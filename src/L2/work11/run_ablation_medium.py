"""L2-11 中等规模代理消融：用更大模型/数据/步数，让 MLM 指标离开“随机猜”区间。

与原 run_ablation.py 的区别：
- 数据：1–5 月训练、6 月测试（时间切分，避免同月泄漏）；默认最多 10M 字符训练。
- 模型：默认 8 层、d=384、6 头、FFN=1536（约 14–16M 参数），字符级。
- 评测：默认取前 1024 个测试块，降低评估成本。

仍不是 300M/8K 的复现，而是为了让 15/30/40%、随机/片段、Pre-LN/Post-LN
的差异处在可观察的指标区间内。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
MASK_ID = 4
SEP_ID = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_texts(paths: list[str], max_chars: int) -> list[str]:
    texts, total = [], 0
    for path in paths:
        if not Path(path).exists():
            continue
        for line in open(path, encoding="utf-8"):
            obj = json.loads(line)
            text = obj["text"]
            texts.append(text)
            total += len(text)
            if total >= max_chars:
                return texts
    return texts


def build_vocab(texts: list[str]) -> dict[str, int]:
    chars = sorted({ch for text in texts for ch in text})
    itos = SPECIALS + chars
    return {ch: i for i, ch in enumerate(itos)}


def encode_blocks(texts: list[str], stoi: dict[str, int], seq_len: int) -> torch.Tensor:
    ids = []
    for text in texts:
        ids.extend(stoi.get(ch, 1) for ch in text)
        ids.append(SEP_ID)
    n = (len(ids) // seq_len) * seq_len
    return torch.tensor(ids[:n], dtype=torch.long).view(-1, seq_len)


def random_mask(seq: torch.Tensor, ratio: float, rng: torch.Generator, seq_len: int):
    labels = torch.full_like(seq, -100)
    n = max(1, int(seq_len * ratio))
    pos = torch.randperm(seq_len, generator=rng)[:n]
    labels[pos] = seq[pos]
    inp = seq.clone()
    inp[pos] = MASK_ID
    return inp, labels


def span_mask(seq: torch.Tensor, ratio: float, rng: torch.Generator, seq_len: int):
    labels = torch.full_like(seq, -100)
    budget = max(1, int(seq_len * ratio))
    used = torch.zeros(seq_len, dtype=torch.bool)
    guard = 0
    while used.sum() < budget and guard < 1000:
        guard += 1
        start = int(torch.randint(0, seq_len, (1,), generator=rng))
        length = int(torch.randint(3, 6, (1,), generator=rng))
        used[start : min(seq_len, start + length)] = True
    pos = used.nonzero(as_tuple=False).squeeze(-1)
    labels[pos] = seq[pos]
    inp = seq.clone()
    inp[pos] = MASK_ID
    return inp, labels


class TinyBERT(nn.Module):
    def __init__(self, vocab: int, seq_len: int, norm_first: bool, d_model: int, n_head: int, n_layer: int, ffn: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=ffn,
            dropout=0.1, batch_first=True, norm_first=norm_first,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, input_ids):
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.tok(input_ids) + self.pos(pos)
        return self.head(self.norm(self.encoder(x)))


def run_config(name, ratio, mode, norm_first, train_blocks, test_blocks, vocab, args, warmup_steps=0):
    torch.manual_seed(args.seed)
    model = TinyBERT(
        vocab, args.seq_len, norm_first, args.d_model, args.heads, args.layers, args.ffn
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = None
    if warmup_steps > 0:
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warmup_steps))
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    rng = torch.Generator().manual_seed(args.seed)
    mask = span_mask if mode == "span" else random_mask
    started = time.perf_counter()
    model.train()
    for step in range(args.steps):
        idx = torch.randint(0, train_blocks.size(0), (args.batch_size,))
        inp, labels = [], []
        for seq in train_blocks[idx]:
            i, l = mask(seq, ratio, rng, args.seq_len)
            inp.append(i)
            labels.append(l)
        inp = torch.stack(inp).to(DEVICE)
        labels = torch.stack(labels).to(DEVICE)
        logits = model(inp)
        loss = loss_fn(logits.view(-1, vocab), labels.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        if (step + 1) % 200 == 0:
            print(f"{name} step {step + 1}/{args.steps}: loss {float(loss):.4f}", flush=True)

    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    eval_rng = torch.Generator().manual_seed(args.seed + 1)
    with torch.inference_mode():
        for start in range(0, test_blocks.size(0), args.batch_size):
            batch = test_blocks[start : start + args.batch_size]
            inp, labels = [], []
            for seq in batch:
                i, l = mask(seq, ratio, eval_rng, args.seq_len)
                inp.append(i)
                labels.append(l)
            inp = torch.stack(inp).to(DEVICE)
            labels = torch.stack(labels).to(DEVICE)
            logits = model(inp)
            total_loss += float(loss_fn(logits.view(-1, vocab), labels.view(-1))) * batch.size(0)
            m = labels != -100
            correct += int((logits.argmax(-1)[m] == labels[m]).sum())
            total += int(m.sum())
    return {
        "name": name,
        "ratio": ratio,
        "mode": mode,
        "norm_first": norm_first,
        "test_loss": total_loss / max(1, test_blocks.size(0)),
        "masked_accuracy": correct / max(1, total),
        "seconds": round(time.perf_counter() - started, 1),
        "params": sum(p.numel() for p in model.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-files", nargs="+", default=[f"data/rmrb1998_clean/char/1998-0{m}.jsonl" for m in range(1, 6)])
    parser.add_argument("--test-file", default="data/rmrb1998_clean/char/1998-06.jsonl")
    parser.add_argument("--max-train-chars", type=int, default=10_000_000)
    parser.add_argument("--max-test-chars", type=int, default=2_000_000)
    parser.add_argument("--test-blocks", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="src/L2/work11/ablation_results_medium.json")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--warmup-steps", type=int, default=0)
    args = parser.parse_args()

    train_texts = read_texts(args.train_files, args.max_train_chars)
    test_texts = read_texts([args.test_file], args.max_test_chars)
    stoi = build_vocab(train_texts)
    train_blocks = encode_blocks(train_texts, stoi, args.seq_len)
    test_blocks = encode_blocks(test_texts, stoi, args.seq_len)[: args.test_blocks]
    print(
        "train chars", sum(len(t) for t in train_texts),
        "test blocks", tuple(test_blocks.shape),
        "train blocks", tuple(train_blocks.shape),
        "vocab", len(stoi),
        flush=True,
    )

    all_configs = {
        "random_15": (0.15, "random", True, 0),
        "random_30": (0.30, "random", True, 0),
        "random_40": (0.40, "random", True, 0),
        "span_30": (0.30, "span", True, 0),
        "random_30_postln": (0.30, "random", False, 0),
        "random_30_postln_warmup": (0.30, "random", False, max(1, args.warmup_steps or int(0.1 * args.steps))),
    }
    selected = args.configs or ["random_15", "random_30", "random_40", "span_30", "random_30_postln"]
    results = []
    for name in selected:
        ratio, mode, norm_first, warmup = all_configs[name]
        result = run_config(name, ratio, mode, norm_first, train_blocks, test_blocks, len(stoi), args, warmup_steps=warmup)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
