"""L2 作业11 的真实小规模消融：字符级 TinyBERT 的掩码目标与归一化位置。

不是 300M/8K 的完整复现，而是在可控预算下验证机制：
- 掩码比例 15/30/40%
- 随机 token vs 连续片段掩码
- Pre-LN vs Post-LN

数据：人民日报 1 月训练、2 月测试；中文字符级词表；4 层 d=256、seq=128。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

SEQ_LEN = 128
BATCH = 64
STEPS = 1200
LR = 5e-4
D_MODEL = 256
N_LAYER = 4
N_HEAD = 4
FFN = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
MASK_ID = 4
SEP_ID = 3


def read_texts(path: str, max_chars: int = 1_200_000) -> list[str]:
    texts, total = [], 0
    for line in open(path, encoding="utf-8"):
        obj = json.loads(line)
        texts.append(obj["text"])
        total += len(obj["text"])
        if total >= max_chars:
            break
    return texts


def build_vocab(texts: list[str]) -> dict[str, int]:
    chars = sorted({ch for text in texts for ch in text})
    itos = SPECIALS + chars
    return {ch: i for i, ch in enumerate(itos)}


def encode_blocks(texts: list[str], stoi: dict[str, int]) -> torch.Tensor:
    ids = []
    for text in texts:
        ids.extend(stoi.get(ch, 1) for ch in text)
        ids.append(SEP_ID)
    n = (len(ids) // SEQ_LEN) * SEQ_LEN
    return torch.tensor(ids[:n], dtype=torch.long).view(-1, SEQ_LEN)


def random_mask(seq: torch.Tensor, ratio: float, rng: torch.Generator):
    labels = torch.full_like(seq, -100)
    n = max(1, int(SEQ_LEN * ratio))
    pos = torch.randperm(SEQ_LEN, generator=rng)[:n]
    labels[pos] = seq[pos]
    inp = seq.clone()
    inp[pos] = MASK_ID
    return inp, labels


def span_mask(seq: torch.Tensor, ratio: float, rng: torch.Generator):
    labels = torch.full_like(seq, -100)
    budget = max(1, int(SEQ_LEN * ratio))
    used = torch.zeros(SEQ_LEN, dtype=torch.bool)
    guard = 0
    while used.sum() < budget and guard < 1000:
        guard += 1
        start = int(torch.randint(0, SEQ_LEN, (1,), generator=rng))
        length = int(torch.randint(3, 6, (1,), generator=rng))
        used[start : min(SEQ_LEN, start + length)] = True
    pos = used.nonzero(as_tuple=False).squeeze(-1)
    labels[pos] = seq[pos]
    inp = seq.clone()
    inp[pos] = MASK_ID
    return inp, labels


class TinyBERT(nn.Module):
    def __init__(self, vocab: int, seq_len: int, norm_first: bool):
        super().__init__()
        self.tok = nn.Embedding(vocab, D_MODEL)
        self.pos = nn.Embedding(seq_len, D_MODEL)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEAD, dim_feedforward=FFN,
            dropout=0.1, batch_first=True, norm_first=norm_first,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYER, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, input_ids):
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.tok(input_ids) + self.pos(pos)
        return self.head(self.norm(self.encoder(x)))


def run_config(name, ratio, mode, norm_first, train_blocks, test_blocks, vocab):
    torch.manual_seed(42)
    model = TinyBERT(vocab, SEQ_LEN, norm_first).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    rng = torch.Generator().manual_seed(42)
    started = time.perf_counter()
    model.train()
    for step in range(STEPS):
        idx = torch.randint(0, train_blocks.size(0), (BATCH,))
        inp, labels = [], []
        for seq in train_blocks[idx]:
            i, l = (span_mask if mode == "span" else random_mask)(seq, ratio, rng)
            inp.append(i)
            labels.append(l)
        inp, labels = torch.stack(inp).to(DEVICE), torch.stack(labels).to(DEVICE)
        logits = model(inp)
        loss = loss_fn(logits.view(-1, vocab), labels.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(f"{name} step {step+1}: loss {float(loss):.4f}", flush=True)

    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for start in range(0, test_blocks.size(0), BATCH):
            batch = test_blocks[start : start + BATCH]
            inp, labels = [], []
            for seq in batch:
                i, l = (span_mask if mode == "span" else random_mask)(seq, ratio, rng)
                inp.append(i)
                labels.append(l)
            inp, labels = torch.stack(inp).to(DEVICE), torch.stack(labels).to(DEVICE)
            logits = model(inp)
            total_loss += float(loss_fn(logits.view(-1, vocab), labels.view(-1))) * batch.size(0)
            mask = labels != -100
            correct += int((logits.argmax(-1)[mask] == labels[mask]).sum())
            total += int(mask.sum())
    return {
        "name": name, "ratio": ratio, "mode": mode, "norm_first": norm_first,
        "test_loss": total_loss / test_blocks.size(0),
        "masked_accuracy": correct / max(1, total),
        "seconds": round(time.perf_counter() - started, 1),
    }


def main() -> None:
    train_texts = read_texts("data/rmrb1998_clean/char/1998-01.jsonl")
    test_texts = read_texts("data/rmrb1998_clean/char/1998-02.jsonl")
    stoi = build_vocab(train_texts)
    train_blocks = encode_blocks(train_texts, stoi)
    test_blocks = encode_blocks(test_texts, stoi)
    print("vocab", len(stoi), "train blocks", tuple(train_blocks.shape), "test blocks", tuple(test_blocks.shape))

    configs = [
        ("random_15", 0.15, "random", True),
        ("random_30", 0.30, "random", True),
        ("random_40", 0.40, "random", True),
        ("span_15", 0.15, "span", True),
        ("span_30", 0.30, "span", True),
        ("random_30_postln", 0.30, "random", False),
        ("span_30_postln", 0.30, "span", False),
    ]
    results = []
    for name, ratio, mode, norm_first in configs:
        result = run_config(name, ratio, mode, norm_first, train_blocks, test_blocks, len(stoi))
        results.append(result)
        print(result, flush=True)

    Path("src/L2/work11/ablation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L2/work11/ablation_results.json")


if __name__ == "__main__":
    main()
