"""L3 作业7 小实验：Qwen3.5-0.8B 的 LoRA SFT。

数据：data/l3_arith/train.jsonl（2 位数乘法，带模板 CoT）。
做法：prompt 部分 loss mask 为 -100，只对答案与 \\boxed{} 计算 NLL。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_PATH = "G:/Models/HF/Qwen/Qwen3.5-0.8B"


class SFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int = 256):
        self.rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        answer = row["answer"] + self.tokenizer.eos_token
        p_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: self.max_len]
        labels = [-100] * len(p_ids) + a_ids
        labels = labels[: self.max_len]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "labels": torch.tensor(labels),
        }


def collate(batch):
    max_len = max(x["input_ids"].size(0) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - x["input_ids"].size(0)
        input_ids.append(torch.cat([x["input_ids"], torch.zeros(pad, dtype=torch.long)]))
        attention_mask.append(torch.cat([x["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/l3_arith/train.jsonl")
    parser.add_argument("--out", default="models/qwen08-sft-lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-out", default="src/L3/work7/sft_metrics.json")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = SFTDataset(args.data, tokenizer)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=generator)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    steps_per_epoch = len(loader)
    total_steps = args.max_steps or (int(steps_per_epoch * args.epochs) if not args.smoke else 5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / max(1, int(0.1 * total_steps)))
        * max(0.0, 1 - step / max(1, total_steps)),
    )

    model.train()
    started = time.perf_counter()
    running = 0.0
    step = 0
    progress = tqdm(total=total_steps, desc="sft")
    while step < total_steps:
        for batch in loader:
            batch = {k: v.to("cuda") for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss)
            step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{float(loss):.4f}")
            if step % 20 == 0:
                print(f"step {step}/{total_steps} loss {running / 20:.4f}", flush=True)
                running = 0.0
            if step >= total_steps:
                break
    progress.close()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    metrics = {
        "steps": step,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_seconds": round(time.perf_counter() - started, 1),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics["seed"] = args.seed
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
