"""L2 作业10 任务一：微调 BERT 做中文标点恢复。

输入：data/punct/{train,dev,test}.jsonl
输出：models/punct-bert/，src/L2/work10/metrics.json

标签为“当前字符后应插入的标点”，O 表示不插入。评估同时报告 token 准确率
与标点类 macro-F1；后者不受大量 O 标签主导。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["O", "，", "。", "？", "！", "；", "：", "、"]
MAX_LEN = 202


class PunctDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int = MAX_LEN):
        self.rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        chars = list(row["chars"])[: self.max_len - 2]
        labels = row["labels"][: len(chars)]
        enc = self.tokenizer(
            chars,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        label_ids = [-100] + labels + [-100]
        label_ids += [-100] * (self.max_len - len(label_ids))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }


def evaluate(model, loader, device):
    model.eval()
    true_all, pred_all = [], []
    total_loss = 0.0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
            total_loss += float(out.loss) * batch["labels"].size(0)
            preds = out.logits.argmax(dim=-1)
            mask = batch["labels"] != -100
            true_all.extend(batch["labels"][mask].cpu().tolist())
            pred_all.extend(preds[mask].cpu().tolist())

    label_ids = list(range(1, len(LABELS)))
    per_class = f1_score(true_all, pred_all, labels=label_ids, average=None, zero_division=0)
    punct_true = [y for y in true_all if y != 0]
    punct_pred = [p for y, p in zip(true_all, pred_all) if y != 0]
    return {
        "loss": total_loss / max(1, len(loader.dataset)),
        "token_accuracy": accuracy_score(true_all, pred_all),
        "macro_f1": f1_score(true_all, pred_all, labels=label_ids, average="macro", zero_division=0),
        "punct_accuracy": accuracy_score(punct_true, punct_pred) if punct_true else 0.0,
        "per_class_f1": {LABELS[i]: float(per_class[i - 1]) for i in label_ids},
        "label_counts": {LABELS[i]: int(true_all.count(i)) for i in range(len(LABELS))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/bert-base-chinese")
    parser.add_argument("--data", default="data/punct")
    parser.add_argument("--out", default="models/punct-bert")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--metrics", default="src/L2/work10/metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model, num_labels=len(LABELS), use_kernels=False).to(device)

    train_ds = PunctDataset(Path(args.data) / "train.jsonl", tokenizer)
    dev_ds = PunctDataset(Path(args.data) / "dev.jsonl", tokenizer)
    test_ds = PunctDataset(Path(args.data) / "test.jsonl", tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    best = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss) * batch["labels"].size(0)
            progress.set_postfix(loss=f"{float(loss):.4f}")

        dev = evaluate(model, dev_loader, device)
        dev["epoch"] = epoch
        dev["train_loss"] = running / len(train_ds)
        history.append(dev)
        print(f"epoch {epoch}: train_loss={dev['train_loss']:.4f} "
              f"dev_token_acc={dev['token_accuracy']:.4f} dev_macro_f1={dev['macro_f1']:.4f}")

        if best is None or dev["macro_f1"] > best["macro_f1"]:
            best = dev
            Path(args.out).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)
            print(f"  saved best to {args.out}")

    test = evaluate(model, test_loader, device)
    payload = {
        "config": vars(args),
        "history": history,
        "best_dev": best,
        "test": test,
        "train_seconds": round(time.perf_counter() - started, 1),
        "labels": LABELS,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_dev": best, "test": test, "train_seconds": payload["train_seconds"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
