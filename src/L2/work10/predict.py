"""L2 作业10 任务二：长文标点恢复的滑窗与 Batch 解码。

对比两种做法：
1) baseline：每次 400 字，只取前 300 字，遇到句号截断后作为下一次起点，串行执行；
2) batch：一次构造全部 400 字窗口（stride=300），批量前向，按字符平均 logits，
   再统一 argmax 与插标点。

用法：
    .venv/Scripts/python.exe src/L2/work10/predict.py --benchmark
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from prepare_data import LABELS, normalize_sentence

PERIOD_IDS = {2, 3, 4}  # 。？！


class Punctuator:
    def __init__(self, model_dir: str = "models/punct-bert", device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir, use_kernels=False).to(self.device).eval()

    def _forward(self, chunks: list[str]) -> list[np.ndarray]:
        enc = self.tokenizer(
            [list(c) for c in chunks],
            is_split_into_words=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(**enc).logits.float().cpu().numpy()
        results = []
        for i, chunk in enumerate(chunks):
            results.append(logits[i, 1 : 1 + len(chunk)])
        return results

    def predict_labels(self, chars: str, batch_size: int = 16) -> np.ndarray:
        if not chars:
            return np.zeros(0, dtype=int)
        chunks = [chars[i : i + 400] for i in range(0, len(chars), 400)]
        outputs = []
        for i in range(0, len(chunks), batch_size):
            outputs.extend(self._forward(chunks[i : i + batch_size]))
        return np.concatenate(outputs, axis=0).argmax(axis=-1)

    @staticmethod
    def insert_punctuation(chars: str, labels: np.ndarray) -> str:
        pieces = []
        for ch, label in zip(chars, labels):
            pieces.append(ch)
            if label:
                pieces.append(LABELS[int(label)])
        return "".join(pieces)

    def restore(self, text: str) -> str:
        chars, _ = normalize_sentence(text)
        labels = self.predict_labels(chars)
        return self.insert_punctuation(chars, labels)

    # ---------- baseline：串行滑窗，句号截断 ----------

    def restore_baseline(self, text: str, window: int = 400, take: int = 300) -> tuple[str, int]:
        chars, _ = normalize_sentence(text)
        out_chars: list[str] = []
        out_labels: list[int] = []
        start = 0
        windows = 0
        while start < len(chars):
            chunk = chars[start : start + window]
            preds = self.predict_labels(chunk)
            windows += 1
            limit = min(take, len(preds))
            cut = limit
            for j in range(limit - 1, -1, -1):
                if int(preds[j]) in PERIOD_IDS:
                    cut = j + 1
                    break
            cut = max(1, cut)
            out_chars.extend(chunk[:cut])
            out_labels.extend(int(x) for x in preds[:cut])
            start += cut
        return self.insert_punctuation("".join(out_chars), np.array(out_labels)), windows

    # ---------- batch：窗口并行 + logits 平均 ----------

    def restore_batch(self, text: str, window: int = 400, stride: int = 300,
                      batch_size: int = 16) -> tuple[str, int]:
        chars, _ = normalize_sentence(text)
        if not chars:
            return "", 0
        starts = list(range(0, max(1, len(chars) - window + 1), stride))
        if starts[-1] + window < len(chars):
            starts.append(max(0, len(chars) - window))
        chunks = [chars[s : s + window] for s in starts]
        sums = np.zeros((len(chars), len(LABELS)), dtype=np.float32)
        counts = np.zeros(len(chars), dtype=np.float32)
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_starts = starts[i : i + batch_size]
            for start, logits in zip(batch_starts, self._forward(batch_chunks)):
                end = min(len(chars), start + len(logits))
                sums[start:end] += logits[: end - start]
                counts[start:end] += 1
        labels = (sums / np.maximum(counts[:, None], 1)).argmax(axis=-1)
        return self.insert_punctuation(chars, labels), len(chunks)


def load_test_texts(limit: int = 5) -> list[dict]:
    rows = []
    with open("data/punct/test.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/punct-bert")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--out", default="src/L2/work10/inference_benchmark.json")
    args = parser.parse_args()

    pun = Punctuator(args.model)

    samples = []
    for row in load_test_texts(5):
        gold_chars = row["chars"]
        gold = Punctuator.insert_punctuation(gold_chars, np.array(row["labels"]))
        restored = pun.restore(gold_chars)
        samples.append({"gold": gold, "restored": restored})
        print("\nGOLD    :", gold[:160])
        print("RESTORED:", restored[:160])

    if args.benchmark:
        # 用测试集前 20 句拼成一篇约 2000 字的长文
        with open("data/punct/test.jsonl", encoding="utf-8") as fh:
            rows = [json.loads(next(fh)) for _ in range(20)]
        long_gold = "".join(Punctuator.insert_punctuation(r["chars"], np.array(r["labels"])) for r in rows)
        chars, _ = normalize_sentence(long_gold)

        # warmup
        pun.restore_baseline(chars[:800])
        pun.restore_batch(chars[:800])

        t0 = time.perf_counter()
        baseline_text, baseline_windows = pun.restore_baseline(long_gold)
        baseline_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        batch_text, batch_windows = pun.restore_batch(long_gold)
        batch_seconds = time.perf_counter() - t0

        result = {
            "chars": len(chars),
            "baseline_seconds": round(baseline_seconds, 3),
            "batch_seconds": round(batch_seconds, 3),
            "speedup": round(baseline_seconds / max(batch_seconds, 1e-9), 2),
            "baseline_windows": baseline_windows,
            "batch_windows": batch_windows,
            "texts_equal": baseline_text == batch_text,
            "diff_index": next((i for i, (a, b) in enumerate(zip(baseline_text, batch_text)) if a != b), None),
            "baseline_text": baseline_text,
            "batch_text": batch_text,
            "samples": samples,
        }
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "samples"},
                         ensure_ascii=False, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
