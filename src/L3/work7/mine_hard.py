"""用 SFT-50 在多步算术训练池上筛出失败 prompt，写成 hard_train.jsonl。

用途：GRPO 在“全对”的 prompt 上没有梯度；先挖难例，再在难例上做组内比较。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL = "G:/Models/HF/Qwen/Qwen3.5-0.8B"
ADAPTER = "models/qwen08-sft50-multi"
BOX_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract(text: str):
    m = BOX_RE.findall(text)
    return m[-1].strip().replace(",", "").replace(" ", "") if m else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/l3_arith_multi/train.jsonl")
    parser.add_argument("--adapter", default="models/qwen08-sft50-multi")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", default="data/l3_arith_multi/hard_train.jsonl")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")][: args.limit]
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()

    hard = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
                )
                for r in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
            )
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for row, text in zip(batch, texts):
                if extract(text) != row["gold"]:
                    hard.append(row)
            print(f"{start + len(batch)}/{len(rows)} hard={len(hard)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in hard:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(hard)} hard prompts to {out_path}")


if __name__ == "__main__":
    main()
