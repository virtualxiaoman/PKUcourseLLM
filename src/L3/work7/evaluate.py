"""L3 作业7：评测 base / SFT / GRPO 在 2 位数乘法上的准确率与格式率。"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_PATH = "G:/Models/HF/Qwen/Qwen3.5-0.8B"
BOX_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_boxed(text: str) -> str | None:
    matches = BOX_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip().replace(",", "").replace(" ", "")


@torch.inference_mode()
def evaluate(model, tokenizer, rows, batch_size: int = 8, max_new_tokens: int = 128):
    model.eval()
    correct = format_ok = 0
    lengths = []
    outputs = []
    started = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for row, text in zip(batch, texts):
            pred = extract_boxed(text)
            format_ok += int(pred is not None)
            correct += int(pred == row["gold"])
            lengths.append(len(text))
            outputs.append({"prompt": row["prompt"], "gold": row["gold"], "pred": pred, "text": text})
    seconds = time.perf_counter() - started
    return {
        "accuracy": correct / len(rows),
        "format_rate": format_ok / len(rows),
        "avg_output_chars": sum(lengths) / len(lengths),
        "seconds": round(seconds, 1),
        "examples": outputs[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", default="src/L3/work7/eval_results.json")
    parser.add_argument("--test", default="data/l3_arith/test.jsonl")
    parser.add_argument("--sft", default="models/qwen08-sft-lora")
    parser.add_argument("--grpo", default="models/qwen08-grpo")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.test, encoding="utf-8")][: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )

    results = {"test_size": len(rows), "models": {}}
    if not args.skip_base:
        print("evaluating base ...", flush=True)
        results["models"]["base"] = evaluate(base, tokenizer, rows)
    del base
    torch.cuda.empty_cache()

    for name, path in (("sft", args.sft), ("grpo", args.grpo)):
        if not Path(path).exists():
            print(f"skip {name}: {path} not found")
            continue
        print(f"evaluating {name} ...", flush=True)
        fresh = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
        )
        model = PeftModel.from_pretrained(fresh, path)
        results["models"][name] = evaluate(model, tokenizer, rows)
        del model, fresh
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, r in results["models"].items():
        print(f"{name}: acc={r['accuracy']:.4f} format={r['format_rate']:.4f} "
              f"chars={r['avg_output_chars']:.1f} time={r['seconds']}s")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
