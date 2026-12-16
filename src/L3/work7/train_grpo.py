"""L3 作业7 小实验：Qwen3.5-0.8B 的 LoRA GRPO。

奖励：最终 \\boxed{} 与 gold 完全一致得 1.0，格式正确再加 0.1。
数据：data/l3_arith/train.jsonl，只给 prompt，不给示范答案。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from trl import GRPOConfig, GRPOTrainer

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_PATH = "G:/Models/HF/Qwen/Qwen3.5-0.8B"
REWARD_MODE = "exact"
BOX_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_boxed(text: str) -> str | None:
    matches = BOX_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip().replace(",", "").replace(" ", "")


def reward_func(completions, answer, product=None, **kwargs):
    rewards = []
    for i, (completion, gold) in enumerate(zip(completions, answer)):
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        pred = extract_boxed(text)
        reward = 1.0 if pred == gold else 0.0
        if pred is not None:
            reward += 0.1
        if REWARD_MODE == "partial" and product is not None and product[i]:
            if str(product[i]) in text:
                reward += 0.2
        rewards.append(reward)
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--out", default="models/qwen08-grpo")
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--data", default="data/l3_arith/train.jsonl")
    parser.add_argument("--reward-mode", choices=["exact", "partial"], default="exact")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--metrics-out", default="src/L3/work7/grpo_metrics.json")
    args = parser.parse_args()
    global REWARD_MODE
    REWARD_MODE = args.reward_mode

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )

    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print("initialized from adapter", args.init_adapter)

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    ds = Dataset.from_list(
        [{"prompt": [{"role": "user", "content": r["prompt"]}], "answer": r["gold"], "product": r.get("product", "")} for r in rows]
    )

    config = GRPOConfig(
        output_dir=args.out,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr,
        logging_steps=5,
        save_steps=args.max_steps,
        bf16=True,
        report_to=[],
        remove_unused_columns=False,
        temperature=1.0,
        beta=args.beta,
        loss_type="grpo",
        use_vllm=False,
        seed=args.seed,
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules="all-linear",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_func],
        args=config,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=None if args.init_adapter else lora,
    )
    started = time.perf_counter()
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    metrics = {
        "train_seconds": round(time.perf_counter() - started, 1),
        "steps": args.max_steps,
        "seed": args.seed,
        "reward_mode": args.reward_mode,
        "num_generations": args.num_generations,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "beta": args.beta,
        "data": args.data,
        "init_adapter": args.init_adapter,
    }
    out_metrics = Path(args.metrics_out)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
