"""生成 2 位数乘法的可验证数据，用于 SFT 与 GRPO 对照。

任务：计算 a × b，要求逐步计算，最后一行写 \\boxed{答案}。
标签：最终整数答案可程序精确校验，适合 RLVR（可验证奖励）。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make_item(a: int, b: int) -> dict:
    high = (b // 10) * 10
    low = b % 10
    p_high = a * high
    p_low = a * low
    ans = a * b
    prompt = f"计算 {a} × {b}。请逐步计算，最后一行写成 \\boxed{{答案}}。"
    cot = (
        f"{a} × {b} = {a} × {high} + {a} × {low} "
        f"= {p_high} + {p_low} = {ans}\n\\boxed{{{ans}}}"
    )
    return {"prompt": prompt, "answer": cot, "gold": str(ans), "a": a, "b": b}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/l3_arith")
    parser.add_argument("--train", type=int, default=1500)
    parser.add_argument("--dev", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pairs = [(a, b) for a in range(11, 100) for b in range(11, 100)]
    rng.shuffle(pairs)
    total = args.train + args.dev + args.test
    pairs = pairs[:total]
    splits = {
        "train": pairs[: args.train],
        "dev": pairs[args.train : args.train + args.dev],
        "test": pairs[args.train + args.dev :],
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, chunk in splits.items():
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for a, b in chunk:
                fh.write(json.dumps(make_item(a, b), ensure_ascii=False) + "\n")
        print(name, len(chunk))

    print(json.dumps(make_item(37, 58), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
