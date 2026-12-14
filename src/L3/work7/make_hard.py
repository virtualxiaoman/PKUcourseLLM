"""生成 harder 算术集：3 位数 × 2 位数，用于检查 SFT 的难度带与 GRPO 是否有奖励方差。"""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_item(a: int, b: int) -> dict:
    high = (b // 10) * 10
    low = b % 10
    ans = a * b
    prompt = f"计算 {a} × {b}。请逐步计算，最后一行写成 \\boxed{{答案}}。"
    cot = (
        f"{a} × {b} = {a} × {high} + {a} × {low} "
        f"= {a * high} + {a * low} = {ans}\n\\boxed{{{ans}}}"
    )
    return {"prompt": prompt, "answer": cot, "gold": str(ans), "a": a, "b": b}


def main() -> None:
    rng = random.Random(7)
    pairs = [(a, b) for a in range(100, 1000) for b in range(11, 100)]
    rng.shuffle(pairs)
    train, test = pairs[:500], pairs[500:600]
    out = Path("data/l3_arith_hard")
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in (("train", train), ("test", test)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for a, b in chunk:
                fh.write(json.dumps(make_item(a, b), ensure_ascii=False) + "\n")
    print(json.dumps(make_item(*test[0]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
