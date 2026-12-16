"""生成多步算术分布外测试集：训练是两位数 a×b+c，测试用三位数 a（100–999）。"""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_item(a: int, b: int, c: int) -> dict:
    p = a * b
    ans = p + c
    prompt = f"计算 {a} × {b} + {c}。请逐步计算，最后一行写成 \\boxed{{答案}}。"
    cot = f"{a} × {b} = {p}\n{p} + {c} = {ans}\n\\boxed{{{ans}}}"
    return {"prompt": prompt, "answer": cot, "gold": str(ans), "a": a, "b": b, "c": c, "product": str(p)}


def main() -> None:
    rng = random.Random(2026)
    triples = [(a, b, c) for a in range(100, 1000) for b in range(10, 100) for c in range(10, 100)]
    rng.shuffle(triples)
    out = Path("data/l3_arith_multi_ood/test.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for a, b, c in triples[:100]:
            fh.write(json.dumps(make_item(a, b, c), ensure_ascii=False) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
