"""生成多步算术数据：a × b + c，用于制造“有时成功”的难度带。"""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_item(a: int, b: int, c: int) -> dict:
    p = a * b
    ans = p + c
    prompt = f"计算 {a} × {b} + {c}。请逐步计算，最后一行写成 \\boxed{{答案}}。"
    cot = f"{a} × {b} = {p}\n{p} + {c} = {ans}\n\\boxed{{{ans}}}"
    return {
        "prompt": prompt,
        "answer": cot,
        "gold": str(ans),
        "a": a,
        "b": b,
        "c": c,
        "product": str(p),
    }


def main() -> None:
    rng = random.Random(123)
    triples = [(a, b, c) for a in range(10, 100) for b in range(10, 100) for c in range(10, 100)]
    rng.shuffle(triples)
    train, dev, test = triples[:1500], triples[1500:1700], triples[1700:1900]
    out = Path("data/l3_arith_multi")
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in (("train", train), ("dev", dev), ("test", test)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for a, b, c in chunk:
                fh.write(json.dumps(make_item(a, b, c), ensure_ascii=False) + "\n")
    with (out / "train200.jsonl").open("w", encoding="utf-8") as fh:
        for a, b, c in train[:200]:
            fh.write(json.dumps(make_item(a, b, c), ensure_ascii=False) + "\n")
    print(json.dumps(make_item(*train[0]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
