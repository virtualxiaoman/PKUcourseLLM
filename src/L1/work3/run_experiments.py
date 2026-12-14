"""L1 作业3实验：n-gram 训练、困惑度对比与文本生成。

用法示例：
    .venv/Scripts/python.exe src/L1/work3/run_experiments.py \
        --level word --months 01 --orders 2,3,4 --generation

    .venv/Scripts/python.exe src/L1/work3/run_experiments.py \
        --level both --months all --orders 3 --no-generation
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ngram_lm import NGramLM

PROMPT = "在阳光明媚的五月，我们学校胜利召开了"
JM_LAMBDAS = (0.5, 0.7, 0.9)


def load_docs(level: str, months: str) -> dict[str, list[str]]:
    if months == "all":
        paths = sorted(Path("data/rmrb1998_clean").glob(f"{level}/*.jsonl"))
    else:
        paths = [Path("data/rmrb1998_clean") / level / f"1998-{months}.jsonl"]
    docs: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run clean_corpus.py first")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                docs[obj["doc"]].append(obj["text"])
    return docs


def split_docs(docs: dict[str, list[str]], seed: int = 42):
    keys = sorted(docs)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_train = int(n * 0.9)
    n_dev = int(n * 0.95)
    train = [s for k in keys[:n_train] for s in docs[k]]
    dev = [s for k in keys[n_train:n_dev] for s in docs[k]]
    test = [s for k in keys[n_dev:] for s in docs[k]]
    return train, dev, test, len(keys)


def run_one(level: str, months: str, order: int, generation: bool) -> dict:
    docs = load_docs(level, months)
    train, dev, test, n_docs = split_docs(docs)
    model = NGramLM(order=order, level=level, build_index=generation)
    stats = model.fit(train)

    results = []
    # JM：在 dev 上选 lambda，再报告 test
    best_jm = None
    for lam in JM_LAMBDAS:
        model.jm_lambda = lam
        model.set_smoothing("jm")
        dev_ppl = model.perplexity(dev)
        if best_jm is None or dev_ppl < best_jm[1]:
            best_jm = (lam, dev_ppl)
    model.jm_lambda = best_jm[0]
    model.set_smoothing("jm")
    results.append(
        {
            "smoothing": "jm",
            "jm_lambda": best_jm[0],
            "dev_ppl": best_jm[1],
            "test_ppl": model.perplexity(test),
        }
    )

    # KN：D 由 count-of-counts 自动估计
    model.set_smoothing("kn")
    results.append(
        {
            "smoothing": "kn",
            "jm_lambda": None,
            "dev_ppl": model.perplexity(dev),
            "test_ppl": model.perplexity(test),
        }
    )

    record = {
        "level": level,
        "months": months,
        "order": order,
        "documents": n_docs,
        "train_sentences": len(train),
        "dev_sentences": len(dev),
        "test_sentences": len(test),
        "vocab_size": stats.vocab_size,
        "tokens": stats.tokens,
        "counts": stats.counts,
        "fit_seconds": round(stats.fit_seconds, 3),
        "results": results,
    }

    if generation:
        model.set_smoothing("kn")
        samples = []
        for temperature in (0.7, 1.0, 1.3):
            for seed in (42, 43, 44):
                out = model.generate(PROMPT, max_new=40 if level == "word" else 80,
                                     temperature=temperature, top_k=20, seed=seed)
                samples.append(out)
        record["generation"] = samples
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=["word", "char", "both"], default="word")
    parser.add_argument("--months", default="01", help="01..06 或 all")
    parser.add_argument("--orders", default="2,3,4")
    parser.add_argument("--generation", action="store_true")
    parser.add_argument("--out", default="src/L1/work3/results.json")
    args = parser.parse_args()

    levels = ["word", "char"] if args.level == "both" else [args.level]
    orders = [int(x) for x in args.orders.split(",")]
    records = []
    for level in levels:
        for order in orders:
            print(f"\n=== level={level} months={args.months} order={order} ===", flush=True)
            record = run_one(level, args.months, order, args.generation)
            records.append(record)
            print(f"vocab={record['vocab_size']} tokens={record['tokens']} "
                  f"fit={record['fit_seconds']}s counts={record['counts']}")
            for r in record["results"]:
                lam = f"lambda={r['jm_lambda']}" if r["jm_lambda"] else ""
                print(f"  {r['smoothing']:<2} {lam:<10} dev_ppl={r['dev_ppl']:.2f} "
                      f"test_ppl={r['test_ppl']:.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
