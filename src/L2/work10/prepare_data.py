"""为 BERT 标点恢复准备数据。

输入：data/rmrb1998_clean/char/1998-01.jsonl（每行 {"doc","text"}，text 含标点）
输出：data/punct/{train,dev,test}.jsonl，每行 {"doc","chars","labels"}

标签定义：每个输入字符对应“它后面应插入的标点”，O 表示不插入。
只保留中文与数字，去掉引号、括号、破折号等非目标符号；省略号统一视为句号。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["O", "，", "。", "？", "！", "；", "：", "、"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
PRIORITY = {"。": 5, "？": 4, "！": 4, "；": 3, "：": 3, "，": 2, "、": 1}

KEEP = set("0123456789０１２３４５６７８９")
TARGET = set("，。？！；：、")
ELLIPSIS = set("…")
SKIP = set("“”‘’（）《》〈〉【】[]{}<>·—～- \t\r\n\u3000")


def normalize_sentence(text: str) -> tuple[str, list[int]]:
    """返回去掉目标标点后的字符序列，以及每个字符后的标点标签。"""
    chars: list[str] = []
    labels: list[int] = []

    for ch in text:
        if ch in TARGET or ch in ELLIPSIS:
            label = "。" if ch in ELLIPSIS else ch
            if not chars:
                continue
            prev = labels[-1]
            prev_label = LABELS[prev]
            if prev_label == "O" or PRIORITY[label] > PRIORITY.get(prev_label, 0):
                labels[-1] = LABEL_TO_ID[label]
            continue
        if ch in SKIP:
            continue
        if "\u4e00" <= ch <= "\u9fff" or ch in KEEP:
            chars.append(ch)
            labels.append(0)

    return "".join(chars), labels


def chunk_sentence(chars: str, labels: list[int], size: int) -> list[tuple[str, list[int]]]:
    return [
        (chars[i : i + size], labels[i : i + size])
        for i in range(0, len(chars), size)
        if len(chars[i : i + size]) >= 8
    ]


def split_docs(docs: dict[str, list[str]], seed: int = 42):
    keys = sorted(docs)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_train = int(n * 0.9)
    n_dev = int(n * 0.95)
    return set(keys[:n_train]), set(keys[n_train:n_dev]), set(keys[n_dev:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/rmrb1998_clean/char/1998-01.jsonl")
    parser.add_argument("--output", default="data/punct")
    parser.add_argument("--chunk-size", type=int, default=200)
    args = parser.parse_args()

    docs: dict[str, list[str]] = defaultdict(list)
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            docs[obj["doc"]].append(obj["text"])

    train_docs, dev_docs, test_docs = split_docs(docs)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    label_counts = Counter()
    for split_name, split_docs_set in (
        ("train", train_docs),
        ("dev", dev_docs),
        ("test", test_docs),
    ):
        with (out_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as out:
            for doc in sorted(split_docs_set):
                for text in docs[doc]:
                    chars, labels = normalize_sentence(text)
                    for chunk, chunk_labels in chunk_sentence(chars, labels, args.chunk_size):
                        out.write(
                            json.dumps(
                                {"doc": doc, "chars": chunk, "labels": chunk_labels},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        stats[f"{split_name}_chunks"] += 1
                        stats[f"{split_name}_chars"] += len(chunk)
                        if split_name == "train":
                            label_counts.update(chunk_labels)

    meta = {
        "labels": LABELS,
        "label_counts_train": {LABELS[i]: label_counts.get(i, 0) for i in range(len(LABELS))},
        "stats": dict(stats),
        "source": args.input,
        "chunk_size": args.chunk_size,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
