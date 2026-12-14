"""清洗人民日报 1998 语料：去文档 ID、去 {拼音} 标签，输出词级/字级 JSONL。

原始文件为 GBK、已分词，每行形如：
    19980101-01-001-001 迈向 充满 希望 的 新 世纪 —— ...
其中 {shang5} 一类是拼音标注，不属于语言内容；行首 ID 也不是训练语料。

输出：
    data/rmrb1998_clean/word/1998-01.jsonl   {"doc": "...", "text": "词 词 词"}
    data/rmrb1998_clean/char/1998-01.jsonl   {"doc": "...", "text": "词词词"}
    data/rmrb1998_clean/stats.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

DOC_RE = re.compile(r"^(\d{8}-\d{2}-\d{3})-\d{3}\s*")
TAG_RE = re.compile(r"\{[^}]*\}")
SPACE_RE = re.compile(r"\s+")
LATIN_RE = re.compile(r"[A-Za-z]")


def iter_month_files(input_dir: Path):
    for path in sorted(input_dir.glob("*.txt")):
        match = re.search(r"1998-(\d{2})", path.name)
        month = match.group(1) if match else path.stem
        yield month, path


def clean_month(path: Path, output_dir: Path, stats: Counter, seen: set[str]):
    word_lines: list[dict] = []
    char_lines: list[dict] = []
    raw = path.read_text(encoding="gbk", errors="replace").splitlines()

    for line in raw:
        stats["lines_read"] += 1
        line = line.strip()
        if not line:
            continue

        doc_match = DOC_RE.match(line)
        doc = doc_match.group(1) if doc_match else "unknown"
        text = DOC_RE.sub("", line)

        tags = TAG_RE.findall(text)
        if tags:
            stats["lines_with_tags"] += 1
            stats["tags_removed"] += len(tags)
            text = TAG_RE.sub("", text)

        word_text = SPACE_RE.sub(" ", text).strip()
        char_text = SPACE_RE.sub("", text).strip()

        if len(char_text) < 2:
            stats["lines_too_short"] += 1
            continue
        if LATIN_RE.search(word_text):
            stats["lines_with_residual_latin"] += 1

        key = (doc, char_text)
        if key in seen:
            stats["duplicates_removed"] += 1
            continue
        seen.add(key)

        word_lines.append({"doc": doc, "text": word_text})
        char_lines.append({"doc": doc, "text": char_text})
        stats["lines_kept"] += 1
        stats["word_tokens"] += len(word_text.split())
        stats["char_tokens"] += len(char_text)

    month = re.search(r"1998-(\d{2})", path.name).group(1)
    for level, rows in (("word", word_lines), ("char", char_lines)):
        target = output_dir / level / f"1998-{month}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return month, len(word_lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/rmrb1998/1998-上半年-带音")
    parser.add_argument("--output", default="data/rmrb1998_clean")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    stats = Counter()
    seen: set[str] = set()
    per_month = {}

    for month, path in iter_month_files(input_dir):
        month, kept = clean_month(path, output_dir, stats, seen)
        per_month[month] = kept
        print(f"1998-{month}: kept {kept} sentences")

    stats["months"] = len(per_month)
    stats["per_month"] = per_month
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
