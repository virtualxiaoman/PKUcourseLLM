"""L2 作业3 第 5 章练习：HuggingFace Datasets 的加载、map、filter、切分与本地保存。

使用本地人民日报清洗语料，不下载外部数据集。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_DATASETS_CACHE", str(Path(".cache/hf_datasets").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from datasets import Dataset, load_from_disk  # noqa: E402

SOURCE = "data/rmrb1998_clean/char/1998-01.jsonl"
OUT_DIR = "data/hf_demo"


def main() -> None:
    ds = Dataset.from_json(SOURCE)
    print("原始数据:", ds)
    print("列:", ds.column_names, "行数:", len(ds))

    ds = ds.map(
        lambda batch: {"n_chars": [len(text) for text in batch["text"]]},
        batched=True,
        desc="统计字符数",
    )
    print("增加 n_chars 后的列:", ds.column_names)

    filtered = ds.filter(lambda row: row["n_chars"] >= 20, desc="过滤短句")
    print("过滤后行数:", len(filtered))

    split = filtered.train_test_split(test_size=0.1, seed=42)
    print("切分:", {name: len(part) for name, part in split.items()})

    split.save_to_disk(OUT_DIR)
    reloaded = load_from_disk(OUT_DIR)
    print("从磁盘重载:", {name: len(part) for name, part in reloaded.items()})
    print("首行:", reloaded["train"][0])

    stats = {
        "source": SOURCE,
        "rows": len(ds),
        "rows_after_filter": len(filtered),
        "splits": {name: len(part) for name, part in split.items()},
        "mean_chars": sum(ds["n_chars"]) / len(ds),
        "max_chars": max(ds["n_chars"]),
    }
    Path("src/L2/work3/datasets_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
