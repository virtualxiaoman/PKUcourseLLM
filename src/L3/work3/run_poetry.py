"""L3 作业3：唐诗英译的三种提示对照。

A 直接翻译
B 任务标准（受众、意象、情感张力、拟人关系、注释范围）
C 任务标准 + 一个边界示例（另一首诗的直译/改译对照）

每首诗每个版本生成 1 个候选；人工 rubric 评分见报告。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.qwen import QwenText  # noqa: E402

POEMS = [
    {
        "id": "du_mu_farewell",
        "title": "杜牧《赠别二首·其二》",
        "text": "多情却似总无情，唯觉尊前笑不成。\n蜡烛有心还惜别，替人垂泪到天明。",
    },
    {
        "id": "wang_wei_deer_park",
        "title": "王维《鹿柴》",
        "text": "空山不见人，但闻人语响。\n返景入深林，复照青苔上。",
    },
    {
        "id": "li_bai_quiet_night",
        "title": "李白《静夜思》",
        "text": "床前明月光，疑是地上霜。\n举头望明月，低头思故乡。",
    },
]

EXAMPLE = (
    "示例（另一首诗）：\n"
    "原文：春眠不觉晓，处处闻啼鸟。\n"
    "直译：Spring sleep does not know it is dawn; everywhere birds are heard.\n"
    "改译：I wake to spring, unaware of the dawn; birds are singing everywhere.\n"
)


def prompt(version: str, poem: dict) -> str:
    body = f"{poem['title']}\n{poem['text']}"
    if version == "A_direct":
        return f"翻译成英文：\n{body}"
    if version == "B_standard":
        return (
            "面向不了解中文的读者，把这首诗翻译成英文。保留原诗的核心意象、情感张力与拟人关系；"
            "说明你允许的注释范围与改写自由度；不要只追求押韵。\n" + body
        )
    if version == "C_example":
        return (
            "面向不了解中文的读者，把这首诗翻译成英文。保留原诗的核心意象、情感张力与拟人关系；"
            "说明你允许的注释范围与改写自由度；不要只追求押韵。\n"
            + EXAMPLE
            + "\n现在翻译：\n"
            + body
        )
    raise ValueError(version)


def main() -> None:
    qwen = QwenText()
    rows = []
    for poem in POEMS:
        for version in ("A_direct", "B_standard", "C_example"):
            out = qwen.chat(QwenText.user(prompt(version, poem)), max_new_tokens=260, temperature=0.7, seed=42)
            rows.append({"poem": poem["id"], "version": version, **out})
            print(f"[{poem['id']} / {version}] {out['answer'][:160]}")

    Path("src/L3/work3/results.json").write_text(
        json.dumps({"poems": POEMS, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L3/work3/results.json")


if __name__ == "__main__":
    main()
