"""L3 作业3 的独立盲评：用 Qwen3.5-2B 作为第二评审，隐藏版本标签并随机顺序。

评审只看到“原诗 + 译文”，不知道 A/B/C 版本；按含义、意象、语气、英文四项 1–5 打分。
输出 JSON；与作者 rubric 做一致性比较。
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.qwen import QwenText  # noqa: E402

QWEN_2B = "G:/Models/HF/Qwen/Qwen3.5-2B"
SCORE_RE = re.compile(r"\{[^{}]*\"meaning\"[^{}]*\}", re.S)

JUDGE_SYSTEM = (
    "你是一位独立、严格的诗歌翻译评审。你只看到原诗和一份匿名英文译文，"
    "不知道译者使用了什么提示。请按四项各 1–5 分打分：含义（是否忠实）、"
    "意象（核心意象是否保留）、语气（情感张力是否传达）、英文（是否自然）。"
    "不要因为英文流畅就忽略含义错误。只输出 JSON，不要解释。"
)


def parse_scores(text: str):
    match = SCORE_RE.search(text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return {k: int(obj[k]) for k in ("meaning", "imagery", "tone", "english")}
    except Exception:
        return None


def main() -> None:
    data = json.loads(Path("src/L3/work3/results.json").read_text(encoding="utf-8"))
    poems = {p["id"]: p for p in data["poems"]}
    qwen = QwenText(model_path=QWEN_2B)

    rows = []
    for poem_id, poem in poems.items():
        candidates = [r for r in data["rows"] if r["poem"] == poem_id]
        random.Random(42).shuffle(candidates)
        for index, row in enumerate(candidates):
            prompt = (
                f"原诗：{poem['title']}\n{poem['text']}\n\n"
                f"匿名英文译文：\n{row['answer']}\n\n"
                "请输出 JSON：{\"meaning\":1-5,\"imagery\":1-5,\"tone\":1-5,\"english\":1-5}"
            )
            out = qwen.chat(
                [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                max_new_tokens=120,
            )
            scores = parse_scores(out["answer"])
            rows.append({
                "poem": poem_id,
                "anonymous_index": index,
                "version": row["version"],
                "scores": scores,
                "raw": out["answer"],
            })
            print(poem_id, index, row["version"], scores)

    valid = [r for r in rows if r["scores"]]
    summary = {}
    for version in ("A_direct", "B_standard", "C_example"):
        vals = [r["scores"] for r in valid if r["version"] == version]
        summary[version] = {
            "n": len(vals),
            "mean_total": sum(sum(v.values()) for v in vals) / max(1, len(vals)),
            "mean_meaning": sum(v["meaning"] for v in vals) / max(1, len(vals)),
            "mean_imagery": sum(v["imagery"] for v in vals) / max(1, len(vals)),
            "mean_tone": sum(v["tone"] for v in vals) / max(1, len(vals)),
            "mean_english": sum(v["english"] for v in vals) / max(1, len(vals)),
        }
    payload = {"summary": summary, "rows": rows}
    Path("src/L3/work3/blind_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote src/L3/work3/blind_eval.json")


if __name__ == "__main__":
    main()
