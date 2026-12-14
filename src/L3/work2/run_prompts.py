"""L3 作业2：用可核查的规则翻译任务检验三条提示经验。

H1 详细步骤：direct vs decomposed vs 同长度无关说明
H2 专家角色：no_role vs role_only vs standard_only vs role_standard
H3 自动批评：no_critique vs generic vs targeted vs verified

指标：术语保留率、条件/否定/例外模式保留率、全保留成功率、输出长度与延迟。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.qwen import QwenText  # noqa: E402


def accepts(answer: str, token: str) -> bool:
    return any(alt in answer for alt in token.split("|"))


def score(answer: str, rule: dict) -> dict:
    term_hits = [accepts(answer, t) for t in rule["terms"]]
    pattern_hits = [accepts(answer, p) for p in rule["patterns"]]
    term_rate = sum(term_hits) / len(term_hits)
    pattern_rate = sum(pattern_hits) / len(pattern_hits)
    return {
        "term_rate": term_rate,
        "pattern_rate": pattern_rate,
        "success": term_rate == 1.0 and pattern_rate == 1.0,
    }


def direct_prompt(en: str) -> str:
    return f"翻译成中文：\n{en}"


def decomposed_prompt(en: str) -> str:
    return f"先列出句子中的条件、否定和例外，再翻译成中文：\n{en}"


def length_control_prompt(en: str) -> str:
    return f"请在翻译时注意以下说明：这是一段需要仔细处理的语言材料，请保持原意并输出中文译文。\n{en}"


def standard(en: str) -> str:
    return f"翻译成中文，保持条件、否定、例外与术语：\n{en}"


CONDITIONS = {
    "H1_direct": lambda en: direct_prompt(en),
    "H1_decomposed": lambda en: decomposed_prompt(en),
    "H1_length_control": lambda en: length_control_prompt(en),
    "H2_no_role": lambda en: direct_prompt(en),
    "H2_role_only": lambda en: f"你是一位资深法律翻译。翻译成中文：\n{en}",
    "H2_standard_only": lambda en: standard(en),
    "H2_role_standard": lambda en: f"你是一位资深法律翻译。{standard(en)}",
}


def run_revision(qwen: QwenText, en: str, initial: str, mode: str) -> dict:
    if mode == "generic":
        instruction = "请检查并改进译文。"
    elif mode == "targeted":
        instruction = "请检查译文是否保留了条件、否定、例外和术语，并改进。"
    elif mode == "verified":
        instruction = "请对照英文原文逐项核对条件、否定、例外和术语，先列出遗漏，再给出改进译文。"
    else:
        raise ValueError(mode)
    prompt = f"英文原文：\n{en}\n\n中文初译：\n{initial}\n\n{instruction}\n改进后的译文："
    return qwen.chat(QwenText.user(prompt), max_new_tokens=240)


def main() -> None:
    rules = json.loads(Path("data/l3_rules/rules.json").read_text(encoding="utf-8"))
    qwen = QwenText()
    outputs: dict[str, list] = {name: [] for name in CONDITIONS}
    outputs.update({"H3_no_critique": [], "H3_generic": [], "H3_targeted": [], "H3_verified": []})

    for idx, rule in enumerate(rules):
        en = rule["en"]
        for name, builder in CONDITIONS.items():
            out = qwen.chat(QwenText.user(builder(en)))
            out.update({"rule": idx, **score(out["answer"], rule)})
            outputs[name].append(out)

        initial = qwen.chat(QwenText.user(direct_prompt(en)))
        outputs["H3_no_critique"].append({"rule": idx, **initial, **score(initial["answer"], rule)})
        for mode, name in (("generic", "H3_generic"), ("targeted", "H3_targeted"), ("verified", "H3_verified")):
            out = run_revision(qwen, en, initial["answer"], mode)
            out.update({"rule": idx, **score(out["answer"], rule)})
            outputs[name].append(out)

    summary = {}
    for name, rows in outputs.items():
        summary[name] = {
            "term_rate": sum(r["term_rate"] for r in rows) / len(rows),
            "pattern_rate": sum(r["pattern_rate"] for r in rows) / len(rows),
            "success_rate": sum(r["success"] for r in rows) / len(rows),
            "avg_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
            "avg_latency_s": sum(r["latency_s"] for r in rows) / len(rows),
        }
        print(f"{name:<22} term={summary[name]['term_rate']:.3f} "
              f"pattern={summary[name]['pattern_rate']:.3f} "
              f"success={summary[name]['success_rate']:.3f} "
              f"tokens={summary[name]['avg_output_tokens']:.0f}")

    payload = {"summary": summary, "rows": outputs}
    Path("src/L3/work2/results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L3/work2/results.json")


if __name__ == "__main__":
    main()
