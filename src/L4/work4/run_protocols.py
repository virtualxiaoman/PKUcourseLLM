"""L4 作业4：同一翻译目标的四种调用协议。

direct：单次直译
decompose：先列条件/否定/例外，再翻译
multi_random：4 候选，随机选一个
multi_verifier：4 候选，用“术语是否出现”的弱验证器选一个

评估用完整 checklist（术语 + 条件/否定/例外模式），因此验证器与评估不完全相同。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.qwen import QwenText  # noqa: E402


def accepts(answer: str, token: str) -> bool:
    return any(alt in answer for alt in token.split("|"))


def full_score(answer: str, rule: dict) -> bool:
    return all(accepts(answer, t) for t in rule["terms"]) and all(
        accepts(answer, p) for p in rule["patterns"]
    )


def term_score(answer: str, rule: dict) -> float:
    return sum(accepts(answer, t) for t in rule["terms"]) / len(rule["terms"])


def direct_prompt(en: str) -> str:
    return f"翻译成中文：\n{en}"


def decompose_prompt(en: str) -> str:
    return f"先列出句子中的条件、否定和例外，再翻译成中文：\n{en}"


def main() -> None:
    rules = json.loads(Path("data/l3_rules/rules.json").read_text(encoding="utf-8"))[:6]
    qwen = QwenText()
    rows = []
    for idx, rule in enumerate(rules):
        en = rule["en"]
        direct = qwen.chat(QwenText.user(direct_prompt(en)), temperature=0.7, seed=42)
        decomposed = qwen.chat(QwenText.user(decompose_prompt(en)), temperature=0.7, seed=42)
        candidates = []
        for i, temperature in enumerate((0.7, 1.0, 1.3, 1.5)):
            out = qwen.chat(QwenText.user(direct_prompt(en)), temperature=temperature, seed=42 + i)
            candidates.append(out)

        random_pick = random.Random(42 + idx).choice(candidates)
        verifier_pick = max(candidates, key=lambda c: term_score(c["answer"], rule))
        row = {
            "rule": idx,
            "en": en,
            "direct": {"ok": full_score(direct["answer"], rule), **direct},
            "decomposed": {"ok": full_score(decomposed["answer"], rule), **decomposed},
            "multi_random": {"ok": full_score(random_pick["answer"], rule), **random_pick},
            "multi_verifier": {"ok": full_score(verifier_pick["answer"], rule), **verifier_pick},
            "coverage": any(full_score(c["answer"], rule) for c in candidates),
            "candidate_ok": [full_score(c["answer"], rule) for c in candidates],
        }
        rows.append(row)
        print(f"rule {idx}: direct={row['direct']['ok']} decomposed={row['decomposed']['ok']} "
              f"random={row['multi_random']['ok']} verifier={row['multi_verifier']['ok']} "
              f"coverage={row['coverage']}")

    summary = {}
    for protocol in ("direct", "decomposed", "multi_random", "multi_verifier"):
        summary[protocol] = {
            "success_rate": sum(r[protocol]["ok"] for r in rows) / len(rows),
            "avg_output_tokens": sum(r[protocol]["output_tokens"] for r in rows) / len(rows),
            "avg_latency_s": sum(r[protocol]["latency_s"] for r in rows) / len(rows),
        }
    summary["coverage"] = sum(r["coverage"] for r in rows) / len(rows)
    summary["avg_candidates"] = {"multi_random": 4, "multi_verifier": 4, "direct": 1, "decomposed": 1}
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    Path("src/L4/work4/results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote src/L4/work4/results.json")


if __name__ == "__main__":
    main()
