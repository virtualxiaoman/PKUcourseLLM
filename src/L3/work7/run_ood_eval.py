"""L3-7 OOD 评测：在三位数 a 的多步算式上与训练分布（两位数）分离，检查 3 个 seed 的 SFT/GRPO。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORK = ROOT / "src" / "L3" / "work7"
SEEDS = (42, 43, 44)


def main() -> None:
    started = time.perf_counter()
    summary = {}
    for seed in SEEDS:
        sft = f"models/qwen08-sft50-paired-s{seed}"
        grpo = f"models/qwen08-grpo-multi-paired-s{seed}"
        out = WORK / f"eval_ood_s{seed}.json"
        cmd = [
            str(PYTHON), "src/L3/work7/evaluate.py",
            "--test", "data/l3_arith_multi_ood/test.jsonl",
            "--limit", "100",
            "--sft", sft,
            "--grpo", grpo,
            "--skip-base",
            "--out", str(out.relative_to(ROOT)).replace("\\", "/"),
        ]
        print("RUN:", " ".join(cmd), flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        log = WORK / "logs" / "ood_eval.log"
        with log.open("a", encoding="utf-8") as fh:
            fh.write("\n$ " + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"eval failed for seed {seed}; see {log}")
        data = json.loads(out.read_text(encoding="utf-8"))
        summary[str(seed)] = {
            name: {k: m[k] for k in ("accuracy", "format_rate", "avg_output_chars", "seconds") if k in m}
            for name, m in data.get("models", {}).items()
        }
        (WORK / "ood_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["total_seconds"] = round(time.perf_counter() - started, 1)
    (WORK / "ood_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
