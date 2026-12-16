"""L3-7 多种子配对实验：3 个 seed 各训练 SFT-50 与 GRPO，并在 200 道留出题上评测。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORK = ROOT / "src" / "L3" / "work7"
LOGS = WORK / "logs"
SEEDS = (42, 43, 44)


def run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print("RUN:", " ".join(cmd), flush=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}; see {log_path}")


def read_eval(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, metrics in data["models"].items():
        out[name] = {k: metrics[k] for k in ("accuracy", "format_rate", "avg_output_chars", "seconds") if k in metrics}
    return out


def read_dynamics(out_dir: Path, steps: int) -> list[dict]:
    state = out_dir / f"checkpoint-{steps}" / "trainer_state.json"
    if not state.exists():
        return []
    data = json.loads(state.read_text(encoding="utf-8"))
    keep = ("step", "reward", "reward_std", "frac_reward_zero_std", "grad_norm", "loss", "entropy", "completions/mean_length")
    return [{k: entry.get(k) for k in keep if k in entry} for entry in data.get("log_history", [])]


def main() -> None:
    started = time.perf_counter()
    summary = {"seeds": list(SEEDS), "results": {}}
    base_ref = json.loads((WORK / "eval_multi_grpo_s42_clean.json").read_text(encoding="utf-8"))
    summary["base_reference"] = read_eval(WORK / "eval_multi_grpo_s42_clean.json")["base"]

    for seed in SEEDS:
        sft_dir = ROOT / "models" / f"qwen08-sft50-paired-s{seed}"
        grpo_dir = ROOT / "models" / f"qwen08-grpo-multi-paired-s{seed}"
        sft_metrics = WORK / f"metrics_sft_paired_s{seed}.json"
        grpo_metrics = WORK / f"metrics_grpo_paired_s{seed}.json"
        eval_path = WORK / f"eval_paired_s{seed}.json"
        log = LOGS / f"seed{seed}.log"

        run(
            [
                str(PYTHON), "src/L3/work7/train_sft.py",
                "--data", "data/l3_arith_multi/train50.jsonl",
                "--out", str(sft_dir.relative_to(ROOT)).replace("\\", "/"),
                "--seed", str(seed),
                "--metrics-out", str(sft_metrics.relative_to(ROOT)).replace("\\", "/"),
            ],
            log,
        )
        run(
            [
                str(PYTHON), "src/L3/work7/train_grpo.py",
                "--data", "data/l3_arith_multi/train.jsonl",
                "--init-adapter", str(sft_dir.relative_to(ROOT)).replace("\\", "/"),
                "--out", str(grpo_dir.relative_to(ROOT)).replace("\\", "/"),
                "--max-steps", "60",
                "--batch-size", "8",
                "--num-generations", "8",
                "--reward-mode", "partial",
                "--lr", "5e-6",
                "--seed", str(seed),
                "--metrics-out", str(grpo_metrics.relative_to(ROOT)).replace("\\", "/"),
            ],
            log,
        )
        run(
            [
                str(PYTHON), "src/L3/work7/evaluate.py",
                "--test", "data/l3_arith_multi/test.jsonl",
                "--limit", "200",
                "--sft", str(sft_dir.relative_to(ROOT)).replace("\\", "/"),
                "--grpo", str(grpo_dir.relative_to(ROOT)).replace("\\", "/"),
                "--skip-base",
                "--out", str(eval_path.relative_to(ROOT)).replace("\\", "/"),
            ],
            log,
        )
        entry = {
            "sft_metrics": json.loads(sft_metrics.read_text(encoding="utf-8")),
            "grpo_metrics": json.loads(grpo_metrics.read_text(encoding="utf-8")),
            "eval": read_eval(eval_path),
            "grpo_dynamics": read_dynamics(grpo_dir, 60),
        }
        summary["results"][str(seed)] = entry
        print(json.dumps({str(seed): entry["eval"]}, ensure_ascii=False), flush=True)
        (WORK / "multiseed_paired_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    summary["total_seconds"] = round(time.perf_counter() - started, 1)
    (WORK / "multiseed_paired_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", summary["total_seconds"])


if __name__ == "__main__":
    main()
