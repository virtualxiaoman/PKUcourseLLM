"""L3-7 补充配置消融：binary reward vs partial reward，以及 group size 4 vs 8。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORK = ROOT / "src" / "L3" / "work7"
LOGS = WORK / "logs"
INIT = "models/qwen08-sft50-paired-s42"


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


def read_dynamics(out_dir: Path) -> list[dict]:
    state = out_dir / "checkpoint-60" / "trainer_state.json"
    if not state.exists():
        return []
    data = json.loads(state.read_text(encoding="utf-8"))
    keep = ("step", "reward", "reward_std", "frac_reward_zero_std", "grad_norm", "loss", "entropy", "completions/mean_length")
    return [{k: e.get(k) for k in keep if k in e} for e in data.get("log_history", [])]


def main() -> None:
    started = time.perf_counter()
    log = LOGS / "ablations.log"
    experiments = {
        "exact_group8": {"reward_mode": "exact", "num_generations": 8, "out": "models/qwen08-grpo-exact-s42"},
        "partial_group4": {"reward_mode": "partial", "num_generations": 4, "out": "models/qwen08-grpo-g4-s42"},
    }
    summary = {"init_adapter": INIT, "experiments": {}}
    for name, cfg in experiments.items():
        m = WORK / f"metrics_grpo_{name}.json"
        eval_path = WORK / f"eval_{name}.json"
        run(
            [
                str(PYTHON), "src/L3/work7/train_grpo.py",
                "--data", "data/l3_arith_multi/train.jsonl",
                "--init-adapter", INIT,
                "--out", cfg["out"],
                "--max-steps", "60",
                "--batch-size", "8",
                "--num-generations", str(cfg["num_generations"]),
                "--reward-mode", cfg["reward_mode"],
                "--lr", "5e-6",
                "--seed", "42",
                "--metrics-out", str(m.relative_to(ROOT)).replace("\\", "/"),
            ],
            log,
        )
        run(
            [
                str(PYTHON), "src/L3/work7/evaluate.py",
                "--test", "data/l3_arith_multi/test.jsonl",
                "--limit", "200",
                "--sft", "models/__none__",
                "--grpo", cfg["out"],
                "--skip-base",
                "--out", str(eval_path.relative_to(ROOT)).replace("\\", "/"),
            ],
            log,
        )
        summary["experiments"][name] = {
            "config": cfg,
            "metrics": json.loads(m.read_text(encoding="utf-8")),
            "eval": json.loads(eval_path.read_text(encoding="utf-8")).get("models", {}),
            "dynamics": read_dynamics(ROOT / cfg["out"]),
        }
        (WORK / "ablation_extra_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["total_seconds"] = round(time.perf_counter() - started, 1)
    (WORK / "ablation_extra_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", summary["total_seconds"])


if __name__ == "__main__":
    main()
