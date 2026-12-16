"""L3-7 难例挖掘实验：用 SFT-50 在训练池上筛失败 prompt，再只在这些 prompt 上做 GRPO。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
WORK = ROOT / "src" / "L3" / "work7"
LOGS = WORK / "logs"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.perf_counter()
    seed = args.seed
    init_adapter = f"models/qwen08-sft50-paired-s{seed}"
    hard_data = Path(f"data/l3_arith_multi/hard_train_l{args.limit}.jsonl")
    grpo_dir = Path(f"models/qwen08-grpo-hard-l{args.limit}-s{seed}")
    log = LOGS / f"hard_l{args.limit}_s{seed}.log"

    run(
        [
            str(PYTHON), "src/L3/work7/mine_hard.py",
            "--data", "data/l3_arith_multi/train.jsonl",
            "--adapter", init_adapter,
            "--limit", str(args.limit),
            "--out", str(hard_data),
        ],
        log,
    )
    hard_count = sum(1 for _ in hard_data.open(encoding="utf-8"))
    print("hard_count", hard_count, flush=True)
    if hard_count == 0:
        raise RuntimeError("no hard prompts found")

    run(
        [
            str(PYTHON), "src/L3/work7/train_grpo.py",
            "--data", str(hard_data),
            "--init-adapter", init_adapter,
            "--out", str(grpo_dir),
            "--max-steps", "60",
            "--batch-size", "8",
            "--num-generations", "8",
            "--reward-mode", "partial",
            "--lr", "5e-6",
            "--seed", str(seed),
            "--metrics-out", str(WORK / f"metrics_grpo_hard_l{args.limit}_s{seed}.json"),
        ],
        log,
    )
    eval_path = WORK / f"eval_hard_l{args.limit}_s{seed}.json"
    run(
        [
            str(PYTHON), "src/L3/work7/evaluate.py",
            "--test", "data/l3_arith_multi/test.jsonl",
            "--limit", "200",
            "--sft", "models/__none__",
            "--grpo", str(grpo_dir),
            "--skip-base",
            "--out", str(eval_path.relative_to(ROOT)).replace("\\", "/"),
        ],
        log,
    )
    state = grpo_dir / "checkpoint-60" / "trainer_state.json"
    dynamics = []
    if state.exists():
        data = json.loads(state.read_text(encoding="utf-8"))
        keep = ("step", "reward", "reward_std", "frac_reward_zero_std", "grad_norm", "loss", "entropy", "completions/mean_length")
        dynamics = [{k: e.get(k) for k in keep if k in e} for e in data.get("log_history", [])]
    result = {
        "seed": seed,
        "limit": args.limit,
        "hard_count": hard_count,
        "grpo_metrics": json.loads((WORK / f"metrics_grpo_hard_l{args.limit}_s{seed}.json").read_text(encoding="utf-8")),
        "eval": json.loads(eval_path.read_text(encoding="utf-8")).get("models", {}),
        "grpo_dynamics": dynamics,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (WORK / f"hard_results_l{args.limit}_s{seed}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
