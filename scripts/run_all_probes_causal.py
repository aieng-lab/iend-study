"""Run LMS-gated causal steering on supervised logistic probes across canonical models/tasks.

Usage:
    python scripts/run_all_probes_causal.py --model gpt2-small
    python scripts/run_all_probes_causal.py --all
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CANONICAL_MODELS = [
    "pythia-70m-deduped",
    "gpt2-small",
    "qwen3.5-2b-base",
    "gemma-2-2b",
    "mistral-7b",
    "llama-3.1-8b",
]

CANONICAL_TASKS = [
    "gender_en",
    "emotion",
    "pronoun_number",
    "ravel_country",
    "language",
    "key_value",
    "religion",
    "ioi_mib",
]


def run_model(model: str, tasks: list[str], *, out_dir: Path, smoke: bool = False) -> None:
    print(f"\n=======================================================", flush=True)
    print(f"  Starting Probe Causal Steering: {model}", flush=True)
    print(f"  Tasks: {tasks}", flush=True)
    print(f"=======================================================\n", flush=True)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_probe_baseline.py"),
        "--model", model,
        "--tasks", *tasks,
        "--out", str(out_dir),
        "--causal",
    ]
    if smoke:
        cmd.append("--smoke")

    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"Probe causal run failed on model {model} (exit {res.returncode})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=CANONICAL_MODELS, help="Single model to evaluate.")
    ap.add_argument("--all", action="store_true", help="Run across all 6 canonical models sequentially.")
    ap.add_argument("--tasks", nargs="+", default=CANONICAL_TASKS, help="Task subset (default: all 8 canonical tasks).")
    ap.add_argument("--out", default=str(ROOT / "runs" / "_probe_baseline"), help="Output directory for probe JSONs.")
    ap.add_argument("--smoke", action="store_true", help="Smoke run cap.")
    args = ap.parse_args()

    models = CANONICAL_MODELS if args.all else ([args.model] if args.model else [])
    if not models:
        ap.error("Must specify either --model <name> or --all")

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    for m in models:
        run_model(m, args.tasks, out_dir=out_path, smoke=args.smoke)

    print("\nAll probe causal steering runs completed successfully!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
