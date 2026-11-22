#!/usr/bin/env python
"""Estimate the GPU-hours still needed per model and method, from the Slurm logs already on disk.

Everything is derived, nothing is hardcoded per model:

* **Measured job times** -- every ``slurm-logs/*.out`` carries ``Job started/finished`` and the
  ``python run_study.py --model M --task T --methods X`` line it ran, so one log is one
  (model, task, method) wall-time sample. Skip-existing no-ops, smoke runs, causal-only reruns and
  LR-search jobs are classified apart (``--include-reuse`` also counts reload-only jobs).
* **Task weights** -- the geometric mean, over the models that have both, of a task's job time
  relative to the same model's mean for that method (a canonical "this task is Nx slower" factor).
* **Model scaling** -- per method, ``log(time) ~ a + b log(params)`` over the models with samples; with a
  single measured model the exponent is ``--assumed-exponent`` (default 1.0) and the row is flagged.
* **GPUs per job** -- from ``configs/slurm_profiles.yaml`` + ``slurm/profiles/*.sh``. A sharded job takes
  the same wall time as on one GPU (layers run sequentially) but N times the GPU-hours.
* **What is still needed** -- the ``missing`` / ``det`` / ``int`` / ``rows`` / ``trained`` cells of
  ``analysis/tables/latex_across_models/progress_long.csv`` (``python analysis/progress_report.py``),
  collapsed to (model, task, method) jobs. A model without rows there is planned in full: every
  (task, method) that applies to at least one other model.

  python scripts/estimate_gpu_hours.py                       # models in the progress CSV
  python scripts/estimate_gpu_hours.py --models gemma-3-12b-pt,mistral-7b,qwen3.5-27b
  python scripts/estimate_gpu_hours.py --plan-new gemma-3-1b-pt,gemma-3-12b-pt --lr-search
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS = ("gradiend", "actiend", "agiend", "cga", "caga", "caa", "sae")
OPEN_STATES = {"missing", "det", "int", "rows", "trained"}
FRESH_COST = re.compile(r"\[cost\]\s+(train:|cga_fit|caga_fit|caa_fit|sae_select|sae_encode|tune_lr)")
TIME_FMT = "%a %b %d %I:%M:%S %p %Y"
_TZ = re.compile(r"\s(?:[A-Z]{3,5})\s(?=\d{4}\s*$)")


@dataclass(frozen=True)
class Sample:
    model: str
    task: str
    method: str
    wall_h: float
    kind: str  # fresh | reuse | lr_search
    log: str


def parse_time(line: str) -> Optional[datetime]:
    text = line.split(":", 1)[1].strip() if ":" in line else ""
    text = _TZ.sub(" ", text + " ").strip()
    try:
        return datetime.strptime(text, TIME_FMT)
    except ValueError:
        return None


def parse_log(path: Path) -> Optional[Sample]:
    """One finished, successful single-method job, or ``None`` (smoke, causal-only, failed, partial)."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    err = path.with_suffix(".err")
    if err.is_file() and "CUDA initialization" in err.read_text(encoding="utf-8", errors="replace"):
        return None  # CUDA was broken on the node: the job silently ran on the CPU, its time says nothing about the GPU
    start = end = None
    cmd = None
    train_cmd = ""
    ok = fresh = False
    for line in lines:
        if line.startswith("Job started:"):
            start = parse_time(line)
        elif line.startswith("Job finished:"):
            end = parse_time(line)
        elif line.startswith("Train command:"):
            train_cmd = line
        elif line.startswith("Running: python run_study.py"):
            cmd = line
        elif line.startswith("Wrote ") and "status=ok" in line:
            ok = True
        elif "[cost]" in line and FRESH_COST.search(line):
            fresh = True
    if not (start and end and cmd and ok):
        return None
    arg = lambda flag: (re.search(rf"{flag}\s+(\S+)", cmd) or [None, None])[1]  # noqa: E731
    model, task, methods = arg("--model"), arg("--task"), arg("--methods")
    if not (model and task and methods) or "," in methods:
        return None
    if "--smoke" in cmd or "--causal-only" in cmd:
        return None
    wall_h = (end - start).total_seconds() / 3600.0
    if wall_h <= 0:
        return None
    kind = "lr_search" if re.search(r"\bTUNE_LR=1\b", train_cmd) or "--tune-lr" in cmd else ("fresh" if fresh else "reuse")
    return Sample(model, task, methods, wall_h, kind, path.name)


TUNE_COST = re.compile(r"\[cost\] tune_lr:(\w+?):\S+: ([\d.]+)s")


def read_tune_samples(log_dir: Path) -> List[Sample]:
    """One sample per LR-searched artifact (``[cost] tune_lr`` line), whatever the job's final status."""
    out = []
    for path in sorted(log_dir.glob("*.out")):
        text = path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"Running: python run_study.py --model (\S+)", text)
        if not m:
            continue
        for backend, seconds in TUNE_COST.findall(text):
            out.append(Sample(m.group(1), "gender_en", backend, float(seconds) / 3600.0, "fresh", path.name))
    return out


def read_samples(log_dir: Path) -> List[Sample]:
    out = []
    for path in sorted(log_dir.glob("*.out")):
        sample = parse_log(path)
        if sample is not None:
            out.append(sample)
    return out


# ------------------------------------------------------------------ GPUs per job
def _profile_gpus(profile: str, profile_dir: Path) -> int:
    path = profile_dir / f"{profile}.sh"
    if not path.is_file():
        return int((re.search(r"-(\d+)x$", profile) or [None, 1])[1])
    m = re.search(r"SBATCH_GRES=\S*?(\d+)\s*$", path.read_text(encoding="utf-8"), re.M)
    return int(m.group(1)) if m else 1


def gpus_per_job(model: str, method: str, profiles_yaml: Path, profile_dir: Path) -> int:
    import yaml

    table = yaml.safe_load(profiles_yaml.read_text(encoding="utf-8")) or {}
    profile = ((table.get("models") or {}).get(model) or {}).get(method) or (table.get("defaults") or {}).get(method)
    return _profile_gpus(str(profile), profile_dir) if profile else 1


# ------------------------------------------------------------------ the estimator
def _geomean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def task_weights(samples: Iterable[Sample]) -> Dict[str, float]:
    """Canonical per-task time factor: job time relative to the same (model, method) mean, geometric over models."""
    by_cell: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
    for s in samples:
        by_cell[(s.model, s.method)].setdefault(s.task, []).append(s.wall_h)  # type: ignore[arg-type]
    ratios: Dict[str, List[float]] = defaultdict(list)
    for tasks in by_cell.values():
        means = {t: statistics.mean(v) for t, v in tasks.items()}  # type: ignore[arg-type]
        if len(means) < 2:
            continue
        ref = _geomean(list(means.values()))
        for t, v in means.items():
            ratios[t].append(v / ref)
    return {t: _geomean(r) for t, r in ratios.items()}


def fit_scaling(points: Sequence[Tuple[float, float]], assumed_exponent: float) -> Tuple[float, float, str]:
    """``(a, b, how)`` for ``log(h) = a + b log(params)`` from ``(params, hours)`` points."""
    xs = [math.log(p) for p, _ in points]
    ys = [math.log(h) for _, h in points]
    if len(points) >= 2 and max(xs) - min(xs) > 1.0:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        b = min(max(b, 0.0), 1.5)  # a time that shrinks with size, or grows >1.5x per decade, is noise
        a = my - b * mx
        return a, b, f"fit b={b:.2f} n={len(points)}"
    x, y = (xs[0], ys[0]) if points else (0.0, 0.0)
    return y - assumed_exponent * x, assumed_exponent, f"assumed b={assumed_exponent:.1f}"


def packed_gpu_hours(rows: Iterable["Estimate"], node_gpus: int = 8) -> float:
    """GPU-hours including the idle GPUs a node loses to its job size (a 3-GPU job strands 2 of 8)."""
    total = 0.0
    for e in rows:
        slots = max(1, node_gpus // e.gpus)
        total += e.gpu_h * node_gpus / (slots * e.gpus)
    return total


@dataclass
class Estimate:
    model: str
    method: str
    n_jobs: int
    wall_h: float
    gpus: int
    how: str

    @property
    def gpu_h(self) -> float:
        return self.n_jobs * self.wall_h * self.gpus


def estimate(
    samples: Sequence[Sample],
    needed: Mapping[Tuple[str, str], Sequence[str]],
    params: Mapping[str, float],
    gpus: Mapping[Tuple[str, str], int],
    *,
    kinds: Sequence[str] = ("fresh",),
    assumed_exponent: float = 1.0,
) -> List[Estimate]:
    """``needed[(model, method)]`` = the tasks still to run. Returns one estimate per key."""
    pool = [s for s in samples if s.kind in kinds]
    weights = task_weights(pool)
    base: Dict[Tuple[str, str], float] = {}
    for (model, method) in {(s.model, s.method) for s in pool}:
        vals = [s.wall_h / weights.get(s.task, 1.0) for s in pool if s.model == model and s.method == method]
        base[(model, method)] = statistics.median(vals)
    out = []
    for (model, method), tasks in sorted(needed.items()):
        if not tasks:
            continue
        if (model, method) in base:
            unit, how = base[(model, method)], f"measured n={sum(1 for s in pool if s.model == model and s.method == method)}"
        else:
            pts = [(params[m], h) for (m, me), h in base.items() if me == method and m in params]
            if not pts or model not in params:
                continue
            a, b, how = fit_scaling(pts, assumed_exponent)
            unit = math.exp(a + b * math.log(params[model]))
        wall = sum(unit * weights.get(t, 1.0) for t in tasks) / len(tasks)
        out.append(Estimate(model, method, len(tasks), wall, gpus.get((model, method), 1), how))
    return out


# ------------------------------------------------------------------ what is needed
def needed_from_progress(csv_path: Path, models: Optional[Sequence[str]]) -> Tuple[Dict[Tuple[str, str], List[str]], Dict[str, set]]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    df["method"] = df["method_group"].str.split(":").str[0]
    df = df[df["method"].isin(METHODS)]
    applicable: Dict[str, set] = defaultdict(set)  # method -> tasks where some model has a non-n/a cell
    for row in df[df["state"] != "n/a"].itertuples():
        applicable[row.method].add(row.task)
    if models:
        df = df[df["model"].isin(models)]
    needed: Dict[Tuple[str, str], List[str]] = {}
    for (model, method), g in df.groupby(["model", "method"]):
        tasks = sorted(set(g[g["state"].isin(OPEN_STATES)]["task"]))
        if tasks:
            needed[(model, method)] = tasks
    return needed, applicable


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, default=ROOT / "slurm-logs")
    ap.add_argument("--progress", type=Path, default=ROOT / "analysis/tables/latex_across_models/progress_long.csv")
    ap.add_argument("--models", help="comma list; default: every model in the progress CSV")
    ap.add_argument("--plan-new", help="comma list of models to plan in full (every applicable task x method)")
    ap.add_argument("--assumed-exponent", type=float, default=1.0, help="time ~ params^b when only one model is measured")
    ap.add_argument("--include-reuse", action="store_true", help="also use reload-only jobs as samples")
    ap.add_argument("--lr-search", action="store_true",
                    help="add the cost of one gender_en LR search per learned method (pair + 2 one-pole artifacts)")
    ap.add_argument("--a100-nodes", type=int, default=2, help="8-GPU A100 nodes assumed free for this work (Rhaegal, Starforge)")
    ap.add_argument("--lr-artifacts", type=int, default=3, help="artifacts searched per method on gender_en")
    args = ap.parse_args()

    from analysis.summary_latex import MODEL_PARAMS

    samples = read_samples(args.logs)
    kinds = ("fresh", "reuse") if args.include_reuse else ("fresh",)
    print(f"{len(samples)} usable job logs: " + ", ".join(
        f"{k}={sum(1 for s in samples if s.kind == k)}" for k in ("fresh", "reuse", "lr_search")))

    models = args.models.split(",") if args.models else None
    needed, applicable = ({}, {})
    if args.progress.is_file():
        needed, applicable = needed_from_progress(args.progress, models)
    for model in (args.plan_new.split(",") if args.plan_new else []):
        for method in METHODS:
            needed[(model, method)] = sorted(applicable.get(method, set()))
    if not needed:
        print("nothing to plan: run analysis/progress_report.py first or pass --plan-new")
        return 1

    prof_yaml, prof_dir = ROOT / "configs/slurm_profiles.yaml", ROOT / "slurm/profiles"
    gpus = {key: gpus_per_job(key[0], key[1], prof_yaml, prof_dir) for key in needed}
    est = estimate(samples, needed, MODEL_PARAMS, gpus, kinds=kinds, assumed_exponent=args.assumed_exponent)

    lr_rows: List[Estimate] = []
    if args.lr_search:
        lr_needed = {(m, me): ["gender_en"] * args.lr_artifacts
                     for (m, me) in {(m, me) for (m, me) in needed} | {(m, me) for m in (args.plan_new or "").split(",") if m
                                                                      for me in ("gradiend", "actiend", "agiend")}
                     if me in ("gradiend", "actiend", "agiend")}
        lr_rows = estimate(read_tune_samples(args.logs), lr_needed, MODEL_PARAMS, gpus,
                           assumed_exponent=args.assumed_exponent)

    def table(title: str, rows: Sequence[Estimate]) -> None:
        print(f"\n== {title}")
        print(f"{'model':<30}{'method':<10}{'jobs':>5}{'h/job':>8}{'GPUs':>5}{'GPU-h':>9}  basis")
        per_model: Dict[str, float] = defaultdict(float)
        for e in rows:
            print(f"{e.model:<30}{e.method:<10}{e.n_jobs:>5}{e.wall_h:>8.2f}{e.gpus:>5}{e.gpu_h:>9.1f}  {e.how}")
            per_model[e.model] += e.gpu_h
        print("-- per model GPU-h: " + ", ".join(f"{m} {h:.0f}" for m, h in sorted(per_model.items(), key=lambda x: -x[1])))
        print(f"-- total {sum(per_model.values()):.0f} GPU-h")

    table("jobs still to run (fresh-job times)", est)
    if lr_rows:
        table("one gender_en LR search per learned method (pair + one-pole artifacts, from [cost] tune_lr lines)", lr_rows)
    everything = list(est) + list(lr_rows)
    packed = packed_gpu_hours(everything)
    gpus_free = 8 * args.a100_nodes
    print(f"\n== capacity: {packed:.0f} GPU-h incl. node-packing loss; on {gpus_free} A100s that run only this work, "
          f"a perfect-packing lower bound of {packed / gpus_free / 24:.1f} days "
          f"(queue time, preemption and other work come on top)")
    missing = [k for k in needed if not any((e.model, e.method) == k for e in est)]
    if missing:
        print("\nno estimate (no samples and no parameter count): " + ", ".join(f"{m}/{me}" for m, me in missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
