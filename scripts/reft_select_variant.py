#!/usr/bin/env python
"""Tune ReFT-r1 variant and layer selection by VALIDATION Detection across variants.

For each (model, task, class):
  1. Pools candidate rows ``reft_r1:<cls>:L<k>`` across all supplied variants.
  2. Tags each candidate with its variant name.
  3. Selects the single (variant, layer) strictly via ``lock_by_validation_detection``
     (validation only; never test metrics).
  4. Attaches causal metrics from the chosen variant's own results (``_attach_suitability``).
  5. Aggregates classes like a one-pole group (``_aggregate_metric_dict``) and scores
     via ``analysis.across_model_detail._score``.
  6. Emits ``analysis/tables/latex_across_models/reft_tuned_det_int_<model>.csv``
     (the across-model baseline CSV plus one ``reft_r1_tuned`` row).
  7. Prints the chosen (variant, layer) per (task, class) and comparison table.
  8. Fails fast (prints PROBLEMS and exits nonzero) if validation selection fails or
     causal metrics are missing for the selected row.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.across_model_detail import DEFAULT_OUT, _score  # noqa: E402
from analysis.method_groups import _aggregate_metric_dict, _attach_suitability  # noqa: E402
from results_schema import require_claim_classes  # noqa: E402
from study.validation_selection import lock_by_validation_detection  # noqa: E402

DEFAULT_TASKS = [
    "emotion",
    "gender_en",
    "language",
    "ravel_continent",
    "ravel_country",
    "religion",
]


def cell(det: float, inte: float) -> str:
    f = lambda v: "--" if not math.isfinite(v) else f"{100 * v:.1f}"  # noqa: E731
    return f"{f(det)}/{f(inte)}"


def parse(text: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
    if not isinstance(text, str) or "/" not in text:
        return None
    d, i = text.split("/", 1)
    num = lambda s: None if s == "--" else float(s)  # noqa: E731
    return num(d), num(i)


def mean(vals: Sequence[Optional[float]]) -> Tuple[float, int]:
    valid = [v for v in vals if v is not None and math.isfinite(v)]
    return (sum(valid) / len(valid), len(valid)) if valid else (float("nan"), 0)


def select_reft_variants(
    model: str,
    tasks: Sequence[str],
    variants: Sequence[str],
    *,
    runs_dir: Path,
    out_dir: Path,
) -> Tuple[Optional[pd.DataFrame], Dict[Tuple[str, str], Tuple[str, str]], List[str]]:
    """Pool rows across variants, pick (variant, layer) by validation Detection, and score."""
    problems: List[str] = []
    chosen: Dict[Tuple[str, str], Tuple[str, str]] = {}

    csv_in = out_dir / f"across_model_det_int_{model}.csv"
    if csv_in.is_file():
        table = pd.read_csv(csv_in, dtype=str, keep_default_na=False)
    else:
        table = pd.DataFrame(columns=["method_group"] + list(tasks))

    reft_tuned: Dict[str, str] = {t: "--" for t in table.columns if t != "method_group"}
    reft_all: Dict[str, str] = {t: "--" for t in table.columns if t != "method_group"}
    reft_val_causal: Dict[str, str] = {t: "--" for t in table.columns if t != "method_group"}

    for task in tasks:
        results_by_var: Dict[str, Dict[str, Any]] = {}
        for v in variants:
            path = runs_dir / model / v / task / "results.json"
            if not path.is_file():
                problems.append(f"{model}/{task}/{v}: no results.json at {path}")
            else:
                try:
                    results_by_var[v] = json.loads(path.read_text(encoding="utf-8"))
                except Exception as exc:
                    problems.append(f"{model}/{task}/{v}: failed to read {path}: {exc}")

        if len(results_by_var) != len(variants):
            continue

        first_var = variants[0]
        try:
            claim = require_claim_classes(dict(results_by_var[first_var]))
        except Exception as exc:
            problems.append(f"{model}/{task}/{first_var}: cannot resolve claim classes: {exc}")
            continue

        pool_by_cls: Dict[str, List[Dict[str, Any]]] = {c: [] for c in claim}
        for v in variants:
            res = results_by_var[v]
            for row in (res.get("methods") or []):
                mid = str(row.get("method") or "")
                if "|" in mid:
                    continue
                parts = mid.split(":")
                if parts[0] != "reft_r1" or len(parts) not in {2, 3} or parts[1] not in claim:
                    continue
                if len(parts) == 3 and not (parts[2] == "all" or re.fullmatch(r"L\d+", parts[2])):
                    continue
                if row.get("status") != "ok":
                    problems.append(f"{model}/{task}/{v}: {mid} status={row.get('status')}")
                    continue
                metrics = _attach_suitability(res, mid, dict(row.get("metrics") or {}))
                pool_by_cls[parts[1]].append({**row, "metrics": metrics, "_variant": v})

        # 1. reft_r1_tuned: best overall across variants & {all-layer, L*} locked by validation Detection
        locked_tuned: List[Dict[str, Any]] = []
        for cls in claim:
            candidates = pool_by_cls.get(cls, [])
            pick = lock_by_validation_detection(candidates)
            if pick is None:
                problems.append(f"{model}/{task}: class {cls}: no validation-lockable layer across variants {list(variants)}")
                continue

            inte_score = _score(pick.get("metrics") or {}, "intervention")
            if not math.isfinite(inte_score):
                problems.append(
                    f"{model}/{task}: class {cls}: chosen row {pick['method']} in variant {pick['_variant']} "
                    f"lacks finite causal metrics (Int={inte_score})"
                )
                continue

            layer_name = pick["method"].split(":")[-1] if len(pick["method"].split(":")) == 3 else "all"
            chosen[(task, cls)] = (str(pick["_variant"]), layer_name)
            locked_tuned.append(pick)

        if len(locked_tuned) == len(claim):
            agg_tuned = _aggregate_metric_dict(locked_tuned, pair=False)
            det_tuned = _score(agg_tuned, "detection")
            inte_tuned = _score(agg_tuned, "intervention")
            reft_tuned[task] = cell(det_tuned, inte_tuned)

        # 2. reft_r1_all_layer: best variant's all-layer (:all / reft_r1:C) locked by validation Detection
        locked_all: List[Dict[str, Any]] = []
        for cls in claim:
            candidates_all = [
                c for c in pool_by_cls.get(cls, [])
                if len(c["method"].split(":")) == 2 or c["method"].split(":")[-1] == "all"
            ]
            if candidates_all:
                pick_all = lock_by_validation_detection(candidates_all)
                if pick_all is not None:
                    locked_all.append(pick_all)

        if len(locked_all) == len(claim):
            agg_all = _aggregate_metric_dict(locked_all, pair=False)
            det_all = _score(agg_all, "detection")
            inte_all = _score(agg_all, "intervention")
            reft_all[task] = cell(det_all, inte_all)

        # 3. reft_r1_val_causal_layer: Detection from validation-detection lock; Intervention
        # from (variant, layer) that maximizes validation causal score on val_rows.
        locked_cau: List[Dict[str, Any]] = []
        for cls in claim:
            candidates_layer = [
                c for c in pool_by_cls.get(cls, [])
                if re.fullmatch(r"L\d+", c["method"].split(":")[-1])
            ]
            if candidates_layer:
                def _val_causal_score(cand: Dict[str, Any]) -> float:
                    m = cand.get("metrics") or {}
                    s_str = float(m.get("causal_selection_signed_effect") or 0.0)
                    s_wea = float(m.get("causal_weaken_selection_signed_effect") or 0.0)
                    return 0.5 * (s_str + s_wea)

                pick_cau = max(candidates_layer, key=_val_causal_score)
                locked_cau.append(pick_cau)

        if len(locked_cau) == len(claim) and len(locked_tuned) == len(claim):
            agg_cau = _aggregate_metric_dict(locked_cau, pair=False)
            inte_cau = _score(agg_cau, "intervention")
            det_from_lock = _score(_aggregate_metric_dict(locked_tuned, pair=False), "detection")
            reft_val_causal[task] = cell(det_from_lock, inte_cau)

    if problems:
        return None, chosen, problems

    out_rows = [
        {"method_group": "reft_r1_tuned", **reft_tuned},
        {"method_group": "reft_r1_all_layer", **reft_all},
        {"method_group": "reft_r1_val_causal_layer", **reft_val_causal},
    ]
    out = pd.concat([table, pd.DataFrame(out_rows)], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"reft_tuned_det_int_{model}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")
    return out, chosen, problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model name (e.g. gpt2-small)")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Tasks to evaluate (default: emotion gender_en language ravel_continent ravel_country religion)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        required=True,
        help="Variant output subdir names under runs/<model>/<variant>/<task>/results.json",
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Base runs directory")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for CSVs")
    args = parser.parse_args(argv)

    tasks = list(args.tasks) if args.tasks else list(DEFAULT_TASKS)

    out, chosen, problems = select_reft_variants(
        args.model, tasks, args.variants, runs_dir=args.runs_dir, out_dir=args.out_dir
    )
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1

    assert out is not None
    print(f"\n== {args.model} tuned ReFT-r1 (variants: {args.variants})")
    print("Chosen variant and layer per (task, class):")
    for task in tasks:
        entries = [
            f"{cls}={chosen[(task, cls)][0]}:{chosen[(task, cls)][1]}"
            for (t, cls) in sorted(chosen)
            if t == task
        ]
        print(f"  {task:20s}: {', '.join(entries)}")

    print(f"\n{'method_group':22s} {'Det':>6s} {'Int':>6s}  n_det/n_int")
    for _, r in out.iterrows():
        cells = [parse(r[t]) for t in tasks if t in out.columns]
        cells = [c for c in cells if c is not None]
        d, nd = mean([c[0] for c in cells])
        i, ni = mean([c[1] for c in cells])
        print(f"{r['method_group']:22s} {d:6.1f} {i:6.1f}  {nd}/{ni}")

    print(f"\nWrote {args.out_dir / f'reft_tuned_det_int_{args.model}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
