#!/usr/bin/env python
"""Put the ReFT-r1 baseline on the paper's Det./Int. scale.

Per (model, task, class): pick the ReFT layer by VALIDATION Detection (same
lock as CAA/CGA: ``lock_by_validation_detection``), attach causal metrics with
the headline code path (``_attach_suitability``), aggregate the classes like a
one-pole method group (``_aggregate_metric_dict``) and score the group row with
``suitability.detection_score`` / ``intervention_score`` exactly as
``analysis/across_model_detail.py`` does.  Writes
``analysis/tables/latex_across_models/reft_det_int_<model>.csv`` (the existing
across-model csv plus one ``reft_r1`` row) and prints like-for-like means.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.across_model_detail import DEFAULT_OUT, _score  # noqa: E402
from analysis.method_groups import _aggregate_metric_dict, _attach_suitability  # noqa: E402
from results_schema import require_claim_classes  # noqa: E402
from study.validation_selection import lock_by_validation_detection  # noqa: E402

MODELS = ["gpt2-small", "qwen3.5-2b-base", "gemma-3-4b-pt", "llama-3.1-8b"]
TASKS = ["gender_en", "emotion", "pronoun_number", "ravel_country", "language", "key_value"]
GROUP = "reft_r1"
problems: list[str] = []


def group_row(results: dict, model: str, task: str) -> dict | None:
    claim = require_claim_classes(dict(results))
    by_cls: dict[str, list[dict]] = {}
    for row in results.get("methods") or []:
        mid = str(row.get("method") or "")
        if "|" in mid:  # alternate proxy readouts are skipped by the headline path too
            continue
        parts = mid.split(":")
        if parts[0] != GROUP or len(parts) not in {2, 3} or parts[1] not in claim:
            continue
        if len(parts) == 3 and not (parts[2] == "all" or re.fullmatch(r"L\d+", parts[2])):
            continue
        if row.get("status") != "ok":
            problems.append(f"{model}/{task}: {mid} status={row.get('status')}")
            continue
        metrics = _attach_suitability(results, mid, dict(row.get("metrics") or {}))
        by_cls.setdefault(parts[1], []).append({**row, "metrics": metrics})
    locked = []
    for cls in claim:
        pick = lock_by_validation_detection(by_cls.get(cls, []))
        if pick is None:
            problems.append(f"{model}/{task}: class {cls}: no validation-lockable layer")
            return None
        locked.append(pick)
    agg = _aggregate_metric_dict(locked, pair=False)
    agg["_layers"] = ",".join(r["method"].split(":")[-1] if len(r["method"].split(":")) == 3 else "all" for r in locked)
    return agg


def cell(det: float, inte: float) -> str:
    f = lambda v: "--" if not math.isfinite(v) else f"{100 * v:.1f}"
    return f"{f(det)}/{f(inte)}"


def parse(text: str):
    if not isinstance(text, str) or "/" not in text:
        return None
    d, i = text.split("/")
    num = lambda s: None if s == "--" else float(s)
    return num(d), num(i)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)


def main() -> int:
    for model in MODELS:
        csv = DEFAULT_OUT / f"across_model_det_int_{model}.csv"
        table = pd.read_csv(csv, dtype=str, keep_default_na=False)
        reft = {t: "--" for t in table.columns[1:]}
        layers = {}
        for task in TASKS:
            path = ROOT / "runs" / model / "reft_r1" / task / "results.json"
            if not path.exists():
                problems.append(f"{model}/{task}: no results.json")
                continue
            results = json.loads(path.read_text(encoding="utf-8"))
            agg = group_row(results, model, task)
            if agg is None:
                continue
            det, inte = _score(agg, "detection"), _score(agg, "intervention")
            if not math.isfinite(inte):
                problems.append(f"{model}/{task}: Int missing (causal absent for locked layers {agg['_layers']})")
            reft[task] = cell(det, inte)
            layers[task] = agg["_layers"]
        out = pd.concat([table, pd.DataFrame([{"method_group": GROUP, **reft}])], ignore_index=True)
        out.to_csv(DEFAULT_OUT / f"reft_det_int_{model}.csv", index=False, encoding="utf-8")
        print(f"\n== {model}  (reft layers per task: {layers})")
        print(f"{'method_group':22s} {'Det':>6s} {'Int':>6s}  n_det/n_int")
        for _, r in out.iterrows():
            cells = [parse(r[t]) for t in TASKS if t in out.columns]
            cells = [c for c in cells if c]
            d, nd = mean([c[0] for c in cells])
            i, ni = mean([c[1] for c in cells])
            print(f"{r['method_group']:22s} {d:6.1f} {i:6.1f}  {nd}/{ni}")
    print("\nPROBLEMS:", *problems, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
