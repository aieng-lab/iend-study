"""Probe vs CAA detection table (same protocol: validation selects among all-layer / single-layer candidates).

    python scripts/summarize_probe_baseline.py --probe runs/_probe_baseline --runs runs --subdir suite_full2 \
        --models gpt2-small pythia-70m-deduped

For each (model, task, class regime, class): the candidate with the best VALIDATION Detection is locked
(``study.validation_selection.lock_by_validation_detection``, the paper's rule) and its TEST Detection and
components are reported. Probe candidates come from ``runs/_probe_baseline/<model>_<task>.json``, CAA candidates
from ``<runs>/<model>/<subdir>/<task>/results.json`` (act policy ``prediction``). Averages are over classes.
The probe is SUPERVISED (discriminative labels); CAA and the IEND methods learn from the contrast specification.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COLS = ("roc_auc_neutral", "roc_auc_other", "specificity", "class_exclusivity")


def _group_key(m: dict):
    return (m.get("ablation"), tuple(m.get("pair") or ()), str(m.get("target_class")))


def _locked_test(candidates):
    from study.validation_selection import lock_by_validation_detection
    from suitability import detection_score
    best = lock_by_validation_detection([{"metrics": c} for c in candidates])
    if best is None:
        return None
    m = best["metrics"]
    det = detection_score(m)
    return {"det": det, **{c: m.get(c) for c in COLS}, "part": m.get("component_part")}


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _regime_means(candidates_by_group):
    by_regime = defaultdict(list)
    for (abl, pair, cls), cands in candidates_by_group.items():
        r = _locked_test(cands)
        if r is not None:
            by_regime[abl].append(r)
    return {abl: {k: _mean([r[k] for r in rs]) for k in ("det", *COLS)} | {"n": len(rs)} for abl, rs in by_regime.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", default="runs/_probe_baseline")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--subdir", default="suite_full2")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    lines = ["| model | task | regime | method | n | Det | AUC_n | AUC_o | Spec_n | Excl |", "|---|---|---|---|---|---|---|---|---|---|"]
    for model in a.models:
        for pf in sorted(Path(a.probe).glob(f"{model}_*.json")):
            probe = json.loads(pf.read_text(encoding="utf-8"))
            task = probe["task"]
            groups = defaultdict(list)
            for m in probe["method_metrics"].values():
                groups[_group_key(m)].append(m)
            rows = {"probe (supervised)": _regime_means(groups)}
            rf = Path(a.runs) / model / a.subdir / task / "results.json"
            if rf.exists():
                from analysis.method_groups import _load_results
                cg = defaultdict(list)
                for row in _load_results(rf).get("methods", []):
                    mm = row.get("metrics") or {}
                    if row.get("method", "").startswith("caa:") and mm.get("act_policy") == "prediction" and not row.get("error"):
                        cg[_group_key(mm)].append(mm)
                rows["CAA"] = _regime_means(cg)
            for name, reg in rows.items():
                for abl, v in sorted(reg.items(), key=lambda kv: str(kv[0])):
                    lines.append(f"| {model} | {task} | {abl} | {name} | {v['n']} | {v['det']:.2f} | "
                                 f"{v['roc_auc_neutral']:.2f} | {v['roc_auc_other']:.2f} | {v['specificity']:.2f} | {v['class_exclusivity']:.2f} |")
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
