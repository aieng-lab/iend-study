#!/usr/bin/env python
"""Compare Hybrid IEND against all targeted methods and baselines across models and tasks.

Methods included:
  1. Targeted Feature Learning (3 Signals x 2 Estimators):
     - Activation value:        CAA, ACTIEND
     - Activation gradient:     CAGA, AGIEND
     - Parameter gradient:      CGA, GRADIEND
  2. Unsupervised / Pretrained Baseline:
     - Pretrained SAE:          SAE_pre (SAELens)
  3. Supervised Baselines:
     - Linear Probe:            Probe (Logistic Regression on activations)
     - ReFT:                    ReFT-r1 (Representation Finetuning)
  4. Hybrid Architecture:
     - Hybrid IEND (Native):    h -> grad_theta (from runs/_hybrid_native)
     - Hybrid IEND (PoC):       h -> grad_theta (from runs/_hybrid_iend, optional)

Usage:
  python scripts/compare_hybrid_all_methods.py
  python scripts/compare_hybrid_all_methods.py --models gpt2-small qwen3.5-2b-base llama-3.1-8b
  python scripts/compare_hybrid_all_methods.py --models gpt2-small --tasks gender_en emotion ravel_country
  python scripts/compare_hybrid_all_methods.py --format markdown --out analysis/tables/hybrid_comparison.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(os.environ.get("GRADIEND_SAE_ROOT") or Path(__file__).resolve().parents[1])
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.method_groups import collect_group_rows_for_results, _load_results
from suitability import detection_score, intervention_score
from study.validation_selection import lock_by_validation_detection


DEFAULT_MODELS = (
    "pythia-70m-deduped",
    "gpt2-small",
    "qwen3.5-2b-base",
    "gemma-2-2b",
    "mistral-7b",
)
DEFAULT_TASKS = ("gender_en", "emotion", "pronoun_number", "ravel_country", "language", "key_value", "religion", "ioi_mib")

TAXONOMY = {
    # 3x2 Grid
    "caa": ("Act. Value (h)", "Contrastive Mean", "CAA"),
    "actiend": ("Act. Value (h)", "Learned IEND", "ACTIEND"),
    "caga": ("Act. Grad (dL/dh)", "Contrastive Mean", "CAGA"),
    "agiend": ("Act. Grad (dL/dh)", "Learned IEND", "AGIEND"),
    "cga": ("Param. Grad (grad_w)", "Contrastive Mean", "CGA"),
    "gradiend": ("Param. Grad (grad_w)", "Learned IEND", "GRADIEND"),
    # Baselines
    "sae_pre": ("Pretrained SAE", "Dictionary", "SAE (Pretrained)"),
    "sae": ("Trained SAE", "Dictionary", "SAE"),
    "probe": ("Supervised", "Discriminative", "Linear Probe"),
    "reft_r1": ("Supervised", "Intervention Edit", "ReFT-r1"),
    # Hybrid
    "hybrid_native": ("Hybrid (h -> grad_w)", "Learned IEND", "HYBRIEND"),
    "hybrid_poc": ("Hybrid (h -> grad_w)", "Learned IEND", "HYBRIEND (PoC)"),
}


def find_results_json(runs_root: Path, model: str, task: str) -> Optional[Path]:
    """Find primary results.json for model and task."""
    candidates = [
        runs_root / model / task / "results.json",
        runs_root / model / "suite_full2" / task / "results.json",
        runs_root / model / "full_suite2" / task / "results.json",
    ]
    best_path = None
    best_size = -1
    for c in candidates:
        if c.is_file():
            try:
                sz = c.stat().st_size
                if sz > best_size:
                    best_size = sz
                    best_path = c
            except Exception:
                if best_path is None:
                    best_path = c
    return best_path


def load_study_methods(runs_root: Path, model: str, task: str) -> Dict[str, Dict[str, Any]]:
    """Load study methods from the standard results.json or summary_merged CSV fast path."""
    try:
        from analysis.report_model_policy import subdir_for, summary_csv_path
        sub = subdir_for(model)
        csv_path = summary_csv_path(model, sub)
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            rows = df[df["task"] == task]
            if not rows.empty:
                out: Dict[str, Dict[str, Any]] = {}
                for _, r in rows.iterrows():
                    mg = r.get("method_group")
                    if mg and not pd.isna(mg):
                        out[str(mg)] = {
                            "detection": None if pd.isna(r.get("detection_score")) else float(r["detection_score"]),
                            "intervention": None if pd.isna(r.get("intervention_score")) else float(r["intervention_score"]),
                            "roc_auc_neutral": None if pd.isna(r.get("roc_auc_neutral")) else float(r["roc_auc_neutral"]),
                            "specificity": None if pd.isna(r.get("specificity")) else float(r["specificity"]),
                            "class_exclusivity": None if pd.isna(r.get("class_exclusivity")) else float(r["class_exclusivity"]),
                            "source_methods": None if pd.isna(r.get("source_methods")) else str(r["source_methods"]),
                        }
                if out:
                    return out
    except Exception:
        pass

    path = find_results_json(runs_root, model, task)
    if not path:
        return {}
    payload = _load_results(path)
    if not payload:
        return {}
    group_rows = collect_group_rows_for_results(payload, results_path=str(path))
    out: Dict[str, Dict[str, Any]] = {}
    for r in group_rows:
        mg = r.get("method_group")
        if not mg:
            continue
        out[mg] = {
            "detection": r.get("detection_score"),
            "intervention": r.get("intervention_score"),
            "roc_auc_neutral": r.get("roc_auc_neutral"),
            "specificity": r.get("specificity"),
            "class_exclusivity": r.get("class_exclusivity"),
            "source_methods": r.get("source_methods"),
        }
    return out


def load_probe_baseline(probe_dir: Path, model: str, task: str) -> Optional[Dict[str, Any]]:
    """Load supervised probe baseline for model and task."""
    pf = probe_dir / f"{model}_{task}.json"
    if not pf.is_file():
        return None
    try:
        data = json.loads(pf.read_text(encoding="utf-8"))
    except Exception:
        return None
    cands = list((data.get("method_metrics") or {}).values())
    if not cands:
        return None
    # Best detection across all candidates
    best_det = lock_by_validation_detection([{"metrics": c} for c in cands])
    if best_det is None:
        return None
    m_det = best_det.get("metrics") or {}
    det = detection_score(m_det)

    # Prefer candidate with causal evaluation if available (avoids picking unsteered opposite pole)
    cands_causal = [c for c in cands if c.get("causal_signed_effect") is not None]
    if cands_causal:
        best_causal = lock_by_validation_detection([{"metrics": c} for c in cands_causal])
        m_causal = best_causal.get("metrics") or {} if best_causal else {}
        inte = m_causal.get("causal_signed_effect")
    else:
        inte = m_det.get("causal_signed_effect")

    return {
        "detection": det,
        "intervention": float(inte) if (inte is not None and not math.isnan(float(inte))) else float("nan"),
        "roc_auc_neutral": m_det.get("roc_auc_neutral"),
        "specificity": m_det.get("specificity"),
        "class_exclusivity": m_det.get("class_exclusivity"),
    }


def load_reft_baseline(runs_root: Path, model: str, task: str) -> Optional[Dict[str, Any]]:
    """Load ReFT-r1 baseline from runs/<model>/reft_r1/<task>/results.json."""
    rf = runs_root / model / "reft_r1" / task / "results.json"
    if not rf.is_file():
        return None
    try:
        data = json.loads(rf.read_text(encoding="utf-8"))
    except Exception:
        return None

    # Fair comparison: all-layer ReFT (steers every layer like CAA/ACTIEND), protocol v3 only.
    # Old single-layer (v2) results are treated as missing, never substituted.
    group_rows = collect_group_rows_for_results(data, results_path=str(rf))
    for r in group_rows:
        if str(r.get("method_group") or "").startswith("reft_r1_all"):
            return {
                "detection": r.get("detection_score"),
                "intervention": r.get("intervention_score"),
                "roc_auc_neutral": r.get("roc_auc_neutral"),
                "specificity": r.get("specificity"),
                "class_exclusivity": r.get("class_exclusivity"),
            }
    return None


def load_hybrid_native(hybrid_dir: Path, model: str, task: str) -> List[Dict[str, Any]]:
    """Load native hybrid results from runs/_hybrid_native."""
    matches = list(hybrid_dir.glob(f"{model}_{task}_*.json"))
    out = []
    for f in matches:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        summary = d.get("summary") or {}
        regime = d.get("regime", "pair")
        cls = d.get("class")
        det = summary.get("task_detection_min")
        inte = summary.get("task_intervention_mean")
        enc = d.get("encoder_metrics") or {}
        roc_n = enc.get("roc_auc_neutral")
        if roc_n is None:
            pcrs = list((d.get("per_class_readouts") or {}).values())
            if pcrs:
                vals = [p.get("roc_auc_neutral") for p in pcrs if p.get("roc_auc_neutral") is not None]
                if vals:
                    roc_n = sum(vals) / len(vals)
        out.append({
            "model": model,
            "task": task,
            "regime": regime,
            "class": cls,
            "detection": det,
            "intervention": inte,
            "roc_auc_neutral": roc_n,
            "correlation": summary.get("corr"),
            "file": f.name,
            "source": "native",
        })
    return out


def load_hybrid_poc(poc_dir: Path, model: str, task: str) -> List[Dict[str, Any]]:
    """Load earlier PoC hybrid results from runs/_hybrid_iend."""
    matches = list(poc_dir.glob(f"{model}_{task}_hybrid_*.json"))
    out = []
    for f in matches:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        enc = (d.get("encoding") or {}).get("encoder_metrics") or {}
        causal = (d.get("causal") or {}).get("rows") or []
        det = enc.get("test_min_score") or enc.get("det_min")
        mean_int = float("nan")
        if causal:
            shifts = [row.get("target_prob_shift") for row in causal if isinstance(row.get("target_prob_shift"), (int, float))]
            if shifts:
                mean_int = sum(shifts) / len(shifts)
        out.append({
            "model": model,
            "task": task,
            "regime": "pair",
            "class": None,
            "detection": det,
            "intervention": mean_int,
            "correlation": enc.get("correlation"),
            "file": f.name,
            "source": "poc",
        })
    return out


def build_comparison_dataframe(
    runs_root: Path,
    models: Sequence[str],
    tasks: Sequence[str],
    hybrid_native_dir: Path,
    hybrid_poc_dir: Optional[Path] = None,
    probe_dir: Optional[Path] = None,
    include_poc: bool = False,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for model in models:
        for task in tasks:
            # 1. Main study methods
            study_methods = load_study_methods(runs_root, model, task)
            
            # Map headline groups
            # Preferred pole: 'two_pole' if present, else 'one_pole'
            method_keys = [
                ("caa", ["caa:two_pole", "caa:one_pole"]),
                ("actiend", ["actiend:two_pole", "actiend:one_pole"]),
                ("caga", ["caga:two_pole", "caga:one_pole"]),
                ("agiend", ["agiend:two_pole", "agiend:one_pole"]),
                ("cga", ["cga:two_pole", "cga:one_pole"]),
                ("gradiend", ["gradiend:two_pole", "gradiend:one_pole"]),
                ("sae_pre", ["sae_pre:k1", "sae_pre:kstar", "sae:k1", "sae:kstar"]),
            ]

            for short_name, cand_keys in method_keys:
                found_key = next((k for k in cand_keys if k in study_methods), None)
                if found_key:
                    mdata = study_methods[found_key]
                    sig, est, dname = TAXONOMY[short_name]
                    pole = "pair" if "two_pole" in found_key else "one_pole"
                    rows.append({
                        "model": model,
                        "task": task,
                        "regime": pole,
                        "signal": sig,
                        "estimator": est,
                        "method": dname,
                        "detection": mdata.get("detection"),
                        "intervention": mdata.get("intervention"),
                        "roc_auc_neutral": mdata.get("roc_auc_neutral"),
                        "status": "ok",
                    })

            # 2. Supervised Probe
            if probe_dir and probe_dir.is_dir():
                probe_res = load_probe_baseline(probe_dir, model, task)
                if probe_res:
                    sig, est, dname = TAXONOMY["probe"]
                    rows.append({
                        "model": model,
                        "task": task,
                        "regime": "all",
                        "signal": sig,
                        "estimator": est,
                        "method": dname,
                        "detection": probe_res.get("detection"),
                        "intervention": probe_res.get("intervention"),
                        "roc_auc_neutral": probe_res.get("roc_auc_neutral"),
                        "status": "ok",
                    })

            # 3. Supervised ReFT-r1
            reft_res = load_reft_baseline(runs_root, model, task)
            if reft_res:
                sig, est, dname = TAXONOMY["reft_r1"]
                rows.append({
                    "model": model,
                    "task": task,
                    "regime": "all",
                    "signal": sig,
                    "estimator": est,
                    "method": dname,
                    "detection": reft_res.get("detection"),
                    "intervention": reft_res.get("intervention"),
                    "roc_auc_neutral": reft_res.get("roc_auc_neutral"),
                    "status": "ok",
                })

            # 4. Hybrid Native (prefer 'pair' if present, else average 'one_pole', matching headline study methods)
            if hybrid_native_dir and hybrid_native_dir.is_dir():
                hn = load_hybrid_native(hybrid_native_dir, model, task)
                if hn:
                    sig, est, dname = TAXONOMY["hybrid_native"]
                    pair_rows = [h for h in hn if h.get("regime") == "pair"]
                    chosen = pair_rows if pair_rows else hn
                    chosen_regime = "pair" if pair_rows else "one_pole"
                    valid_det = [float(h["detection"]) for h in chosen if isinstance(h.get("detection"), (int, float)) and not math.isnan(float(h["detection"]))]
                    valid_int = [float(h["intervention"]) for h in chosen if isinstance(h.get("intervention"), (int, float)) and not math.isnan(float(h["intervention"]))]
                    valid_roc_n = [float(h["roc_auc_neutral"]) for h in chosen if isinstance(h.get("roc_auc_neutral"), (int, float)) and not math.isnan(float(h["roc_auc_neutral"]))]
                    rows.append({
                        "model": model,
                        "task": task,
                        "regime": chosen_regime,
                        "signal": sig,
                        "estimator": est,
                        "method": dname,
                        "detection": sum(valid_det) / len(valid_det) if valid_det else float("nan"),
                        "intervention": sum(valid_int) / len(valid_int) if valid_int else float("nan"),
                        "roc_auc_neutral": sum(valid_roc_n) / len(valid_roc_n) if valid_roc_n else float("nan"),
                        "status": "ok",
                    })

            # 5. Hybrid PoC (if requested)
            if include_poc and hybrid_poc_dir and hybrid_poc_dir.is_dir():
                hp = load_hybrid_poc(hybrid_poc_dir, model, task)
                for h in hp:
                    sig, est, dname = TAXONOMY["hybrid_poc"]
                    rows.append({
                        "model": model,
                        "task": task,
                        "regime": h["regime"],
                        "signal": sig,
                        "estimator": est,
                        "method": dname,
                        "detection": h.get("detection"),
                        "intervention": h.get("intervention"),
                        "status": "poc",
                    })

    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a GitHub-flavored Markdown table without tabulate."""
    headers = [str(c) for c in df.columns]
    rows = [[str(val) for val in row] for row in df.itertuples(index=False)]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(val))
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    row_lines = ["| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |" for r in rows]
    return "\n".join([header_line, sep_line] + row_lines)


METHOD_ORDER: Tuple[str, ...] = (
    "CAA",
    "ACTIEND",
    "CAGA",
    "AGIEND",
    "CGA",
    "GRADIEND",
    "SAE (Pretrained)",
    "Linear Probe",
    "ReFT-r1",
    "HYBRIEND",
)


def _fmt_val(v: Any) -> str:
    if isinstance(v, (int, float)) and not math.isnan(v):
        return f"{v:.3f}"
    return "-"


def format_wide_table(
    df: pd.DataFrame,
    tasks: Sequence[str],
    split_cols: bool = False,
    fmt: str = "markdown",
) -> str:
    """Format table with tasks as columns and Det/Int side-by-side per task."""
    if df.empty:
        return "No data."

    records: List[Dict[str, Any]] = []

    # Iterate by model, then method order
    for model in df["model"].unique():
        m_df = df[df["model"] == model]
        methods_present = [m for m in METHOD_ORDER if m in m_df["method"].values]
        # Include any extra methods not in standard list
        extras = [m for m in m_df["method"].unique() if m not in METHOD_ORDER]
        methods_to_show = methods_present + extras

        for method in methods_to_show:
            row: Dict[str, Any] = {"Model": model, "Method": method}
            method_sub = m_df[m_df["method"] == method]

            det_vals: List[float] = []
            int_vals: List[float] = []

            for task in tasks:
                t_sub = method_sub[method_sub["task"] == task]
                det = t_sub["detection"].iloc[0] if not t_sub.empty and pd.notna(t_sub["detection"].iloc[0]) else float("nan")
                inte = t_sub["intervention"].iloc[0] if not t_sub.empty and pd.notna(t_sub["intervention"].iloc[0]) else float("nan")

                if not math.isnan(det):
                    det_vals.append(det)
                if not math.isnan(inte):
                    int_vals.append(inte)

                if split_cols:
                    row[f"{task} (Det)"] = _fmt_val(det)
                    row[f"{task} (Int)"] = _fmt_val(inte)
                else:
                    s_det = _fmt_val(det)
                    s_int = _fmt_val(inte)
                    row[task] = f"{s_det} / {s_int}"

            # Compute Means
            mean_det = sum(det_vals) / len(det_vals) if det_vals else float("nan")
            mean_int = sum(int_vals) / len(int_vals) if int_vals else float("nan")

            if split_cols:
                row["Mean (Det)"] = _fmt_val(mean_det)
                row["Mean (Int)"] = _fmt_val(mean_int)
            else:
                row["Mean (Det / Int)"] = f"{_fmt_val(mean_det)} / {_fmt_val(mean_int)}"

            records.append(row)

    wdf = pd.DataFrame(records)

    if fmt == "csv":
        return wdf.to_csv(index=False)
    elif fmt == "markdown":
        return _df_to_markdown(wdf)
    elif fmt == "latex":
        return wdf.to_latex(index=False)
    else:
        return wdf.to_string(index=False)


def plot_hybrid_scatter(df: pd.DataFrame, out_path: Path, tasks: Sequence[str], detection_metric: str = "strict") -> List[Path]:
    """Generate exact publication-style Detection vs. Intervention scatter plots using the paper's headline scatter logic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plot_style import (
        BACKEND_SCIENCE,
        SIGNAL_PALETTE,
        SIGNAL_LABELS,
        SIGNAL_MARKERS,
        ESTIMATOR_LABELS,
        method_color,
        scatter_style,
        strip_figure_titles,
    )
    from analysis.headline_scatter import (
        PLOT_LABELS,
        MODEL_LATEX,
        MODEL_PARAMS,
        _draw_panel,
        _add_dimension_legends,
        _construction,
        _save_by_model_figures,
    )

    # Register Hybrid IEND in the paper's style dictionaries
    # NOTE: signal is set to 'hybrid' (not 'parameter_gradient') so that:
    # 1. Hybrid IEND is NOT connected to CGA (it is not a pure parameter gradient method).
    # 2. GRADIEND's connection to CGA is preserved (not overwritten in by_estimator).
    BACKEND_SCIENCE["hybrid"] = ("hybrid", "iend")
    SIGNAL_PALETTE["hybrid"] = {
        "light": "#D8B2D8",
        "dark": "#805B8C",
        "base": "#805B8C",
    }
    SIGNAL_MARKERS["hybrid"] = "p"  # pentagon distinct from o (act), s (act_grad), ^ (param_grad)
    SIGNAL_LABELS["hybrid"] = r"$\mathrm{HYBRIEND}$"
    PLOT_LABELS["hybrid:two_pole"] = r"$\mathrm{HYBRIEND}$"
    PLOT_LABELS["hybrid:one_pole"] = r"$\mathrm{HYBRIEND}^{\mathrm{1s}}$"

    # Register ReFT-r1 baseline in style dictionaries
    BACKEND_SCIENCE["reft_r1"] = ("reft", "reft")
    SIGNAL_PALETTE["reft"] = {
        "light": "#9E9E9E",
        "dark": "#424242",
        "base": "#424242",
    }
    SIGNAL_MARKERS["reft"] = "v"
    PLOT_LABELS["reft_r1"] = r"$\mathrm{ReFT\text{-}r1}$"

    # Register Probe baseline in style dictionaries
    BACKEND_SCIENCE["probe"] = ("probe", "probe")
    SIGNAL_PALETTE["probe"] = {
        "light": "#B39DDB",
        "dark": "#7B5294",
        "base": "#7B5294",
    }
    SIGNAL_MARKERS["probe"] = "P"
    PLOT_LABELS["probe"] = r"$\mathrm{Probe}$"

    # Clean SAE label for this comparison: "SAE" instead of "SAE_{pre}^{k=1}"
    PLOT_LABELS["sae_pre:k1"] = r"$\mathrm{SAE}$"
    PLOT_LABELS["sae_pre"] = r"$\mathrm{SAE}$"
    PLOT_LABELS["sae:k1"] = r"$\mathrm{SAE}$"
    PLOT_LABELS["sae"] = r"$\mathrm{SAE}$"

    # Map our DataFrame method names to canonical headline method_groups
    NAME_TO_GROUP = {
        "CAA": "caa:two_pole",
        "ACTIEND": "actiend:two_pole",
        "CAGA": "caga:two_pole",
        "AGIEND": "agiend:two_pole",
        "CGA": "cga:two_pole",
        "GRADIEND": "gradiend:two_pole",
        "SAE (Pretrained)": "sae_pre:k1",
        "ReFT-r1": "reft_r1",
        "Linear Probe": "probe",
        "HYBRIEND": "hybrid:two_pole",
    }

    models = [m for m in df["model"].unique() if not df[df["model"] == m].empty]
    if not models:
        return []

    # Filter to requested tasks
    task_df = df[df["task"].isin(set(tasks))].copy()

    # Collect per-model records and probe detection baselines
    panels: List[Tuple[str, List[Dict[str, Any]]]] = []
    probe_by_model: Dict[str, float] = {}

    for model in models:
        m_df = task_df[task_df["model"] == model]

        # Probe baseline: average detection across tasks
        probe_sub = m_df[m_df["method"] == "Linear Probe"]
        if not probe_sub.empty:
            valid_p = probe_sub["detection"].dropna()
            if not valid_p.empty:
                probe_by_model[model] = float(valid_p.mean())

        # Targeted & SAE methods
        model_records: List[Dict[str, Any]] = []
        for display_name, group_id in NAME_TO_GROUP.items():
            sub = m_df[m_df["method"] == display_name]
            if sub.empty:
                continue
            det_col = "roc_auc_neutral" if detection_metric == "auroc" and "roc_auc_neutral" in sub else "detection"
            det = sub[det_col].dropna()
            inte = sub["intervention"].dropna()
            if det.empty or inte.empty:
                continue
            construction = "one_pole" if "one_pole" in str(sub["regime"].iloc[0]) or "sae" in group_id else "pairwise"
            model_records.append({
                "model": model,
                "method_group": group_id,
                "construction": construction,
                "detection_score": float(det.mean()),
                "intervention_score": float(inte.mean()),
            })

        if model_records:
            panels.append((model, model_records))

    panels.sort(key=lambda item: MODEL_PARAMS.get(str(item[0]), float("inf")))

    written: List[Path] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _add_hybrid_legends(
        figure, *, where: str, fontsize: float = 8.5, title_fontsize: float = 8.5,
    ) -> None:
        """One framed, titled legend per encoding dimension, including HYBRIEND and Baselines."""
        from matplotlib.lines import Line2D
        from analysis.plot_style import HOLLOW_EDGE_WIDTH, SAE_MARKER, SAE_VARIANT_COLORS
        from analysis.headline_scatter import _legend_handles

        handles = _legend_handles(sae_variants=False)
        signal_h = [h for h in handles["signal"] if "ReFT" not in h.get_label()]

        baseline_handles = [
            Line2D(
                [0], [0], marker=SAE_MARKER, linestyle="none", markerfacecolor="none",
                markeredgecolor=SAE_VARIANT_COLORS["k1"],
                label=r"$\mathrm{SAE}$",
                markersize=7, markeredgewidth=HOLLOW_EDGE_WIDTH,
            ),
            Line2D(
                [0], [0], marker="v", linestyle="none", markerfacecolor="#424242",
                markeredgecolor="#424242",
                label=r"$\mathrm{ReFT\text{-}r1}$",
                markersize=7,
            ),
            Line2D(
                [0], [0], marker="P", linestyle="none", markerfacecolor="#7B5294",
                markeredgecolor="#7B5294",
                label=r"$\mathrm{Probe}$",
                markersize=7,
            ),
        ]
        groups = (
            ("Signal", signal_h),
            ("Estimator", handles["estimator"]),
            ("Construction", handles["construction"]),
            ("Baselines", baseline_handles),
        )
        top = where == "top"
        legends = [
            figure.legend(
                handles=group, title=title, frameon=True, fontsize=fontsize,
                title_fontsize=title_fontsize,
                ncol=len(group) if top else 1, loc="lower left" if top else "upper left",
            )
            for title, group in groups
        ]
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = [legend.get_window_extent(renderer) for legend in legends]
        width, height = figure.get_size_inches() * figure.dpi
        gap = 8.0
        if top:
            x = (width - sum(b.width for b in boxes) - gap * (len(boxes) - 1)) / 2
            for legend, box in zip(legends, boxes):
                legend.set_bbox_to_anchor((x / width, 1.0), transform=figure.transFigure)
                x += box.width + gap
        else:
            y = figure.axes[0].get_position().y1
            for legend, box in zip(legends, boxes):
                legend.set_bbox_to_anchor((1.0, y), transform=figure.transFigure)
                y -= (box.height + gap) / height

    # 1. By-Model Faceted Scatter Plot (one panel per model)
    from analysis.panel_grid import model_grid, panel_axes

    rows, cols = model_grid(len(panels))
    fig_by_model, axes = plt.subplots(
        rows, cols, figsize=(4.6 * cols, 4.4 * rows), squeeze=False,
    )
    for index, (ax, (model, records)) in enumerate(zip(panel_axes(axes, len(panels)), panels)):
        _draw_panel(
            ax, records, include_construction=False, connect="estimator",
            annotation_fontsize=11.5, tick_labelsize=16, axis_labelsize=18, y_tick_decimals=2,
        )
        if detection_metric == "auroc":
            ax.set_xlabel(r"$\mathrm{Detection}\ (\mathrm{AUC}_n)$", fontsize=18)
        ax.set_title(MODEL_LATEX.get(str(model), str(model)), fontsize=19)

    fig_by_model.tight_layout()
    _add_hybrid_legends(fig_by_model, where="top", fontsize=12.5, title_fontsize=12.5)

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_model_pdf = out_path.with_name(f"{out_path.stem}_by_model.pdf")
    by_model_png = out_path.with_name(f"{out_path.stem}_by_model.png")
    try:
        fig_by_model.savefig(by_model_pdf, bbox_inches="tight")
        written.append(by_model_pdf)
    except (PermissionError, OSError):
        print(f"Warning: {by_model_pdf} is locked by another program (e.g. PDF viewer)", file=sys.stderr)
    try:
        fig_by_model.savefig(by_model_png, bbox_inches="tight", dpi=200)
        written.append(by_model_png)
    except (PermissionError, OSError):
        print(f"Warning: {by_model_png} is locked", file=sys.stderr)
    plt.close(fig_by_model)
    print(f"Saved by-model scatter plot to {by_model_pdf} and {by_model_png}", file=sys.stderr)

    # 2. Pooled / Model-Balanced Headline Scatter Plot
    all_records: List[Dict[str, Any]] = [r for _m, recs in panels for r in recs]
    if all_records:
        rec_df = pd.DataFrame(all_records)
        pooled = rec_df.groupby(["method_group", "construction"], as_index=False).agg(
            detection_score=("detection_score", "mean"),
            intervention_score=("intervention_score", "mean"),
        )
        pooled_records = pooled.to_dict(orient="records")

        fig_pooled, ax_pooled = plt.subplots(figsize=(14.4, 5.4))

        _draw_panel(
            ax_pooled, pooled_records, include_construction=False, connect="estimator",
            annotation_fontsize=17.5, tick_labelsize=22, axis_labelsize=26, y_tick_decimals=2,
        )
        if detection_metric == "auroc":
            ax_pooled.set_xlabel(r"$\mathrm{Detection}\ (\mathrm{AUC}_n)$", fontsize=26)
        fig_pooled.tight_layout()
        _add_hybrid_legends(fig_pooled, where="right", fontsize=14.0, title_fontsize=14.0)
        strip_figure_titles(fig_pooled)

        pooled_pdf = out_path.with_suffix(".pdf")
        pooled_png = out_path.with_suffix(".png")
        try:
            fig_pooled.savefig(pooled_pdf, bbox_inches="tight")
            written.append(pooled_pdf)
        except (PermissionError, OSError):
            print(f"Warning: {pooled_pdf} is locked by another program (e.g. PDF viewer)", file=sys.stderr)
        try:
            fig_pooled.savefig(pooled_png, bbox_inches="tight", dpi=200)
            written.append(pooled_png)
        except (PermissionError, OSError):
            print(f"Warning: {pooled_png} is locked", file=sys.stderr)
        plt.close(fig_pooled)
        print(f"Saved pooled headline scatter plot to {pooled_pdf} and {pooled_png}", file=sys.stderr)

    return written


GRID_METHOD_ORDER = (
    "CAA", "ACTIEND", "CAGA", "AGIEND", "CGA", "GRADIEND",
    "SAE (Pretrained)", "Linear Probe", "ReFT-r1", "HYBRIEND",
)
# Display name -> key in analysis.summary_latex.METHOD_LATEX (paper macros). Regime-dependent
# methods resolve to ``<key>:two_pole`` (pairwise) or ``<key>:one_pole`` (one-sided).
GRID_METHOD_KEY = {
    "CAA": "caa", "ACTIEND": "actiend", "CAGA": "caga", "AGIEND": "agiend",
    "CGA": "cga", "GRADIEND": "gradiend", "ReFT-r1": "reft_r1", "HYBRIEND": "hybriend",
}
GRID_METHOD_FIXED = {"SAE (Pretrained)": "sae:k1", "Linear Probe": "probe"}


def format_grid_latex(df: pd.DataFrame, models: Sequence[str], tasks: Sequence[str]) -> str:
    """Compact LaTeX grid: rows = methods grouped by model, columns = tasks, cells = Det/Int (percent, 1 decimal).

    A cell that is entirely absent from ``df`` is printed as ``--`` (missing run).
    A present cell whose intervention is undefined by design (Linear Probe) is ``Det/n.a.``.
    Method and task labels are the paper's LaTeX macros (``METHOD_LATEX`` / ``TASK_LATEX``); the
    preamble needs ``TASK_COMMAND_DEFINITIONS`` and ``SUMMARY_TABLE_COMMAND_DEFINITIONS``.
    A row's pw/1s subscript is the regime used by most of its cells.
    """
    from analysis.summary_latex import METHOD_LATEX, MODEL_LATEX, TASK_LATEX

    def latex_escape(s: str) -> str:
        return s.replace("_", r"\_")

    def pct(v: Any) -> Optional[str]:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return f"{round(100.0 * float(v), 1) + 0.0:.1f}"

    lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in df.to_dict("records"):
        lookup[(r["model"], r["method"], r["task"])] = r

    def method_label(model: str, method: str) -> str:
        if method in GRID_METHOD_FIXED:
            return METHOD_LATEX[GRID_METHOD_FIXED[method]]
        regimes = [lookup[(model, method, t)]["regime"] for t in tasks if (model, method, t) in lookup]
        if not regimes:
            regimes = [r["regime"] for (_, meth, _), r in lookup.items() if meth == method]
        pole = "two_pole" if regimes and regimes.count("pair") * 2 > len(regimes) else "one_pole"
        key = f"{GRID_METHOD_KEY[method]}:{pole}"
        if key not in METHOD_LATEX:
            key = f"{GRID_METHOD_KEY[method]}:one_pole"
        return METHOD_LATEX[key]

    headers = [TASK_LATEX.get(t, latex_escape(t)) for t in tasks]
    ncol = len(tasks) + 1
    head = "Method & " + " & ".join(headers) + r" \\"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Detection and Intervention scores ($\mathrm{Det.}/\mathrm{Int.}$, percent) across the six canonical ablation models, methods, and eight benchmark tasks. A dashed cell (``--'') marks a missing run; ``n.a.'' marks an undefined intervention.}",
        r"\label{tab:hybrid_ablation_grid}",
        r"\begin{tabular}{l" + "c" * len(tasks) + "}",
        r"\toprule",
        head,
        r"\midrule",
    ]
    for mi, model in enumerate(models):
        if mi > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{ncol}}}{{c}}{{\textbf{{{MODEL_LATEX.get(model, latex_escape(model))}}}}} \\")
        lines.append(r"\midrule")
        for method in GRID_METHOD_ORDER:
            cells = []
            for t in tasks:
                r = lookup.get((model, method, t))
                if r is None:
                    cells.append("--")
                    continue
                det = pct(r.get("detection"))
                inte = pct(r.get("intervention"))
                if det is None and inte is None:
                    cells.append("--")
                elif det is not None and inte is not None:
                    cells.append(f"{det}/{inte}")
                elif det is not None:
                    cells.append(f"{det}/n.a.")
                else:
                    cells.append(f"--/{inte}")
            lines.append(method_label(model, method) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def format_table(df: pd.DataFrame, fmt: str = "table") -> str:
    """Format the comparison table into markdown, csv, or pretty ascii."""
    if df.empty:
        return "No matching rows found."

    display_df = df.copy()
    display_df["detection"] = display_df["detection"].apply(
        lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and not math.isnan(v) else "-"
    )
    display_df["intervention"] = display_df["intervention"].apply(
        lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and not math.isnan(v) else "-"
    )

    cols = ["model", "task", "regime", "signal", "estimator", "method", "detection", "intervention"]
    display_df = display_df[cols]

    if fmt == "csv":
        return display_df.to_csv(index=False)
    elif fmt == "markdown":
        return _df_to_markdown(display_df)
    elif fmt == "latex":
        return display_df.to_latex(index=False)
    else:
        # Standard ascii table
        return display_df.to_string(index=False)


def format_summary_table(df: pd.DataFrame, fmt: str = "table") -> str:
    """Produce a concise method-level summary aggregated across models and tasks."""
    if df.empty:
        return "No data."
    
    rows = []
    for method, group in df.groupby("method", sort=False):
        sig = group["signal"].iloc[0]
        est = group["estimator"].iloc[0]
        valid_det = group["detection"].dropna()
        valid_int = group["intervention"].dropna()
        
        mean_det = valid_det.mean() if not valid_det.empty else float("nan")
        mean_int = valid_int.mean() if not valid_int.empty else float("nan")
        
        rows.append({
            "signal": sig,
            "estimator": est,
            "method": method,
            "mean_detection": mean_det,
            "mean_intervention": mean_int,
            "n_cells": len(group),
        })
    
    sdf = pd.DataFrame(rows)
    sdf["mean_detection"] = sdf["mean_detection"].apply(
        lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and not math.isnan(v) else "-"
    )
    sdf["mean_intervention"] = sdf["mean_intervention"].apply(
        lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and not math.isnan(v) else "-"
    )
    
    if fmt == "csv":
        return sdf.to_csv(index=False)
    elif fmt == "markdown":
        return _df_to_markdown(sdf)
    elif fmt == "latex":
        return sdf.to_latex(index=False)
    else:
        return sdf.to_string(index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="Models to compare.")
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS), help="Tasks to compare.")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="Study runs directory.")
    parser.add_argument("--hybrid-dir", type=Path, default=ROOT / "runs" / "_hybrid_native", help="Native hybrid results dir.")
    parser.add_argument("--poc-dir", type=Path, default=ROOT / "runs" / "_hybrid_iend", help="Earlier PoC hybrid results dir.")
    parser.add_argument("--probe-dir", type=Path, default=ROOT / "runs" / "_probe_baseline", help="Probe results dir.")
    parser.add_argument("--include-poc", action="store_true", help="Include earlier PoC hybrid runs.")
    parser.add_argument("--style", choices=["wide", "long", "summary", "grid"], default="wide", help="Table presentation style (default: wide with Det / Int side-by-side per task).")
    parser.add_argument("--split-cols", action="store_true", help="In wide style, split Det and Int into separate columns instead of 'Det / Int'.")
    parser.add_argument("--plot", type=Path, default=None, help="Generate publication scatter plot and save to specified path (.png/.pdf).")
    parser.add_argument("--plot-auroc", type=Path, default=None, help="Generate publication scatter plot using AUROC vs neutral on x-axis.")
    parser.add_argument("--format", choices=["table", "markdown", "csv", "latex"], default="markdown", help="Output format.")
    parser.add_argument("--out", type=Path, default=None, help="Optional file path to write results.")
    args = parser.parse_args()

    df = build_comparison_dataframe(
        runs_root=args.runs,
        models=args.models,
        tasks=args.tasks,
        hybrid_native_dir=args.hybrid_dir,
        hybrid_poc_dir=args.poc_dir,
        probe_dir=args.probe_dir,
        include_poc=args.include_poc,
    )

    if args.plot:
        plot_hybrid_scatter(df, args.plot, args.tasks, detection_metric="strict")
    if args.plot_auroc:
        plot_hybrid_scatter(df, args.plot_auroc, args.tasks, detection_metric="auroc")

    if args.style == "wide":
        rendered = format_wide_table(df, tasks=args.tasks, split_cols=args.split_cols, fmt=args.format)
    elif args.style == "grid":
        rendered = format_grid_latex(df, models=args.models, tasks=args.tasks)
    elif args.style == "summary":
        rendered = format_summary_table(df, fmt=args.format)
    else:
        rendered = format_table(df, fmt=args.format)
        
    print(rendered)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"\nWrote results to {args.out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
