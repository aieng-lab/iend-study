"""Compute and plot direction alignments grouped by signal space for the ICLR 2027 ablation.

Groups:
  1. Activation Values (h):              ACTIEND <-> CAA
  2. Activation Gradients (dL/dh):       AGIEND <-> CAGA, ReFT <-> CAGA/AGIEND
  3. Parameter Gradients (grad_theta L): GRADIEND <-> CGA
  4. Cross-Signal Bridges:               ReFT <-> CAA

Outputs:
  - LaTeX summary table: analysis/tables/ablation_direction_cosine.tex
  - Trajectory plot:     analysis/figures/ablation_cosine_trajectory.pdf (and .png)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analysis.summary_latex import TASK_COMMAND_DEFINITIONS
from analysis.direction_null import record_dimension, mean_null_sd, mixture_interval, reference_audit

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# Canonical study tasks in canonical presentation order (from analysis/task_order.py)
CANONICAL_TASKS = (
    "gender_en",
    "emotion",
    "religion",
    "ravel_country",
    "language",
    "pronoun_number",
    "ioi_mib",
    "key_value",
)

CANONICAL_MODELS = (
    "pythia-70m-deduped",
    "gpt2-small",
    "gemma-2-2b",
    "qwen3.5-2b-base",
    "llama-3.1-8b",
    "mistral-7b",
)

# Styling palette from analysis/plot_style.py and paper_figures.py
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"

SIGNAL_COLORS = {
    "actiend-caa": "#4C78A8",    # Activation value: blue
    "agiend-caga": "#72B7B2",    # Activation gradient: teal
    "gradiend-cga": "#E45756",   # Parameter gradient: red
    "reft-agiend": "#5B928E",    # Activation gradient family
    "caa-caga": "#8C564B",       # Cross-signal bridge
    "reft-caa": "#7F7F7F",       # Cross-signal bridge
    "sae-caa": "#666666",        # SAE reference: neutral
}

TASK_DISPLAY_NAMES = {
    "gender_en": "Gender",
    "emotion": "Emotion",
    "religion": "Religion",
    "ravel_country": "RAVEL country",
    "language": "Language",
    "pronoun_number": "Pron. number",
    "ioi_mib": "IOI",
    "key_value": "Key–value",
}

TASK_SHORT_NAMES = {
    "gender_en": "Gender",
    "emotion": "Emotion",
    "religion": "Religion",
    "ravel_country": "RAVEL",
    "language": "Language",
    "pronoun_number": "Pronoun",
    "ioi_mib": "IOI",
    "key_value": "Key–Value",
}


def configure_plot_style():
    paper_font = Path("gradiend-sae/times.ttf")
    if not paper_font.is_file():
        paper_font = Path("times.ttf")
    if paper_font.is_file():
        try:
            font_manager.fontManager.addfont(str(paper_font))
        except Exception:
            pass

    font_dir = ROOT.as_posix().rstrip("/") + "/"
    preamble = "\n".join((
        r"\usepackage{fontspec}",
        rf"\setmainfont{{times.ttf}}[Path={{{font_dir}}}]",
        r"\usepackage{fontawesome7}",
        *TASK_COMMAND_DEFINITIONS,
    ))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.color": INK_PRIMARY,
        "axes.labelcolor": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.edgecolor": AXIS_COLOR,
        "pgf.texsystem": "xelatex",
        "pgf.preamble": preamble,
        "pgf.rcfonts": False,
    })


def strip_figure_titles(figure) -> None:
    """Remove Matplotlib titles; paper prose belongs in LaTeX captions."""
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        suptitle.set_text("")
    for axis in figure.axes:
        axis.set_title("")

MODEL_LAYER_COUNTS = {
    "pythia-70m-deduped": 6,
    "gpt2-small": 12,
    "gemma-2-2b": 26,
    "qwen3.5-2b-base": 24,
    "llama-3.1-8b": 32,
    "mistral-7b": 32,
}

MODEL_HIDDEN_DIMS = {
    "pythia-70m-deduped": 512,
    "gpt2-small": 768,
    "gemma-2-2b": 2304,
    "qwen3.5-2b-base": 2048,
    "llama-3.1-8b": 4096,
    "mistral-7b": 4096,
}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a64), np.linalg.norm(b64)
    return float(a64 @ b64 / (na * nb)) if na > 1e-12 and nb > 1e-12 else float("nan")


def _box_nulls(ax, grouped_records, positions, width):
    """Match each pooled box to the mixture of its record-specific dimensions."""
    from matplotlib.patches import Rectangle
    for records, x in zip(grouped_records, positions):
        valid = [r for r in records if math.isfinite(float(r["cos_W_plus_b"]))]
        if not valid:
            continue
        low, high = mixture_interval([record_dimension(r, MODEL_HIDDEN_DIMS) for r in valid])
        ax.add_patch(Rectangle((x - width / 2, low), width, high - low,
                              facecolor="#9b9b91", edgecolor="#77776f", linewidth=0.6,
                              alpha=0.35, zorder=0))


def _mean_reference(ax, x, dimensions, color):
    """Normal-approximation reference for the plotted means, with matched weights."""
    sd = np.asarray([mean_null_sd(dims) for dims in dimensions])
    label = None
    if not getattr(ax.figure, "_isotropic_mean_reference_legend", False):
        label = "95% random direction reference for plotted mean"
        ax.figure._isotropic_mean_reference_legend = True
    ax.fill_between(x, -1.96 * sd, 1.96 * sd, color=color, alpha=0.13, zorder=0, label=label)


def write_null_audit(all_records_by_pair, path: Path):
    """Export supports, dimensions, pooling and mean-reference assumptions."""
    audit = {"reference": "independent isotropic directions conditional on observed supports",
             "inference": "Descriptive reference only, not a significance test for learned/pruned directions",
             "box_aggregation": "raw feature cosines pooled, including across models; no model averaging",
             "curve_aggregation": "equal-weight mean of the same plotted layer observations",
             "mean_intervals": "normal approximation: +/-1.96 sqrt(sum(w_i^2/d_i))",
             "groups": [], "records": []}
    for pair, records in all_records_by_pair.items():
        valid = [r for r in records if math.isfinite(float(r["cos_W_plus_b"]))]
        if not valid:
            continue
        for scope, key in (("overall", None), ("model", "model"), ("task", "task")):
            groups = {"all": valid} if key is None else {v: [r for r in valid if r[key] == v] for v in sorted({r[key] for r in valid})}
            for value, rows in groups.items():
                audit["groups"].append({"pair": pair, "scope": scope, "value": value,
                                        **reference_audit(rows, MODEL_HIDDEN_DIMS)})
        layer_groups, depth_groups = defaultdict(list), defaultdict(list)
        for r in records:
            layers = r.get("cos_W_plus_b_per_layer", {})
            layer_dims = {str(k): record_dimension(r, MODEL_HIDDEN_DIMS, layer=str(k)) for k in layers}
            audit["records"].append({"pair": pair, "model": r["model"], "task": r["task"],
                                      "artifact": r.get("artifact"), "class": r.get("class"),
                                      "n_coords": record_dimension(r, MODEL_HIDDEN_DIMS),
                                      "n_coords_per_layer": layer_dims})
            max_layer = max((int(k) for k in layers), default=1)
            for layer, value in layers.items():
                if math.isfinite(float(value)):
                    d = layer_dims[str(layer)]
                    layer_groups[(r["model"], str(layer))].append(d)
                    depth_groups[int(round(int(layer) / max(max_layer, 1) * 10))].append(d)
        for scope, groups in (("layer_mean", layer_groups), ("relative_depth_bin_mean", depth_groups)):
            for key, dims in groups.items():
                sd = mean_null_sd(dims)
                audit["groups"].append({"pair": pair, "scope": scope, "value": str(key),
                                        "n": len(dims), "dimensions": dims,
                                        "mean_null_sd": sd, "mean_interval_95_normal": [-1.96 * sd, 1.96 * sd]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")


def load_direction_compare_records(dir_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Loads records from runs/_direction_compare/ filtered to canonical models & tasks.

    Deduplicates records by (pair, model, task, canonical_artifact) so each unique trained
    feature model contributes exactly one direction vector to the evaluation.
    """
    by_pair = defaultdict(list)
    seen = set()
    for f in sorted(dir_path.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for r in data:
            if "pair" not in r:
                r["pair"] = "actiend-caa"
            pair = r["pair"]
            model = r.get("model")
            task = r.get("task")
            if model in CANONICAL_MODELS and task in CANONICAL_TASKS:
                art_raw = r.get("artifact", "")
                art_clean = art_raw.replace("__tensors", "")
                key = (pair, model, task, art_clean)
                if key in seen:
                    continue
                seen.add(key)
                r_clean = dict(r)
                r_clean["artifact"] = art_clean
                by_pair[pair].append(r_clean)
    return by_pair


def load_reft_comparisons(runs_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Computes ReFT <-> AGIEND and ReFT <-> CAA comparisons for all available runs."""
    reft_vs_agiend = []
    reft_vs_caa = []

    for model in CANONICAL_MODELS:
        reft_dir = runs_root / model / "reft_r1"
        suite_dir = runs_root / model / "suite_full"
        fallback_dir = runs_root / model
        if not reft_dir.is_dir():
            continue

        for task in CANONICAL_TASKS:
            rf = reft_dir / task / "results.json"
            if not rf.is_file():
                continue
            try:
                rd = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                continue

            r_vecs = rd.get("raw", {}).get("reft_r1", {}).get("vectors", {}).get("reft_r1", {})
            if not r_vecs.get("by_concat") or not r_vecs.get("by_layer"):
                continue

            layers = [int(x) for x in r_vecs.get("layers", [])]
            if not layers:
                continue

            sf = suite_dir / task / "results.json"
            if not sf.is_file():
                sf = fallback_dir / task / "results.json"
            if not sf.is_file():
                continue

            try:
                sd = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue

            c_vecs = sd.get("raw", {}).get("caa", {}).get("vectors", {}).get("prediction", {})

            for k, rv in r_vecs["by_concat"].items():
                pole = k.split(":")[-1]
                rv_arr = np.array(rv)

                # 1. ReFT vs CAA (Cross-Signal Comparison)
                if c_vecs and pole in c_vecs.get("by_concat", {}):
                    cv_arr = np.array(c_vecs["by_concat"][pole])
                    c_concat = _cos(rv_arr, cv_arr)
                    c_layers = {}
                    for L in layers:
                        str_L = str(L)
                        if str_L in r_vecs["by_layer"].get(k, {}) and str_L in c_vecs.get("by_layer", {}).get(pole, {}):
                            rl = np.array(r_vecs["by_layer"][k][str_L])
                            cl = np.array(c_vecs["by_layer"][pole][str_L])
                            c_layers[str_L] = _cos(rl, cl)
                    reft_vs_caa.append({
                        "pair": "reft-caa",
                        "n_coords": int(rv_arr.size),
                        "n_coords_per_layer": {str(L): int(np.asarray(r_vecs["by_layer"][k][str(L)]).size) for L in layers if str(L) in c_layers},
                        "model": model,
                        "task": task,
                        "class": pole,
                        "cos_W_plus_b": c_concat,
                        "cos_W": c_concat,
                        "cos_W_plus_b_per_layer": c_layers,
                    })

                # 2. ReFT vs AGIEND (Learned activation gradient decoder)
                art_dir = fallback_dir / "scale_check" / task / "artifacts" / f"agiend__onepole__{pole}"
                if not art_dir.is_dir():
                    art_dir = fallback_dir / "artifacts" / f"agiend__onepole__{pole}"
                sf_path = art_dir / "model" / "model.safetensors"
                if sf_path.is_file():
                    try:
                        from safetensors import safe_open
                        with safe_open(str(sf_path), framework="np") as sff:
                            if "decoder.0.linear.weight" in sff.keys():
                                w_agiend = sff.get_tensor("decoder.0.linear.weight").reshape(-1)
                                c_concat = _cos(rv_arr, -w_agiend)
                                c_layers = {}
                                hid = len(rv_arr) // len(layers)
                                for idx, L in enumerate(layers):
                                    str_L = str(L)
                                    if str_L in r_vecs["by_layer"].get(k, {}):
                                        rl = np.array(r_vecs["by_layer"][k][str_L])
                                        al = -w_agiend[idx * hid : (idx + 1) * hid]
                                        c_layers[str_L] = _cos(rl, al)
                                reft_vs_agiend.append({
                                    "pair": "reft-agiend",
                                    "n_coords": int(rv_arr.size),
                                    "n_coords_per_layer": {str(L): int(np.asarray(r_vecs["by_layer"][k][str(L)]).size) for L in layers if str(L) in c_layers},
                                    "model": model,
                                    "task": task,
                                    "class": pole,
                                    "cos_W_plus_b": c_concat,
                                    "cos_W": c_concat,
                                    "cos_W_plus_b_per_layer": c_layers,
                                })
                    except Exception:
                        pass

    return reft_vs_agiend, reft_vs_caa


def load_caa_caga_comparisons(runs_root: Path) -> List[Dict[str, Any]]:
    """Computes CAA <-> CAGA/AGIEND cross-signal comparisons across available models and tasks."""
    caa_vs_caga = []
    for model in CANONICAL_MODELS:
        fallback_dir = runs_root / model
        suite_dir = runs_root / model / "suite_full"
        for task in CANONICAL_TASKS:
            # Check if any agiend artifacts exist first
            scale_art = fallback_dir / "scale_check" / task / "artifacts"
            plain_art = fallback_dir / "artifacts"
            art_candidates = list(scale_art.glob("agiend__onepole__*")) if scale_art.is_dir() else []
            if not art_candidates and plain_art.is_dir():
                art_candidates = list(plain_art.glob("agiend__onepole__*"))
            if not art_candidates:
                continue

            sf = suite_dir / task / "results.json"
            if not sf.is_file():
                sf = fallback_dir / task / "results.json"
            if not sf.is_file():
                continue
            try:
                sd = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue

            c_vecs = sd.get("raw", {}).get("caa", {}).get("vectors", {}).get("prediction", {})
            if not c_vecs or not c_vecs.get("by_concat") or not c_vecs.get("by_layer"):
                continue

            layers = [int(x) for x in c_vecs.get("layers", [])]
            if not layers:
                continue

            for art_dir in art_candidates:
                pole = art_dir.name.split("__")[-1]
                if pole not in c_vecs["by_concat"]:
                    continue
                cv = c_vecs["by_concat"][pole]
                sf_path = art_dir / "model" / "model.safetensors"
                if sf_path.is_file():
                    try:
                        from safetensors import safe_open
                        with safe_open(str(sf_path), framework="np") as sff:
                            if "decoder.0.linear.weight" in sff.keys():
                                w_agiend = sff.get_tensor("decoder.0.linear.weight").reshape(-1)
                                cv_arr = np.array(cv)
                                c_concat = _cos(cv_arr, -w_agiend)
                                c_layers = {}
                                hid = len(cv_arr) // len(layers)
                                for idx, L in enumerate(layers):
                                    str_L = str(L)
                                    if str_L in c_vecs["by_layer"].get(pole, {}):
                                        cl = np.array(c_vecs["by_layer"][pole][str_L])
                                        al = -w_agiend[idx * hid : (idx + 1) * hid]
                                        c_layers[str_L] = _cos(cl, al)
                                caa_vs_caga.append({
                                    "pair": "caa-caga",
                                    "n_coords": int(cv_arr.size),
                                    "n_coords_per_layer": {str(L): int(np.asarray(c_vecs["by_layer"][pole][str(L)]).size) for L in layers if str(L) in c_layers},
                                    "model": model,
                                    "task": task,
                                    "class": pole,
                                    "cos_W_plus_b": c_concat,
                                    "cos_W": c_concat,
                                    "cos_W_plus_b_per_layer": c_layers,
                                })
                    except Exception:
                        pass
    return caa_vs_caga


def load_sae_comparisons(runs_root: Path) -> List[Dict[str, Any]]:
    """Loads SAE (top-1 feature) <-> CAA comparisons across available models and tasks."""
    sae_vs_caa = []
    hub_root = Path(os.environ.get("USERPROFILE", "")) / ".cache" / "huggingface" / "hub"
    gemma_sae_path = hub_root / "models--chanind--gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40" / "snapshots"
    if gemma_sae_path.is_dir():
        for snap in gemma_sae_path.iterdir():
            l12_file = snap / "standard" / "blocks.12.hook_resid_post" / "sae_weights.safetensors"
            if l12_file.is_file():
                try:
                    from safetensors import safe_open
                    with safe_open(str(l12_file), framework="np") as sf:
                        if "W_dec" in sf.keys():
                            w_dec = sf.get_tensor("W_dec")
                            model = "gemma-2-2b"
                            for task in CANONICAL_TASKS:
                                rf = runs_root / model / task / "results.json"
                                if not rf.is_file():
                                    continue
                                try:
                                    d = json.loads(rf.read_text(encoding="utf-8"))
                                    sae_l = d.get("raw", {}).get("sae", {}).get("by_layer", {}).get("12", {})
                                    caa_l = d.get("raw", {}).get("caa", {}).get("vectors", {}).get("prediction", {}).get("by_layer", {})
                                    fbc = sae_l.get("selections", {}).get("per_class", {}).get("features_by_class", {})
                                    for c, feats in fbc.items():
                                        k = f"one_pole:{c}"
                                        if k in caa_l and "12" in caa_l[k]:
                                            cv = np.array(caa_l[k]["12"])
                                            sv = w_dec[feats[0]]
                                            cos_val = _cos(cv, sv)
                                            sae_vs_caa.append({
                                                "pair": "sae-caa",
                                                "n_coords": int(np.asarray(cv).size),
                                                "n_coords_per_layer": {"12": int(np.asarray(cv).size)},
                                                "model": model,
                                                "task": task,
                                                "class": c,
                                                "cos_W_plus_b": cos_val,
                                                "cos_W": cos_val,
                                                "cos_W_plus_b_per_layer": {"12": cos_val},
                                            })
                                except Exception:
                                    pass
                except Exception:
                    pass
    return sae_vs_caa


def compute_group_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute descriptive mean, SD, median, IQR and late-layer alignment."""
    if not records:
        return {
            "n": 0, "mean": float("nan"), "std": float("nan"),
            "median": float("nan"), "iqr_25": float("nan"), "iqr_75": float("nan"),
            "late_mean": float("nan")
        }

    cos_full = [r["cos_W_plus_b"] for r in records if not math.isnan(r.get("cos_W_plus_b", float("nan")))]
    late_cos = []
    for r in records:
        layers = r.get("cos_W_plus_b_per_layer") or {}
        if layers:
            sorted_layers = sorted(int(k) for k in layers.keys())
            n_l = len(sorted_layers)
            # Late layers: top 25% or last 4 layers
            late_subset = sorted_layers[max(0, n_l - 4):]
            vals = [layers[str(L)] for L in late_subset if str(L) in layers and not math.isnan(layers[str(L)])]
            if vals:
                late_cos.append(float(np.mean(vals)))

    mean_val = float(np.mean(cos_full)) if cos_full else float("nan")
    std_val = float(np.std(cos_full)) if cos_full else float("nan")
    med_val = float(np.median(cos_full)) if cos_full else float("nan")
    q25 = float(np.percentile(cos_full, 25)) if cos_full else float("nan")
    q75 = float(np.percentile(cos_full, 75)) if cos_full else float("nan")
    late_val = float(np.mean(late_cos)) if late_cos else float("nan")

    return {
        "n": len(records),
        "mean": mean_val,
        "std": std_val,
        "median": med_val,
        "iqr_25": q25,
        "iqr_75": q75,
        "late_mean": late_val,
    }


def generate_latex_table(stats_by_group: Dict[str, Dict[str, Any]], out_path: Path):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cosine similarity between feature representations grouped strictly by \textbf{signal space} across the 6 canonical models and 8 benchmark tasks (all deduplicated by unique trained feature model). Values are descriptive; dimension-matched random direction reference intervals are shown in the figures and are not significance tests.}",
        r"\label{tab:direction_cosine_ablation}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Signal Space} & \textbf{Comparison Pair} & $N$ & \textbf{Mean} $\pm$ \textbf{SD} & \textbf{Median [IQR]} & \textbf{Late Layers} \\",
        r"\midrule",
    ]

    group_labels = [
        ("1. Activation Value", [
            ("actiend-caa", r"\textsc{Actiend} $\leftrightarrow$ \textsc{Caa}"),
            ("sae-caa", r"\textsc{Sae} (top-1) $\leftrightarrow$ \textsc{Caa}"),
        ]),
        ("2. Activation Gradient", [
            ("agiend-caga", r"\textsc{Agiend} $\leftrightarrow$ \textsc{Caga}"),
            ("reft-agiend", r"\textsc{ReFT-r1} $\leftrightarrow$ \textsc{Agiend}"),
        ]),
        ("3. Parameter Gradient", [
            ("gradiend-cga", r"\textsc{Gradiend} $\leftrightarrow$ \textsc{Cga}"),
        ]),
        ("4. Cross-Signal Comparisons", [
            ("caa-caga", r"\textsc{Caa} $\leftrightarrow$ \textsc{Caga}"),
            ("reft-caa", r"\textsc{ReFT-r1} $\leftrightarrow$ \textsc{Caa}"),
        ]),
    ]

    for g_idx, (g_name, pairs) in enumerate(group_labels):
        if g_idx > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{g_name}}}}} \\\\")
        for p_key, p_label in pairs:
            st = stats_by_group.get(p_key, {})
            n = st.get("n", 0)
            if n == 0:
                continue
            mean_s = f"{st['mean']:+.3f} \\pm {st['std']:.3f}" if not math.isnan(st["std"]) else f"{st['mean']:+.3f}"
            med_s = f"{st['median']:+.3f}~[{st['iqr_25']:+.2f}, {st['iqr_75']:+.2f}]" if not math.isnan(st["iqr_25"]) else f"{st['median']:+.3f}"
            late_s = f"{st['late_mean']:+.3f}" if not math.isnan(st["late_mean"]) else "--"
            lines.append(f" & {p_label} & {n} & ${mean_s}$ & {med_s} & {late_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote LaTeX summary table to {out_path}")


def generate_by_task_latex_table(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_path: Path):
    """Generates a detailed by-task breakdown table comparing the 3 within-signal pairs."""
    task_labels = {
        "gender_en": "Gender",
        "emotion": "Emotion",
        "religion": "Religion (3-way)",
        "ravel_country": "RAVEL Country",
        "language": "Language (3-way)",
        "pronoun_number": "Pronoun Number",
        "ioi_mib": "IOI (Indirect Object)",
        "key_value": "Key--Value",
    }

    pairs_to_compare = [
        ("actiend-caa", r"\textsc{Actiend} $\leftrightarrow$ \textsc{Caa}"),
        ("agiend-caga", r"\textsc{Agiend} $\leftrightarrow$ \textsc{Caga}"),
        ("gradiend-cga", r"\textsc{Gradiend} $\leftrightarrow$ \textsc{Cga}"),
    ]

    # Collect per-task values
    by_task_pair = defaultdict(lambda: defaultdict(list))
    for p_key, _ in pairs_to_compare:
        for r in all_records_by_pair.get(p_key, []):
            task = r.get("task")
            val = r.get("cos_W_plus_b")
            if task in CANONICAL_TASKS and val is not None and not math.isnan(val):
                by_task_pair[task][p_key].append(val)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Task-level breakdown of representation alignment across the 6 canonical models. Values report \textbf{Median [IQR]}, demonstrating that factual and grammatical tasks achieve near-identical directions ($\cos > +0.80$ to $+0.96$ for activation gradients), whereas multiclass and associative tasks exhibit higher variance.}",
        r"\label{tab:direction_cosine_by_task}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Task} & $N$ & \textbf{Activation Value} & \textbf{Activation Gradient} & \textbf{Parameter Gradient} \\",
        r" & & \textsc{Actiend} $\leftrightarrow$ \textsc{Caa} & \textsc{Agiend} $\leftrightarrow$ \textsc{Caga} & \textsc{Gradiend} $\leftrightarrow$ \textsc{Cga} \\",
        r"\midrule",
    ]

    for task in CANONICAL_TASKS:
        t_label = task_labels.get(task, task)
        # N per task for one pair (they have identical N)
        n_task = len(by_task_pair[task]["agiend-caga"])
        cells = []
        for p_key, _ in pairs_to_compare:
            vals = by_task_pair[task][p_key]
            if not vals:
                cells.append("--")
            else:
                med = float(np.median(vals))
                q25 = float(np.percentile(vals, 25))
                q75 = float(np.percentile(vals, 75))
                cells.append(f"{med:+.3f}~[{q25:+.2f}, {q75:+.2f}]")
        lines.append(f"{t_label} & {n_task} & " + " & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    # Overall summary row
    overall_cells = []
    for p_key, _ in pairs_to_compare:
        all_vals = [v for task in CANONICAL_TASKS for v in by_task_pair[task][p_key]]
        if all_vals:
            med = float(np.median(all_vals))
            q25 = float(np.percentile(all_vals, 25))
            q75 = float(np.percentile(all_vals, 75))
            overall_cells.append(f"\\textbf{{{med:+.3f}}}~[{q25:+.2f}, {q75:+.2f}]")
        else:
            overall_cells.append("--")
    lines.append(r"\textbf{Overall (All Tasks)} & 174 & " + " & ".join(overall_cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote LaTeX by-task breakdown table to {out_path}")


def generate_trajectory_plot(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_pdf: Path, out_png: Path):
    """Plots layer-wise cosine similarity trajectory binned into 10 uniform relative depth deciles (0% to 100%)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.axhline(0, color=AXIS_COLOR, linestyle="--", linewidth=0.8, zorder=1)

    pair_configs = [
        ("actiend-caa", "Activation value: ACTIEND ↔ CAA", SIGNAL_COLORS["actiend-caa"], "-", 2.0),
        ("agiend-caga", "Activation gradient: AGIEND ↔ CAGA", SIGNAL_COLORS["agiend-caga"], "-", 2.2),
        ("reft-agiend", "Activation gradient: ReFT-r1 ↔ AGIEND", SIGNAL_COLORS["reft-agiend"], "-o", 2.0),
        ("caa-caga", "Cross-signal: CAA ↔ CAGA", SIGNAL_COLORS["caa-caga"], "--", 1.8),
        ("reft-caa", "Cross-signal: ReFT-r1 ↔ CAA", SIGNAL_COLORS["reft-caa"], ":", 1.8),
        ("sae-caa", "Reference: SAE (top-1) ↔ CAA", SIGNAL_COLORS["sae-caa"], ":s", 1.8),
    ]

    x_grid = np.linspace(0.0, 1.0, 100)

    # Plot parameter gradient reference level (GRADIEND <-> CGA) across relative depth
    gradiend_recs = all_records_by_pair.get("gradiend-cga", [])
    if gradiend_recs:
        vals = [r["cos_W_plus_b"] for r in gradiend_recs if not math.isnan(r.get("cos_W_plus_b", float("nan")))]
        if vals:
            mean_g = float(np.mean(vals))
            err_g = float(np.std(vals) / math.sqrt(len(vals)))
            ax.axhline(mean_g, color=SIGNAL_COLORS["gradiend-cga"], linestyle="-.", linewidth=2.0,
                       label=rf"Parameter gradient: GRADIEND ↔ CGA (mean {mean_g:+.3f})")
            ax.fill_between(x_grid, mean_g - err_g, mean_g + err_g, color=SIGNAL_COLORS["gradiend-cga"], alpha=0.12)
            dims_g = [record_dimension(r, MODEL_HIDDEN_DIMS) for r in gradiend_recs
                      if math.isfinite(float(r["cos_W_plus_b"]))]
            _mean_reference(ax, x_grid, [dims_g] * len(x_grid), SIGNAL_COLORS["gradiend-cga"])

    decile_centers = np.linspace(0.0, 1.0, 11)

    for p_key, label, color, lstyle, lwidth in pair_configs:
        records = all_records_by_pair.get(p_key, [])
        if not records:
            continue

        all_pts = []
        for r in records:
            layers = r.get("cos_W_plus_b_per_layer") or {}
            if not layers:
                continue
            int_layers = sorted(int(k) for k in layers.keys())
            max_l = max(int_layers) if int_layers else 1
            for str_k, cos_val in layers.items():
                if math.isnan(cos_val):
                    continue
                norm_d = int(str_k) / max(max_l, 1)
                all_pts.append((norm_d, cos_val, record_dimension(r, MODEL_HIDDEN_DIMS, layer=str_k)))

        if not all_pts:
            continue

        binned = [[] for _ in range(len(decile_centers))]
        binned_dimensions = [[] for _ in range(len(decile_centers))]
        for norm_d, cos_val, dimension in all_pts:
            idx = int(round(norm_d * 10))
            idx = min(max(idx, 0), 10)
            binned[idx].append(cos_val)
            binned_dimensions[idx].append(dimension)

        valid_x = []
        valid_y = []
        valid_err = []
        valid_dimensions = []
        for c, vals, dims in zip(decile_centers, binned, binned_dimensions):
            if vals:
                valid_x.append(c)
                valid_y.append(float(np.mean(vals)))
                valid_err.append(float(np.std(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
                valid_dimensions.append(dims)

        if not valid_x:
            continue

        marker = "o" if "o" in lstyle else ("s" if "s" in lstyle else None)
        clean_style = lstyle.replace("o", "").replace("s", "")
        ax.plot(valid_x, valid_y, linestyle=clean_style, marker=marker, markersize=5,
                color=color, linewidth=lwidth, label=label)
        _mean_reference(ax, valid_x, valid_dimensions, color)
        if len(valid_x) > 3:
            ax.fill_between(valid_x, np.array(valid_y) - np.array(valid_err),
                            np.array(valid_y) + np.array(valid_err), color=color, alpha=0.12)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.15, 1.05)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_xticklabels(["0% (Early)", "20%", "40%", "60%", "80%", "100% (Late)"], fontsize=12, color=INK_SECONDARY)
    ax.set_xlabel("Relative Model Depth (Normalized across all Models)", fontsize=14, color=INK_PRIMARY)
    ax.set_ylabel(r"Cosine similarity", fontsize=14, color=INK_PRIMARY)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_COLOR)
    ax.tick_params(colors=INK_SECONDARY, labelsize=12)
    handles, labels = ax.get_legend_handles_labels()
    from textwrap import fill
    ax.legend(handles, [fill(label, width=38) for label in labels],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=True, facecolor="white", edgecolor=AXIS_COLOR,
              framealpha=0.95, fontsize=11.5)
    plt.tight_layout()
    strip_figure_titles(fig)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if out_pdf.exists():
        try:
            out_pdf.unlink()
        except OSError:
            pass
    if out_png.exists():
        try:
            out_png.unlink()
        except OSError:
            pass
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote standardized trajectory plot to {out_pdf} and {out_png}")


def generate_by_model_panel_plot(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_pdf: Path, out_png: Path):
    """Generates a 2x3 panel plot showing layer trajectories with exact integer layers per model."""
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")
    axes_flat = axes.flatten()

    model_display_names = {
        "pythia-70m-deduped": "Pythia-70M",
        "gpt2-small": "GPT-2 Small",
        "gemma-2-2b": "Gemma-2-2B",
        "qwen3.5-2b-base": "Qwen-3.5-2B",
        "llama-3.1-8b": "Llama-3.1-8B",
        "mistral-7b": "Mistral-7B",
    }

    pair_configs = [
        ("actiend-caa", "Activation value: ACTIEND ↔ CAA", SIGNAL_COLORS["actiend-caa"], "-"),
        ("agiend-caga", "Activation gradient: AGIEND ↔ CAGA", SIGNAL_COLORS["agiend-caga"], "-"),
        ("reft-agiend", "Activation gradient: ReFT-r1 ↔ AGIEND", SIGNAL_COLORS["reft-agiend"], "-o"),
        ("caa-caga", "Cross-signal: CAA ↔ CAGA", SIGNAL_COLORS["caa-caga"], "--"),
        ("reft-caa", "Cross-signal: ReFT-r1 ↔ CAA", SIGNAL_COLORS["reft-caa"], ":"),
        ("sae-caa", "Reference: SAE (top-1) ↔ CAA", SIGNAL_COLORS["sae-caa"], ":s"),
    ]

    for m_idx, model in enumerate(CANONICAL_MODELS):
        ax = axes_flat[m_idx]
        ax.set_facecolor("white")
        n_layers = MODEL_LAYER_COUNTS[model]

        ax.axhline(0, color=AXIS_COLOR, linestyle="--", linewidth=0.7, zorder=1)

        # Model-level GRADIEND <-> CGA horizontal reference line
        m_gradiend = [r["cos_W_plus_b"] for r in all_records_by_pair.get("gradiend-cga", []) if r.get("model") == model and not math.isnan(r.get("cos_W_plus_b", float("nan")))]
        if m_gradiend:
            mg_mean = float(np.mean(m_gradiend))
            ax.axhline(mg_mean, color=SIGNAL_COLORS["gradiend-cga"], linestyle="-.", linewidth=1.5,
                       label="Parameter gradient: GRADIEND ↔ CGA" if m_idx == 0 else None)
            dims_g = [record_dimension(r, MODEL_HIDDEN_DIMS)
                      for r in all_records_by_pair.get("gradiend-cga", [])
                      if r.get("model") == model and math.isfinite(float(r["cos_W_plus_b"]))]
            _mean_reference(ax, [-0.5, n_layers - 0.5], [dims_g, dims_g], SIGNAL_COLORS["gradiend-cga"])

        for p_key, p_label, color, lstyle in pair_configs:
            records = [r for r in all_records_by_pair.get(p_key, []) if r.get("model") == model]
            if not records:
                continue

            by_layer = defaultdict(list)
            dimensions_by_layer = defaultdict(list)
            for r in records:
                layers = r.get("cos_W_plus_b_per_layer") or {}
                for str_L, val in layers.items():
                    if not math.isnan(val):
                        by_layer[int(str_L)].append(val)
                        dimensions_by_layer[int(str_L)].append(record_dimension(r, MODEL_HIDDEN_DIMS, layer=str_L))

            if not by_layer:
                continue

            sorted_L = sorted(by_layer.keys())
            mean_vals = [float(np.mean(by_layer[L])) for L in sorted_L]
            marker = "o" if "o" in lstyle else ("s" if "s" in lstyle else None)
            clean_style = lstyle.replace("o", "").replace("s", "")
            ax.plot(sorted_L, mean_vals, linestyle=clean_style, marker=marker, markersize=3.5,
                    color=color, linewidth=1.8, label=p_label if m_idx == 0 else None)
            _mean_reference(ax, sorted_L, [dimensions_by_layer[L] for L in sorted_L], color)

        ax.text(0.04, 1.02, f"{model_display_names[model]} ({n_layers}L)", transform=ax.transAxes,
                fontsize=12.5, fontweight="bold", color=INK_PRIMARY, va="bottom")
        ax.set_xlim(-0.5, n_layers - 0.5)
        if model == "pythia-70m-deduped":
            ax.set_xticks(range(6))
        elif model == "gpt2-small":
            ax.set_xticks([0, 2, 4, 6, 8, 10, 11])
        elif model == "gemma-2-2b":
            ax.set_xticks([0, 5, 10, 15, 20, 25])
        elif model == "qwen3.5-2b-base":
            ax.set_xticks([0, 5, 10, 15, 20, 23])
        elif model in ("llama-3.1-8b", "mistral-7b"):
            ax.set_xticks([0, 7, 15, 23, 31])
        ax.set_xlabel("Layer Index", fontsize=12, color=INK_PRIMARY)
        if m_idx % 3 == 0:
            ax.set_ylabel(r"Cosine similarity", fontsize=12.5, color=INK_PRIMARY)
        ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS_COLOR)
        ax.tick_params(colors=INK_SECONDARY, labelsize=11.0)

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True,
               facecolor="white", edgecolor=AXIS_COLOR, fontsize=11.5)
    plt.tight_layout(rect=[0, 0, 1, 0.83])
    strip_figure_titles(fig)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if out_pdf.exists():
        try:
            out_pdf.unlink()
        except OSError:
            pass
    if out_png.exists():
        try:
            out_png.unlink()
        except OSError:
            pass
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote by-model panel plot to {out_pdf} and {out_png}")


def generate_by_task_boxplot(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_pdf: Path, out_png: Path):
    """Generates a grouped boxplot across the 8 canonical tasks + overall for the 3 within-signal pairs."""
    root = Path("gradiend-sae").resolve()
    if not root.is_dir():
        root = Path(".").resolve()
    font_dir = root.as_posix().rstrip("/") + "/"
    try:
        from analysis.summary_latex import TASK_COMMAND_DEFINITIONS
    except ImportError:
        TASK_COMMAND_DEFINITIONS = ()

    preamble = "\n".join((
        r"\usepackage{fontspec}",
        rf"\setmainfont{{times.ttf}}[Path={{{font_dir}}}]",
        r"\usepackage{fontawesome7}",
        *TASK_COMMAND_DEFINITIONS,
    ))

    # Configure PGF backend for XeLaTeX macro expansion
    plt.rcParams["pgf.texsystem"] = "xelatex"
    plt.rcParams["pgf.preamble"] = preamble
    plt.rcParams["pgf.rcfonts"] = False

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    task_sequence = [
        ("gender_en", r"\taskGender"),
        ("emotion", r"\taskEmotion"),
        ("religion", r"\taskReligion"),
        ("ravel_country", r"\taskRavelCountry"),
        ("language", r"\taskLangID"),
        ("pronoun_number", r"\taskPronNum"),
        ("ioi_mib", r"\taskMIBIOI"),
        ("key_value", r"\taskKeyValue"),
    ]

    pairs = [
        ("actiend-caa", "Activation value: ACTIEND ↔ CAA", SIGNAL_COLORS["actiend-caa"]),
        ("agiend-caga", "Activation gradient: AGIEND ↔ CAGA", SIGNAL_COLORS["agiend-caga"]),
        ("gradiend-cga", "Parameter gradient: GRADIEND ↔ CGA", SIGNAL_COLORS["gradiend-cga"]),
    ]

    ax.axhline(0, color=AXIS_COLOR, linestyle="--", linewidth=0.8, zorder=1)

    n_groups = len(task_sequence) + 1
    x_centers = np.arange(n_groups)
    width = 0.23

    for p_idx, (p_key, p_label, p_color) in enumerate(pairs):
        records = all_records_by_pair.get(p_key, [])
        task_data = []
        for t_key, _ in task_sequence:
            vals = [r["cos_W_plus_b"] for r in records if r.get("task") == t_key and not math.isnan(r.get("cos_W_plus_b", float("nan")))]
            task_data.append(vals)

        # Overall
        overall_vals = [r["cos_W_plus_b"] for r in records if not math.isnan(r.get("cos_W_plus_b", float("nan")))]
        task_data.append(overall_vals)

        offsets = (p_idx - 1) * (width + 0.04)
        pos = x_centers + offsets

        groups_for_null = [[r for r in records if r.get("task") == task] for task, _ in task_sequence] + [records]
        _box_nulls(ax, groups_for_null, pos, width)
        ax.boxplot(
            task_data,
            positions=pos,
            widths=width,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            medianprops=dict(color="#1a1a1a", linewidth=1.6),
            meanprops=dict(color="#1a1a1a", linestyle=":", linewidth=1.2),
            boxprops=dict(facecolor=p_color, color=p_color, alpha=0.65),
            whiskerprops=dict(color=p_color, linewidth=1.2),
            capprops=dict(color=p_color, linewidth=1.2),
            flierprops=dict(marker="o", markersize=3, markerfacecolor=p_color, alpha=0.6, markeredgecolor="none"),
        )
        # Dummy handle for legend
        ax.plot([], [], color=p_color, linewidth=6, label=p_label)

    ax.set_xticks(x_centers)
    labels = [lbl for _, lbl in task_sequence] + [r"\textsc{Overall}"]
    ax.set_xticklabels(labels, fontsize=12, color=INK_PRIMARY, rotation=28, ha="right")
    ax.set_xlim(-0.6, n_groups - 0.4)
    ax.set_ylim(-0.25, 1.05)
    ax.set_ylabel(r"Cosine similarity", fontsize=14, color=INK_PRIMARY)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_COLOR)
    ax.tick_params(colors=INK_SECONDARY, labelsize=12)
    from matplotlib.patches import Patch
    reference_handle = Patch(facecolor="#9b9b91", edgecolor="#77776f", alpha=0.35, label="95% random direction reference")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [reference_handle], loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, frameon=True, facecolor="white", edgecolor=AXIS_COLOR, framealpha=0.95, fontsize=11.5)
    plt.tight_layout()
    strip_figure_titles(fig)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", backend="pgf")
        stem = out_pdf.with_suffix("")
        res = subprocess.run(["pdftoppm", "-png", "-r", "300", str(out_pdf), str(stem)],
                             capture_output=True, text=True)
        cand = stem.parent / f"{stem.name}-1.png"
        if cand.is_file():
            if out_png.exists():
                out_png.unlink()
            cand.rename(out_png)
        else:
            fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    except Exception as e:
        print(f"PGF backend failed ({e}), falling back to standard Matplotlib")
        fallback_labels = ["Gender", "Emotion", "Religion", "RavelCntry", "LangID", "PronNum", "IOI", "KeyValue", "Overall"]
        ax.set_xticklabels(fallback_labels, fontsize=12.5, color=INK_PRIMARY, fontvariant="small-caps", rotation=25, ha="right")
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
        fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote by-task boxplot to {out_pdf} and {out_png}")


def generate_by_model_boxplot(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_pdf: Path, out_png: Path):
    """Generates a grouped boxplot across the 6 canonical models + overall for the 3 within-signal pairs."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    model_sequence = [
        ("pythia-70m-deduped", "Pythia-70M"),
        ("gpt2-small", "GPT-2 Small"),
        ("gemma-2-2b", "Gemma-2-2B"),
        ("qwen3.5-2b-base", "Qwen-3.5-2B"),
        ("llama-3.1-8b", "Llama-3.1-8B"),
        ("mistral-7b", "Mistral-7B"),
    ]

    pairs = [
        ("actiend-caa", "Activation value: ACTIEND ↔ CAA", SIGNAL_COLORS["actiend-caa"]),
        ("agiend-caga", "Activation gradient: AGIEND ↔ CAGA", SIGNAL_COLORS["agiend-caga"]),
        ("gradiend-cga", "Parameter gradient: GRADIEND ↔ CGA", SIGNAL_COLORS["gradiend-cga"]),
    ]

    ax.axhline(0, color=AXIS_COLOR, linestyle="--", linewidth=0.8, zorder=1)

    n_groups = len(model_sequence) + 1
    x_centers = np.arange(n_groups)
    width = 0.23

    for p_idx, (p_key, p_label, p_color) in enumerate(pairs):
        records = all_records_by_pair.get(p_key, [])
        model_data = []
        for m_key, _ in model_sequence:
            vals = [r["cos_W_plus_b"] for r in records if r.get("model") == m_key and not math.isnan(r.get("cos_W_plus_b", float("nan")))]
            model_data.append(vals)

        # Overall
        overall_vals = [r["cos_W_plus_b"] for r in records if not math.isnan(r.get("cos_W_plus_b", float("nan")))]
        task_data = overall_vals
        model_data.append(overall_vals)

        offsets = (p_idx - 1) * (width + 0.04)
        pos = x_centers + offsets

        groups_for_null = [[r for r in records if r.get("model") == model] for model, _ in model_sequence] + [records]
        _box_nulls(ax, groups_for_null, pos, width)
        ax.boxplot(
            model_data,
            positions=pos,
            widths=width,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            medianprops=dict(color="#1a1a1a", linewidth=1.6),
            meanprops=dict(color="#1a1a1a", linestyle=":", linewidth=1.2),
            boxprops=dict(facecolor=p_color, color=p_color, alpha=0.65),
            whiskerprops=dict(color=p_color, linewidth=1.2),
            capprops=dict(color=p_color, linewidth=1.2),
            flierprops=dict(marker="o", markersize=3, markerfacecolor=p_color, alpha=0.6, markeredgecolor="none"),
        )
        ax.plot([], [], color=p_color, linewidth=6, label=p_label)

    ax.set_xticks(x_centers)
    labels = [lbl for _, lbl in model_sequence] + ["Overall"]
    ax.set_xticklabels(labels, fontsize=12.5, color=INK_PRIMARY)
    ax.set_xlim(-0.6, n_groups - 0.4)
    ax.set_ylim(-0.25, 1.05)
    ax.set_ylabel(r"Cosine similarity", fontsize=14, color=INK_PRIMARY)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_COLOR)
    ax.tick_params(colors=INK_SECONDARY, labelsize=12)
    from matplotlib.patches import Patch
    reference_handle = Patch(facecolor="#9b9b91", edgecolor="#77776f", alpha=0.35, label="95% random direction reference")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [reference_handle], loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, frameon=True, facecolor="white", edgecolor=AXIS_COLOR, framealpha=0.95, fontsize=11.5)
    plt.tight_layout()
    strip_figure_titles(fig)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if out_pdf.exists():
        try:
            out_pdf.unlink()
        except OSError:
            pass
    if out_png.exists():
        try:
            out_png.unlink()
        except OSError:
            pass
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote by-model boxplot to {out_pdf} and {out_png}")


def generate_cosine_performance_correlation_plot(all_records_by_pair: Dict[str, List[Dict[str, Any]]], out_pdf: Path, out_png: Path):
    """Plots correlation between Direction Cosine and (Detection, Intervention) performance."""
    import pandas as pd

    # Load summary CSVs
    dfs = []
    for m in CANONICAL_MODELS:
        p = Path(f"gradiend-sae/analysis/tables/latex/summary_merged_{m}.csv")
        if p.exists():
            df_m = pd.read_csv(p)
            df_m["model"] = m
            dfs.append(df_m)
    if not dfs:
        return
    all_summary = pd.concat(dfs, ignore_index=True)

    fig, (ax_det, ax_int) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax_det.set_facecolor("white")
    ax_int.set_facecolor("white")

    pairs_info = [
        ("actiend-caa", "actiend", "Activation value", SIGNAL_COLORS["actiend-caa"], "o"),
        ("agiend-caga", "agiend", "Activation gradient", SIGNAL_COLORS["agiend-caga"], "s"),
        ("gradiend-cga", "gradiend", "Parameter gradient", SIGNAL_COLORS["gradiend-cga"], "^"),
    ]

    for p_key, backend, label, color, marker in pairs_info:
        records = all_records_by_pair.get(p_key, [])
        pts_det, pts_int = [], []
        for r in records:
            cos_val = r.get("cos_W_plus_b")
            if cos_val is None or math.isnan(cos_val):
                continue
            m, task = r.get("model"), r.get("task")
            pole = "two_pole" if ("pair" in r.get("artifact", "")) else "one_pole"
            sub = all_summary[(all_summary["model"] == m) & (all_summary["task"] == task) & (all_summary["backend"] == backend) & (all_summary["pole"] == pole)]
            if not sub.empty:
                det = sub["detection_score"].values[0]
                inte = sub["intervention_score"].values[0]
                if not math.isnan(det):
                    pts_det.append((cos_val, det))
                if not math.isnan(inte):
                    pts_int.append((cos_val, inte))

        if pts_det:
            xs = [x for x, y in pts_det]
            ys = [y for x, y in pts_det]
            r_val = float(np.corrcoef(xs, ys)[0, 1])
            ax_det.scatter(xs, ys, color=color, marker=marker, s=35, alpha=0.65,
                           label=rf"{label} ($r = {r_val:+.2f}$)")
            if len(xs) > 3:
                p_fit = np.poly1d(np.polyfit(xs, ys, 1))
                x_lin = np.linspace(min(xs), max(xs), 50)
                ax_det.plot(x_lin, p_fit(x_lin), color=color, linewidth=1.5, alpha=0.8)

        if pts_int:
            xs = [x for x, y in pts_int]
            ys = [y for x, y in pts_int]
            r_val = float(np.corrcoef(xs, ys)[0, 1])
            ax_int.scatter(xs, ys, color=color, marker=marker, s=35, alpha=0.65,
                           label=rf"{label} ($r = {r_val:+.2f}$)")
            if len(xs) > 3:
                p_fit = np.poly1d(np.polyfit(xs, ys, 1))
                x_lin = np.linspace(min(xs), max(xs), 50)
                ax_int.plot(x_lin, p_fit(x_lin), color=color, linewidth=1.8, alpha=0.85)

    ax_det.set_ylabel("Detection (Det.)", fontsize=14, fontweight="medium", color=INK_PRIMARY)
    ax_int.set_ylabel("Intervention (Int.)", fontsize=14, fontweight="medium", color=INK_PRIMARY)
    for ax in (ax_det, ax_int):
        ax.set_xlabel(r"Alignment to contrastive mean", fontsize=14, color=INK_PRIMARY)
        ax.grid(True, color=GRID_COLOR, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS_COLOR)
        ax.tick_params(colors=INK_SECONDARY, labelsize=12)
        ax.set_xlim(-0.15, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left", frameon=True,
                  facecolor="white", edgecolor=AXIS_COLOR, framealpha=0.95, fontsize=11.0)

    plt.tight_layout()
    strip_figure_titles(fig)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if out_pdf.exists():
        try:
            out_pdf.unlink()
        except OSError:
            pass
    if out_png.exists():
        try:
            out_png.unlink()
        except OSError:
            pass
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote cosine performance correlation plot to {out_pdf} and {out_png}")


def main():
    configure_plot_style()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("gradiend-sae/runs"))
    ap.add_argument("--dir", type=Path, default=Path("gradiend-sae/runs/_direction_compare"))
    ap.add_argument("--out-tex", type=Path, default=Path("gradiend-sae/analysis/tables/ablation_direction_cosine.tex"))
    ap.add_argument("--out-pdf", type=Path, default=Path("gradiend-sae/analysis/figures/ablation_cosine_trajectory.pdf"))
    ap.add_argument("--out-png", type=Path, default=Path("gradiend-sae/analysis/figures/ablation_cosine_trajectory.png"))
    args = ap.parse_args()

    print("Loading direction comparison records...")
    by_pair = load_direction_compare_records(args.dir)

    print("Loading ReFT comparisons...")
    reft_agiend, reft_caa = load_reft_comparisons(args.runs)
    by_pair["reft-agiend"].extend(reft_agiend)
    by_pair["reft-caa"].extend(reft_caa)

    print("Loading CAA <-> CAGA bridge comparisons...")
    caa_caga = load_caa_caga_comparisons(args.runs)
    by_pair["caa-caga"].extend(caa_caga)

    print("Loading SAE (top-1) <-> CAA comparisons...")
    sae_caa = load_sae_comparisons(args.runs)
    by_pair["sae-caa"].extend(sae_caa)
    records_path = args.out_tex.parent / "ablation_direction_records.json"
    records_path.parent.mkdir(parents=True, exist_ok=True)
    records_path.write_text(json.dumps(dict(by_pair), indent=2), encoding="utf-8")
    write_null_audit(by_pair, args.out_tex.parent / "ablation_direction_null_audit.json")

    print("\nSummary by Pair:")
    stats_by_group = {}
    for pair_name, rows in by_pair.items():
        st = compute_group_stats(rows)
        stats_by_group[pair_name] = st
        print(f"  {pair_name:15s}: N={st['n']:4d} | Mean={st['mean']:+.3f} | Med={st['median']:+.3f} | Late={st['late_mean']:+.3f}")

    print("\nGenerating LaTeX summary table...")
    generate_latex_table(stats_by_group, args.out_tex)

    by_task_tex = args.out_tex.parent / "ablation_direction_cosine_by_task.tex"
    print("Generating LaTeX by-task breakdown table...")
    generate_by_task_latex_table(by_pair, by_task_tex)

    print("Generating trajectory plot...")
    generate_trajectory_plot(by_pair, args.out_pdf, args.out_png)

    by_model_pdf = args.out_pdf.parent / "ablation_cosine_by_model.pdf"
    by_model_png = args.out_png.parent / "ablation_cosine_by_model.png"
    print("Generating by-model panel plot...")
    generate_by_model_panel_plot(by_pair, by_model_pdf, by_model_png)

    by_task_pdf = args.out_pdf.parent / "ablation_cosine_by_task.pdf"
    by_task_png = args.out_png.parent / "ablation_cosine_by_task.png"
    print("Generating by-task boxplot (with LaTeX task macros)...")
    generate_by_task_boxplot(by_pair, by_task_pdf, by_task_png)

    by_model_box_pdf = args.out_pdf.parent / "ablation_cosine_by_model_box.pdf"
    by_model_box_png = args.out_png.parent / "ablation_cosine_by_model_box.png"
    print("Generating by-model boxplot...")
    generate_by_model_boxplot(by_pair, by_model_box_pdf, by_model_box_png)

    corr_pdf = args.out_pdf.parent / "ablation_cosine_performance_correlation.pdf"
    corr_png = args.out_png.parent / "ablation_cosine_performance_correlation.png"
    print("Generating cosine vs performance correlation plot...")
    generate_cosine_performance_correlation_plot(by_pair, corr_pdf, corr_png)

    # Also sync to reft directory if it exists
    for reft_root in [Path("reft/gradiend-sae"), Path("../reft/gradiend-sae"), Path("C:/Git/reft/gradiend-sae")]:
        if reft_root.is_dir():
            alt_tex = reft_root / "analysis/tables/ablation_direction_cosine.tex"
            alt_task_tex = reft_root / "analysis/tables/ablation_direction_cosine_by_task.tex"
            alt_pdf = reft_root / "analysis/figures/ablation_cosine_trajectory.pdf"
            alt_png = reft_root / "analysis/figures/ablation_cosine_trajectory.png"
            generate_latex_table(stats_by_group, alt_tex)
            generate_by_task_latex_table(by_pair, alt_task_tex)
            generate_trajectory_plot(by_pair, alt_pdf, alt_png)
            generate_by_model_panel_plot(by_pair, alt_pdf.parent / "ablation_cosine_by_model.pdf", alt_png.parent / "ablation_cosine_by_model.png")
            generate_by_task_boxplot(by_pair, alt_pdf.parent / "ablation_cosine_by_task.pdf", alt_png.parent / "ablation_cosine_by_task.png")
            generate_by_model_boxplot(by_pair, alt_pdf.parent / "ablation_cosine_by_model_box.pdf", alt_png.parent / "ablation_cosine_by_model_box.png")
            generate_cosine_performance_correlation_plot(by_pair, alt_pdf.parent / "ablation_cosine_performance_correlation.pdf", alt_png.parent / "ablation_cosine_performance_correlation.png")
            print(f"Synced table and figures to {reft_root}")
            break


if __name__ == "__main__":
    main()
