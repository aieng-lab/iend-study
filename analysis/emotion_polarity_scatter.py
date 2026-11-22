"""Plot positive versus negative EMOTION Detection for the paper models.

Run ``python analysis/emotion_polarity_scatter.py`` from the study repository.
Uses the same validation-selected class members as the paper's headline
tables; no test-score selection or coordinate jitter is performed.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.method_groups import _load_results, collect_class_rows_for_results
from analysis.plot_style import method_color, method_marker
from analysis.report_model_policy import PAPER_MODELS
from analysis.summary_latex import MODEL_LATEX

METHODS = (
    ("sae:k1", "SAE"),
    ("caa:two_pole", "CAA"),
    ("actiend:two_pole", "ACTIEND"),
    ("caga:two_pole", "CAGA"),
    ("agiend:two_pole", "AGIEND"),
    ("cga:two_pole", "CGA"),
    ("gradiend:two_pole", "GRADIEND"),
)


def source_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect_points(runs: Path) -> list[dict]:
    points = []
    for model, subdir in PAPER_MODELS:
        path = (runs / model / subdir / "emotion" / "results.json").resolve()
        payload = _load_results(path)
        if payload is None:
            raise ValueError(f"Cannot read required results: {path}")
        rows = collect_class_rows_for_results(payload, results_path=str(path))
        digest = source_digest(path)
        for group, label in METHODS:
            point = {
                "model": model,
                "method_group": group,
                "method_label": label,
                "results_path": str(path),
                "results_sha256": digest,
                "representation_view": "best_overall",
            }
            for polarity in ("positive", "negative"):
                matches = [
                    row for row in rows
                    if row["method_group"] == group
                    and row["target_class"] == polarity
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Expected one {model}/{group}/{polarity} row, "
                        f"found {len(matches)}: {matches}"
                    )
                row = matches[0]
                value = row["detection_score"]
                if (
                    row["row_status"] != "ok"
                    or not row["detection_complete"]
                    or not isinstance(value, (float, int))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError(f"Invalid Detection row: {row}")
                point[f"detection_{polarity}"] = value
                point[f"selected_method_{polarity}"] = row["method"]
                for metric in (
                    "roc_auc_neutral", "roc_auc_other",
                    "neutral_specificity", "class_exclusivity",
                ):
                    point[f"{metric}_{polarity}"] = row[metric]
            points.append(point)
        print(f"Validated {model}: {len(METHODS)} methods", flush=True)
        del payload, rows
        gc.collect()
    return points


def render(points: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    if len(PAPER_MODELS) != 10:
        raise ValueError("The 2x5 appendix layout requires exactly ten paper models")
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 5, figsize=(7.6, 4.1), sharex=True, sharey=True)
    handles = []
    for index, ((model, _), axis) in enumerate(zip(PAPER_MODELS, axes.flat)):
        axis.plot([0, 1], [0, 1], color="#b8b8b8", lw=0.55,
                  linestyle=(0, (3, 3)), zorder=1)
        for group, label in METHODS:
            matches = [p for p in points if p["model"] == model and p["method_group"] == group]
            if len(matches) != 1:
                raise ValueError(f"Invalid plot point count for {model}/{group}")
            point = matches[0]
            # Open and filled markers distinguish the estimators.
            backend = group.split(":", 1)[0]
            mean = backend in {"caa", "caga", "cga"}
            learned_partner = {"caa": "actiend", "caga": "agiend", "cga": "gradiend"}
            color = method_color(learned_partner[backend] if mean else group)
            style = {
                "marker": method_marker(group),
                "facecolors": "white" if mean or backend == "sae" else color,
                "edgecolors": color,
                "linewidths": 0.95 if mean or backend == "sae" else 0.55,
            }
            handle = axis.scatter(
                point["detection_positive"], point["detection_negative"],
                s=30,
                zorder=4 if not mean and backend != "sae" else 3,
                label=label, **style,
            )
            if index == 0:
                handles.append(handle)
        axis.set_title(MODEL_LATEX[model], fontsize=9.5, pad=7)
        axis.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035), aspect="equal")
        axis.set_xticks([0, 0.5, 1])
        axis.set_yticks([0, 0.5, 1])
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.grid(color="#eeeeee", lw=0.4, zorder=0)
        axis.tick_params(length=2, width=0.5, color="#888888", labelsize=9)
        for spine in axis.spines.values():
            spine.set_color("#999999")
            spine.set_linewidth(0.5)
    fig.supxlabel("Positive emotion (Detection)", y=0.025, fontsize=11)
    fig.supylabel("Negative emotion (Detection)", x=0.012, fontsize=11)
    fig.legend(handles, [label for _, label in METHODS], ncol=7, loc="upper center",
               bbox_to_anchor=(0.52, 1.005), frameon=True, fancybox=True,
               edgecolor="#cfcec6", facecolor="white", framealpha=1.0,
               columnspacing=0.9, borderpad=0.5,
               handletextpad=0.3, handlelength=1.0, fontsize=9)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.155, top=0.83,
                        wspace=0.22, hspace=0.43)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=400,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "analysis/figures/emotion_polarity_scatter")
    args = parser.parse_args()
    points = collect_points(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    render(points, args.output)
    args.output.with_suffix(".caption.txt").write_text(
        "Positive- and negative-emotion Detection across ten base models. "
        "Each point is one method; the diagonal denotes equal Detection for both "
        "polarities. Circles, squares and triangles denote activation values, "
        "activation gradients and parameter gradients; open markers denote "
        "contrastive means and filled markers denote IEND. SAE uses an open "
        "diamond. Targeted methods use pairwise features. SAE uses the "
        "prediction-site k=1 recipe. Readout selection, including single-layer "
        "versus all-layer candidates where applicable, follows the paper's "
        "validation-based selection rule. Coordinates are held-out test "
        "Detection, the minimum of neutral AUROC, rival AUROC, neutral "
        "specificity and class exclusivity. No coordinates are jittered.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(points)} points and PNG/PDF/SVG/CSV: {args.output}")


if __name__ == "__main__":
    main()
