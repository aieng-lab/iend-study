"""Summarize direction comparison results (IEND decoder vs contrastive mean).

Reads JSONs from runs/_direction_compare/ and produces aggregated markdown and LaTeX
tables for the paper appendix and rebuttal replies.

Usage:
    python scripts/summarize_direction_compare.py [--dir runs/_direction_compare] [--format markdown|latex|both]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any

import numpy as np


def _mean(xs: List[float]) -> float:
    vals = [x for x in xs if not math.isnan(x)]
    return float(np.mean(vals)) if vals else float("nan")


def _median(xs: List[float]) -> float:
    vals = [x for x in xs if not math.isnan(x)]
    return float(np.median(vals)) if vals else float("nan")


def load_records(directory: Path) -> List[Dict[str, Any]]:
    records = []
    for f in sorted(directory.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for r in data:
            if "pair" not in r:
                r["pair"] = "actiend-caa"
            records.append(r)
    return records


def format_markdown_table(records: List[Dict[str, Any]]) -> str:
    lines = [
        "### Direction Alignment: Learned IEND Decoder vs. Contrastive Mean",
        "",
        "#### By Model",
        "| Model | Pair | N | cos(W+b) Mean | cos(W+b) Med | cos(W) Mean | cos(b) Mean | |b|/|W| Mean | |b|/|W| Med |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    by_model_pair = defaultdict(list)
    for r in records:
        by_model_pair[(r["model"], r["pair"])].append(r)

    for (model, pair), rows in sorted(by_model_pair.items()):
        c_wb = [r["cos_W_plus_b"] for r in rows]
        c_w = [r["cos_W"] for r in rows]
        c_b = [r["cos_b"] for r in rows]
        b_w = [r["bias_to_weight_norm"] for r in rows]
        lines.append(
            f"| `{model}` | {pair} | {len(rows)} | "
            f"{_mean(c_wb):+.3f} | {_median(c_wb):+.3f} | "
            f"{_mean(c_w):+.3f} | {_mean(c_b):+.3f} | "
            f"{_mean(b_w):.3f} | {_median(b_w):.3f} |"
        )

    lines.extend([
        "",
        "#### By Task",
        "| Task | Pair | N | cos(W+b) Mean | cos(W+b) Med | cos(W) Mean | |b|/|W| Mean |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    by_task_pair = defaultdict(list)
    for r in records:
        by_task_pair[(r["task"], r["pair"])].append(r)

    for (task, pair), rows in sorted(by_task_pair.items()):
        c_wb = [r["cos_W_plus_b"] for r in rows]
        c_w = [r["cos_W"] for r in rows]
        b_w = [r["bias_to_weight_norm"] for r in rows]
        lines.append(
            f"| `{task}` | {pair} | {len(rows)} | "
            f"{_mean(c_wb):+.3f} | {_median(c_wb):+.3f} | "
            f"{_mean(c_w):+.3f} | {_mean(b_w):.3f} |"
        )

    # Overall Summary
    c_wb_all = [r["cos_W_plus_b"] for r in records]
    c_w_all = [r["cos_W"] for r in records]
    c_b_all = [r["cos_b"] for r in records]
    b_w_all = [r["bias_to_weight_norm"] for r in records]

    lines.extend([
        "",
        "#### Overall Pooled",
        f"- **Total comparisons**: {len(records)} across {len(set(r['model'] for r in records))} models and {len(set(r['task'] for r in records))} tasks.",
        f"- **cos(W + b) [effective direction]**: mean = {_mean(c_wb_all):+.3f}, median = {_median(c_wb_all):+.3f}, std = {np.std(c_wb_all):.3f}",
        f"- **cos(W) [weight vector alone]**: mean = {_mean(c_w_all):+.3f}, median = {_median(c_w_all):+.3f}",
        f"- **cos(b) [decoder bias alone vs mean]**: mean = {_mean(c_b_all):+.3f} (essentially orthogonal)",
        f"- **|b| / |W| [relative bias magnitude]**: mean = {_mean(b_w_all):.3f}, median = {_median(b_w_all):.3f}",
    ])

    return "\n".join(lines)


def format_latex_table(records: List[Dict[str, Any]]) -> str:
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model"]].append(r)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Cosine similarity and bias magnitude between learned \textsc{IEND} decoder directions ($W + b$) and contrastive mean directions ($\Delta \mu$).}",
        r"\label{tab:direction_cosine}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & $N$ & \textbf{cos}$(W{+}b)$ & \textbf{Med.} & \textbf{cos}$(W)$ & \textbf{cos}$(b)$ & $\|b\|/\|W\|$ \\",
        r"\midrule",
    ]

    for model, rows in sorted(by_model.items()):
        c_wb = [r["cos_W_plus_b"] for r in rows]
        c_w = [r["cos_W"] for r in rows]
        c_b = [r["cos_b"] for r in rows]
        b_w = [r["bias_to_weight_norm"] for r in rows]
        m_name = model.replace("_", r"\_")
        lines.append(
            f"{m_name} & {len(rows)} & {_mean(c_wb):.2f} & {_median(c_wb):.2f} & "
            f"{_mean(c_w):.2f} & {_mean(c_b):.2f} & {_mean(b_w):.2f} \\\\"
        )

    c_wb_all = [r["cos_W_plus_b"] for r in records]
    c_w_all = [r["cos_W"] for r in records]
    c_b_all = [r["cos_b"] for r in records]
    b_w_all = [r["bias_to_weight_norm"] for r in records]

    lines.extend([
        r"\midrule",
        f"\\textbf{{Mean}} & {len(records)} & \\textbf{{{_mean(c_wb_all):.2f}}} & \\textbf{{{_median(c_wb_all):.2f}}} & "
        f"{_mean(c_w_all):.2f} & {_mean(c_b_all):.2f} & {_mean(b_w_all):.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="runs/_direction_compare", help="Path to direction compare JSON directory")
    ap.add_argument("--out-md", default=None, help="Path to write markdown summary")
    ap.add_argument("--out-tex", default=None, help="Path to write latex summary")
    args = ap.parse_args()

    cmp_dir = Path(args.dir)
    if not cmp_dir.exists():
        raise FileNotFoundError(f"Directory {cmp_dir} not found")

    records = load_records(cmp_dir)
    if not records:
        print(f"No records found in {cmp_dir}")
        return 0

    md_text = format_markdown_table(records)
    tex_text = format_latex_table(records)

    print(md_text)
    print("\n" + "=" * 80 + "\n")
    print(tex_text)

    if args.out_md:
        Path(args.out_md).write_text(md_text, encoding="utf-8")
        print(f"\nWrote markdown to {args.out_md}")
    if args.out_tex:
        Path(args.out_tex).write_text(tex_text, encoding="utf-8")
        print(f"Wrote LaTeX to {args.out_tex}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
