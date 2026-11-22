#!/usr/bin/env python
"""Per-model / per-task / per-method progress of the study, as CSV + LaTeX book.

One cell per (model, task, headline method group) -- the same groups and the same
applicability rules the summary tables use (``headline_method_groups``,
``task_specs.group_is_applicable``). Two cheap sources, never a ``results.json``:

* ``analysis/tables/latex_<model>[_<subdir>]/summary_merged_<model>.csv`` -- written
  by ``summary_latex.py`` (phase 1 of ``scripts/summary_tables_pdf.sh``): whether the
  group has a Detection and an Intervention value for that task;
* ``runs/<model>/[<subdir>/]<task>/artifacts/<backend>__<pair|onepole>__<cls>/done.json``
  -- whether each trained artifact converged (``extras.convergence_info``) and with
  which LR (``extras.learning_rate``, ``extras.lr_search``).

Cell states: ``done`` (Det + Int), ``det`` (Detection only), ``int`` (Intervention
only), ``rows`` (a row exists but neither value), ``trained`` (artifacts on disk, no
summary row yet), ``missing`` (nothing), ``n/a`` (group does not apply to the task).
Trained methods additionally carry ``converged/trained`` artifact counts.

  python analysis/progress_report.py                 # every paper model (configs/report_model_sets.json)
  python analysis/progress_report.py --models gemma-3-4b-pt,qwen3.5-27b
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAINED_BACKENDS = ("gradiend", "actiend", "agiend")
STATE_ORDER = ("done", "det", "int", "rows", "trained", "missing")
STATE_TEX = {
    "done": (r"\cellcolor{pgDone}D+I", "D+I"),
    "det": (r"\cellcolor{pgPart}D", "D"),
    "int": (r"\cellcolor{pgPart}I", "I"),
    "rows": (r"\cellcolor{pgPart}row", "row"),
    "trained": (r"\cellcolor{pgTrained}tr", "tr"),
    "missing": (r"\cellcolor{pgMissing}--", "--"),
    "n/a": (r"\cellcolor{pgNA}\textcolor{gray}{\textperiodcentered}", "."),
}


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    try:
        import math

        return bool(value) and not (isinstance(value, float) and math.isnan(value))
    except Exception:
        return bool(value)


def _regime_of_group(group: str) -> Tuple[str, str]:
    backend, _, rest = group.partition(":")
    return backend, rest


def _artifact_regime(name: str) -> Optional[Tuple[str, str]]:
    """``gradiend__pair__F-M`` -> (gradiend, two_pole); ``*__tensors`` ablations are ignored."""
    parts = name.split("__")
    if len(parts) < 3 or (len(parts) > 3 and parts[3] == "tensors"):
        return None
    backend, ablation = parts[0], parts[1]
    regime = {"pair": "two_pole", "onepole": "one_pole"}.get(ablation)
    return (backend, regime) if regime else None


def collect_artifacts(task_dir: Path) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """(backend, regime) -> one record per trained artifact's ``done.json``."""
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    art_root = task_dir / "artifacts"
    if not art_root.is_dir():
        return out
    for done in sorted(art_root.glob("*/done.json")):
        key = _artifact_regime(done.parent.name)
        if key is None:
            continue
        try:
            payload = json.loads(done.read_text(encoding="utf-8"))
        except Exception as exc:  # a corrupt done.json is itself progress information
            out[key].append({"artifact": done.parent.name, "converged": None, "error": str(exc)})
            continue
        extras = payload.get("extras") or {}
        info = extras.get("convergence_info") or {}
        search = extras.get("lr_search") or {}
        out[key].append(
            {
                "artifact": done.parent.name,
                "converged": info.get("converged") if info else None,
                "learning_rate": extras.get("learning_rate"),
                "lr_search_status": search.get("status") if isinstance(search, Mapping) else None,
                "fallback_lr": search.get("fallback_lr") if isinstance(search, Mapping) else None,
            }
        )
    return out


def load_summary(csv_path: Path):
    import pandas as pd

    if not csv_path.is_file():
        return None
    return pd.read_csv(csv_path)


def progress_rows(
    *,
    runs_root: Path,
    sources: Sequence[Tuple[str, str]],
    tasks: Sequence[str],
    groups: Sequence[str],
) -> List[Dict[str, Any]]:
    from analysis.report_model_policy import summary_csv_path
    from analysis.task_specs import group_is_applicable, spec_for_task

    rows: List[Dict[str, Any]] = []
    for model, subdir in sources:
        csv_path = summary_csv_path(model, subdir)
        summary = load_summary(csv_path)
        by_key: Dict[Tuple[str, str], Mapping[str, Any]] = {}
        if summary is not None:
            for record in summary.to_dict("records"):
                by_key[(str(record.get("task")), str(record.get("method_group")))] = record
        model_root = runs_root / model / subdir if subdir else runs_root / model
        for task in tasks:
            task_dir = model_root / task
            spec = spec_for_task(task, suite="core", model=model)
            artifacts = collect_artifacts(task_dir) if task_dir.is_dir() else {}
            for group in groups:
                backend, regime = _regime_of_group(group)
                row: Dict[str, Any] = {
                    "model": model, "subdir": subdir, "task": task, "method_group": group,
                    "summary_csv": str(csv_path) if summary is not None else "",
                }
                if not group_is_applicable(group, spec):
                    row["state"] = "n/a"
                    rows.append(row)
                    continue
                record = by_key.get((task, group))
                arts = artifacts.get((backend, regime), [])
                if record is not None:
                    det = _truthy(record.get("detection_complete"))
                    intv = _truthy(record.get("intervention_complete"))
                    row["state"] = "done" if det and intv else "det" if det else "int" if intv else "rows"
                    row["run_status"] = record.get("run_status")
                else:
                    row["state"] = "trained" if arts else "missing"
                if backend in TRAINED_BACKENDS:
                    known = [a for a in arts if a.get("converged") is not None]
                    row["n_trained"] = len(arts)
                    row["n_converged"] = sum(1 for a in known if a["converged"])
                    row["n_fallback_lr"] = sum(1 for a in arts if a.get("lr_search_status") not in (None, "converged"))
                    lrs = sorted({a["learning_rate"] for a in arts if a.get("learning_rate") is not None})
                    row["learning_rates"] = ",".join(f"{float(lr):g}" for lr in lrs)
                rows.append(row)
    return rows


def _tex_escape(text: str) -> str:
    return str(text).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _cell(row: Mapping[str, Any]) -> str:
    tex, _plain = STATE_TEX[row["state"]]
    n_tr = row.get("n_trained")
    if n_tr:
        n_conv = int(row.get("n_converged") or 0)
        mark = f"{n_conv}/{n_tr}"
        tex += rf"\,\textsuperscript{{{mark}}}" if n_conv == n_tr else rf"\,\textsuperscript{{\textcolor{{red}}{{{mark}}}}}"
    return tex


def _model_tex(model: str, model_rows: Sequence[Mapping[str, Any]], groups: Sequence[str], tasks: Sequence[str]) -> List[str]:
    from analysis.summary_latex import METHOD_LATEX, MODEL_LATEX, TASK_LATEX

    cell = {(r["task"], r["method_group"]): r for r in model_rows}
    has_csv = any(r.get("summary_csv") for r in model_rows)
    lines = [rf"\section*{{{_tex_escape(MODEL_LATEX.get(model, model))}}}"]
    if not has_csv:
        lines.append(r"\noindent\textcolor{red}{No summary CSV yet -- Detection/Intervention unknown; only trained artifacts shown.}\par\medskip")
    lines.append(r"\begin{tabular}{l" + "c" * len(groups) + "}")
    lines.append(r"\toprule")
    lines.append("Task & " + " & ".join(r"\rotatebox{75}{" + METHOD_LATEX.get(g, _tex_escape(g)) + "}" for g in groups) + r" \\")
    lines.append(r"\midrule")
    for task in tasks:
        label = TASK_LATEX.get(task, _tex_escape(task))
        lines.append(label + " & " + " & ".join(_cell(cell[(task, g)]) for g in groups) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    applicable = [r for r in model_rows if r["state"] != "n/a"]
    done = sum(1 for r in applicable if r["state"] == "done")
    trained = [r for r in applicable if r.get("n_trained")]
    conv = sum(int(r.get("n_converged") or 0) for r in trained)
    total = sum(int(r.get("n_trained") or 0) for r in trained)
    lines.append(
        rf"\par\smallskip\noindent {done}/{len(applicable)} applicable cells have Detection and Intervention"
        + (rf"; {conv}/{total} trained IEND artifacts converged." if total else ".")
    )
    lines.append(r"\clearpage")
    return lines


def overview_tex(rows: Sequence[Mapping[str, Any]], sources: Sequence[Tuple[str, str]], groups: Sequence[str]) -> List[str]:
    from analysis.summary_latex import METHOD_LATEX, MODEL_LATEX

    lines = [
        r"\section*{Overview: cells with Detection + Intervention / applicable cells}",
        r"\begin{tabular}{l" + "c" * (len(groups) + 1) + "}",
        r"\toprule",
        "Model & " + " & ".join(r"\rotatebox{75}{" + METHOD_LATEX.get(g, _tex_escape(g)) + "}" for g in groups) + r" & All \\",
        r"\midrule",
    ]
    for model, _subdir in sources:
        mrows = [r for r in rows if r["model"] == model and r["state"] != "n/a"]
        cells = []
        for g in groups:
            g_rows = [r for r in mrows if r["method_group"] == g]
            done = sum(1 for r in g_rows if r["state"] == "done")
            frac = done / len(g_rows) if g_rows else None
            colour = "pgDone" if frac == 1 else "pgPart" if frac else "pgMissing"
            cells.append(rf"\cellcolor{{{colour}}}{done}/{len(g_rows)}" if g_rows else r"\cellcolor{pgNA}")
        done_all = sum(1 for r in mrows if r["state"] == "done")
        pct = 100.0 * done_all / len(mrows) if mrows else 0.0
        lines.append(_tex_escape(MODEL_LATEX.get(model, model)) + " & " + " & ".join(cells) + rf" & {pct:.0f}\% \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    lines.append(
        r"\par\medskip\noindent Cell legend (per-model pages): D+I = Detection and Intervention; D / I = only one; "
        r"row = summary row without either value; tr = trained artifacts but no summary row yet; -- = nothing; "
        r"\textperiodcentered{} = not applicable to the task. Superscript = converged/trained IEND artifacts "
        r"(red when not all converged)."
    )
    lines.append(r"\clearpage")
    return lines


def write_book(rows: Sequence[Mapping[str, Any]], sources, groups, tasks, out_dir: Path) -> Path:
    from analysis.summary_latex import TASK_COMMAND_DEFINITIONS

    body: List[str] = []
    body += overview_tex(rows, sources, groups)
    for model, _subdir in sources:
        body += _model_tex(model, [r for r in rows if r["model"] == model], groups, tasks)
    preamble = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[landscape,margin=1.5cm]{geometry}",
        r"\usepackage{booktabs,graphicx,amsmath}",
        r"\usepackage[table]{xcolor}",
        r"\usepackage{fontawesome7}",
        r"\definecolor{pgDone}{HTML}{C8E6C9}",
        r"\definecolor{pgPart}{HTML}{FFF3B0}",
        r"\definecolor{pgTrained}{HTML}{D6E4FF}",
        r"\definecolor{pgMissing}{HTML}{F8C9C9}",
        r"\definecolor{pgNA}{HTML}{F2F2F2}",
        r"\providecommand{\MethodSAEkOne}{SAE$_{k=1}$}",
        *TASK_COMMAND_DEFINITIONS,
        r"\pagestyle{empty}",
        r"\begin{document}",
        r"\begin{center}{\Large Study progress}\end{center}",
    ]
    tex = "\n".join(preamble + body + [r"\end{document}", ""])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "progress_summary.tex"
    path.write_text(tex, encoding="utf-8")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    from analysis.report_model_policy import PAPER_MODELS, subdir_for
    from analysis.summary_latex import headline_method_groups
    from analysis.task_order import task_sort_key
    from study.config import list_tasks

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--models", default=None, help="comma list; default: paper_models of configs/report_model_sets.json")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis" / "tables" / "latex_across_models")
    args = parser.parse_args(argv)

    if args.models:
        sources = [(m.strip(), subdir_for(m.strip())) for m in args.models.split(",") if m.strip()]
    else:
        sources = list(PAPER_MODELS)
    groups = headline_method_groups("selected")
    tasks = sorted(list_tasks(), key=task_sort_key)
    rows = progress_rows(runs_root=args.runs, sources=sources, tasks=tasks, groups=groups)

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "progress_long.csv", index=False)
    tex = write_book(rows, sources, groups, tasks, args.out)
    print(f"Wrote {args.out / 'progress_long.csv'}")
    print(f"Wrote {tex}")
    for model, _subdir in sources:
        mrows = [r for r in rows if r["model"] == model and r["state"] != "n/a"]
        done = sum(1 for r in mrows if r["state"] == "done")
        missing = sum(1 for r in mrows if r["state"] == "missing")
        print(f"  {model:20s} {done:3d}/{len(mrows):3d} cells with Det+Int, {missing:3d} missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
