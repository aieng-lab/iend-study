"""Complete-case block selection for the headline scatters."""

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.complete_case import select_complete_case  # noqa: E402


def _cells(models, tasks, methods, missing=()):
    return {(m, t, k) for m in models for t in tasks for k in methods if (m, t, k) not in set(missing)}


def test_full_matrix_selects_everything():
    sel = select_complete_case(_cells("ab", "xyz", "pqr"), models=list("ab"), tasks=list("xyz"),
                               methods=list("pqr"), min_methods=2, min_tasks=2)
    assert sel.best.models == ("a", "b") and sel.best.methods == ("p", "q", "r") and sel.best.tasks == ("x", "y", "z")


def test_one_bad_method_is_dropped_when_it_costs_more_than_it_gives():
    # method r is missing on 3 of 4 tasks: dropping r keeps 4 tasks x 2 methods = 8 > 1 task x 3 = 3
    missing = [("a", t, "r") for t in "xyz"]
    sel = select_complete_case(_cells("a", "xyzw", "pqr", missing), models=["a"], tasks=list("xyzw"),
                               methods=list("pqr"), min_methods=2, min_tasks=1, joint=False)
    assert sel.best.methods == ("p", "q") and set(sel.best.tasks) == set("wxyz")


def test_one_bad_task_is_dropped_when_a_method_is_cheap_to_keep():
    missing = [("a", "x", "p")]  # task x lacks p only: dropping the task keeps all three methods (9 cells vs 8)
    sel = select_complete_case(_cells("a", "wxyz", "pqr", missing), models=["a"], tasks=list("wxyz"),
                               methods=list("pqr"), min_methods=2, min_tasks=1, joint=False)
    assert sel.best.tasks == ("w", "y", "z") and sel.best.methods == ("p", "q", "r")  # 9 cells > 8


def test_weak_model_is_dropped_from_the_joint_block():
    missing = [("c", t, k) for t in "xyz" for k in "pq"]  # model c is nearly empty
    sel = select_complete_case(_cells("abc", "xyz", "pqr", missing), models=list("abc"), tasks=list("xyz"),
                               methods=list("pqr"), min_methods=2, min_tasks=2)
    assert sel.best.models == ("a", "b") and sel.dropped_models == ("c",)


def test_exact_against_brute_force_on_random_matrices():
    import random

    rng = random.Random(7)
    for _ in range(20):
        models, tasks, methods = list("ab"), list("wxyz"), list("pqrs")
        present = {c for c in itertools.product(models, tasks, methods) if rng.random() < 0.8}
        sel = select_complete_case(present, models=models, tasks=tasks, methods=methods,
                                   min_methods=2, min_tasks=2, joint=True)
        best = 0
        for r in range(1, 3):
            for ms in itertools.combinations(models, r):
                for k in range(2, 5):
                    for meths in itertools.combinations(methods, k):
                        ts = [t for t in tasks if all((m, t, x) in present for m in ms for x in meths)]
                        if len(ts) >= 2:
                            best = max(best, len(ms) * len(meths) * len(ts))
        assert (sel.best.score if sel.best else 0) == best


def test_thresholds_can_make_the_selection_empty():
    sel = select_complete_case(_cells("a", "xy", "pq"), models=["a"], tasks=list("xy"), methods=list("pq"),
                               min_methods=3, min_tasks=1, joint=False)
    assert sel.best is None


def test_frontier_lists_the_best_tasks_for_every_method_count():
    missing = [("a", "x", "r"), ("a", "y", "r"), ("a", "y", "q")]
    sel = select_complete_case(_cells("a", "xyz", "pqr", missing), models=["a"], tasks=list("xyz"),
                               methods=list("pqr"), min_methods=1, min_tasks=1, joint=False,
                               collect_frontier=True)
    sizes = {len(b.methods): len(b.tasks) for b in sel.frontier}
    assert sizes == {1: 3, 2: 2, 3: 1}


def test_headline_complete_case_rows_are_selected_per_model():
    import pandas as pd

    from analysis.headline_scatter import TASK_SCOPES, complete_case_rows

    tasks = TASK_SCOPES["non_one_side_tasks"][0][:4]
    methods = ["cga:two_pole", "cga:one_pole", "caa:two_pole", "caa:one_pole"]
    rows = []
    for model in ("big", "small"):
        for t in tasks:
            for m in methods:
                if model == "small" and m.startswith("caa"):
                    continue  # the small model never got CAA
                rows.append({"model": model, "task": t, "method_group": m,
                             "detection_score": 0.8, "intervention_score": 0.2})
    frame = pd.DataFrame(rows)
    out, manifest = complete_case_rows(frame, [("big", ""), ("small", "")], min_methods=2, min_tasks=2)
    by_model = {m: set(g["method_group"]) for m, g in out.groupby("model")}
    assert by_model["big"] == set(methods)          # each model keeps its own method set ...
    assert by_model["small"] == {"cga:two_pole", "cga:one_pole"}
    assert set(out[out.model == "small"]["task"]) == set(tasks)  # ... and all tasks it can fill
    assert manifest["scopes"]["non_one_side_tasks"]["selection"]
