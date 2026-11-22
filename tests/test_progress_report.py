"""Progress overview: cell states, applicability and IEND convergence counts."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from analysis import progress_report  # noqa: E402


def _done(path: Path, converged, lr=1e-5):
    path.mkdir(parents=True)
    extras = {"learning_rate": lr}
    if converged is not None:
        extras["convergence_info"] = {"converged": converged}
    (path / "done.json").write_text(json.dumps({"extras": extras}), encoding="utf-8")


def test_states_applicability_and_convergence(tmp_path, monkeypatch):
    import analysis.report_model_policy as policy

    csv = tmp_path / "summary.csv"
    pd.DataFrame(
        [
            {"task": "gender_en", "method_group": "gradiend:two_pole", "detection_complete": True, "intervention_complete": True},
            {"task": "gender_en", "method_group": "caa:two_pole", "detection_complete": True, "intervention_complete": False},
        ]
    ).to_csv(csv, index=False)
    monkeypatch.setattr(policy, "summary_csv_path", lambda model, subdir: csv)
    art = tmp_path / "runs" / "m" / "gender_en" / "artifacts"
    _done(art / "gradiend__pair__F-M", True)
    _done(art / "gradiend__onepole__F", False)
    _done(art / "gradiend__onepole__M", None)
    _done(art / "gradiend__pair__F-M__tensors", False)  # ablation split: ignored

    rows = progress_report.progress_rows(
        runs_root=tmp_path / "runs",
        sources=[("m", "")],
        tasks=["gender_en", "ioi_mib"],
        groups=["gradiend:two_pole", "gradiend:one_pole", "caa:two_pole", "cga:two_pole"],
    )
    cell = {(r["task"], r["method_group"]): r for r in rows}
    assert cell[("gender_en", "gradiend:two_pole")]["state"] == "done"
    assert cell[("gender_en", "gradiend:two_pole")]["n_trained"] == 1
    assert cell[("gender_en", "gradiend:two_pole")]["n_converged"] == 1
    one_pole = cell[("gender_en", "gradiend:one_pole")]
    assert one_pole["state"] == "trained" and one_pole["n_trained"] == 2 and one_pole["n_converged"] == 0
    assert cell[("gender_en", "caa:two_pole")]["state"] == "det"
    assert cell[("gender_en", "cga:two_pole")]["state"] == "missing"
    # ioi_mib is one-pole only: pair groups do not apply
    assert cell[("ioi_mib", "gradiend:two_pole")]["state"] == "n/a"
    assert cell[("ioi_mib", "gradiend:one_pole")]["state"] == "missing"
