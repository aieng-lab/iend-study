"""ReFT-r1 is wired into every whitelist like CAA/CAGA (the CAGA whitelist-sweep lesson)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from analysis.method_groups import _pole_from_row, collect_group_rows_for_results
from study.config import METHOD_FAMILIES, parse_methods_arg
from study.results_merge import _cli_family_for, method_family


def _row(mid, val_det, *, ablation, cls="F", test_auc=0.5):
    flat = lambda v: {  # noqa: E731
        "roc_auc_neutral": v, "neutral_specificity": v,
        "roc_auc_other": v, "class_exclusivity": v,
    }
    metrics = {
        **flat(test_auc), "ablation": ablation, "target_class": cls,
        "val_readout": flat(val_det),
    }
    return {"method": mid, "backend": mid.split(":")[0], "status": "ok", "metrics": metrics}


def test_parse_methods_arg_and_families():
    assert parse_methods_arg(["reft_r1"]) == ["reft_r1"]
    assert "reft_r1" in METHOD_FAMILIES


def test_method_family_and_cli_family_of_variants():
    assert method_family("reft_r1:F:L3") == "reft_r1"
    assert _cli_family_for("reft_r1") == "reft_r1"
    assert method_family("reft_r1_neutral_neg:F:L3") != "reft_r1_neutral_neg"  # variant is gone


def test_pole_from_row_buckets_by_id_shape():
    assert _pole_from_row({"method": "reft_r1:F", "metrics": {}}) == "one_pole"
    assert _pole_from_row({"method": "reft_r1:F:L3", "metrics": {}}) == "one_pole"
    assert _pole_from_row({"method": "reft_r1:F:all", "metrics": {}}) == "one_pole"
    assert _pole_from_row({"method": "reft_r1:F-M:F", "metrics": {}}) is None
    assert _pole_from_row({"method": "reft_r1:F-M:F:L3", "metrics": {}}) is None  # one-pole only


# Hashes computed from the code at commit 39aab69 (before ReFT-r1 existed), task gender_en.
_BASE_HASHES = {
    ("gpt2-small", "full_plus"): "2346f381b30a",
    ("llama-3.1-8b", "core"): "fdcb10c56a13",
    ("gemma-2-2b", "core"): "ee4e48888661",
}


def test_config_hash_byte_identical_to_pre_reft_commit():
    from study.config import load_study_config

    for (model, suite), expected in _BASE_HASHES.items():
        cfg = load_study_config(model=model, task="gender_en", suite=suite)
        assert "reft_r1" in cfg.raw  # block lives in defaults.yaml ...
        assert "reft_r1" not in (cfg.suite.get("methods") or {})  # ... no suite lists it
        assert cfg.config_hash() == expected, (model, suite)


def test_methods_reft_r1_changes_hash_and_hashes_block():
    from dataclasses import replace

    from study.config import load_study_config

    cli = {"methods": ["reft_r1"]}
    cfg = load_study_config(model="gpt2-small", task="gender_en", suite="core")
    on = replace(cfg, raw={**cfg.raw, "cli": cli})
    assert on.config_hash() != cfg.config_hash()
    stripped = replace(on, raw={k: v for k, v in on.raw.items() if k != "reft_r1"})
    assert on.config_hash() != stripped.config_hash()  # block is hashed when requested
    other = replace(cfg, raw={**cfg.raw, "cli": {"methods": ["sae"]}})
    assert other.config_hash() == replace(
        other, raw={k: v for k, v in other.raw.items() if k != "reft_r1"}
    ).config_hash()


def _results(methods):
    return {
        "model": "m", "task": "t", "status": "ok", "suite": "full_plus",
        "config": {
            "target_classes": ["F", "M"], "claim_classes": ["F", "M"],
            "ablations": {"pair": True, "one_pole": True},
        },
        "methods": methods,
    }


def test_table_picks_validation_best_layer_one_pole_only():
    methods = [
        _row("reft_r1:F:L0", 0.4, ablation="one_pole", test_auc=0.99),  # best on TEST only
        _row("reft_r1:F:L1", 0.9, ablation="one_pole", test_auc=0.6),   # best on validation
        # a stray pair-shaped id (old v1 result) must not create a two-pole group
        _row("reft_r1:F-M:F:L1", 0.8, ablation="pair", test_auc=0.55),
    ]
    rows = collect_group_rows_for_results(_results(methods), results_path="runs/m/t/results.json")
    by_group = {r["method_group"]: r for r in rows}
    assert "reft_r1:two_pole" not in by_group
    # the reported (test) number comes from the validation-selected layer
    assert by_group["reft_r1:one_pole"]["roc_auc_neutral"] == pytest.approx(0.6)


def test_causal_stage_selects_the_same_layer_as_the_table():
    pytest.importorskip("torch")
    from causal_study import selected_reft_part_by_validation_detection

    mm = {
        "reft_r1:F:L0": _row("reft_r1:F:L0", 0.4, ablation="one_pole")["metrics"],
        "reft_r1:F:L1": _row("reft_r1:F:L1", 0.9, ablation="one_pole")["metrics"],
    }
    kw = dict(cls="F", layers=[0, 1], backend="reft_r1")
    assert selected_reft_part_by_validation_detection(mm, **kw) == "L1"

    # With concat present in pool
    mm_with_concat = dict(mm)
    mm_with_concat["reft_r1:F"] = _row("reft_r1:F", 0.99, ablation="one_pole")["metrics"]
    assert selected_reft_part_by_validation_detection(mm_with_concat, **kw) == "__concat__"

    del mm["reft_r1:F:L0"]  # incomplete candidate pool -> no selection (never a guess)
    assert selected_reft_part_by_validation_detection(mm, **kw) is None


def test_collect_group_rows_representation_views():
    methods = [
        _row("reft_r1:F", 0.95, ablation="one_pole", test_auc=0.92, cls="F"),
        _row("reft_r1:F:L0", 0.4, ablation="one_pole", test_auc=0.5, cls="F"),
        _row("reft_r1:F:L1", 0.8, ablation="one_pole", test_auc=0.7, cls="F"),
        _row("reft_r1:M", 0.93, ablation="one_pole", test_auc=0.90, cls="M"),
        _row("reft_r1:M:L0", 0.3, ablation="one_pole", test_auc=0.4, cls="M"),
        _row("reft_r1:M:L1", 0.7, ablation="one_pole", test_auc=0.6, cls="M"),
    ]
    res = _results(methods)

    rows_all = collect_group_rows_for_results(res, representation_view="all_layer")
    by_all = {r["method_group"]: r for r in rows_all}
    assert "reft_r1:one_pole" in by_all
    assert by_all["reft_r1:one_pole"]["roc_auc_neutral"] == pytest.approx(0.91)

    rows_single = collect_group_rows_for_results(res, representation_view="best_single_layer")
    by_single = {r["method_group"]: r for r in rows_single}
    assert "reft_r1:one_pole" in by_single
    assert by_single["reft_r1:one_pole"]["roc_auc_neutral"] == pytest.approx(0.65)

    rows_overall = collect_group_rows_for_results(res, representation_view="best_overall")
    by_overall = {r["method_group"]: r for r in rows_overall}
    assert "reft_r1:one_pole" in by_overall
    assert by_overall["reft_r1:one_pole"]["roc_auc_neutral"] == pytest.approx(0.91)


def test_protocol_stamp_gates_reuse_of_stored_results():
    pytest.importorskip("torch")
    from study.method_ids import REFT_R1_PROTOCOL_VERSION
    from study.stages.reft import reft_protocol_current

    assert REFT_R1_PROTOCOL_VERSION == 5
    assert reft_protocol_current({"protocol_version": 5})
    assert not reft_protocol_current({"protocol_version": 4})
    assert not reft_protocol_current({"protocol_version": 3})
    assert not reft_protocol_current({"protocol_version": 2})  # v2 runs (single-layer only)
    assert not reft_protocol_current({"protocol_version": 1})  # buggy v1 runs
    assert not reft_protocol_current({})  # unstamped = v1
    assert not reft_protocol_current(None)


def test_reft_enabled_only_by_cli_methods():
    from study.deep_pipeline import _default_enabled

    def cfg(methods):
        return SimpleNamespace(
            suite={"methods": methods, "causal": {"enabled": True}},
            model={"sae_release": "r"}, training={},
        )

    assert "reft_r1" in _default_enabled(cfg({}), {"methods": ["reft_r1"]})
    assert "reft_r1" not in _default_enabled(cfg({}), {})
    # a suite listing it no longer enables it (CLI is the only path)
    assert "reft_r1" not in _default_enabled(cfg({"reft_r1": ["plain"]}), {})


def test_array_table_has_reft_only_when_requested():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slurm"))
    import _study_array_table as t

    kw = dict(models=["gpt2-small"], tasks=["gender_en"], suite="core", array_by_method=True)
    assert [r["methods"] for r in t.build_jobs(methods=["reft_r1"], **kw)] == ["reft_r1"]
    assert "reft_r1" not in [r.get("methods") for r in t.build_jobs(**kw)]


def test_reft_micro_batch_is_not_part_of_the_hash():
    from dataclasses import replace

    from study.config import load_study_config

    cli = {"methods": ["reft_r1"]}
    base = load_study_config(model="gpt2-small", task="gender_en", suite="core", cli_overrides=cli)
    with_mb = load_study_config(
        model="gpt2-small", task="gender_en", suite="core",
        cli_overrides={**cli, "reft_r1": {"micro_batch_size": 2}},
    )
    assert with_mb.raw["reft_r1"]["micro_batch_size"] == 2
    a = replace(base, raw={**base.raw, "cli": cli})
    b = replace(with_mb, raw={**with_mb.raw, "cli": {**cli, "reft_r1": {"micro_batch_size": 2}}})
    assert a.config_hash() == b.config_hash()
    # a real hyper-parameter in the same block still changes it
    c = replace(a, raw={**a.raw, "reft_r1": {**a.raw["reft_r1"], "topk": 4}})
    assert c.config_hash() != a.config_hash()


def test_reft_set_parsing():
    from study.config import parse_reft_set
    from reft_eval import ReftR1Config
    import pytest

    # int, float, bool, None/null
    parsed = parse_reft_set([
        "lr=0.003",
        "n_epochs=10",
        "rival_negatives=true",
        "max_positives=null",
        "max_rivals=None",
        "micro_batch_size=2",
    ])
    assert parsed["lr"] == 0.003
    assert parsed["n_epochs"] == 10
    assert parsed["rival_negatives"] is True
    assert parsed["max_positives"] is None
    assert parsed["max_rivals"] is None
    assert parsed["micro_batch_size"] == 2

    # Multiple space-separated items in one string
    parsed2 = parse_reft_set(["lr=0.005 n_epochs=5 rival_negatives=false"])
    assert parsed2 == {"lr": 0.005, "n_epochs": 5, "rival_negatives": False}

    # Unknown key fails fast in ReftR1Config.from_mapping
    bad = parse_reft_set(["bogus_key=123"])
    with pytest.raises(ValueError, match="unknown reft_r1 config keys"):
        ReftR1Config.from_mapping(bad)

    # Malformed argument without = fails
    with pytest.raises(ValueError, match="expected KEY=VALUE"):
        parse_reft_set(["invalid_entry"])


def test_reft_set_hash_and_variants():
    from study.config import load_study_config, parse_reft_set

    cli = {"methods": ["reft_r1"]}
    base = load_study_config(model="gpt2-small", task="gender_en", suite="core", cli_overrides=cli)
    base_hash = base.config_hash()

    v_lr1 = load_study_config(
        model="gpt2-small", task="gender_en", suite="core",
        cli_overrides={**cli, "reft_r1": parse_reft_set(["lr=0.003"])},
    )
    v_lr2 = load_study_config(
        model="gpt2-small", task="gender_en", suite="core",
        cli_overrides={**cli, "reft_r1": parse_reft_set(["lr=0.03"])},
    )
    v_riv = load_study_config(
        model="gpt2-small", task="gender_en", suite="core",
        cli_overrides={**cli, "reft_r1": parse_reft_set(["rival_negatives=true"])},
    )
    v_mb = load_study_config(
        model="gpt2-small", task="gender_en", suite="core",
        cli_overrides={**cli, "reft_r1": parse_reft_set(["micro_batch_size=2"])},
    )

    # Overriding learning rate or rival negatives changes config hash
    assert v_lr1.config_hash() != base_hash
    assert v_lr2.config_hash() != base_hash
    assert v_lr1.config_hash() != v_lr2.config_hash()
    assert v_riv.config_hash() != base_hash

    # micro_batch_size stays unhashed
    assert v_mb.config_hash() == base_hash


def test_reft_select_variant_picks_by_validation_not_test(tmp_path):
    import json
    import math
    from scripts.reft_select_variant import select_reft_variants

    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "out"
    model = "gpt2-small"
    task = "gender_en"

    # Create synthetic results for two variants:
    # var1: high TEST detection (0.99), low VALIDATION (0.40)
    # var2: lower TEST detection (0.65), high VALIDATION (0.92)
    # Selection MUST pick var2 by validation score.

    def make_res(mid_val_test_list):
        methods = []
        for mid, val_det, test_det in mid_val_test_list:
            flat = lambda v: {
                "roc_auc_neutral": v, "neutral_specificity": v,
                "roc_auc_other": v, "class_exclusivity": v,
            }
            methods.append({
                "method": mid,
                "backend": "reft_r1",
                "status": "ok",
                "metrics": {
                    **flat(test_det),
                    "ablation": "one_pole",
                    "target_class": mid.split(":")[1],
                    "val_readout": flat(val_det),
                    "causal_signed_effect": 0.15,
                    "causal_signed_effect_weaken": 0.10,
                    "causal_lms": 1.0,
                    "causal_lms_ok": True,
                },
            })
        return {
            "model": model,
            "task": task,
            "status": "ok",
            "suite": "core",
            "config": {
                "target_classes": ["F", "M"],
                "claim_classes": ["F", "M"],
                "ablations": {"pair": False, "one_pole": True},
            },
            "methods": methods,
        }

    p1 = runs_dir / model / "var1" / task / "results.json"
    p2 = runs_dir / model / "var2" / task / "results.json"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p2.parent.mkdir(parents=True, exist_ok=True)

    res1 = make_res([("reft_r1:F:L0", 0.40, 0.99), ("reft_r1:M:L0", 0.40, 0.99)])
    res2 = make_res([("reft_r1:F:L1", 0.92, 0.65), ("reft_r1:M:L1", 0.91, 0.65)])

    p1.write_text(json.dumps(res1), encoding="utf-8")
    p2.write_text(json.dumps(res2), encoding="utf-8")

    out, chosen, problems = select_reft_variants(
        model, [task], ["var1", "var2"], runs_dir=runs_dir, out_dir=out_dir
    )

    assert not problems, problems
    assert chosen[(task, "F")] == ("var2", "L1")
    assert chosen[(task, "M")] == ("var2", "L1")
    assert out is not None
    assert "reft_r1_tuned" in out["method_group"].values

    # Check that missing causal metric triggers failure fast
    res2_bad = make_res([("reft_r1:F:L1", 0.92, 0.65), ("reft_r1:M:L1", 0.91, 0.65)])
    del res2_bad["methods"][0]["metrics"]["causal_signed_effect"]
    p2.write_text(json.dumps(res2_bad), encoding="utf-8")

    out_bad, _, problems_bad = select_reft_variants(
        model, [task], ["var1", "var2"], runs_dir=runs_dir, out_dir=out_dir
    )
    assert out_bad is None
    assert any("causal metrics" in p for p in problems_bad)
