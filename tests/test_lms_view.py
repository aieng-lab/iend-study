"""The global LMS-protocol view: tables and plots read ONE protocol's causal scores consistently."""
import copy
import json

import pytest

from study import lms_view
from study.lms_view import apply_lms_view, normalize_mode

V1 = {"meta": {}, "selected": {"signed_effect": 0.50}}
V2 = {"meta": {"lms_protocol_version": 2}, "selected": {"signed_effect": 0.10}}


def _row(method, effect, version=None, archive=None, causal_only=False):
    metrics = {"causal_signed_effect": effect}
    if version:
        metrics["causal_lms_protocol_version"] = version
    if causal_only:
        metrics["readout_kind"] = "causal_only"
    else:
        metrics["roc_auc_neutral"] = 0.9
    row = {"method": method, "metrics": metrics, "extras": {"causal": {"x": effect}}}
    if archive:
        row["archived_causal"] = archive
    return row


def _payload():
    return {
        "methods": [
            # re-run under v2, v1 archived
            _row("gradiend:A-B:A", 0.10, 2, archive={"lms_v1": {"metrics": {"causal_signed_effect": 0.50}, "extras": {"causal": {"x": 0.50}}}}),
            # only ever computed under v1 (not re-run yet)
            _row("actiend:A", 0.30),
            # computed for the first time under v2 (no v1 counterpart)
            _row("cga:A", 0.20, 2),
            # causal-only row, v1 only
            _row("caa:A", 0.40, causal_only=True),
        ],
        "raw": {
            "causal": {
                "lms_protocol_version": 2,
                "by_method": {"gradiend:A-B:A": V2, "actiend:A": V1, "cga:A": V2},
                "by_method_lms_v1": {"gradiend:A-B:A": V1},
            }
        },
    }


def _effects(payload):
    return {r["method"]: r["metrics"].get("causal_signed_effect") for r in payload["methods"]}


def test_mode_parsing():
    assert normalize_mode("V2") == "v2" and normalize_mode("1") == "v1" and normalize_mode("raw") == "raw"
    with pytest.raises(ValueError):
        normalize_mode("v3")


def test_v2_view_shows_only_v2_scores():
    out = apply_lms_view(_payload(), "v2")
    eff = _effects(out)
    assert eff["gradiend:A-B:A"] == 0.10 and eff["cga:A"] == 0.20
    assert eff["actiend:A"] is None  # v1-only cell is missing, not silently v1
    assert "caa:A" not in eff  # causal-only row without v2 data carries nothing
    by_method = out["raw"]["causal"]["by_method"]
    assert set(by_method) == {"gradiend:A-B:A", "cga:A"}
    assert by_method["gradiend:A-B:A"]["selected"]["signed_effect"] == 0.10
    assert out["raw"]["causal"]["lms_protocol_version"] == 2


def test_v1_view_restores_archived_v1_and_hides_v2_only():
    out = apply_lms_view(_payload(), "v1")
    eff = _effects(out)
    assert eff["gradiend:A-B:A"] == 0.50  # restored from archived_causal
    assert eff["actiend:A"] == 0.30 and eff["caa:A"] == 0.40
    assert eff["cga:A"] is None  # exists only under v2
    by_method = out["raw"]["causal"]["by_method"]
    assert set(by_method) == {"gradiend:A-B:A", "actiend:A"}
    assert by_method["gradiend:A-B:A"]["selected"]["signed_effect"] == 0.50  # from by_method_lms_v1
    row = next(r for r in out["methods"] if r["method"] == "gradiend:A-B:A")
    assert row["extras"]["causal"] == {"x": 0.50}
    assert out["raw"]["causal"]["lms_protocol_version"] == 1


def test_encoder_metrics_survive_a_cleared_causal_block():
    out = apply_lms_view(_payload(), "v2")
    row = next(r for r in out["methods"] if r["method"] == "actiend:A")
    assert row["metrics"]["roc_auc_neutral"] == 0.9
    assert "causal" not in row["extras"]


def test_raw_is_the_legacy_mixture_and_is_the_same_object():
    payload = _payload()
    assert apply_lms_view(payload, "raw") is payload


def test_view_never_mutates_its_input_and_is_idempotent():
    payload = _payload()
    snapshot = copy.deepcopy(payload)
    once = apply_lms_view(payload, "v1")
    assert payload == snapshot
    assert apply_lms_view(once, "v1") is once


def test_global_mode_from_env_and_override(monkeypatch):
    lms_view.set_mode(None)
    monkeypatch.delenv(lms_view.ENV_VAR, raising=False)
    assert lms_view.current_mode() == lms_view.DEFAULT_MODE == "v2"
    monkeypatch.setenv(lms_view.ENV_VAR, "v1")
    assert lms_view.current_mode() == "v1"
    lms_view.set_mode("raw")
    assert lms_view.current_mode() == "raw"
    lms_view.set_mode(None)
    assert lms_view.current_mode() == "v1"


def test_the_central_loaders_follow_the_view(tmp_path, monkeypatch):
    """method_groups / family_overview / suitability all go through apply_package_decoder_headlines."""
    from analysis import family_overview, method_groups

    path = tmp_path / "results.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    for loader in (method_groups._load_results, family_overview._load_results):
        monkeypatch.setenv(lms_view.ENV_VAR, "v2")
        lms_view.set_mode(None)
        assert _effects(loader(path))["gradiend:A-B:A"] == 0.10
        monkeypatch.setenv(lms_view.ENV_VAR, "v1")
        assert _effects(loader(path))["gradiend:A-B:A"] == 0.50
        monkeypatch.setenv(lms_view.ENV_VAR, "raw")
        assert _effects(loader(path))["actiend:A"] == 0.30  # raw keeps the unfiltered mixture


@pytest.fixture(autouse=True)
def _reset_mode():
    lms_view.set_mode(None)
    yield
    lms_view.set_mode(None)
