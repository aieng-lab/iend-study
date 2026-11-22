"""promote_subdir_results must promote the causal sweeps of the promoted families, not only their rows."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("promote", ROOT / "scripts" / "promote_subdir_results.py")
promote = importlib.util.module_from_spec(spec)
sys.modules["promote"] = promote
spec.loader.exec_module(promote)


def _sweep(version, effect):
    meta = {"lms_protocol_version": version} if version else {}
    return {"meta": meta, "selected": {"signed_effect": effect, "strength": 1.0}, "strengths": []}


def _payload(rows, by_method, version=None):
    return {
        "config_hash": "h",
        "suite": "core",
        "methods": rows,
        "raw": {"causal": {"by_method": by_method, "lms_protocol_version": version}, "enabled": ["gradiend"]},
    }


def test_promoted_family_sweeps_replace_old_ones_and_other_families_survive():
    dst = _payload(
        [{"method": "gradiend:A-B:A", "metrics": {"correlation": 0.1}}],
        {"gradiend:A-B:A": _sweep(None, 0.5), "actiend:A": _sweep(None, 0.3)},
    )
    src = _payload(
        [{"method": "gradiend:A-B:A", "metrics": {"correlation": 0.9, "causal_signed_effect": 0.2}}],
        {"gradiend:A-B:A": _sweep(2, 0.2)},
        version=2,
    )
    merged = promote.promote_payload(dst, src, ["gradiend"], "postfix")
    by_method = merged["raw"]["causal"]["by_method"]
    assert by_method["gradiend:A-B:A"]["meta"]["lms_protocol_version"] == 2
    assert by_method["gradiend:A-B:A"]["selected"]["signed_effect"] == 0.2
    assert by_method["actiend:A"]["selected"]["signed_effect"] == 0.3  # untouched family
    assert merged["raw"]["promoted"]["gradiend"]["from_subdir"] == "postfix"
