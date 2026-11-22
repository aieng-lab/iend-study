"""Causal results of different LMS protocols must coexist: new ones are added, old ones archived, never overwritten.

LMS protocol 1 = the decoder-only package LMS without the causal next-token shift; protocol 2 = shifted.
"""

import torch
import torch.nn.functional as F

from study.lms_protocol import (
    LMS_PROTOCOL_SHIFTED,
    LMS_PROTOCOL_UNSHIFTED,
    installed_lms_protocol_version,
    lms_protocol_from_evaluator,
)
from study.results_merge import (
    LMS_ROW_METRIC,
    ROW_CAUSAL_ARCHIVE_KEY,
    _merge_causal_raw,
    causal_entry_lms_version,
    merge_method_rows,
    row_causal_lms_version,
)
from study.stages.causal import _attach_causal_to_rows, entries_for_lms_protocol


# ----------------------------------------------------------------------------- detection
def _unshifted_evaluator(model, tokenizer, texts, batch_size=32, **_):
    """The protocol-1 computation (logits at t vs token t)."""
    enc = tokenizer(texts)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    labels = ids.clone()
    labels[mask == 0] = -100
    logits = model(ids).logits
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum", ignore_index=-100)
    return {"total_log_likelihood": loss.item(), "total_tokens": int((labels != -100).sum())}


def test_detection_classifies_unshifted_evaluator_as_protocol_1():
    assert lms_protocol_from_evaluator(_unshifted_evaluator) == LMS_PROTOCOL_UNSHIFTED


def test_installed_package_is_protocol_2():
    installed_lms_protocol_version.cache_clear()
    assert installed_lms_protocol_version() == LMS_PROTOCOL_SHIFTED


# ----------------------------------------------------------------------------- entries
def _entry(effect, lms=None):
    meta = {} if lms is None else {"lms_protocol_version": lms}
    return {
        "method": "caa:F",
        "meta": meta,
        "strengths": [{"strength": 1.0}],
        "selected_strength": 1.0,
        "selected": {"signed_effect": effect},
        "weaken_strengths": [{"strength": 1.0}],
        "weaken_selected_strength": 1.0,
        "weaken_selected": {"signed_effect": -effect},
    }


def test_unstamped_entries_are_protocol_1():
    assert causal_entry_lms_version(_entry(0.3)) == 1
    assert causal_entry_lms_version(_entry(0.3, lms=2)) == 2
    assert row_causal_lms_version({"metrics": {"causal_signed_effect": 0.1}}) == 1


def test_entries_of_another_protocol_are_not_reused():
    keep, other = entries_for_lms_protocol(
        {"caa:F": _entry(0.3), "caa:M": _entry(0.2, lms=2)}, 2
    )
    assert set(keep) == {"caa:M"}
    assert other == {"caa:F"}


def test_merge_archives_superseded_entry_and_keeps_untouched_families():
    previous = {"by_method": {"caa:F": _entry(0.30), "gradiend:F": _entry(0.50)}}
    new = {"by_method": {"caa:F": _entry(0.12, lms=2)}}
    out = _merge_causal_raw(previous, new, enabled={"caa", "causal"})
    assert out["by_method"]["caa:F"]["selected"]["signed_effect"] == 0.12
    assert out["by_method_lms_v1"]["caa:F"]["selected"]["signed_effect"] == 0.30
    # a family that was not re-run keeps its (protocol-1) entry
    assert out["by_method"]["gradiend:F"]["selected"]["signed_effect"] == 0.50
    assert "gradiend:F" not in out["by_method_lms_v1"]


def test_archive_is_never_overwritten():
    first = _merge_causal_raw(
        {"by_method": {"caa:F": _entry(0.30)}},
        {"by_method": {"caa:F": _entry(0.12, lms=2)}},
        enabled={"caa", "causal"},
    )
    # a later protocol-2 rerun replaces protocol 2 without touching the protocol-1 archive
    second = _merge_causal_raw(first, {"by_method": {"caa:F": _entry(0.15, lms=2)}}, enabled={"caa", "causal"})
    assert second["by_method"]["caa:F"]["selected"]["signed_effect"] == 0.15
    assert second["by_method_lms_v1"]["caa:F"]["selected"]["signed_effect"] == 0.30
    assert "by_method_lms_v2" not in second


def test_same_protocol_replacement_does_not_archive():
    out = _merge_causal_raw(
        {"by_method": {"caa:F": _entry(0.30)}},
        {"by_method": {"caa:F": _entry(0.31)}},
        enabled={"caa", "causal"},
    )
    assert "by_method_lms_v1" not in out


# ----------------------------------------------------------------------------- rows
def _row(effect, *, lms=None, encoder=True):
    metrics = {"causal_signed_effect": effect, "causal_lms_ok": True}
    if lms is not None:
        metrics[LMS_ROW_METRIC] = lms
    if encoder:
        metrics.update({"roc_auc_neutral": 0.9, "roc_auc_other": 0.95})
    return {
        "method": "caa:F",
        "model": "m",
        "task": "t",
        "status": "ok",
        "metrics": metrics,
        "extras": {"causal": {"selected": {"signed_effect": effect}}},
    }


def test_row_merge_archives_old_protocol_causal_metrics():
    merged = merge_method_rows([_row(0.30)], [_row(0.12, lms=2)], enabled={"caa", "causal"})
    (row,) = merged
    assert row["metrics"]["causal_signed_effect"] == 0.12
    assert row["metrics"][LMS_ROW_METRIC] == 2
    arch = row[ROW_CAUSAL_ARCHIVE_KEY]["lms_v1"]
    assert arch["metrics"]["causal_signed_effect"] == 0.30
    assert arch["extras"]["causal"]["selected"]["signed_effect"] == 0.30


def test_row_archive_survives_later_merges():
    (row,) = merge_method_rows([_row(0.30)], [_row(0.12, lms=2)], enabled={"caa", "causal"})
    (row2,) = merge_method_rows([row], [_row(0.15, lms=2)], enabled={"caa", "causal"})
    assert row2["metrics"]["causal_signed_effect"] == 0.15
    assert row2[ROW_CAUSAL_ARCHIVE_KEY]["lms_v1"]["metrics"]["causal_signed_effect"] == 0.30
    assert "lms_v2" not in row2[ROW_CAUSAL_ARCHIVE_KEY]


def test_attach_archives_old_causal_in_place():
    rows = [_row(0.30)]
    causal_raw = {"by_method": {"caa:F": {**_entry(0.12, lms=2), "target_class": "F"}}, "summaries": []}
    _attach_causal_to_rows(rows, causal_raw, model_key="m", task_id="t")
    row = rows[0]
    assert row["metrics"][LMS_ROW_METRIC] == 2
    assert row[ROW_CAUSAL_ARCHIVE_KEY]["lms_v1"]["metrics"]["causal_signed_effect"] == 0.30
    # encoder metrics are untouched
    assert row["metrics"]["roc_auc_other"] == 0.95
