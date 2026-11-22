"""A pooled pair must not duplicate an already explicit class readout."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import method_groups


@pytest.mark.parametrize("backend", ["actiend", "agiend", "gradiend"])
def test_complete_class_readouts_are_not_synthesized_twice(monkeypatch, backend):
    for name in (
        "_caa_encode_rows_from_raw", "_sae_encode_rows_from_artifacts",
        "_gradient_encode_rows_from_artifacts",
    ):
        monkeypatch.setattr(method_groups, name, lambda *args: [])
    monkeypatch.setattr(method_groups, "_attach_suitability", lambda results, mid, metrics: metrics)
    monkeypatch.setattr(method_groups, "spec_for_task", lambda *args, **kwargs: {"pair": True})

    def metrics(score, target=None):
        result = {
            "ablation": "pair", "eval_split": "test",
            "roc_auc_neutral": score, "roc_auc_other": 1.0,
            "neutral_specificity": 1.0, "class_exclusivity": 1.0,
        }
        if target is not None:
            result["target_class"] = target
        return result

    prefix = f"{backend}:negative-positive"
    results = {
        "model": "gpt2-small", "task": "emotion", "status": "ok",
        "config": {"claim_classes": ["negative", "positive"],
                   "target_classes": ["negative", "positive"]},
        "methods": [
            {"method": prefix, "status": "ok", "metrics": metrics(0.6)},
            {"method": prefix + ":negative", "status": "ok",
             "metrics": metrics(0.8, "negative")},
            {"method": prefix + ":positive", "status": "ok",
             "metrics": metrics(0.9, "positive")},
        ],
    }
    rows = method_groups.collect_class_rows_for_results(results)
    assert len(rows) == 2
    assert {row["target_class"]: row["detection_score"] for row in rows} == {
        "negative": 0.8, "positive": 0.9,
    }
