"""Artifacts remember which decoder-only label-token protocol trained them.

New runs use the package default ("first_differing_token"); a reload must follow the artifact's
own stamp so nothing already trained is re-interpreted (unstamped == "no_leading_space").
Stamps written under the old names ("canonical" / "legacy") are read as the new names.
"""

import json
from pathlib import Path

import pytest


def _done(tmp_path: Path, extras) -> Path:
    d = tmp_path / "gradiend__pair__F-M"
    d.mkdir()
    payload = {"stage": d.name, "config_hash": "x"}
    if extras is not None:
        payload["extras"] = extras
    (d / "done.json").write_text(json.dumps(payload), encoding="utf-8")
    return d


def test_unstamped_artifact_is_no_leading_space(tmp_path):
    from study.stages.train import artifact_label_token_protocol

    assert artifact_label_token_protocol(_done(tmp_path, {"learning_rate": 1e-5})) == "no_leading_space"


def test_artifact_without_extras_is_no_leading_space(tmp_path):
    from study.stages.train import artifact_label_token_protocol

    assert artifact_label_token_protocol(_done(tmp_path, None)) == "no_leading_space"


def test_missing_or_unreadable_done_json_is_no_leading_space(tmp_path):
    from study.stages.train import artifact_label_token_protocol

    assert artifact_label_token_protocol(tmp_path / "does-not-exist") == "no_leading_space"
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "done.json").write_text("{not json", encoding="utf-8")
    assert artifact_label_token_protocol(bad) == "no_leading_space"


@pytest.mark.parametrize("stamp", ["first_differing_token", "no_leading_space"])
def test_stamp_round_trips_through_done_json(tmp_path, stamp):
    from study.stages.train import _mark_train_artifact_done, artifact_label_token_protocol

    d = tmp_path / "actiend__pair__F-M"
    _mark_train_artifact_done(d, config_hash="h", extras={"label_token_protocol": stamp})
    assert artifact_label_token_protocol(d) == stamp


@pytest.mark.parametrize("old,new", [("canonical", "first_differing_token"), ("legacy", "no_leading_space")])
def test_stamp_written_under_the_old_names_is_read_as_the_new_names(tmp_path, old, new):
    from study.stages.train import artifact_label_token_protocol

    assert artifact_label_token_protocol(_done(tmp_path, {"label_token_protocol": old})) == new


def test_unknown_stamp_is_treated_as_no_leading_space(tmp_path):
    from study.stages.train import artifact_label_token_protocol

    assert artifact_label_token_protocol(_done(tmp_path, {"label_token_protocol": "v9"})) == "no_leading_space"


def test_config_forwards_the_protocol_only_when_set():
    from study.config import load_study_config, training_kwargs_from_config

    cfg = load_study_config(model="gpt2-small", task="gender_en")
    assert "label_token_protocol" not in training_kwargs_from_config(cfg, backend="gradiend")

    cfg.raw["training"]["label_token_protocol"] = "no_leading_space"
    assert training_kwargs_from_config(cfg, backend="gradiend")["label_token_protocol"] == "no_leading_space"
