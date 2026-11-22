"""Study-side wiring for ``encoder_eval_balance`` protocol preservation.

Upstream ``gradiend`` changed ``TrainingArguments.encoder_eval_balance`` default
from ``True`` to ``False`` (full natural test split without cyclic modulo
duplication). The controlled study in ``gradiend-sae`` preserves the historical
balanced-eval protocol (``True``) in ``build_training_arguments`` without adding
any key to ``defaults.yaml`` or ``shared_training_kwargs``, keeping every
existing ``config_hash`` and ``_train_artifact_hash`` byte-identical.
"""

from __future__ import annotations

from study.config import load_study_config, training_kwargs_from_config
from study.training_profiles import build_training_arguments, shared_training_kwargs


def _cfg(**training):
    cfg = load_study_config(model="gpt2-small", task="gender_en")
    if training:
        cfg.raw.setdefault("training", {}).update(training)
    return cfg


def test_unconfigured_omits_encoder_eval_balance_from_shared_kwargs() -> None:
    cfg = _cfg()
    assert "encoder_eval_balance" not in training_kwargs_from_config(cfg, backend="gradiend")
    assert "encoder_eval_balance" not in shared_training_kwargs(cfg, backend="gradiend")


def test_build_training_arguments_preserves_true_by_default_and_respects_false() -> None:
    cfg_default = _cfg()
    shared_default = shared_training_kwargs(cfg_default, backend="gradiend")
    args_default = build_training_arguments(
        "gradiend",
        experiment_dir="/tmp/test_balance_default",
        shared=shared_default,
        learning_rate=1e-4,
    )
    assert args_default.encoder_eval_balance is True

    cfg_false = _cfg(encoder_eval_balance=False)
    kwargs_false = training_kwargs_from_config(cfg_false, backend="gradiend")
    assert kwargs_false["encoder_eval_balance"] is False
    shared_false = shared_training_kwargs(cfg_false, backend="gradiend")
    assert shared_false["encoder_eval_balance"] is False
    args_false = build_training_arguments(
        "gradiend",
        experiment_dir="/tmp/test_balance_false",
        shared=shared_false,
        learning_rate=1e-4,
    )
    assert args_false.encoder_eval_balance is False
