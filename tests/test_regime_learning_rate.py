"""Separate pair / one-pole learning rates: learning_rate_<method>_pair|_one_pole."""

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from study.config import load_study_config  # noqa: E402
from study.stages import train as train_stage  # noqa: E402
from study.training_profiles import shared_training_kwargs  # noqa: E402


def _cfg(**training):
    cfg = load_study_config(model="gemma-3-4b-pt", task="gender_en", suite="core")
    cfg.raw["training"] = {**copy.deepcopy(cfg.raw.get("training") or {}), **training}
    return cfg


def test_without_regime_keys_nothing_changes():
    cfg = _cfg(learning_rate_gradiend=2e-6)
    assert cfg.learning_rate(backend="gradiend", regime="pair") == 2e-6
    assert cfg.learning_rate(backend="gradiend", regime="one_pole") == 2e-6
    shared = shared_training_kwargs(cfg, backend="gradiend")
    assert train_stage.regime_learning_rate(cfg, "gradiend", shared, is_one_pole=True) is None


def test_regime_keys_override_the_plain_key_per_regime():
    cfg = _cfg(learning_rate_agiend=1e-3, learning_rate_agiend_pair=2e-2, learning_rate_agiend_one_pole=5e-4)
    assert cfg.learning_rate(backend="agiend", regime="pair") == 2e-2
    assert cfg.learning_rate(backend="agiend", regime="one_pole") == 5e-4
    assert cfg.learning_rate(backend="agiend") == 1e-3  # callers that do not know the regime
    shared = shared_training_kwargs(cfg, backend="agiend")
    assert train_stage.regime_learning_rate(cfg, "agiend", shared, is_one_pole=False) == 2e-2
    assert train_stage.regime_learning_rate(cfg, "agiend", shared, is_one_pole=True) == 5e-4


def test_a_command_line_lr_beats_the_regime_keys():
    cfg = _cfg(learning_rate_gradiend=2e-6, learning_rate_gradiend_one_pole=9e-6)
    shared = shared_training_kwargs(cfg, backend="gradiend", cli_lr=3e-5)  # --lr 3e-5
    assert shared["learning_rate"] == 3e-5
    assert train_stage.regime_learning_rate(cfg, "gradiend", shared, is_one_pole=True) is None


def test_artifact_hash_follows_the_regime_lr_and_only_for_that_regime():
    base = _cfg(learning_rate_gradiend=2e-6)
    tuned = _cfg(learning_rate_gradiend=2e-6, learning_rate_gradiend_one_pole=1e-5)

    def h(cfg, one_pole):
        shared = shared_training_kwargs(cfg, backend="gradiend")
        kw = dict(backend="gradiend", shared=shared, split_mode="none", target_classes=["F"])
        if one_pole:
            return train_stage._train_artifact_hash(cfg, feature_class="F", counterfactual_classes="all", **kw)
        return train_stage._train_artifact_hash(cfg, **{**kw, "target_classes": ["F", "M"]})

    assert h(base, False) == h(tuned, False)   # pair artifacts keep their hash: nothing retrains
    assert h(base, True) != h(tuned, True)     # one-pole artifacts hash differently: hash_match retrains them


def test_adam_epsilon_is_forwarded_only_when_configured():
    from study.config import load_study_config, training_kwargs_from_config

    base = training_kwargs_from_config(load_study_config(model="gemma-3-1b-pt", task="gender_en"), backend="agiend")
    eps = training_kwargs_from_config(load_study_config(model="gemma-3-1b-pt-eps", task="gender_en"), backend="agiend")
    assert "adam_epsilon" not in base
    assert eps["adam_epsilon"] == 1e-14


def test_agiend_signal_scale_is_opt_in_and_agiend_only():
    from study.config import load_study_config, training_kwargs_from_config
    from study.training_profiles import build_training_arguments

    def args_for(model, backend):
        shared = training_kwargs_from_config(load_study_config(model=model, task="gender_en"), backend=backend)
        built = build_training_arguments(backend, experiment_dir="x", shared=shared)
        return built[0] if isinstance(built, tuple) else built

    assert "scale" not in args_for("gemma-3-1b-pt", "agiend").signal.options
    scaled = args_for("gemma-3-1b-pt-scale", "agiend").signal.options
    assert scaled["scale"] == "running_rms" and scaled["token_selector"] == "prediction"
    assert "scale" not in args_for("gemma-3-1b-pt-scale", "caga").signal.options  # CAGA is closed-form
