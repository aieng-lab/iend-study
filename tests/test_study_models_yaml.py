"""``configs/models/<key>.yaml`` is the source of truth for a study model; ``STUDY_MODELS`` is legacy."""

from pathlib import Path

import pytest
import yaml

import study_models
from study_models import MODEL_CONFIG_DIR, STUDY_MODELS, get_study_model, study_model_from_yaml

YAMLS = sorted(p.stem for p in MODEL_CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("key", YAMLS)
def test_every_model_yaml_resolves(key):
    model = get_study_model(key)
    assert model.key == key
    assert model.layers
    hf_module, sae_id = model.sites(model.layers[0])
    assert "{" not in hf_module and "{" not in sae_id


@pytest.mark.parametrize("key", sorted(set(YAMLS) & set(STUDY_MODELS)))
def test_registry_and_yaml_agree_where_both_exist(key):
    reg, yml = STUDY_MODELS[key], study_model_from_yaml(key)
    for field in ("hf_model", "sae_release", "n_layers", "hf_resid_template", "sae_id_template", "arch", "layers"):
        assert getattr(reg, field) == getattr(yml, field), (key, field)


def test_unknown_model_lists_yaml_only_models():
    with pytest.raises(ValueError, match="mistral-7b"):
        get_study_model("no-such-model")


def test_mistral_resid_pre_sites_are_shifted_by_one_block():
    m = get_study_model("mistral-7b")
    assert m.layers == (7, 15, 23)
    assert [m.sites(L) for L in m.layers] == [
        ("model.layers.7", "blocks.8.hook_resid_pre"),
        ("model.layers.15", "blocks.16.hook_resid_pre"),
        ("model.layers.23", "blocks.24.hook_resid_pre"),
    ]


def test_template_without_next_layer_is_unchanged():
    assert get_study_model("gemma-3-4b-pt").sites(3) == ("model.layers.3", "layer_3_width_16k_l0_small")


def test_new_gemma_sizes_cover_every_layer():
    assert get_study_model("gemma-3-1b-pt").layers == tuple(range(26))
