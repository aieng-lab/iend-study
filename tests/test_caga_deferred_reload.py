"""CAGA causal must read the INSTALLED decoder direction, never a fresh decoder.

A re-entered task defers the checkpoint load (train stage ``deferred_model_reload``).
The CAGA causal block used to call ``trainer.get_model()`` without loading it, which
builds a randomly initialised decoder: detection stayed perfect (scored elsewhere)
while steering was noise (Pythia gender_en ``caga:F`` dP -0.001 at strength 1).
"""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from caga_eval import caga_direction_from_model

ROOT = Path(__file__).resolve().parents[1]


def _model(weight, bias):
    linear = torch.nn.Linear(1, weight.numel(), bias=bias is not None)
    with torch.no_grad():
        linear.weight.copy_(weight.reshape(-1, 1))
        if bias is not None:
            linear.bias.copy_(bias)
    gm = SimpleNamespace(decoder=[SimpleNamespace(linear=linear)])
    return SimpleNamespace(gradiend=gm)


def test_installed_direction_is_read_back():
    d = torch.randn(12)
    d = d / d.norm()
    out = caga_direction_from_model(_model(d, torch.zeros(12)))
    assert np.allclose(out, d.numpy(), atol=1e-6)


def test_fresh_decoder_with_bias_raises():
    torch.manual_seed(0)
    fresh = torch.nn.Linear(1, 12)  # default init: non-zero bias, norm != 1
    with pytest.raises(ValueError, match="installed direction"):
        caga_direction_from_model(_model(fresh.weight.detach().reshape(-1), fresh.bias.detach()))


def test_non_unit_weight_raises_even_without_bias():
    with pytest.raises(ValueError, match="installed direction"):
        caga_direction_from_model(_model(torch.full((12,), 0.05), None))


def test_caga_causal_block_loads_deferred_checkpoint_before_reading_specs():
    src = (ROOT / "causal_study.py").read_text(encoding="utf-8")
    i_specs = src.index("specs = caga_specs_from_model(trainer.get_model())")
    block = src[max(0, i_specs - 1500): i_specs]
    assert re.search(r"load_deferred_trainer_for_causal\(trainer, raw, backend\)", block)


def test_learned_decoder_can_opt_out():
    w = torch.full((12,), 0.05)
    out = caga_direction_from_model(_model(w, torch.ones(12)), require_installed=False)
    assert np.allclose(out, w.numpy())


def test_every_trainer_loop_in_run_study_causal_loads_deferred_checkpoints():
    """The tensors and per-layer ACTIEND loops must load a deferred trainer too.

    pythia emotion GRADIEND tensors failed with ``'NoneType' object is not callable``
    on ``gradiend.decoder`` because only the 'none' and CAGA loops loaded it.
    """
    src = (ROOT / "causal_study.py").read_text(encoding="utf-8")
    for anchor in (
        "(all trained sites, use_cache=False) …",
        'trainer = actiend_tensors["trainer"]',
        "specs = caga_specs_from_model(trainer.get_model())",
        "load_deferred_trainer_for_causal(trainer, raw, backend)\n            if str(backend) not in enabled_set:",
    ):
        i = src.index(anchor)
        assert "load_deferred_trainer_for_causal(" in src[max(0, i - 1800): i + 400], anchor
