"""Standalone smoke test for Supervised IEND baselines (ACTIEND, AGIEND, GRADIEND).

Tests:
1. TrainingArguments(supervised_encoder=True, ...) for:
   - Activation signal (ACTIEND)
   - Activation gradient signal (AGIEND)
   - Parameter gradient signal (GRADIEND)
2. TrainingArguments(supervised_decoder=True, convergent_score_threshold=100.0, ...)
   with bias_decoder=False and bias_decoder=True for those signals.
3. Combination into ModelWithGradiend:
   - Transfer of trained supervised encoder weights into the supervised decoder model.
   - evaluate_encoder() produces valid correlation / metrics.
   - intervene() executes mock causal steering / weight rewrite without error.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure gradiend package is found before namespace directory
for candidate in [
    Path("C:/Git/gradiend"),
    Path(__file__).resolve().parents[2] / "gradiend",
]:
    if (candidate / "gradiend" / "__init__.py").is_file():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

import os
import pytest

if os.environ.get("GRADIEND_RUN_HEAVY_TESTS", "").strip().lower() not in {"1", "true", "yes"}:
    pytest.skip(
        "Heavy PyTorch/model smoke test skipped to protect local laptop RAM (<2GB). Run on workstation1 via SSH, or set GRADIEND_RUN_HEAVY_TESTS=1.",
        allow_module_level=True,
    )

import torch

from gradiend import Signal, SignalScope

# Import tiny_gpt2 harness from package tests
try:
    from tests.tiny_gpt2_support import (
        make_tiny_gpt2,
        make_trainer,
        tiny_backbone,
        tiny_gpt2_available,
        training_arguments,
    )
except ImportError:
    # If tests are not in python path, import via file location
    import importlib.util
    from pathlib import Path
    import sys

    found = False
    for candidate_root in [
        Path("C:/Git/gradiend"),
        Path(__file__).resolve().parents[2] / "gradiend",
    ]:
        support_file = candidate_root / "tests" / "tiny_gpt2_support.py"
        if support_file.is_file():
            spec = importlib.util.spec_from_file_location("tiny_gpt2_support", support_file)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            make_tiny_gpt2 = mod.make_tiny_gpt2
            make_trainer = mod.make_trainer
            tiny_backbone = mod.tiny_backbone
            tiny_gpt2_available = mod.tiny_gpt2_available
            training_arguments = mod.training_arguments
            found = True
            break
    if not found:
        tiny_gpt2_available = lambda: False  # noqa: E731

pytestmark = pytest.mark.skipif(not tiny_gpt2_available(), reason="gpt2 tokenizer not cached")


@pytest.fixture
def tiny():
    model, tok = make_tiny_gpt2()
    ctx = tiny_backbone(model, tok)
    ctx.__enter__()
    try:
        yield model, tok
    finally:
        ctx.__exit__(None, None, None)


@pytest.mark.parametrize(
    ("signal_name", "signal_fn", "scope_fn"),
    [
        ("ACTIEND", lambda: Signal.activation(), lambda: SignalScope.layers()),
        ("AGIEND", lambda: Signal.activation_gradient(token_selector="prediction"), lambda: SignalScope.layers()),
        ("GRADIEND", lambda: Signal.gradient(), lambda: SignalScope.layers()),
    ],
)
@pytest.mark.parametrize("bias_decoder", [False, True])
def test_supervised_iend_smoke(tiny, tmp_path, signal_name, signal_fn, scope_fn, bias_decoder):
    model, tok = tiny
    sig = signal_fn()
    scope = scope_fn()

    # 1. Train Supervised Encoder (encoder only against labels)
    enc_dir = tmp_path / f"{signal_name}_enc"
    args_enc = training_arguments(
        str(enc_dir),
        signal=sig,
        signal_scope=scope,
        supervised_encoder=True,
        eval_steps=1,
        max_steps=2,
    )
    t_enc = make_trainer(args_enc, model, tok)
    t_enc.train()

    # 2. Train Supervised Decoder (decoder only against target gradients)
    dec_dir = tmp_path / f"{signal_name}_dec_bias_{bias_decoder}"
    args_dec = training_arguments(
        str(dec_dir),
        signal=sig,
        signal_scope=scope,
        supervised_decoder=True,
        convergent_score_threshold=100.0,
        bias_decoder=bias_decoder,
        eval_steps=1,
        max_steps=2,
    )
    t_dec = make_trainer(args_dec, model, tok)
    t_dec.train()

    # 3. Combine into ModelWithGradiend:
    # Take the decoder-trained model and load the trained encoder weights into it
    combined = t_dec.get_model()
    trained_enc_weights = t_enc.get_model().gradiend.encoder.state_dict()
    combined.gradiend.encoder.load_state_dict(trained_enc_weights)

    # 4. Verify evaluate_encoder() runs cleanly on combined model
    eval_res = t_dec.evaluate_encoder(split="test")
    corr = eval_res.get("correlation")
    assert corr is not None, f"Expected valid correlation, got {eval_res}"
    assert isinstance(corr, float) and not torch.isnan(torch.tensor(corr))

    # 5. Verify causal intervention runs cleanly on combined model
    tok_sel = "all" if signal_name in ("ACTIEND", "AGIEND") else None
    dev = next(combined.base_model.parameters()).device
    dummy_input = {k: v.to(dev) for k, v in tok("The dog ran", return_tensors="pt").items()}

    with combined.intervene(value=1.0, token_selector=tok_sel):
        out = combined.base_model(**dummy_input)
        assert out.logits is not None
        assert torch.isfinite(out.logits).all()
