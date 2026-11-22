"""Tests for IG and IxG baselines (AxBench and Contrastive Directions).

Pure-CPU tests run locally; PyTorch/model smoke tests are gated behind
``GRADIEND_RUN_HEAVY_TESTS=1`` to protect local laptop RAM (<2 GB ceiling).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ig_ixg_eval import resolve_caa_single_layer

_APPENDIX_MODELS = {
    "pythia-70m-deduped",
    "gpt2-small",
    "qwen3.5-2b-base",
    "gemma-2-2b",
    "mistral-7b",
}

_RUN_HEAVY = os.environ.get("GRADIEND_RUN_HEAVY_TESTS", "").strip().lower() in {
    "1",
    "true",
    "yes",
}


def test_resolve_caa_single_layer_all_appendix_cells() -> None:
    """Every appendix cell across the 5 models x 8 tasks resolves an integer L*."""
    cells_path = ROOT / "scripts" / "hybrid_native_cells.txt"
    assert cells_path.is_file(), f"Missing {cells_path}"

    appendix_cells = []
    for raw_line in cells_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        model, task, regime = parts[0], parts[1], parts[2]
        raw_cls = parts[3] if len(parts) > 3 else None
        cls = None if raw_cls in (None, "-", "") else raw_cls
        if model in _APPENDIX_MODELS:
            appendix_cells.append((model, task, regime, cls))

    assert len(appendix_cells) == 55, f"Expected 55 appendix cells, got {len(appendix_cells)}"

    resolved = {}
    for model, task, regime, cls in appendix_cells:
        layer, source = resolve_caa_single_layer(model, task, regime, cls=cls, root=ROOT)
        assert isinstance(layer, int)
        assert layer >= 0
        assert source in {"decisions", "long:best_single_layer"}
        resolved[(model, task, regime, cls)] = (layer, source)

    assert len(resolved) == 55
    assert resolve_caa_single_layer("pythia-70m-deduped", "emotion", "one_pole", cls="negative")[0] == 0
    assert resolve_caa_single_layer("pythia-70m-deduped", "emotion", "one_pole", cls="positive")[0] == 5


def test_submit_and_rsync_scripts_updated() -> None:
    """Verify LF endings on shell scripts and _ig_ixg rsync includes."""
    submit_sh = ROOT / "scripts" / "ig_ixg_submit.sh"
    hybrid_sh = ROOT / "scripts" / "hybrid_native_submit.sh"
    rsync_sh = ROOT / "scripts" / "rsync_analysis.sh"
    rsync_ps1 = ROOT / "scripts" / "rsync_analysis.ps1"

    for p in (submit_sh, hybrid_sh, rsync_sh):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CRLF found in {p}"

    text = submit_sh.read_text(encoding="utf-8")
    for m in _APPENDIX_MODELS:
        assert m in text
    for t in ("gender_en", "emotion", "pronoun_number", "ravel_country", "language", "key_value", "religion", "ioi_mib"):
        assert t in text
    assert "${USER_DIR}/gradiend" in hybrid_sh.read_text(encoding="utf-8")
    assert "_ig_ixg/*.json" in rsync_sh.read_text(encoding="utf-8")
    assert "_ig_ixg/*.json" in rsync_ps1.read_text(encoding="utf-8")


@pytest.mark.skipif(
    not _RUN_HEAVY,
    reason="Heavy PyTorch/model test skipped locally; run on workstation1 with GRADIEND_RUN_HEAVY_TESTS=1",
)
def test_axbench_and_dir_gpu_smoke() -> None:
    """Heavy smoke test: AxBench head, per-row causal loss, and tiny_gpt2 IxG/IG extraction."""
    import importlib.util
    import numpy as np
    import torch
    import torch.nn.functional as F

    for candidate in (
        Path("/home/drechsel/Git/gradiend"),
        Path("C:/Git/gradiend"),
        ROOT.parent / "gradiend",
    ):
        if (candidate / "gradiend" / "__init__.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            break

    from ig_ixg_eval import (
        AxBenchLMClassifierHead,
        avg_embedding_baseline,
        extract_lm_ixg_ig_vectors_batch,
        per_row_causal_lm_loss,
        resolve_residual_module,
        score_axbench_ixg_ig_batch,
        train_axbench_classifier,
    )

    support_file = None
    for candidate in (
        Path("/home/drechsel/Git/gradiend"),
        Path("C:/Git/gradiend"),
        ROOT.parent / "gradiend",
    ):
        p = candidate / "tests" / "tiny_gpt2_support.py"
        if p.is_file():
            support_file = p
            break
    if support_file is None:
        pytest.skip("tiny_gpt2_support.py not found")

    spec = importlib.util.spec_from_file_location("tiny_gpt2_support", support_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.tiny_gpt2_available():
        pytest.skip("tiny_gpt2 tokenizer not cached")

    # 1. Verify AxBenchLMClassifierHead shape and softmax normalization
    head = AxBenchLMClassifierHead(hidden_size=16, dropout=0.3)
    head.eval()
    probs = head(torch.randn(3, 16))
    assert probs.shape == (3, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)

    # 2. Verify exact per-row causal LM loss matches unbatched per-row F.cross_entropy
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor(
        [
            [-100, -100, 3, -100, -100, -100],
            [-100, 4, 7, -100, -100, -100],
        ]
    )
    batched = per_row_causal_lm_loss(logits, labels)
    expected_0 = F.cross_entropy(logits[0, 1:2], labels[0, 2:3])
    expected_1 = F.cross_entropy(logits[1, 0:2], labels[1, 1:3])
    assert torch.allclose(batched, torch.stack([expected_0, expected_1]), atol=1e-6)

    # 3. tiny_gpt2 residual hook, AxBench trainer/scorer, and LM IxG/IG direction vectors
    base_model, tok = mod.make_tiny_gpt2()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = base_model.to(device)
    resid_name, resid_mod = resolve_residual_module(base_model, 0, "transformer.h.{layer}")
    assert resid_name == "transformer.h.0"
    baseline = avg_embedding_baseline(base_model, sample_size=64, seed=0)
    assert baseline.shape == (1, 1, base_model.config.n_embd)

    pos_texts = ["She is very happy today.", "He was thrilled about it."]
    neg_texts = ["The table is near the window.", "Numbers appear in books."]
    pos_items = [
        {"input_ids": tok(t, return_tensors="pt")["input_ids"][0], "attention_mask": tok(t, return_tensors="pt")["attention_mask"][0]}
        for t in pos_texts
    ]
    neg_items = [
        {"input_ids": tok(t, return_tensors="pt")["input_ids"][0], "attention_mask": tok(t, return_tensors="pt")["attention_mask"][0]}
        for t in neg_texts
    ]
    clf, stats = train_axbench_classifier(
        base_model, tok, pos_items, neg_items, seed=0, n_epochs=4, batch_size=2, grad_accum=1
    )
    assert stats["n_pos"] == 2 and stats["n_neg"] == 2

    enc = tok(pos_texts + neg_texts, padding=True, return_tensors="pt").to(device)
    s_ixg, s_ig = score_axbench_ixg_ig_batch(
        base_model,
        resid_mod,
        clf,
        baseline,
        enc["input_ids"],
        enc["attention_mask"],
        ig_steps=4,
        step_batch_size=2,
    )
    assert s_ixg.shape == (4,) and s_ig.shape == (4,)
    assert np.isfinite(s_ixg).all() and np.isfinite(s_ig).all()
    assert (s_ixg >= 0.0).all() and (s_ig >= 0.0).all()

    lbls = enc["input_ids"].clone()
    lbls[:, :-1] = -100
    lbls[:, -1] = enc["input_ids"][:, -1]
    lbls = torch.where(enc["attention_mask"].bool(), lbls, torch.tensor(-100, device=device))
    v_ixg, v_ig, valid = extract_lm_ixg_ig_vectors_batch(
        base_model,
        resid_mod,
        baseline,
        enc["input_ids"],
        enc["attention_mask"],
        lbls,
        ig_steps=4,
        step_batch_size=2,
    )
    assert v_ixg.shape == (4, base_model.config.n_embd)
    assert v_ig.shape == (4, base_model.config.n_embd)
    assert valid.dtype == torch.bool and valid.any()
