"""ReFT-r1 (rank-1 representation finetuning; AxBench, Wu et al. 2025) as a study method.

Reference: ``axbench/models/lsreft.py`` (``LsReFT``, "ReFT-r1"),
``axbench/models/interventions.py::TopKReLUIntervention`` and
``axbench/utils/model_utils.py`` (``calculate_l1_losses`` & the unit-norm helpers).

Layering (one-directional)
--------------------------
1. **Mechanism** -- pure torch/numpy, no study types: the latent ``ReLU(h . w)``,
   the padding-aware top-k magnitude, the non-top-k L1 term, the intervention
   ``h + m * w``, the forward hook, one optimisation step and the training loop.
2. **Policy** -- which rows are positives / negatives for a contrast, how many are
   used, which variants add neutral negatives.
3. **Integration** -- fitting one direction per (contrast, layer) into the
   :class:`caa_eval.CaaVectors` container and scoring through the *shared*
   :func:`caa_eval.encode_caa_scores` engine (so frozen validation rules, neutral
   sampling, id handling and metrics are the same code as CAA's).  The pipeline
   stage lives in ``study/stages/reft.py``.

What the learned object is
--------------------------
One vector ``w`` in R^d per residual layer; the LM is frozen and gradients flow
through it to ``w``.  A token's latent is ``a_t = ReLU(h_t . w)``.  In training the
residual stream is intervened as ``h_t <- h_t + m * w`` at every scored position,
``m`` being the mean of the ``k`` largest latents of the sequence
(``k = min(topk, n_scored_tokens)``).  Loss = LM cross-entropy on the supervised
tokens + ``(step / n_steps) * coeff * L1`` with L1 the masked mean of the NON-top-k
latents.  Detection score = ``ReLU(h . w)``; steering adds ``strength * w``.

Study protocol (v5, ``REFT_R1_PROTOCOL_VERSION``)
-------------------------------------------------
* One-pole only: ``reft_r1:C:L<n>``. Positives supervise their canonical target;
  neutral TRAIN examples supervise one seeded valid token each, with context
  ending at that target. This matches target-token supervision without allowing
  later neutral tokens to affect the top-k intervention magnitude.
  ``neutral_supervision='all_tokens'`` retains the legacy full-text comparison.
* Canonical items (:func:`canonical_prediction_item`) for training AND detection: prefix
  tokens + the package's leading-space label ids.  The package's template fill splices the
  target without its space, an LM target with base loss ~12 instead of ~4.
* The first real token is never scored or intervened on (:func:`scoring_token_mask`;
  AxBench ``exclude_bos``): GPT-2's first position has a huge activation that would
  dominate the top-k.

Differences from the reference (deliberate)
-------------------------------------------
* The reference runs on pyvene, which hands the intervention only the selected
  positions; here the same selection is an explicit mask, so top-k and L1 are taken
  over the scored tokens of the right/left padded batch.
* The LM cross-entropy is computed here (mean over supervised tokens, identical to
  HF's) so that a batch without a single supervised token yields a zero loss
  instead of NaN.
* ``w`` is re-normalised to unit length once training ends (the reference leaves
  it one tiny optimiser step off the unit sphere); the learning rate has decayed
  to ~0 by then, so this changes the direction by < 1e-3.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from study.method_ids import (  # noqa: E402  (torch-free single source of truth)
    REFT_BACKEND,
    REFT_BACKENDS,
    REFT_R1_PROTOCOL_VERSION,
)


def is_reft_backend(backend: Any) -> bool:
    return str(backend) in REFT_BACKENDS


# ---------------------------------------------------------------------------
# Configuration (the ONE place the ``reft_r1:`` block is read)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReftR1Config:
    """AxBench hyper-parameters (``sweep/wuzhengx/2b/l10/lsreft.yaml``) + study knobs."""

    topk: int = 8
    coeff_latent_l1_loss: float = 0.005
    lr: Any = 0.01  # float, or "tune" / "from_gender_en" (resolved per model on gender_en in study/stages/reft.py)
    weight_decay: float = 0.0
    n_epochs: int = 3
    batch_size: int = 8
    grad_clip: float = 1.0
    init_value: float = 0.01  # TopKReLUIntervention: proj.weight.fill_(0.01)
    # Study knobs (not in AxBench's YAML).
    max_length: int = 256
    seed: int = 0
    max_positives: Optional[int] = 72  # target-class rows per class (AxBench: 72 positives; None = all available)
    max_neutrals: Optional[int] = 1000
    rival_negatives: bool = False
    neutral_supervision: str = "single_token"  # or legacy "all_tokens"
    max_rivals: Optional[int] = None  # None = same count as positives actually used
    max_steps: Optional[int] = None  # global step cap (e.g. 500 to match GRADIEND; None = n_epochs * steps_per_epoch)
    # Execution knob, not protocol: rows per forward/backward inside one optimiser step
    # (None = the whole batch). Same gradient; lowers peak memory on large models. Kept out
    # of the config hash (study/config.py) and set with ``run_study.py --reft-micro-batch``.
    micro_batch_size: Optional[int] = None
    eval_max_samples: Optional[int] = None  # total balanced labeled rows per validation/test split
    eval_max_neutrals: Optional[int] = None  # neutral documents per validation/test split

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]], *, smoke: bool = False) -> "ReftR1Config":
        """Build from the ``reft_r1:`` config block; unknown keys fail fast."""
        raw = dict(raw or {})
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown reft_r1 config keys {unknown}; known: {sorted(known)}")
        cfg = cls(**raw)
        if cfg.neutral_supervision not in {"single_token", "all_tokens"}:
            raise ValueError(f"unknown ReFT neutral_supervision {cfg.neutral_supervision!r}")
        if isinstance(cfg.lr, str):
            mode = cfg.lr.strip().lower()
            if mode not in {"tune", "from_gender_en", "auto"}:
                raise ValueError(
                    f"reft_r1.lr must be a positive float or 'tune'/'from_gender_en', got {cfg.lr!r}"
                )
        elif not isinstance(cfg.lr, (int, float)) or isinstance(cfg.lr, bool) or float(cfg.lr) <= 0:
            raise ValueError(f"reft_r1.lr must be a positive float, got {cfg.lr!r}")
        if smoke:
            cfg = replace(
                cfg,
                n_epochs=1,
                max_steps=2,
                max_positives=6 if cfg.max_positives is None else min(cfg.max_positives, 6),
                max_neutrals=6 if cfg.max_neutrals is None else min(cfg.max_neutrals, 6),
                max_rivals=6 if cfg.max_rivals is not None and cfg.max_rivals > 6 else cfg.max_rivals,
                max_length=min(cfg.max_length, 64),
            )
        return cfg


# ---------------------------------------------------------------------------
# 1. Mechanism
# ---------------------------------------------------------------------------
def scoring_token_mask(attention_mask: torch.Tensor, *, exclude_first: bool = True) -> torch.Tensor:
    """Bool ``(B, S)`` mask of the tokens ReFT-r1 may score and intervene on.

    Real tokens minus the first real token of each row (AxBench ``exclude_bos``: the first
    position of a causal LM carries a huge, content-free activation that would dominate the
    top-k).  One rule for every model, for left and right padding alike.  This is the ONLY
    place the exclusion is defined; the top-k / L1 / addition in training and the neutral
    detection all read it.
    """
    from gradiend.util.positions import first_real_token_positions

    real = attention_mask.bool()
    if not exclude_first or not bool(real.any()):
        return real
    first = first_real_token_positions(attention_mask, allow_empty=True)
    cols = torch.arange(real.shape[1], device=real.device)[None, :]
    return real & (cols != first[:, None])


def reft_latent(hidden: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """``ReLU(h . w)`` per token, shape ``(B, S)``, computed in float32."""
    return torch.relu(hidden.float() @ direction.float())


def _topk_selection(
    latent: torch.Tensor, token_mask: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padding-aware top-k: ``(values (B,K), selected (B,S) bool, k_eff (B,))``.

    ``k_eff = min(k, n_real_tokens)`` per row; padding is never selected.  Unused
    slots of ``values`` (rows with fewer than ``K`` real tokens) are zero.
    """
    mask = token_mask.bool()
    n_pos = latent.shape[-1]
    k_max = max(1, min(int(k), n_pos))
    masked = latent.masked_fill(~mask, float("-inf"))
    values, index = masked.topk(k_max, dim=-1)
    k_eff = mask.sum(dim=-1).clamp(max=int(k))
    valid = torch.arange(k_max, device=latent.device)[None, :] < k_eff[:, None]
    values = torch.where(valid, values, torch.zeros_like(values))
    selected = torch.zeros_like(mask).scatter_(1, index, valid)
    return values, selected, k_eff


def topk_mean_magnitude(latent: torch.Tensor, token_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Per-sequence mean of the (up to) ``k`` largest latents over real tokens, ``(B,)``."""
    values, _, k_eff = _topk_selection(latent, token_mask, k)
    return values.sum(dim=-1) / k_eff.clamp(min=1).to(values.dtype)


def non_topk_latent(latent: torch.Tensor, token_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Latents of the real tokens that are NOT in the top-k (zero elsewhere), ``(B, S)``."""
    _, selected, _ = _topk_selection(latent, token_mask, k)
    return latent * (~selected) * token_mask.to(latent.dtype)


def non_topk_l1(latent: torch.Tensor, token_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Scalar L1 term of AxBench's ``calculate_l1_losses`` (non-top-k branch).

    Masked sum of the non-top-k latents divided by the number of real tokens (the
    reference divides by ``mask.sum + eps`` -- top-k tokens included), batch mean.
    """
    nt = non_topk_latent(latent, token_mask, k)
    eps = torch.finfo(latent.dtype).eps
    counts = token_mask.bool().sum(dim=-1).to(latent.dtype)
    return (nt.sum(dim=-1) / (counts + eps)).mean()


def reft_intervene(
    hidden: torch.Tensor, direction: torch.Tensor, score_mask: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``h <- h + m * w`` at every scored position; returns ``(output, latent)``.

    ``score_mask`` is :func:`scoring_token_mask` of the batch (real tokens without the first
    one): top-k, addition and the returned latent are all restricted to it.
    """
    latent = reft_latent(hidden, direction) * score_mask.to(torch.float32)
    magnitude = topk_mean_magnitude(latent, score_mask, k)
    delta = magnitude[:, None, None] * direction.float()[None, None, :]
    delta = delta * score_mask.to(delta.dtype)[:, :, None]
    return (hidden + delta.to(hidden.dtype)), latent


def relu_projection(acts: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Detection score: ``ReLU(h . w)`` (a projection, not a cosine)."""
    a = np.asarray(acts, dtype=np.float64)
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[-1] != v.shape[0]:
        raise ValueError(f"act dim {a.shape[-1]} != direction dim {v.shape[0]}")
    return np.maximum(a @ v, 0.0)


@dataclass
class _HookRecord:
    latent: Optional[torch.Tensor] = None


@contextmanager
def reft_hook(
    model: nn.Module,
    module_name: str,
    direction: torch.Tensor,
    score_mask: torch.Tensor,
    topk: int,
) -> Iterator[_HookRecord]:
    """Forward hook applying the ReFT-r1 intervention to ``module_name``'s output.

    ``score_mask`` (``(B,S)``, :func:`scoring_token_mask` of the batch) must match the batch
    fed to ``model``.  The latent of the last forward pass is exposed on the yielded record
    (it carries the autograd graph to ``direction``).
    """
    from gradiend.model.modified import _first_tensor, _replace_first_tensor, _resolve_module

    module = _resolve_module(model, module_name)
    record = _HookRecord()

    def hook(_module: nn.Module, _args: Any, output: Any) -> Any:
        hidden = _first_tensor(output)
        new_hidden, record.latent = reft_intervene(hidden, direction, score_mask, topk)
        return _replace_first_tensor(output, new_hidden)

    handle = module.register_forward_hook(hook)
    try:
        yield record
    finally:
        handle.remove()


@contextmanager
def frozen_eval(model: nn.Module) -> Iterator[None]:
    """No grads on the LM's parameters and eval mode; both restored on exit."""
    flags = [(p, p.requires_grad) for p in model.parameters()]
    was_training = model.training
    for p, _ in flags:
        p.requires_grad_(False)
    model.eval()
    try:
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        model.train(was_training)


def set_unit_norm_(direction: nn.Parameter) -> None:
    """In place ``w <- w / (||w|| + eps)`` (``set_decoder_norm_to_unit_norm``)."""
    with torch.no_grad():
        eps = torch.finfo(direction.dtype).eps
        direction.data /= direction.data.norm() + eps


def remove_parallel_gradient_(direction: nn.Parameter) -> None:
    """Drop the gradient component parallel to ``w`` (``remove_gradient_parallel_to_decoder_directions``)."""
    with torch.no_grad():
        grad = direction.grad
        assert grad is not None, "no gradient on the ReFT-r1 direction"
        grad -= (grad @ direction.data) * direction.data


def lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean next-token CE over supervised tokens (HF shift); zero if none are supervised."""
    shift_labels = labels[:, 1:]
    supervised = shift_labels != -100
    if not bool(supervised.any()):
        return logits.sum() * 0.0
    # Select the supervised positions BEFORE the fp32 cast: a full (batch x seq x vocab)
    # fp32 copy OOMs on 128k-vocab models with long sentences (DeepSeek-8B, religion).
    picked = logits[:, :-1][supervised].float()
    return nn.functional.cross_entropy(picked, shift_labels[supervised])


def collate_items(items: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack equal-length 1-D items and crop all-padding columns (either side)."""
    batch = {k: torch.stack([it[k] for it in items]) for k in ("input_ids", "attention_mask", "labels")}
    real = batch["attention_mask"].bool().any(dim=0)
    if bool(real.any()):
        idx = torch.nonzero(real).flatten()
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        batch = {k: v[:, lo:hi] for k, v in batch.items()}
    return batch


@dataclass
class ReftTrainResult:
    direction: np.ndarray  # unit-norm, float64
    losses: List[float] = field(default_factory=list)
    lm_losses: List[float] = field(default_factory=list)
    l1_losses: List[float] = field(default_factory=list)
    n_steps: int = 0


def reft_train_step(
    model: nn.Module,
    module_name: str,
    direction: nn.Parameter,
    batch: Mapping[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    *,
    cfg: ReftR1Config,
    step: int,
    n_steps: int,
) -> Tuple[float, float, float]:
    """One optimisation step, in the reference's exact order.

    forward -> loss -> backward -> clip -> ``w`` to unit norm -> remove the gradient
    component parallel to ``w`` -> optimizer step -> scheduler step -> zero grad.
    """
    device = direction.device
    n_rows = int(batch["input_ids"].shape[0])
    # Gradient accumulation (``cfg.micro_batch_size``) reproduces the full-batch loss: the
    # LM term is a mean over supervised tokens and the L1 term a mean over rows, so each
    # micro-batch is weighted by its share of supervised tokens resp. rows.  With the
    # default (whole batch) both weights are exactly 1.
    n_sup = int((batch["labels"][:, 1:] != -100).sum())
    micro = int(cfg.micro_batch_size or n_rows)
    l1_coeff = (step / n_steps) * cfg.coeff_latent_l1_loss
    lm_total = l1_total = 0.0
    for lo in range(0, n_rows, micro):
        part = collate_items(
            [{k: batch[k][i] for k in ("input_ids", "attention_mask", "labels")}
             for i in range(lo, min(lo + micro, n_rows))]
        )
        input_ids = part["input_ids"].to(device)
        mask = part["attention_mask"].to(device)
        labels = part["labels"].to(device)
        score_mask = scoring_token_mask(mask)
        with reft_hook(model, module_name, direction, score_mask, cfg.topk) as rec:
            out = model(input_ids=input_ids, attention_mask=mask, use_cache=False)
        part_sup = int((labels[:, 1:] != -100).sum())
        lm = lm_loss(out.logits, labels) * (part_sup / n_sup if n_sup else 0.0)
        l1 = non_topk_l1(rec.latent, score_mask, cfg.topk) * (int(input_ids.shape[0]) / n_rows)
        (lm + l1_coeff * l1).backward()
        lm_total += float(lm.detach())
        l1_total += float(l1.detach())
        del out, rec
    torch.nn.utils.clip_grad_norm_([direction], cfg.grad_clip)
    set_unit_norm_(direction)
    remove_parallel_gradient_(direction)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return lm_total + l1_coeff * l1_total, lm_total, l1_total


def train_reft_direction(
    model: nn.Module,
    module_name: str,
    items: Sequence[Mapping[str, torch.Tensor]],
    cfg: ReftR1Config,
    *,
    hidden_size: Optional[int] = None,
) -> ReftTrainResult:
    """Learn one rank-1 direction at ``module_name`` on ``items``.

    ``items`` are dicts of equal-length 1-D tensors ``input_ids`` / ``attention_mask``
    / ``labels`` (``-100`` = unsupervised).  AdamW(lr, wd=0), linear decay to zero
    without warm-up over ``n_epochs * ceil(N / batch_size)`` steps, batches
    reshuffled each epoch from ``cfg.seed``.  The model is frozen for the duration.
    """
    if not items:
        raise ValueError("ReFT-r1 needs at least one training item")
    device = next(model.parameters()).device
    d = hidden_size
    if d is None:
        cfg_obj = getattr(model.config, "text_config", model.config)
        d = (
            getattr(cfg_obj, "hidden_size", None)
            or getattr(cfg_obj, "d_model", None)
            or getattr(cfg_obj, "dim", None)
            or getattr(cfg_obj, "n_embd", None)
        )
    if d is None:
        raise AttributeError(f"Could not determine hidden_size from model config {type(model.config)}")
    d = int(d)
    w = nn.Parameter(torch.full((d,), float(cfg.init_value), dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW([w], lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(items) / cfg.batch_size))
    if cfg.max_steps is not None:
        n_steps = int(cfg.max_steps)
        max_epochs = max(cfg.n_epochs, math.ceil(n_steps / steps_per_epoch))
    else:
        n_steps = cfg.n_epochs * steps_per_epoch
        max_epochs = cfg.n_epochs
    # transformers.get_scheduler("linear", warmup=0): lr * max(0, (N - t) / N)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: max(0.0, float(n_steps - t) / float(max(1, n_steps)))
    )
    gen = torch.Generator().manual_seed(int(cfg.seed))
    result = ReftTrainResult(direction=np.zeros(d))
    step = 0
    with frozen_eval(model):
        for _epoch in range(max_epochs):
            if step >= n_steps:
                break
            order = torch.randperm(len(items), generator=gen).tolist()
            for start in range(0, len(order), cfg.batch_size):
                if step >= n_steps:
                    break
                batch = collate_items([items[i] for i in order[start : start + cfg.batch_size]])
                total, lm, l1 = reft_train_step(
                    model, module_name, w, batch, optimizer, scheduler,
                    cfg=cfg, step=step, n_steps=n_steps,
                )
                result.losses.append(total)
                result.lm_losses.append(lm)
                result.l1_losses.append(l1)
                step += 1
    set_unit_norm_(w)
    result.direction = w.detach().double().cpu().numpy()
    result.n_steps = step
    return result


# ---------------------------------------------------------------------------
# 2. Policy: canonical items, which rows train which class
# ---------------------------------------------------------------------------
def canonical_prediction_item(
    tokenizer: Any,
    template: str,
    target: str,
    *,
    max_length: int,
    mask_placeholder: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """The ONE item builder for ReFT-r1 training AND detection.

    ``prefix`` = the template text before its first mask placeholder, tokenized WITH special
    tokens after ``rstrip()`` (the target carries its own leading space); the target ids are
    the package's canonical label ids (:func:`decoder_only_label_token_ids`, leading-space
    variant, all ids).  Item = prefix ids + target ids, left-truncated to ``max_length`` (the
    target is always kept), right padded with an explicit attention mask.  ``prediction_mask``
    marks the target span and ``labels`` carry the target ids there (``-100`` elsewhere).

    The package's own fill splices the target without the space (``"seriously.he"``), whose
    base loss is ~12 instead of ~4; do not use it for anything that supervises the target.
    """
    from gradiend.trainer.text.prediction.dataset import (
        DEFAULT_DATASET_MASK_PLACEHOLDER,
        decoder_only_label_token_ids,
        require_mask_placeholder,
    )

    placeholder = str(mask_placeholder or DEFAULT_DATASET_MASK_PLACEHOLDER)
    template = require_mask_placeholder(str(template), placeholder)
    prefix = template.split(placeholder, 1)[0]
    target_ids = [int(i) for i in decoder_only_label_token_ids(tokenizer, target)]
    if not target_ids:
        raise ValueError(f"Could not tokenize prediction target {target!r}.")
    if len(target_ids) > int(max_length):
        raise ValueError(f"target {target!r} needs {len(target_ids)} tokens > max_length={max_length}")
    prefix_ids = [int(i) for i in tokenizer(prefix.rstrip())["input_ids"]]
    keep = int(max_length) - len(target_ids)
    prefix_ids = prefix_ids[len(prefix_ids) - keep :] if len(prefix_ids) > keep else prefix_ids
    ids = prefix_ids + target_ids
    n, n_prefix = len(ids), len(prefix_ids)
    pad = int(max_length) - n
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
    input_ids = torch.tensor(ids + [pad_id] * pad, dtype=torch.long)
    attention = torch.tensor([1] * n + [0] * pad, dtype=torch.long)
    span = torch.zeros(int(max_length), dtype=torch.bool)
    span[n_prefix:n] = True
    labels = torch.where(span, input_ids, torch.full_like(input_ids, -100))
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "prediction_mask": span,
        "labels": labels,
    }


def has_generating_position(item: Mapping[str, torch.Tensor]) -> bool:
    """True iff something precedes the target (an empty prefix has nothing to predict it from)."""
    return int(torch.nonzero(item["prediction_mask"]).flatten()[0]) > 0


def canonical_fill_batch(
    tokenizer: Any, templates: Sequence[str], targets: Sequence[str], *, max_length: int
) -> Dict[str, torch.Tensor]:
    """Detection inputs: stacked canonical items (a drop-in for CAA's template fill)."""
    items = [
        canonical_prediction_item(tokenizer, t, y, max_length=int(max_length))
        for t, y in zip(templates, targets)
    ]
    return {k: torch.stack([it[k] for it in items]) for k in ("input_ids", "attention_mask", "prediction_mask")}


def row_target(label_tokens: Mapping[str, str], cls: str, row_label: str) -> str:
    """The word a row is filled with: the class token if configured, else the row's own label.

    Same rule as CAA's fill (``label_tokens.get(class, row label)``); tasks without
    ``causal.label_tokens`` (RAVEL, emotion) use each row's own answer word.
    """
    return str(label_tokens.get(str(cls), row_label))


def positive_rows(df: pd.DataFrame, cls: str, *, max_rows: Optional[int], seed: int = 0) -> pd.DataFrame:
    """``max_rows`` rows of class ``cls``, sampled with ``seed`` (deterministic).

    A sample, not the first rows: data files are often grouped by answer word (emotion has
    50 consecutive rows per adjective), so the head would cover one or two words only.
    ``max_rows=None`` uses all available rows of class ``cls``.
    """
    rows = df.loc[df["label_class"].astype(str) == str(cls)]
    if rows.empty:
        return rows
    if max_rows is None:
        n = len(rows)
    else:
        n = min(len(rows), max(1, int(max_rows)))
    return rows.sample(n=n, random_state=int(seed)).reset_index(drop=True)


def lm_items_from_texts(
    tokenizer: Any, texts: Sequence[str], *, max_length: int,
    supervision: str = "single_token", seed: int = 0,
) -> List[Dict[str, torch.Tensor]]:
    """Neutral examples with matched one-token supervision or legacy full-text loss.

    Single-token targets have an intervention-eligible generating predecessor and exclude tokenizer
    special tokens. Future tokens are removed from the context before training.
    """
    if supervision not in {"single_token", "all_tokens"}:
        raise ValueError(f"unknown neutral supervision {supervision!r}")
    enc = tokenizer(
        list(texts), padding="max_length", truncation=True,
        max_length=int(max_length), return_tensors="pt",
    )
    items = []
    rng = np.random.default_rng(int(seed))
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    for row_index, (ids, mask) in enumerate(zip(enc["input_ids"], enc["attention_mask"])):
        if supervision == "single_token":
            valid = mask.bool().clone()
            valid[0] = False
            generating_mask = scoring_token_mask(mask.unsqueeze(0))[0]
            valid[1:] &= generating_mask[:-1]
            for token_id in special_ids:
                valid &= ids != int(token_id)
            candidates = torch.nonzero(valid).flatten().cpu().numpy()
            if not len(candidates):
                raise ValueError(f"ReFT neutral row {row_index} has no valid non-special target with an intervention-eligible predecessor")
            target = int(rng.choice(candidates))
            ids, mask = ids.clone(), mask.clone()
            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                raise ValueError("ReFT single-token neutral supervision requires a pad_token_id")
            ids[target + 1:] = int(pad_id)
            mask[target + 1:] = 0
            labels = torch.full_like(ids, -100)
            labels[target] = ids[target]
        else:
            labels = torch.where(mask.bool(), ids, torch.full_like(ids, -100))
        items.append(
            {
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
            }
        )
    return items


@dataclass(frozen=True)
class ClassTrainingSet:
    items: List[Dict[str, torch.Tensor]]
    n_positive: int
    n_neutral: int
    n_skipped_empty_prefix: int
    n_rival: int = 0


def class_training_items(
    tokenizer: Any,
    df: pd.DataFrame,
    cls: str,
    label_tokens: Mapping[str, str],
    neutral_texts: Sequence[str],
    cfg: ReftR1Config,
    *,
    rival_classes: Optional[Sequence[str]] = None,
) -> ClassTrainingSet:
    """Training items of one class: its canonical positives + optional rival negatives + neutral negatives.

    Positives and neutral examples use matched single-target LM supervision.
    Neutral full-text LM supervision remains an explicit legacy comparison.
    Positives whose target is the first word have no generating position and are
    skipped (counted and logged).
    """
    pos = positive_rows(df, cls, max_rows=cfg.max_positives, seed=cfg.seed)
    neutrals = list(neutral_texts)
    if cfg.max_neutrals is not None:
        neutrals = neutrals[: int(cfg.max_neutrals)]
    if pos.empty:
        raise ValueError(f"ReFT-r1: no training rows for class {cls!r}")
    if cfg.max_neutrals != 0 and not neutrals:
        raise ValueError("ReFT-r1 neutral training was requested but no TRAIN texts are available")
    built = [
        canonical_prediction_item(
            tokenizer, str(t), row_target(label_tokens, str(cls), row_label), max_length=cfg.max_length
        )
        for t, row_label in zip(pos["masked"].astype(str), pos["label"].astype(str))
    ]
    items = [it for it in built if has_generating_position(it)]
    skipped = len(built) - len(items)
    if skipped:
        print(f"  ReFT-r1 [{cls}]: skipped {skipped}/{len(built)} positives with an empty prefix", flush=True)
    if not items:
        raise ValueError(f"ReFT-r1: every positive of class {cls!r} has an empty prefix")
    n_pos = len(items)

    rival_items: List[Dict[str, torch.Tensor]] = []
    if cfg.rival_negatives:
        rcs = list(rival_classes) if rival_classes is not None else sorted(
            {str(c) for c in df["label_class"].unique() if str(c) != str(cls)}
        )
        if not rcs:
            raise ValueError(f"ReFT-r1: rival training requested but no rivals exist for {cls!r}")
        if rcs:
            total_rival_target = n_pos if cfg.max_rivals is None else int(cfg.max_rivals)
            n_rc = len(rcs)
            for i, rc in enumerate(rcs):
                quota = total_rival_target // n_rc + (1 if i < (total_rival_target % n_rc) else 0)
                if quota <= 0:
                    continue
                rc_rows = positive_rows(df, rc, max_rows=quota, seed=cfg.seed)
                rc_built = [
                    canonical_prediction_item(
                        tokenizer,
                        str(t),
                        row_target(label_tokens, str(rc), row_label),
                        max_length=cfg.max_length,
                    )
                    for t, row_label in zip(rc_rows["masked"].astype(str), rc_rows["label"].astype(str))
                ]
                rc_valid = [it for it in rc_built if has_generating_position(it)]
                rival_items.extend(rc_valid)

        if len(rival_items) != total_rival_target:
            raise ValueError(
                f"ReFT-r1: requested {total_rival_target} valid rival rows for {cls!r}, "
                f"found {len(rival_items)}; cannot construct the balanced training set"
            )

    items += rival_items
    if neutrals:
        items += lm_items_from_texts(
            tokenizer, neutrals, max_length=cfg.max_length,
            supervision=cfg.neutral_supervision, seed=cfg.seed,
        )
    return ClassTrainingSet(items, n_pos, len(neutrals), skipped, n_rival=len(rival_items))


# ---------------------------------------------------------------------------
# 3. Integration: fit all (class, layer) directions, score through CAA's engine
# ---------------------------------------------------------------------------
def reft_encoder_id(cls: str, *, part: Optional[str] = None, backend: str = REFT_BACKEND) -> str:
    """``reft_r1:C`` (concat), ``reft_r1:C:all`` (mean over layers), or ``reft_r1:C:L3`` (per-layer)."""
    if part is None or part == "":
        return f"{backend}:{cls}"
    return f"{backend}:{cls}:{part}"


def id_fn_for(backend: str):
    """``caa_eval.encode_caa_scores``-compatible id function for ``backend``."""

    def _id(cls: str, *, policy: str, part: Optional[str] = None, pair: Optional[Sequence[str]] = None) -> str:
        if pair is not None:
            raise ValueError("ReFT-r1 is one-pole only; got a pair contrast")
        if part is not None and part != "all" and not (str(part).startswith("L") and str(part)[1:].isdigit()):
            raise ValueError(f"ReFT-r1 part must be None, 'all', or 'L<n>'; got {part!r}")
        return reft_encoder_id(cls, part=part, backend=backend)

    return _id


def fit_reft_vectors(
    model: nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    *,
    target_classes: Sequence[str],
    layers: Sequence[int],
    hf_resid_template: str,
    label_tokens: Mapping[str, str],
    cfg: ReftR1Config,
    neutral_texts: Sequence[str],
    output_dir: Optional[Any] = None,
    train_split: str = "train",
):
    """Fit one direction per (class, layer); returns a ``CaaVectors`` of one-pole contrasts."""
    from caa_eval import CaaVectors, _subset_df, contrast_definitions, normalize_vec

    classes = [str(c) for c in target_classes]
    if len(classes) < 2:
        raise ValueError("ReFT-r1 requires at least two target classes")
    train_df = _subset_df(df, train_split, None)
    if train_df.empty:
        raise ValueError(f"No rows for ReFT-r1 train split={train_split!r}")
    layers_t = tuple(int(L) for L in layers)
    module_by_layer = {L: str(hf_resid_template).format(layer=L) for L in layers_t}
    vecs = CaaVectors(policy="prediction", layers=layers_t, module_by_layer=dict(module_by_layer))
    for contrast in contrast_definitions(classes, include_pair=False, include_one_pole=True):
        train = class_training_items(
            tokenizer, train_df, contrast.target_class, label_tokens, neutral_texts, cfg,
            rival_classes=contrast.rival_classes,
        )
        by_layer: Dict[int, np.ndarray] = {}
        for L in layers_t:
            try:
                from study.progress import write_pipeline_progress

                write_pipeline_progress(output_dir, stage="reft_fit", policy=contrast.vector_key, layer=L)
            except Exception:
                pass
            res = train_reft_direction(model, module_by_layer[L], train.items, cfg)
            print(
                f"  ReFT-r1 fit {contrast.vector_key} L{L}: {res.n_steps} steps "
                f"({train.n_positive} pos"
                + (f" + {train.n_rival} rival" if train.n_rival else "")
                + f" + {train.n_neutral} neutral), "
                f"loss {res.losses[0]:.4f} -> {res.losses[-1]:.4f}",
                flush=True,
            )
            by_layer[L] = res.direction
        vecs.by_layer[contrast.vector_key] = by_layer
        vecs.by_concat[contrast.vector_key] = normalize_vec(
            np.concatenate([by_layer[L] for L in layers_t], axis=0)
        )
        vecs.contrast_meta[contrast.vector_key] = {
            "target_class": contrast.target_class,
            "rival_classes": list(contrast.rival_classes),
            "ablation": contrast.ablation,
            "pair": None,
            "n_positive": train.n_positive,
            "n_rival": train.n_rival,
            "n_skipped_empty_prefix": train.n_skipped_empty_prefix,
        }
    return vecs


def vectors_payload(vecs: Any) -> Dict[str, Any]:
    """JSON-friendly serialisation (same schema as CAA's per-policy payload)."""
    return {
        "layers": list(vecs.layers),
        "module_by_layer": {str(k): v for k, v in vecs.module_by_layer.items()},
        "by_layer": {
            key: {str(L): vecs.by_layer[key][L].tolist() for L in vecs.layers}
            for key in vecs.by_layer
        },
        "by_concat": {
            key: vecs.by_concat[key].tolist() for key in vecs.by_concat
        },
        "contrast_meta": vecs.contrast_meta,
    }


def load_reft_vectors_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """``{backend: CaaVectors}`` from ``raw.reft_r1.vectors`` (policy forced to ``prediction``)."""
    from caa_eval import load_caa_vectors_payload, normalize_vec

    loaded = load_caa_vectors_payload(payload)
    out = {b: replace(v, policy="prediction") for b, v in loaded.items()}
    for b, v in out.items():
        if v.layers:
            for key, layer_map in v.by_layer.items():
                if key not in v.by_concat or v.by_concat[key].size == 0:
                    v.by_concat[key] = normalize_vec(
                        np.concatenate([layer_map[int(L)] for L in v.layers], axis=0)
                    )
    return out


def encode_reft_scores(
    model: nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    neutral_df: pd.DataFrame,
    vectors: Any,
    *,
    backend: str = REFT_BACKEND,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Detection readouts ``ReLU(h . w)`` per (class, layer) via the shared CAA engine.

    Labeled rows are the SAME canonical items the directions were trained on; the first real
    token of each neutral text is not scored (the training rule, :func:`scoring_token_mask`).
    """
    from caa_eval import encode_caa_scores

    return encode_caa_scores(
        model, tokenizer, df, neutral_df, vectors,
        score_fn=relu_projection, score_name="relu_projection", backend=backend,
        id_fn=id_fn_for(backend), aggregates=True,
        labeled_batch_fn=canonical_fill_batch, neutral_token_mask_fn=scoring_token_mask,
        **kwargs,
    )


def run_reft_study(
    model: nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    neutral_df: pd.DataFrame,
    *,
    target_classes: Sequence[str],
    layers: Sequence[int],
    hf_resid_template: str,
    label_tokens: Mapping[str, str],
    cfg: ReftR1Config,
    neutral_train_texts: Sequence[str],
    max_eval: Optional[int] = None,
    max_neutral: Optional[int] = None,
    batch_size: int = 8,
    n_bootstrap: int = 100,
    excluded_words: Optional[Sequence[str]] = None,
    output_dir: Optional[Any] = None,
    prior_vectors_payload: Optional[Mapping[str, Any]] = None,
    prior_val_readouts: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fit (or reload) the directions and encode them; mirrors ``run_caa_study``.

    ``prior_vectors_payload`` / ``prior_val_readouts`` (test-only migration): stored
    directions and validation readouts of an earlier run (same protocol version, checked by
    the caller) over the same layers.  Otherwise the directions are refit in full.
    """
    from cost_timer import cost_timer

    layers_t = tuple(int(L) for L in layers)
    backend = REFT_BACKEND
    loaded = load_reft_vectors_payload(prior_vectors_payload) if prior_vectors_payload else {}
    vecs = loaded.get(backend)
    reused = vecs is not None and tuple(vecs.layers) == layers_t
    if reused:
        print(f"  ReFT-r1: reusing stored directions; fit skipped", flush=True)
    else:
        with cost_timer("reft_fit", phase="feature_select", backend=backend, ledger_unit="reft_sweep"):
            vecs = fit_reft_vectors(
                model, tokenizer, df,
                target_classes=target_classes, layers=layers_t,
                hf_resid_template=hf_resid_template, label_tokens=label_tokens, cfg=cfg,
                neutral_texts=neutral_train_texts, output_dir=output_dir,
            )
    print("  ReFT-r1 encode ...", flush=True)
    with cost_timer("reft_encode", phase="encode", backend=backend, ledger_unit="reft_sweep"):
        enc = encode_reft_scores(
            model, tokenizer, df, neutral_df, vecs,
            backend=backend, target_classes=target_classes,
            max_eval=max_eval, max_neutral=max_neutral, batch_size=batch_size,
            n_bootstrap=n_bootstrap, label_tokens=label_tokens,
            excluded_words=excluded_words, max_length=cfg.max_length,
            prior_val_readouts=prior_val_readouts if reused else None,
        )
    return {
        "method_metrics": enc.get("method_metrics") or {},
        "encode_meta": {k: v for k, v in enc.items() if k != "method_metrics"},
        "vectors": {backend: vectors_payload(vecs)},
        "layers": list(layers_t),
        "backends": [backend],
        "pole_regimes": ["one_pole"],
        "protocol_version": REFT_R1_PROTOCOL_VERSION,
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
    }
