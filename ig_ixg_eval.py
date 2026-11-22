"""Targeted attribution baselines (AxBench IG/IxG and Contrastive LM Attribution Directions).

Implements two clean baseline families at the CAA-selected physical single layer L*:
1. Faithful AxBench (`ixg_axbench`, `ig_axbench`): detection-only baseline matching
   pinned AxBench `41c83325` (`LMClassification` head over final-layer last-token
   hidden state + unsigned L1 input-times-gradient / integrated-gradients reduced
   by max over non-prefix non-pad tokens, evaluated via frozen validation-to-test
   decision rules).
2. Contrastive LM Attribution Directions (`ixg_dir`, `ig_dir`): unit-normalized
   contrastive residual attribution directions extracted from per-row causal LM
   loss gradients at generating token positions, supporting both Detection
   (cosine scoring) and Causal Intervention (single-layer activation steering via
   `study.stages.causal.run_causal_stage` with `backend="caga"`).
"""

from __future__ import annotations

import copy
import gc
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from study.config import ROOT, StudyConfig

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from study.tasks import TaskBundle

AXBENCH_DEFAULT_LR = 4e-4
AXBENCH_DEFAULT_WEIGHT_DECAY = 2e-4
AXBENCH_DEFAULT_EPOCHS = 24
AXBENCH_DEFAULT_BATCH_SIZE = 18
AXBENCH_DEFAULT_GRAD_ACCUM = 2
AXBENCH_DEFAULT_DROPOUT = 0.3
AXBENCH_BASELINE_SAMPLE_SIZE = 1000


def _split_mask(series: pd.Series, split: str) -> pd.Series:
    want = str(split)
    vals = series.astype(str)
    if want == "validation":
        return vals.isin(["validation", "val"])
    return vals == want


def resolve_caa_single_layer(
    model: str,
    task: str,
    regime: str,
    cls: Optional[str] = None,
    *,
    root: Path = ROOT,
) -> Tuple[int, str]:
    """Resolve CAA best single layer L* from layer selection tables.

    Checks ``layer_selection_decisions.csv`` first when ``choice`` is
    ``single layer`` (ignoring ``all layers``), then falls back to
    ``layer_selection_long.csv`` with ``selection_view == "best_single_layer"``.
    Raises ``RuntimeError`` when no integer layer can be resolved.
    """
    pole = "one_pole" if regime == "one_pole" else "two_pole"
    if cls is not None and str(cls).strip() in ("", "-", "none"):
        cls = None
    decisions_path = root / "analysis" / "tables" / "layer_selection" / "layer_selection_decisions.csv"
    long_path = root / "analysis" / "tables" / "layer_selection" / "layer_selection_long.csv"

    def _extract_from_decisions(df_sub: pd.DataFrame) -> List[int]:
        if df_sub.empty:
            return []
        if regime == "one_pole" and cls is not None:
            cls_tag = f":{cls}:"
            mask_dk = (
                df_sub["decision_key"].astype(str).str.contains(cls_tag, regex=False)
                if "decision_key" in df_sub.columns
                else pd.Series(False, index=df_sub.index)
            )
            mask_sm = (
                df_sub["selected_method"].astype(str).str.contains(cls_tag, regex=False)
                if "selected_method" in df_sub.columns
                else pd.Series(False, index=df_sub.index)
            )
            df_sub = df_sub[mask_dk | mask_sm]
            if df_sub.empty:
                return []
        found: List[int] = []
        for _, row in df_sub.iterrows():
            sm = str(row.get("selected_method", ""))
            for match in re.findall(r":L(\d+)(?:_|$)", sm):
                val = int(match)
                if val not in found:
                    found.append(val)
        return found

    def _extract_from_long(df_sub: pd.DataFrame) -> List[int]:
        if df_sub.empty:
            return []
        found: List[int] = []
        for _, row in df_sub.iterrows():
            tokens = [t.strip() for t in str(row.get("source_methods", "")).split(",") if t.strip()]
            if regime == "one_pole" and cls is not None:
                cls_tag = f":{cls}:"
                tokens = [t for t in tokens if cls_tag in t]
            for tok in tokens:
                for match in re.findall(r":L(\d+)(?:_|$)", tok):
                    val = int(match)
                    if val not in found:
                        found.append(val)
        return found

    if decisions_path.is_file():
        dec = pd.read_csv(decisions_path)
        sub = dec[
            (dec["backend"].astype(str) == "caa")
            & (dec["model"].astype(str) == str(model))
            & (dec["task"].astype(str) == str(task))
            & (dec["pole"].astype(str) == pole)
        ]
        if "choice" in sub.columns:
            sub = sub[sub["choice"].astype(str).str.strip().str.lower() == "single layer"]
        layers = _extract_from_decisions(sub)
        if layers:
            return layers[0], "decisions"

    if not long_path.is_file():
        raise RuntimeError(
            f"Missing {long_path}; cannot resolve CAA single layer for "
            f"model={model!r}, task={task!r}, regime={regime!r}, cls={cls!r}"
        )

    long_df = pd.read_csv(long_path)
    sub_long = long_df[
        (long_df["backend"].astype(str) == "caa")
        & (long_df["model"].astype(str) == str(model))
        & (long_df["task"].astype(str) == str(task))
        & (long_df["pole"].astype(str) == pole)
    ]
    if "selection_view" in sub_long.columns:
        sub_long = sub_long[sub_long["selection_view"].astype(str) == "best_single_layer"]
    layers_long = _extract_from_long(sub_long)
    if not layers_long:
        raise RuntimeError(
            f"Could not resolve CAA best single layer for model={model!r}, "
            f"task={task!r}, regime={regime!r}, cls={cls!r} in {decisions_path} or {long_path}"
        )
    return layers_long[0], "long:best_single_layer"


def _make_axbench_classifier_head_cls() -> Any:
    """Define and cache ``AxBenchLMClassifierHead`` lazily to keep pure-CPU imports torch-free."""
    cached = globals().get("_AXBENCH_HEAD_CLS")
    if cached is not None:
        return cached

    import torch
    import torch.nn as nn

    class AxBenchLMClassifierHead(nn.Module):
        """Classifier head matching pinned upstream AxBench ``LMClassification`` (41c83325)."""

        def __init__(self, hidden_size: int, dropout: float = AXBENCH_DEFAULT_DROPOUT) -> None:
            super().__init__()
            self.dropout = nn.Dropout(float(dropout))
            mid = max(1, int(hidden_size) // 2)
            self.proj1 = nn.Linear(int(hidden_size), mid)
            self.relu = nn.ReLU()
            self.proj2 = nn.Linear(mid, 2)
            self.softmax = nn.Softmax(dim=-1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            x = self.dropout(inputs)
            x = self.relu(self.proj1(x))
            x = self.dropout(x)
            return self.softmax(self.proj2(x))

    globals()["_AXBENCH_HEAD_CLS"] = AxBenchLMClassifierHead
    globals()["AxBenchLMClassifierHead"] = AxBenchLMClassifierHead
    return AxBenchLMClassifierHead


def __getattr__(name: str) -> Any:
    if name == "AxBenchLMClassifierHead":
        return _make_axbench_classifier_head_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_residual_module(
    base_model: Any,
    layer: int,
    hf_resid_template: str,
) -> Tuple[str, Any]:
    """Resolve physical residual-stream module at ``layer`` from config template."""
    from gradiend.model.modified import _resolve_module

    tmpl = str(hf_resid_template or "").strip()
    if not tmpl:
        raise ValueError("hf_resid_template must be a non-empty string")
    module_name = tmpl.format(layer=int(layer))
    module = _resolve_module(base_model, module_name)
    return module_name, module


def avg_embedding_baseline(
    base_model: Any,
    *,
    sample_size: int = AXBENCH_BASELINE_SAMPLE_SIZE,
    seed: int = 0,
) -> "torch.Tensor":
    """Seeded mean over randomly sampled vocabulary embeddings -> ``(1, 1, hidden_size)``."""
    import torch

    emb_layer = base_model.get_input_embeddings()
    if emb_layer is None or getattr(emb_layer, "weight", None) is None:
        raise RuntimeError("Base model has no input embedding weight")
    weight = emb_layer.weight.detach()
    vocab_size = int(weight.shape[0])
    n = min(int(sample_size), vocab_size)
    if n < 1:
        raise ValueError(f"Expected positive vocabulary/sample size, got n={n}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randperm(vocab_size, generator=gen)[:n].to(weight.device)
    return weight[idx].mean(dim=0, keepdim=True).unsqueeze(0).contiguous()


@contextmanager
def _frozen_no_cache(base_model: Any):
    """Freeze parameters, switch to eval mode, and disable KV caching cleanly."""
    prev_requires: List[Tuple[Any, bool]] = []
    for param in base_model.parameters():
        prev_requires.append((param, bool(param.requires_grad)))
        param.requires_grad_(False)
    was_training = bool(base_model.training)
    base_model.eval()
    cfg = getattr(base_model, "config", None)
    had_use_cache = cfg is not None and hasattr(cfg, "use_cache")
    prev_use_cache = getattr(cfg, "use_cache", None) if had_use_cache else None
    if had_use_cache:
        cfg.use_cache = False
    try:
        yield
    finally:
        if had_use_cache:
            cfg.use_cache = prev_use_cache
        base_model.train(was_training)
        for param, req in prev_requires:
            param.requires_grad_(req)


def _model_device(model: Any) -> "torch.device":
    import torch

    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def _capture_residual_activation(
    base_model: Any,
    resid_module: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
) -> "torch.Tensor":
    """Run one ``no_grad`` forward pass capturing detached residual activation at L*."""
    import torch
    from gradiend.util.hook_outputs import first_tensor

    captured: List[torch.Tensor] = []

    def _hook(_mod: Any, _inputs: Any, output: Any) -> Any:
        tensor = first_tensor(output)
        if not torch.is_tensor(tensor):
            raise RuntimeError(f"Expected Tensor from residual module, got {type(output).__name__}")
        captured.append(tensor.detach())
        return output

    handle = resid_module.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(f"Expected 1 residual hook capture, got {len(captured)}")
    return captured[0]


def _forward_with_residual_override(
    base_model: Any,
    resid_module: Any,
    replacement: "torch.Tensor",
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    *,
    output_hidden_states: bool = False,
) -> Any:
    """Forward pass replacing the residual output at L* with ``replacement``."""
    from gradiend.util.hook_outputs import replace_first_tensor

    def _hook(_mod: Any, _inputs: Any, output: Any) -> Any:
        return replace_first_tensor(output, replacement)

    handle = resid_module.register_forward_hook(_hook)
    try:
        return base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
        )
    finally:
        handle.remove()


def _pad_1d_tensors(
    seqs: Sequence["torch.Tensor"],
    pad_value: int,
    *,
    padding_side: str = "right",
) -> "torch.Tensor":
    import torch

    if not seqs:
        raise ValueError("Cannot pad empty tensor sequence")
    max_len = max(int(s.numel()) for s in seqs)
    dtype = seqs[0].dtype
    out = torch.full((len(seqs), max_len), int(pad_value), dtype=dtype)
    left = str(padding_side) == "left"
    for idx, seq in enumerate(seqs):
        s = seq.reshape(-1)
        length = int(s.numel())
        if left:
            out[idx, max_len - length :] = s
        else:
            out[idx, :length] = s
    return out


def _batch_items(
    items: Sequence[Mapping[str, "torch.Tensor"]],
    *,
    pad_token_id: int,
    padding_side: str,
    device: "torch.device",
) -> Dict[str, "torch.Tensor"]:
    input_ids = _pad_1d_tensors(
        [item["input_ids"] for item in items], pad_value=pad_token_id, padding_side=padding_side
    )
    attention_mask = _pad_1d_tensors(
        [item["attention_mask"] for item in items], pad_value=0, padding_side=padding_side
    )
    labels = (
        _pad_1d_tensors(
            [item["labels"] for item in items], pad_value=-100, padding_side=padding_side
        )
        if all("labels" in it for it in items)
        else None
    )
    # Trim batch-wide pure-pad columns (right tail when right-padded; left prefix when left-padded).
    if bool(attention_mask.any()):
        real_cols = attention_mask.any(dim=0).nonzero(as_tuple=False).reshape(-1)
        if str(padding_side) == "left":
            first_real = int(real_cols[0].item())
            if first_real > 0:
                input_ids = input_ids[:, first_real:]
                attention_mask = attention_mask[:, first_real:]
                if labels is not None:
                    labels = labels[:, first_real:]
        else:
            last_real = int(real_cols[-1].item()) + 1
            if last_real < input_ids.shape[1]:
                input_ids = input_ids[:, :last_real]
                attention_mask = attention_mask[:, :last_real]
                if labels is not None:
                    labels = labels[:, :last_real]

    out: Dict[str, Any] = {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }
    if labels is not None:
        out["labels"] = labels.to(device)
    return out


def _ensure_pad_token_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return int(eos_id)
    return 0


def _extract_last_hidden_from_batches(
    base_model: Any,
    batches: Sequence[Dict[str, "torch.Tensor"]],
) -> "torch.Tensor":
    """Extract frozen final-layer last-real-token representations for tokenized batches."""
    import torch
    from gradiend.util.positions import last_real_token_positions

    feats: List[torch.Tensor] = []
    with _frozen_no_cache(base_model):
        with torch.no_grad():
            for batch in batches:
                ids = batch["input_ids"]
                mask = batch["attention_mask"]
                out = base_model(
                    input_ids=ids,
                    attention_mask=mask,
                    output_hidden_states=True,
                )
                h_last_layer = out.hidden_states[-1]
                pos = last_real_token_positions(mask, allow_empty=True).to(h_last_layer.device)
                bsz = ids.shape[0]
                vec = h_last_layer[torch.arange(bsz, device=h_last_layer.device), pos]
                feats.append(vec.detach().float().cpu())
    return torch.cat(feats, dim=0)


def _filled_items_from_df(
    df: pd.DataFrame,
    cls: str,
    *,
    tokenizer: Any,
    mask_placeholder: str,
    max_length: int,
    label_tokens: Mapping[str, str],
    max_rows: Optional[int],
    seed: int = 0,
) -> List[Dict[str, "torch.Tensor"]]:
    """Build canonical filled prediction items for class ``cls`` from ``df``."""
    from reft_eval import canonical_prediction_item, positive_rows, row_target

    sub = positive_rows(df, cls, max_rows=max_rows, seed=seed)
    items: List[Dict[str, Any]] = []
    for _, row in sub.iterrows():
        tmpl = str(row["masked"])
        raw_lbl = str(row["label"]) if "label" in row else str(row.get(cls, cls))
        target = row_target(label_tokens, cls, raw_lbl)
        item = canonical_prediction_item(
            tokenizer,
            tmpl,
            target,
            max_length=int(max_length),
            mask_placeholder=mask_placeholder,
        )
        items.append(item)
    return items


def _neutral_token_items(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    max_length: int,
) -> List[Dict[str, "torch.Tensor"]]:
    """Tokenize neutral strings cleanly with padding metadata preserved per row."""
    import torch

    if not texts:
        return []
    enc = tokenizer(
        list(texts),
        padding=False,
        truncation=True,
        max_length=int(max_length),
    )
    items: List[Dict[str, torch.Tensor]] = []
    for ids, mask in zip(enc["input_ids"], enc["attention_mask"]):
        if not ids or not any(mask):
            continue
        items.append(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        )
    return items


def train_axbench_classifier(
    base_model: Any,
    tokenizer: Any,
    pos_items: Sequence[Mapping[str, "torch.Tensor"]],
    neg_items: Sequence[Mapping[str, "torch.Tensor"]],
    *,
    seed: int = 0,
    lr: float = AXBENCH_DEFAULT_LR,
    weight_decay: float = AXBENCH_DEFAULT_WEIGHT_DECAY,
    n_epochs: int = AXBENCH_DEFAULT_EPOCHS,
    batch_size: int = AXBENCH_DEFAULT_BATCH_SIZE,
    grad_accum: int = AXBENCH_DEFAULT_GRAD_ACCUM,
    dropout: float = AXBENCH_DEFAULT_DROPOUT,
) -> Tuple[Any, Dict[str, Any]]:
    """Train ``AxBenchLMClassifierHead`` matching upstream AxBench ``41c83325``."""
    import torch
    import torch.nn as nn

    if not pos_items or not neg_items:
        raise RuntimeError(
            f"AxBench classifier needs non-empty positive and negative sets "
            f"(got pos={len(pos_items)}, neg={len(neg_items)})"
        )
    head_cls = _make_axbench_classifier_head_cls()
    device = _model_device(base_model)
    pad_id = _ensure_pad_token_id(tokenizer)
    padding_side = str(getattr(tokenizer, "padding_side", "right"))

    all_items: List[Mapping[str, torch.Tensor]] = list(pos_items) + list(neg_items)
    labels_all = torch.cat(
        [
            torch.ones(len(pos_items), dtype=torch.long),
            torch.zeros(len(neg_items), dtype=torch.long),
        ]
    )
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(all_items), int(batch_size)):
        batches.append(
            _batch_items(
                all_items[start : start + int(batch_size)],
                pad_token_id=pad_id,
                padding_side=padding_side,
                device=device,
            )
        )
    features = _extract_last_hidden_from_batches(base_model, batches).to(device)
    labels_dev = labels_all.to(device)
    hidden_size = int(features.shape[-1])

    torch.manual_seed(int(seed))
    clf = head_cls(hidden_size=hidden_size, dropout=dropout).to(
        device=device, dtype=torch.float32
    )
    clf.train()

    n_total = int(features.shape[0])
    bsz = max(1, min(int(batch_size), n_total))
    accum = max(1, int(grad_accum))
    n_micro_per_epoch = math.ceil(n_total / bsz)
    steps_per_epoch = max(1, math.ceil(n_micro_per_epoch / accum))
    total_steps = max(1, int(n_epochs) * steps_per_epoch)

    optimizer = torch.optim.AdamW(
        clf.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: max(0.0, 1.0 - float(step) / float(total_steps))
    )
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    final_loss = float("nan")
    optimizer.zero_grad(set_to_none=True)
    for _epoch in range(int(n_epochs)):
        perm = torch.randperm(n_total, generator=gen).to(device)
        for micro_idx, start in enumerate(range(0, n_total, bsz), start=1):
            idx = perm[start : start + bsz]
            probs = clf(features[idx])
            loss = loss_fn(probs, labels_dev[idx])
            final_loss = float(loss.detach().item())
            scaled = loss / float(accum)
            scaled.backward()
            if micro_idx % accum == 0 or start + bsz >= n_total:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

    clf.eval()
    for param in clf.parameters():
        param.requires_grad_(False)
    stats = {
        "n_pos": len(pos_items),
        "n_neg": len(neg_items),
        "n_epochs": int(n_epochs),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "lr": float(lr),
        "final_loss": final_loss,
    }
    return clf, stats


def score_axbench_ixg_ig_batch(
    base_model: Any,
    resid_module: Any,
    classifier: Any,
    baseline: "torch.Tensor",
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    *,
    ig_steps: int = 20,
    step_batch_size: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute faithful AxBench IxG and IG unsigned-L1 max scores for a tokenized batch."""
    import torch
    from gradiend.util.positions import last_real_token_positions
    from reft_eval import scoring_token_mask

    if int(ig_steps) < 1:
        raise ValueError(f"ig_steps must be >= 1, got {ig_steps}")
    bsz, _seq_len = input_ids.shape
    last_pos = last_real_token_positions(attention_mask, allow_empty=True).to(input_ids.device)
    scored_mask = scoring_token_mask(attention_mask, exclude_first=True)
    no_scored = ~scored_mask.any(dim=-1)
    if no_scored.any():
        scored_mask = torch.where(no_scored.unsqueeze(-1), attention_mask.bool(), scored_mask)
    if not scored_mask.any(dim=-1).all():
        raise ValueError("Encountered empty attention_mask row in score_axbench_ixg_ig_batch")

    head_dtype = next(classifier.parameters()).dtype
    classifier.eval()

    with _frozen_no_cache(base_model):
        h_orig = _capture_residual_activation(base_model, resid_module, input_ids, attention_mask)
        base_b = baseline.to(device=h_orig.device, dtype=h_orig.dtype)

        def _p1_grad(
            h_tilde: torch.Tensor,
            batch_ids: torch.Tensor,
            batch_mask: torch.Tensor,
            batch_last: torch.Tensor,
        ) -> torch.Tensor:
            out = _forward_with_residual_override(
                base_model,
                resid_module,
                h_tilde,
                batch_ids,
                batch_mask,
                output_hidden_states=True,
            )
            h_last_layer = out.hidden_states[-1]
            b_idx = torch.arange(batch_ids.shape[0], device=h_last_layer.device)
            h_last = h_last_layer[b_idx, batch_last.to(h_last_layer.device)]
            probs = classifier(h_last.to(head_dtype))
            target_sum = probs[:, 1].sum()
            grad = torch.autograd.grad(target_sum, h_tilde)[0].detach()
            del out, h_last_layer, h_last, probs, target_sum
            return grad

        with torch.enable_grad():
            h_ixg = h_orig.detach().clone().requires_grad_(True)
            grad_ixg = _p1_grad(h_ixg, input_ids, attention_mask, last_pos)

            hidden_size = int(h_orig.shape[-1])
            eff_step_bsz = max(1, int(step_batch_size))
            if hidden_size >= 2048:
                eff_step_bsz = 1
            alphas = torch.arange(int(ig_steps), device=h_orig.device, dtype=torch.float32) / float(
                ig_steps
            )
            diff = h_orig - base_b
            grad_sum = torch.zeros_like(h_orig, dtype=torch.float32)
            for s_start in range(0, int(ig_steps), eff_step_bsz):
                alpha_chunk = alphas[s_start : s_start + eff_step_bsz]
                k = int(alpha_chunk.shape[0])
                alpha_view = alpha_chunk.to(h_orig.dtype).view(k, 1, 1, 1)
                h_chunk = (base_b.unsqueeze(0) + alpha_view * diff.unsqueeze(0)).reshape(
                    k * bsz, _seq_len, hidden_size
                )
                h_chunk = h_chunk.detach().requires_grad_(True)
                ids_rep = input_ids.unsqueeze(0).expand(k, -1, -1).reshape(k * bsz, _seq_len)
                mask_rep = attention_mask.unsqueeze(0).expand(k, -1, -1).reshape(k * bsz, _seq_len)
                last_rep = last_pos.unsqueeze(0).expand(k, -1).reshape(k * bsz)
                grad_chunk = _p1_grad(h_chunk, ids_rep, mask_rep, last_rep)
                grad_sum = grad_sum + grad_chunk.view(k, bsz, _seq_len, hidden_size).float().sum(dim=0)
                del h_chunk, ids_rep, mask_rep, last_rep, grad_chunk

        avg_grad = grad_sum / float(ig_steps)
        ixg_tok = (h_orig.float() * grad_ixg.float()).abs().sum(dim=-1)
        ig_tok = (diff.float() * avg_grad).abs().sum(dim=-1)
        scored_dev = scored_mask.to(ixg_tok.device)
        ixg_scores = ixg_tok.masked_fill(~scored_dev, float("-inf")).max(dim=-1).values
        ig_scores = ig_tok.masked_fill(~scored_dev, float("-inf")).max(dim=-1).values
        return (
            ixg_scores.detach().cpu().numpy().astype(np.float64),
            ig_scores.detach().cpu().numpy().astype(np.float64),
        )


def _score_items_axbench(
    base_model: Any,
    resid_module: Any,
    tokenizer: Any,
    classifier: Any,
    baseline: "torch.Tensor",
    items: Sequence[Mapping[str, "torch.Tensor"]],
    *,
    batch_size: int,
    ig_steps: int,
    step_batch_size: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    if not items:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    device = _model_device(base_model)
    pad_id = _ensure_pad_token_id(tokenizer)
    padding_side = str(getattr(tokenizer, "padding_side", "right"))
    ixg_parts: List[np.ndarray] = []
    ig_parts: List[np.ndarray] = []
    bsz = max(1, int(batch_size))
    for start in range(0, len(items), bsz):
        batch = _batch_items(
            items[start : start + bsz],
            pad_token_id=pad_id,
            padding_side=padding_side,
            device=device,
        )
        s_ixg, s_ig = score_axbench_ixg_ig_batch(
            base_model,
            resid_module,
            classifier,
            baseline,
            batch["input_ids"],
            batch["attention_mask"],
            ig_steps=ig_steps,
            step_batch_size=step_batch_size,
        )
        ixg_parts.append(s_ixg)
        ig_parts.append(s_ig)
    return np.concatenate(ixg_parts), np.concatenate(ig_parts)


def evaluate_axbench_ig_ixg(
    *,
    base_model: Any,
    tokenizer: Any,
    cfg: StudyConfig,
    bundle: "TaskBundle",
    resolved_layer: int,
    regime: str,
    target_classes: Sequence[str],
    seed: int = 0,
    ig_steps: int = 20,
    max_train_samples: Optional[int] = 200,
    max_eval_samples: Optional[int] = None,
    batch_size: int = 4,
    step_batch_size: int = 2,
) -> List[Dict[str, Any]]:
    """Train & evaluate faithful AxBench ``ixg_axbench`` and ``ig_axbench`` per target class."""
    import torch
    from neutral_protocol import texts_for_split
    from results_schema import fair_metric_fields, method_result
    from sae_eval import class_vs_neutral_metrics, frozen_decision_rules, require_frozen_rules
    from study.tasks import labeled_df_for_eval, resolve_mask_placeholder
    from suitability import detection_score

    df = labeled_df_for_eval(bundle)
    if df is None or df.empty:
        raise RuntimeError(f"Task {cfg.task_id!r} has empty merged_df")

    hf_resid_template = (cfg.raw.get("model") or {}).get("hf_resid_template")
    resid_name, resid_module = resolve_residual_module(base_model, resolved_layer, hf_resid_template)
    baseline = avg_embedding_baseline(base_model, sample_size=AXBENCH_BASELINE_SAMPLE_SIZE, seed=seed)

    mask_placeholder = resolve_mask_placeholder(bundle, cfg.raw)
    max_length = int((cfg.raw.get("model") or {}).get("max_length") or 128)
    label_tokens = dict(bundle.eval_spec.get("label_tokens") or {})

    train_df = df[_split_mask(df["split"], "train")]
    val_df = df[_split_mask(df["split"], "validation")]
    test_df = df[_split_mask(df["split"], "test")]

    neu_train_texts = texts_for_split(bundle.neutrals, "train", max_rows=max_train_samples, fallback="empty")
    neu_val_texts = texts_for_split(bundle.neutrals, "validation", max_rows=max_eval_samples, fallback="empty")
    neu_test_texts = texts_for_split(bundle.neutrals, "test", max_rows=max_eval_samples, fallback="empty")
    if not neu_val_texts or not neu_test_texts:
        raise RuntimeError(
            f"Missing validation/test neutral rows for {cfg.task_id!r} "
            f"(val={len(neu_val_texts)}, test={len(neu_test_texts)})"
        )

    neu_val_items = _neutral_token_items(neu_val_texts, tokenizer=tokenizer, max_length=max_length)
    neu_test_items = _neutral_token_items(neu_test_texts, tokenizer=tokenizer, max_length=max_length)
    neu_train_items = _neutral_token_items(neu_train_texts, tokenizer=tokenizer, max_length=max_length)

    all_classes = [str(c) for c in bundle.classes]
    method_rows: List[Dict[str, Any]] = []

    for cls in target_classes:
        cls_str = str(cls)
        pos_train = _filled_items_from_df(
            train_df,
            cls_str,
            tokenizer=tokenizer,
            mask_placeholder=mask_placeholder,
            max_length=max_length,
            label_tokens=label_tokens,
            max_rows=max_train_samples,
            seed=seed,
        )
        if not pos_train:
            raise RuntimeError(f"No train positives for class {cls_str!r} in task {cfg.task_id!r}")

        rivals = [c for c in all_classes if c != cls_str]
        target_neg = len(pos_train)
        neg_rival: List[Dict[str, torch.Tensor]] = []
        if rivals:
            per_rival = max(1, (target_neg // 2) // len(rivals))
            for r_cls in rivals:
                neg_rival.extend(
                    _filled_items_from_df(
                        train_df,
                        r_cls,
                        tokenizer=tokenizer,
                        mask_placeholder=mask_placeholder,
                        max_length=max_length,
                        label_tokens=label_tokens,
                        max_rows=per_rival,
                        seed=seed,
                    )
                )
        neg_train = list(neg_rival[: target_neg // 2 if neu_train_items else target_neg])
        neg_train.extend(neu_train_items[: max(0, target_neg - len(neg_train))])
        if len(neg_train) < target_neg and len(neg_rival) > len(neg_train):
            extra = target_neg - len(neg_train)
            neg_train.extend(neg_rival[len(neg_rival) - extra :])
        if not neg_train:
            raise RuntimeError(f"No train negatives for class {cls_str!r} in task {cfg.task_id!r}")

        clf, train_stats = train_axbench_classifier(
            base_model,
            tokenizer,
            pos_train,
            neg_train,
            seed=seed,
        )
        print(
            f"  [axbench] class={cls_str}: trained head (n_pos={train_stats['n_pos']}, "
            f"n_neg={train_stats['n_neg']}, loss={train_stats['final_loss']:.4f}); scoring val/test...",
            flush=True,
        )

        split_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        for split_name, split_df, neu_items in (
            ("validation", val_df, neu_val_items),
            ("test", test_df, neu_test_items),
        ):
            per_split: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            tgt_items = _filled_items_from_df(
                split_df,
                cls_str,
                tokenizer=tokenizer,
                mask_placeholder=mask_placeholder,
                max_length=max_length,
                label_tokens=label_tokens,
                max_rows=max_eval_samples,
                seed=seed,
            )
            if not tgt_items:
                raise RuntimeError(f"No {split_name} positives for class {cls_str!r}")
            per_split["__target__"] = _score_items_axbench(
                base_model,
                resid_module,
                tokenizer,
                clf,
                baseline,
                tgt_items,
                batch_size=batch_size,
                ig_steps=ig_steps,
                step_batch_size=step_batch_size,
            )
            per_split["__neutral__"] = _score_items_axbench(
                base_model,
                resid_module,
                tokenizer,
                clf,
                baseline,
                neu_items,
                batch_size=batch_size,
                ig_steps=ig_steps,
                step_batch_size=step_batch_size,
            )
            for r_cls in rivals:
                r_items = _filled_items_from_df(
                    split_df,
                    r_cls,
                    tokenizer=tokenizer,
                    mask_placeholder=mask_placeholder,
                    max_length=max_length,
                    label_tokens=label_tokens,
                    max_rows=max_eval_samples,
                    seed=seed,
                )
                if r_items:
                    per_split[r_cls] = _score_items_axbench(
                        base_model,
                        resid_module,
                        tokenizer,
                        clf,
                        baseline,
                        r_items,
                        batch_size=batch_size,
                        ig_steps=ig_steps,
                        step_batch_size=step_batch_size,
                    )
            split_cache[split_name] = per_split

        for idx, base_name in ((0, "ixg_axbench"), (1, "ig_axbench")):
            val_tgt = split_cache["validation"]["__target__"][idx]
            val_neu = split_cache["validation"]["__neutral__"][idx]
            val_others = {
                r: split_cache["validation"][r][idx]
                for r in rivals
                if r in split_cache["validation"]
            } or None

            test_tgt = split_cache["test"]["__target__"][idx]
            test_neu = split_cache["test"]["__neutral__"][idx]
            test_others = {
                r: split_cache["test"][r][idx]
                for r in rivals
                if r in split_cache["test"]
            } or None

            val_readout = class_vs_neutral_metrics(
                val_tgt,
                val_neu,
                target_class=cls_str,
                scores_other_by_class=val_others,
                n_bootstrap=0,
                seed=seed,
            )
            frozen = frozen_decision_rules(val_readout)
            test_readout = class_vs_neutral_metrics(
                test_tgt,
                test_neu,
                target_class=cls_str,
                scores_other_by_class=test_others,
                n_bootstrap=100,
                seed=seed,
                **frozen,
            )
            test_readout["val_readout"] = val_readout
            require_frozen_rules({cls_str: test_readout}, context=f"{base_name}:{cls_str}")
            det_val = detection_score(test_readout)
            print(
                f"  [axbench] {base_name}:{cls_str}: roc_auc_n={test_readout.get('roc_auc_neutral'):.4f} "
                f"det={det_val:.4f}",
                flush=True,
            )

            method_rows.append(
                method_result(
                    method=f"{base_name}:{cls_str}",
                    model=cfg.model_key,
                    task=cfg.task_id,
                    status="ok",
                    metrics={
                        **fair_metric_fields(test_readout),
                        "detection_score": det_val,
                        "layer": int(resolved_layer),
                        "resid_module": resid_name,
                        "ablation": regime,
                        "target_class": cls_str,
                        "n_neutral": int(len(test_neu)),
                        "ig_steps": int(ig_steps) if base_name == "ig_axbench" else 1,
                        **train_stats,
                    },
                )
            )

        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return method_rows


def per_row_causal_lm_loss(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
    """Compute exact per-example causal next-token cross-entropy loss ``(B,)``.

    Selects only non-ignored (``labels != -100``) next-token positions before
    casting logits to ``float32`` so huge vocabularies (e.g. Qwen3.5 151k, Gemma-2
    256k) do not materialize full-sequence float32 logit buffers in VRAM.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:].long()
    valid_pos = shift_labels.ne(-100)
    row_loss = logits.new_zeros(logits.shape[0], dtype=torch.float32)
    if not bool(valid_pos.any()):
        return row_loss
    row_idx = valid_pos.nonzero(as_tuple=False)[:, 0]
    sel_logits = shift_logits[valid_pos].float()
    sel_targets = shift_labels[valid_pos]
    sel_loss = F.cross_entropy(sel_logits, sel_targets, reduction="none")
    row_loss.scatter_add_(0, row_idx, sel_loss)
    valid_counts = valid_pos.sum(dim=-1).clamp_min(1).to(row_loss.dtype)
    return row_loss / valid_counts


def extract_lm_ixg_ig_vectors_batch(
    base_model: Any,
    resid_module: Any,
    baseline: "torch.Tensor",
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    labels: "torch.Tensor",
    *,
    ig_steps: int = 20,
    step_batch_size: int = 4,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Extract per-row generating-position LM IxG and IG attribution vectors ``(B, d)``.

    Returns ``(ixg_vec, ig_vec, has_valid_gen_pos)``.
    """
    import torch
    from gradiend.trainer.core.signals import ActivationSignalExtractor

    if int(ig_steps) < 1:
        raise ValueError(f"ig_steps must be >= 1, got {ig_steps}")
    bsz, _seq_len = input_ids.shape
    pred_mask = labels.ne(-100)
    gen_mask = ActivationSignalExtractor._generating_positions_mask(pred_mask)
    valid_mask = gen_mask.any(dim=-1)

    with _frozen_no_cache(base_model):
        h_orig = _capture_residual_activation(base_model, resid_module, input_ids, attention_mask)
        base_b = baseline.to(device=h_orig.device, dtype=h_orig.dtype)

        def _loss_grad(
            h_tilde: torch.Tensor,
            batch_ids: torch.Tensor,
            batch_mask: torch.Tensor,
            batch_labels: torch.Tensor,
        ) -> torch.Tensor:
            out = _forward_with_residual_override(
                base_model,
                resid_module,
                h_tilde,
                batch_ids,
                batch_mask,
                output_hidden_states=False,
            )
            losses = per_row_causal_lm_loss(out.logits, batch_labels)
            grad = torch.autograd.grad(losses.sum(), h_tilde)[0].detach()
            del out, losses
            return grad

        with torch.enable_grad():
            h_ixg = h_orig.detach().clone().requires_grad_(True)
            grad_ixg = _loss_grad(h_ixg, input_ids, attention_mask, labels)

            hidden_size = int(h_orig.shape[-1])
            eff_step_bsz = max(1, int(step_batch_size))
            if hidden_size >= 2048:
                eff_step_bsz = 1
            alphas = torch.arange(int(ig_steps), device=h_orig.device, dtype=torch.float32) / float(
                ig_steps
            )
            diff = h_orig - base_b
            grad_sum = torch.zeros_like(h_orig, dtype=torch.float32)
            for s_start in range(0, int(ig_steps), eff_step_bsz):
                alpha_chunk = alphas[s_start : s_start + eff_step_bsz]
                k = int(alpha_chunk.shape[0])
                alpha_view = alpha_chunk.to(h_orig.dtype).view(k, 1, 1, 1)
                h_chunk = (base_b.unsqueeze(0) + alpha_view * diff.unsqueeze(0)).reshape(
                    k * bsz, _seq_len, hidden_size
                )
                h_chunk = h_chunk.detach().requires_grad_(True)
                ids_rep = input_ids.unsqueeze(0).expand(k, -1, -1).reshape(k * bsz, _seq_len)
                mask_rep = attention_mask.unsqueeze(0).expand(k, -1, -1).reshape(k * bsz, _seq_len)
                lbl_rep = labels.unsqueeze(0).expand(k, -1, -1).reshape(k * bsz, _seq_len)
                grad_chunk = _loss_grad(h_chunk, ids_rep, mask_rep, lbl_rep)
                grad_sum = grad_sum + grad_chunk.view(k, bsz, _seq_len, hidden_size).float().sum(dim=0)
                del h_chunk, ids_rep, mask_rep, lbl_rep, grad_chunk

        avg_grad = grad_sum / float(ig_steps)
        ixg_tok = h_orig.float() * grad_ixg.float()
        ig_tok = diff.float() * avg_grad

        ixg_vec = ActivationSignalExtractor._mean_selected_tokens(
            ixg_tok, gen_mask.to(ixg_tok.device), selector_name="ixg_dir", allow_empty_rows=True
        )
        ig_vec = ActivationSignalExtractor._mean_selected_tokens(
            ig_tok, gen_mask.to(ig_tok.device), selector_name="ig_dir", allow_empty_rows=True
        )
        return ixg_vec.detach().cpu(), ig_vec.detach().cpu(), valid_mask.detach().cpu()


def _cosine_np(vecs: np.ndarray, unit_dir: np.ndarray) -> np.ndarray:
    if len(vecs) == 0:
        return np.zeros(0, dtype=np.float64)
    v = vecs.astype(np.float64, copy=False)
    d = unit_dir.astype(np.float64, copy=False)
    d_norm = float(np.linalg.norm(d))
    if d_norm == 0.0:
        return np.zeros(len(v), dtype=np.float64)
    d = d / d_norm
    norms = np.linalg.norm(v, axis=-1)
    dots = v @ d
    return np.where(norms > 0.0, dots / np.where(norms > 0.0, norms, 1.0), 0.0)


class _SharedDirVectorCache:
    """Computes both IxG and IG vectors in a single batched pass and caches per key."""

    def __init__(
        self,
        *,
        base_model: Any,
        resid_module: Any,
        baseline: "torch.Tensor",
        ig_steps: int,
        batch_size: int,
        step_batch_size: int,
    ) -> None:
        self.base_model = base_model
        self.resid_module = resid_module
        self.baseline = baseline
        self.ig_steps = int(ig_steps)
        self.batch_size = max(1, int(batch_size))
        self.step_batch_size = max(1, int(step_batch_size))
        self._labeled_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[int]]] = {}
        self._neutral_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, int]] = {}

    def _run_items(
        self, items: Sequence[Mapping[str, "torch.Tensor"]], tokenizer: Any
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not items:
            d = int(self.baseline.shape[-1])
            return np.zeros((0, d), dtype=np.float32), np.zeros((0, d), dtype=np.float32), np.zeros(0, dtype=bool)
        device = _model_device(self.base_model)
        pad_id = _ensure_pad_token_id(tokenizer)
        padding_side = str(getattr(tokenizer, "padding_side", "right"))
        ixg_list: List[np.ndarray] = []
        ig_list: List[np.ndarray] = []
        valid_list: List[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = _batch_items(
                items[start : start + self.batch_size],
                pad_token_id=pad_id,
                padding_side=padding_side,
                device=device,
            )
            ixg_v, ig_v, val = extract_lm_ixg_ig_vectors_batch(
                self.base_model,
                self.resid_module,
                self.baseline,
                batch["input_ids"],
                batch["attention_mask"],
                batch["labels"],
                ig_steps=self.ig_steps,
                step_batch_size=self.step_batch_size,
            )
            ixg_list.append(ixg_v.numpy().astype(np.float32))
            ig_list.append(ig_v.numpy().astype(np.float32))
            valid_list.append(val.numpy().astype(bool))
        return np.concatenate(ixg_list), np.concatenate(ig_list), np.concatenate(valid_list)

    def get_labeled_vecs(
        self,
        masked_texts: Sequence[str],
        label_tokens: Sequence[str],
        *,
        tokenizer: Any,
        max_length: int,
        mask_placeholder: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        from reft_eval import canonical_prediction_item, has_generating_position

        key = (tuple(masked_texts), tuple(label_tokens), int(max_length), str(mask_placeholder))
        if key not in self._labeled_cache:
            items: List[Dict[str, Any]] = []
            kept_orig_idx: List[int] = []
            for idx, (tmpl, tok) in enumerate(zip(masked_texts, label_tokens)):
                item = canonical_prediction_item(
                    tokenizer,
                    str(tmpl),
                    str(tok),
                    max_length=int(max_length),
                    mask_placeholder=str(mask_placeholder),
                )
                if has_generating_position(item):
                    items.append(item)
                    kept_orig_idx.append(idx)
            ixg_v, ig_v, valid = self._run_items(items, tokenizer)
            kept = [kept_orig_idx[i] for i, ok in enumerate(valid) if ok]
            self._labeled_cache[key] = (ixg_v[valid], ig_v[valid], kept)
        return self._labeled_cache[key]

    def get_neutral_vecs(
        self,
        neu_texts: Sequence[str],
        *,
        tokenizer: Any,
        is_decoder_only: bool,
        excluded: Optional[Sequence[str]],
        max_length: int,
        mask_placeholder: str,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        from gradiend.trainer.text.prediction.dataset import create_masked_pair_from_text
        from reft_eval import canonical_prediction_item, has_generating_position

        key = (tuple(neu_texts), tuple(excluded or ()), int(max_length), str(mask_placeholder))
        if key not in self._neutral_cache:
            excl_list = [str(w) for w in (excluded or ())]
            items: List[Dict[str, Any]] = []
            for text in neu_texts:
                pair = create_masked_pair_from_text(
                    str(text),
                    tokenizer,
                    is_decoder_only_model=bool(is_decoder_only),
                    excluded_tokens=excl_list or None,
                    mask_placeholder=str(mask_placeholder),
                )
                if pair is None:
                    continue
                tmpl, tok = pair
                item = canonical_prediction_item(
                    tokenizer,
                    tmpl,
                    tok,
                    max_length=int(max_length),
                    mask_placeholder=str(mask_placeholder),
                )
                if has_generating_position(item):
                    items.append(item)
            ixg_v, ig_v, valid = self._run_items(items, tokenizer)
            self._neutral_cache[key] = (ixg_v[valid], ig_v[valid], int(valid.sum()))
        return self._neutral_cache[key]


@dataclass
class _ScratchStudyConfig(StudyConfig):
    """Config wrapper redirecting ``output_dir`` to ``work_dir`` for causal scratch."""

    scratch_output_dir: Optional[Path] = None

    @property
    def output_dir(self) -> Path:
        if self.scratch_output_dir is not None:
            return Path(self.scratch_output_dir)
        return super().output_dir


def _causal_rows_for_variant(
    *,
    variant_name: str,
    resolved_layer: int,
    regime: str,
    feature_class: Optional[str],
    cfg: StudyConfig,
    bundle: "TaskBundle",
    work_dir: Path,
    trainer: Any,
    mwg: Any,
    direction: "torch.Tensor",
    enc_eval: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run single-layer CAGA activation steering via ``run_causal_stage`` and tag rows."""
    from cga_eval import install_cga_direction
    from study.stages.causal import run_causal_stage
    from suitability import intervention_score

    install_cga_direction(mwg, direction)
    raw_payload: Dict[str, Any] = {
        "backend": "caga",
        "trainer": trainer,
        "model_path": str(trainer.model_path),
        "split_mode": "none",
        "encoder_metrics": enc_eval.get("encoder_metrics") or {},
        "readout_metrics": enc_eval.get("readout_metrics") or {},
        "per_class_readouts": enc_eval.get("per_class_readouts") or {},
        "cga_variant": f"{variant_name}_L{int(resolved_layer)}",
    }
    raw_copy = copy.deepcopy(dict(cfg.raw))
    raw_copy.setdefault("suite", {}).setdefault("methods", {})["caga"] = ["plain"]
    causal_scratch = work_dir / f"causal_{variant_name}_{regime}_{feature_class or 'pair'}"
    causal_scratch.mkdir(parents=True, exist_ok=True)
    cfg_causal = _ScratchStudyConfig(
        model_key=cfg.model_key,
        task_id=cfg.task_id,
        suite_id=cfg.suite_id,
        raw=raw_copy,
        cli_training_keys=cfg.cli_training_keys,
        scratch_output_dir=causal_scratch,
    )

    if regime == "one_pole":
        if not feature_class:
            raise ValueError("feature_class must be set for one_pole causal eval")
        causal_out = run_causal_stage(
            cfg_causal,
            bundle,
            train_raw_none={},
            train_raw_none_by_class={"caga": {str(feature_class): raw_payload}},
            enabled={"caga", "causal"},
            fail_fast=True,
        )
    else:
        causal_out = run_causal_stage(
            cfg_causal,
            bundle,
            train_raw_none={"caga": raw_payload},
            train_raw_none_by_class=None,
            enabled={"caga", "causal"},
            fail_fast=True,
        )

    out_rows: List[Dict[str, Any]] = []
    for row in causal_out.get("methods") or []:
        r = copy.deepcopy(row)
        orig_method = str(r.get("method", ""))
        if orig_method.startswith("caga:"):
            suffix = orig_method[len("caga:") :]
            r["method"] = f"{variant_name}:{suffix}"
        elif orig_method == "caga":
            r["method"] = variant_name
        metrics = r.setdefault("metrics", {})
        metrics["layer"] = int(resolved_layer)
        metrics["ablation"] = regime
        metrics["causal_source"] = orig_method
        has_lms = (
            metrics.get("causal_lms") is not None
            or metrics.get("lms") is not None
            or (
                isinstance(metrics.get("selected"), Mapping)
                and metrics["selected"].get("lms") is not None
            )
        )
        if "intervention_score" not in metrics and has_lms:
            metrics["intervention_score"] = intervention_score(metrics)
        out_rows.append(r)
    return out_rows, causal_out


def fit_and_eval_ixg_ig_directions(
    *,
    cfg: StudyConfig,
    bundle: "TaskBundle",
    work_dir: Path,
    resolved_layer: int,
    regime: str,
    feature_class: Optional[str] = None,
    seed: int = 0,
    ig_steps: int = 20,
    max_train_samples: Optional[int] = 200,
    max_eval_samples: Optional[int] = None,
    batch_size: int = 4,
    step_batch_size: int = 2,
    run_causal: bool = True,
) -> Dict[str, Any]:
    """Fit ``ixg_dir`` and ``ig_dir`` at ``resolved_layer`` and evaluate detection + causal steering."""
    import torch
    from caga_eval import caga_direction_from_signals
    from cga_eval import fair_cga_encoder_eval
    from gradiend import SignalScope
    from gradiend.model.utils import is_decoder_only_model
    from results_schema import fair_metric_fields, method_result
    from sae_eval import require_frozen_rules
    from study.stages.train import _build_trainer, _mark_cga_encoder_host_only, regime_learning_rate
    from study.tasks import labeled_df_for_eval, resolve_mask_placeholder
    from study.training_profiles import shared_training_kwargs
    from suitability import detection_score

    all_classes = [str(c) for c in bundle.classes]
    if regime == "one_pole":
        if not feature_class:
            raise ValueError("one_pole requires feature_class")
        target_classes = [str(feature_class)]
        counterfactual_classes: Any = [c for c in all_classes if c != str(feature_class)]
        exp_dir = work_dir / f"ixg_ig_dir_one_pole_{feature_class}_L{int(resolved_layer)}"
    else:
        pair_cfg = cfg.raw.get("pair") or (cfg.raw.get("task") or {}).get("pair")
        if pair_cfg and len(pair_cfg) >= 2:
            target_classes = [str(pair_cfg[0]), str(pair_cfg[1])]
        else:
            target_classes = all_classes[:2]
        counterfactual_classes = None
        exp_dir = work_dir / f"ixg_ig_dir_pair_L{int(resolved_layer)}"

    shared = shared_training_kwargs(cfg, backend="caga")
    shared["seed"] = int(seed)
    shared.setdefault("clm_unalignable_rows", "drop")
    lr_ovr = regime_learning_rate(cfg, "caga", shared, is_one_pole=(regime == "one_pole"))
    if lr_ovr is not None:
        shared["learning_rate"] = lr_ovr

    built = _build_trainer(
        backend="caga",
        cfg=cfg,
        bundle=bundle,
        target_classes=target_classes,
        experiment_dir=exp_dir,
        split_mode="none",
        shared=shared,
        smoke=False,
        feature_class=str(feature_class) if regime == "one_pole" else None,
        counterfactual_classes=counterfactual_classes,
        all_classes=all_classes,
    )
    single_scope = SignalScope.layer(int(resolved_layer))
    built.args.signal_scope = single_scope
    if getattr(built.trainer, "training_args", None) is not None:
        built.trainer.training_args.signal_scope = single_scope
    if getattr(built.trainer, "_training_args", None) is not None:
        built.trainer._training_args.signal_scope = single_scope

    mwg = built.trainer.get_model()
    _mark_cga_encoder_host_only(mwg)
    param_map = getattr(getattr(mwg, "gradiend", None), "param_map", None) or {}
    if len(param_map) != 1:
        raise RuntimeError(
            f"Expected single-layer param_map at L{resolved_layer}, got {list(param_map.keys())}"
        )

    hf_resid_template = (cfg.raw.get("model") or {}).get("hf_resid_template")
    resid_name, resid_module = resolve_residual_module(mwg.base_model, resolved_layer, hf_resid_template)
    baseline = avg_embedding_baseline(mwg.base_model, sample_size=AXBENCH_BASELINE_SAMPLE_SIZE, seed=seed)
    tokenizer = built.trainer.tokenizer
    pad_id = _ensure_pad_token_id(tokenizer)
    padding_side = str(getattr(tokenizer, "padding_side", "right"))
    device = mwg._get_base_forward_device()

    train_ds = built.trainer.create_training_data(
        mwg,
        split="train",
        batch_size=1,
        max_size=max_train_samples,
    )
    fac_items: List[Mapping[str, torch.Tensor]] = []
    alt_items: List[Mapping[str, torch.Tensor]] = []
    orientations: List[float] = []
    n_ds = len(train_ds)
    for ds_idx in range(n_ds):
        item = train_ds[ds_idx]
        if bool(item.get("is_identity_transition")):
            continue
        lbl = float(item["label"])
        if abs(lbl) < 1e-8:
            continue
        fac_items.append(item["factual"])
        alt_items.append(item["alternative"])
        orientations.append(lbl)

    print(f"  [dir] collected {len(fac_items)} contrast pairs from train_ds (len={n_ds})", flush=True)
    if not fac_items:
        raise RuntimeError(f"Zero non-identity training pairs for {cfg.task_id!r} ({regime}, {feature_class})")

    fac_ixg_parts: List[np.ndarray] = []
    alt_ixg_parts: List[np.ndarray] = []
    fac_ig_parts: List[np.ndarray] = []
    alt_ig_parts: List[np.ndarray] = []
    valid_orients: List[np.ndarray] = []
    bsz = max(1, int(batch_size))
    for start in range(0, len(fac_items), bsz):
        fb = _batch_items(fac_items[start : start + bsz], pad_token_id=pad_id, padding_side=padding_side, device=device)
        ab = _batch_items(alt_items[start : start + bsz], pad_token_id=pad_id, padding_side=padding_side, device=device)
        f_ixg, f_ig, f_val = extract_lm_ixg_ig_vectors_batch(
            mwg.base_model,
            resid_module,
            baseline,
            fb["input_ids"],
            fb["attention_mask"],
            fb["labels"],
            ig_steps=ig_steps,
            step_batch_size=step_batch_size,
        )
        a_ixg, a_ig, a_val = extract_lm_ixg_ig_vectors_batch(
            mwg.base_model,
            resid_module,
            baseline,
            ab["input_ids"],
            ab["attention_mask"],
            ab["labels"],
            ig_steps=ig_steps,
            step_batch_size=step_batch_size,
        )
        both_ok = (f_val & a_val).numpy().astype(bool)
        if both_ok.any():
            fac_ixg_parts.append(f_ixg.numpy()[both_ok])
            alt_ixg_parts.append(a_ixg.numpy()[both_ok])
            fac_ig_parts.append(f_ig.numpy()[both_ok])
            alt_ig_parts.append(a_ig.numpy()[both_ok])
            valid_orients.append(np.asarray(orientations[start : start + bsz], dtype=np.float32)[both_ok])

    if not fac_ixg_parts:
        raise RuntimeError("No training pairs kept after generating-position check")

    fac_ixg_np = np.concatenate(fac_ixg_parts)
    alt_ixg_np = np.concatenate(alt_ixg_parts)
    fac_ig_np = np.concatenate(fac_ig_parts)
    alt_ig_np = np.concatenate(alt_ig_parts)
    orient_np = np.concatenate(valid_orients)

    w_ixg_np = caga_direction_from_signals(fac_ixg_np, alt_ixg_np, orient_np)
    w_ig_np = caga_direction_from_signals(fac_ig_np, alt_ig_np, orient_np)
    for name, w in (("ixg_dir", w_ixg_np), ("ig_dir", w_ig_np)):
        if not np.isfinite(w).all() or float(np.linalg.norm(w)) == 0.0:
            raise RuntimeError(f"Degenerate direction vector for {name}")

    w_ixg_t = torch.tensor(w_ixg_np, dtype=torch.float32)
    w_ig_t = torch.tensor(w_ig_np, dtype=torch.float32)
    print(f"  [dir] fitted w_ixg & w_ig on {len(orient_np)} pairs at L{resolved_layer} ({resid_name})", flush=True)

    cache = _SharedDirVectorCache(
        base_model=mwg.base_model,
        resid_module=resid_module,
        baseline=baseline,
        ig_steps=ig_steps,
        batch_size=bsz,
        step_batch_size=step_batch_size,
    )
    mask_placeholder = resolve_mask_placeholder(bundle, cfg.raw)
    max_length = int((cfg.raw.get("model") or {}).get("max_length") or 128)
    is_dec = bool(is_decoder_only_model(mwg))

    def _make_score_labeled(which: str) -> Callable[[Sequence[str], Sequence[str]], Tuple[np.ndarray, np.ndarray]]:
        dir_np = w_ixg_np if which == "ixg_dir" else w_ig_np

        def _fn(masked_texts: Sequence[str], label_tokens: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
            v_ixg, v_ig, kept = cache.get_labeled_vecs(
                masked_texts,
                label_tokens,
                tokenizer=tokenizer,
                max_length=max_length,
                mask_placeholder=mask_placeholder,
            )
            vecs = v_ixg if which == "ixg_dir" else v_ig
            return _cosine_np(vecs, dir_np), np.asarray(kept, dtype=np.int64)

        return _fn

    def _make_score_neutral(which: str) -> Callable[[Sequence[str]], Tuple[np.ndarray, int]]:
        dir_np = w_ixg_np if which == "ixg_dir" else w_ig_np

        def _fn(neu_texts: Sequence[str]) -> Tuple[np.ndarray, int]:
            v_ixg, v_ig, n_used = cache.get_neutral_vecs(
                neu_texts,
                tokenizer=tokenizer,
                is_decoder_only=is_dec,
                excluded=bundle.excluded_words,
                max_length=max_length,
                mask_placeholder=mask_placeholder,
            )
            vecs = v_ixg if which == "ixg_dir" else v_ig
            return _cosine_np(vecs, dir_np), n_used

        return _fn

    class_encoding_dir: Optional[Mapping[str, float]] = None
    if regime == "pair":
        class_encoding_dir = {str(target_classes[0]): 1.0, str(target_classes[1]): -1.0}

    method_rows: List[Dict[str, Any]] = []

    eval_df = labeled_df_for_eval(bundle, expand_one_pole=True)
    for variant_name, w_np, w_t in (
        ("ixg_dir", w_ixg_np, w_ixg_t),
        ("ig_dir", w_ig_np, w_ig_t),
    ):
        print(f"  [dir] {variant_name}: running detection eval...", flush=True)
        enc_eval = fair_cga_encoder_eval(
            mwg,
            w_t,
            eval_df,
            bundle.neutrals,
            target_classes=all_classes if regime == "pair" else target_classes,
            class_encoding_direction=class_encoding_dir,
            max_size=max_eval_samples,
            max_neutral=max_eval_samples,
            n_bootstrap=100,
            excluded_words=bundle.excluded_words,
            seed=seed,
            score_labeled_fn=_make_score_labeled(variant_name),
            score_neutral_fn=_make_score_neutral(variant_name),
            backend_name=variant_name,
        )

        per_class = enc_eval.get("per_class_readouts") or {}
        enc_metrics = enc_eval.get("encoder_metrics") or {}
        det_by_id: Dict[str, Dict[str, Any]] = {}
        for cls_str, rd in per_class.items():
            if not isinstance(rd, Mapping) or rd.get("error"):
                raise RuntimeError(
                    f"{variant_name}:{cls_str} encoder eval failed: "
                    f"{rd.get('error') if isinstance(rd, Mapping) else rd}"
                )
            require_frozen_rules({cls_str: rd}, context=f"{variant_name}:{cls_str}")
            det_val = detection_score(rd)
            mid = f"{variant_name}:{cls_str}"
            print(
                f"  [dir] {mid}: roc_auc_n={rd.get('roc_auc_neutral'):.4f} det={det_val:.4f}",
                flush=True,
            )
            det_row = method_result(
                method=mid,
                model=cfg.model_key,
                task=cfg.task_id,
                status="ok",
                metrics={
                    **fair_metric_fields(rd),
                    "detection_score": det_val,
                    "encoder_correlation": enc_metrics.get("correlation"),
                    "mean_by_class": enc_metrics.get("mean_by_class"),
                    "layer": int(resolved_layer),
                    "resid_module": resid_name,
                    "ablation": regime,
                    "target_class": cls_str,
                    "n_train_pairs": int(len(orient_np)),
                    "ig_steps": int(ig_steps) if variant_name == "ig_dir" else 1,
                },
            )
            det_by_id[mid] = det_row
            method_rows.append(det_row)

        if run_causal:
            print(f"  [dir] {variant_name}: running causal stage...", flush=True)
            causal_rows, _ = _causal_rows_for_variant(
                variant_name=variant_name,
                resolved_layer=resolved_layer,
                regime=regime,
                feature_class=feature_class,
                cfg=cfg,
                bundle=bundle,
                work_dir=work_dir,
                trainer=built.trainer,
                mwg=mwg,
                direction=w_t,
                enc_eval=enc_eval,
            )
            for crow in causal_rows:
                cmid = str(crow.get("method", ""))
                cmetrics = crow.get("metrics") or {}
                lms_disp = (
                    cmetrics.get("causal_lms")
                    or cmetrics.get("lms")
                    or (
                        cmetrics["selected"].get("lms")
                        if isinstance(cmetrics.get("selected"), Mapping)
                        else None
                    )
                )
                print(
                    f"  [dir] causal {cmid}: lms={lms_disp} "
                    f"eff={cmetrics.get('causal_signed_effect')} int={cmetrics.get('intervention_score')}",
                    flush=True,
                )
                if cmid in det_by_id:
                    target_metrics = det_by_id[cmid].setdefault("metrics", {})
                    for k, v in cmetrics.items():
                        if v is not None or k not in target_metrics:
                            target_metrics[k] = v
                else:
                    method_rows.append(crow)

    return {
        "methods": method_rows,
        "directions": {"ixg_dir": w_ixg_np.tolist(), "ig_dir": w_ig_np.tolist()},
        "resid_module": resid_name,
        "layer": int(resolved_layer),
        "n_train_pairs": int(len(orient_np)),
        "trainer": built.trainer,
    }


__all__ = [
    "AxBenchLMClassifierHead",
    "avg_embedding_baseline",
    "evaluate_axbench_ig_ixg",
    "extract_lm_ixg_ig_vectors_batch",
    "fit_and_eval_ixg_ig_directions",
    "per_row_causal_lm_loss",
    "resolve_caa_single_layer",
    "resolve_residual_module",
    "score_axbench_ixg_ig_batch",
    "train_axbench_classifier",
]
