"""Supervised linear-probe baseline for targeted feature detection.

A logistic-regression probe is the standard SUPERVISED detection baseline: it sees class labels with a
discriminative objective, whereas the paper's targeted methods learn from the contrast specification only.
It plugs into the CAA machinery without touching it:

* ``logistic_probe_direction`` is a per-layer direction estimator (``caa_eval.fit_caa_vectors(direction_fn=...)``),
  positive class = the target class, negatives = its rivals (the same one-sided / pairwise regimes as CAA).
* ``dot_score`` is the matching score (``caa_eval.encode_caa_scores(score_fn=...)``): the probe's logit up to
  its bias, so AUROC is the probe's own and the validation-fit Youden threshold absorbs the bias. CAA's cosine
  would divide by ||activation|| and thereby score something other than the probe.

Everything else (activation extraction, neutral handling, frozen validation rules, metrics) is the same code
path as CAA, so probe and CAA rows are directly comparable.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

PROBE_C_GRID = (0.01, 0.1, 1.0)


def _rank_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUROC by ranks (ties averaged); no sklearn."""
    from scipy.stats import rankdata
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _fit_logistic(x, y, c: float, steps: int = 100):
    """L2 logistic regression, class-balanced, full-batch L-BFGS (torch). Returns (w, b) on standardized x."""
    import torch
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    w = torch.zeros(xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos_w = (len(y) - y.sum()) / max(y.sum(), 1)            # balanced class weights
    sample_w = torch.where(yt == 1, torch.tensor(float(pos_w)), torch.tensor(1.0))
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        nll = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, weight=sample_w, reduction="sum")
        loss = c * nll + 0.5 * (w @ w)                         # sklearn's parameterisation: C * sum(loss) + ||w||^2 / 2
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().astype(np.float64), float(b.detach())


def logistic_probe_direction(
    acts: np.ndarray,
    labels: Sequence[str],
    pair_ids: Optional[Sequence] = None,   # unused: a probe is unpaired
    *,
    class_pos: str,
    class_neg,
    c_grid: Sequence[float] = PROBE_C_GRID,
    max_rows: int = 4000,
    seed: int = 0,
) -> np.ndarray:
    """Unit weight vector (raw activation space) of an L2 logistic probe: ``class_pos`` vs ``class_neg``.

    Features are standardized for fitting and the weights mapped back, so the direction applies to raw
    activations. ``C`` is chosen by 3-fold CV (AUROC) on the training rows only. Pure torch/numpy/scipy.
    """
    labels_arr = np.asarray(labels).astype(str)
    neg = [str(class_neg)] if isinstance(class_neg, str) else [str(c) for c in class_neg]
    mask = (labels_arr == str(class_pos)) | np.isin(labels_arr, neg)
    x, y = np.asarray(acts, dtype=np.float64)[mask], (labels_arr[mask] == str(class_pos)).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.zeros(acts.shape[-1], dtype=np.float64)
    rng = np.random.default_rng(seed)
    if len(y) > max_rows:
        keep = rng.choice(len(y), size=max_rows, replace=False)
        x, y = x[keep], y[keep]
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (x - mu) / sd
    folds = np.arange(len(y)) % 3
    rng.shuffle(folds)
    best_c, best_auc = c_grid[0], -1.0
    for c in c_grid:
        aucs = []
        for k in range(3):
            tr, te = folds != k, folds == k
            if y[tr].sum() in (0, tr.sum()) or y[te].sum() in (0, te.sum()):
                continue
            w, b = _fit_logistic(z[tr], y[tr], c)
            aucs.append(_rank_auc(z[te] @ w + b, y[te]))
        auc = float(np.nanmean(aucs)) if aucs else -1.0
        if auc > best_auc + 1e-12:
            best_c, best_auc = c, auc
    w, _ = _fit_logistic(z, y, best_c)
    w = w / sd
    n = np.linalg.norm(w)
    return w / n if n > 1e-12 else w


def dot_score(acts: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Projection onto the (unit) probe direction: the probe logit up to its bias."""
    a = np.asarray(acts, dtype=np.float64)
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[-1] != v.shape[0]:
        raise ValueError(f"act dim {a.shape[-1]} != direction dim {v.shape[0]}")
    return a @ v


dot_score.score_name = "probe_logit"
