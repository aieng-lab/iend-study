"""Dimension-matched isotropic reference distributions for direction cosines.

These references condition on the observed supports and aggregation weights.
They are not significance tests for data-dependent feature learning or pruning.
"""
from __future__ import annotations

import math
from numbers import Integral
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta


def dimension(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        raise ValueError(f"Cosine reference requires an integer dimension >=2, got {value!r}")
    return int(value)


def record_dimension(record: Mapping, hidden_dims: Mapping[str, int], *, layer: str | None = None) -> int:
    if layer is not None:
        if "n_coords_per_layer" in record:
            metadata = record["n_coords_per_layer"]
            if str(layer) in metadata:
                return dimension(metadata[str(layer)])
            if int(layer) in metadata:
                return dimension(metadata[int(layer)])
            raise ValueError(f"Missing dimension for compared layer {layer!r}")
        return dimension(hidden_dims[record["model"]])
    if "n_coords" in record:
        return dimension(record["n_coords"])
    if record["pair"] == "gradiend-cga":
        raise ValueError("Parameter-gradient comparisons require stored retained-support n_coords")
    layers = record.get("cos_W_plus_b_per_layer")
    if not isinstance(layers, Mapping) or not layers:
        raise ValueError(f"No coordinate metadata for {record.get('pair')} / {record.get('model')}")
    return sum(record_dimension(record, hidden_dims, layer=str(layer)) for layer in layers)


def mean_null_sd(dimensions: Sequence[int], weights: Sequence[float] | None = None) -> float:
    """SD of the same weighted mean of independently isotropic cosine draws."""
    dims = np.asarray([dimension(d) for d in dimensions], dtype=float)
    if not dims.size:
        raise ValueError("Cannot construct an empty isotropic reference")
    w = np.full(dims.size, 1 / dims.size) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != dims.shape or not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Reference weights must be finite, nonnegative, sum to one, and match dimensions")
    return float(np.sqrt(np.sum(w * w / dims)))


def mixture_interval(dimensions: Sequence[int], coverage: float = 0.95) -> tuple[float, float]:
    """Exact central interval of the equally weighted record-wise null mixture.

    If C is a cosine in R^d, (C+1)/2 follows Beta((d-1)/2,(d-1)/2).
    Pooling observations mixes these distributions; it does not average draws.
    """
    dims = [dimension(d) for d in dimensions]
    if not dims or not 0 < coverage < 1:
        raise ValueError("A nonempty dimension list and coverage in (0,1) are required")
    unique, counts = np.unique(dims, return_counts=True)
    a = (unique.astype(float) - 1) / 2
    weights = counts / counts.sum()
    q = (1 + coverage) / 2
    upper = brentq(lambda x: float(weights @ beta.cdf((x + 1) / 2, a, a)) - q,
                   0.0, 1.0, xtol=1e-13)
    return -upper, upper


def reference_audit(records: Sequence[Mapping], hidden_dims: Mapping[str, int]) -> dict:
    valid = [r for r in records if math.isfinite(float(r["cos_W_plus_b"]))]
    dims = [record_dimension(r, hidden_dims) for r in valid]
    lo, hi = mixture_interval(dims)
    return {"n": len(dims), "dimensions": dims, "pooled_interval_95": [lo, hi],
            "mean_null_sd": mean_null_sd(dims),
            "assumption": "independent isotropic directions conditional on observed supports; not an inferential test"}
