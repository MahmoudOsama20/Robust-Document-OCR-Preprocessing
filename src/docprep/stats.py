"""Cluster bootstrap confidence intervals.

Frames from the same clip (same document, condition and phone, 1 s apart) are strongly
correlated, so resampling individual fields would give falsely narrow intervals. We
resample whole clips instead (cluster bootstrap; Field & Welsh, 2007).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence[str],
                         n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0) -> tuple[float, float, float]:
    """(mean, lower, upper) of `values`, resampling `clusters` with replacement."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    labels, idx = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(idx, weights=v, minlength=len(labels))
    counts = np.bincount(idx, minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)
