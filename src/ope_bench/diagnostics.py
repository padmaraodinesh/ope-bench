"""Importance-weight diagnostics that flag when IPS-style estimates cannot be trusted."""

from __future__ import annotations

import numpy as np


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size: (sum w)^2 / sum w^2."""
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        raise ValueError("weights must be non-empty")
    if np.any(w < 0):
        raise ValueError("importance weights must be non-negative")
    sq = float(np.sum(w**2))
    return 0.0 if sq == 0.0 else float(np.sum(w) ** 2 / sq)


def max_weight_share(weights: np.ndarray) -> float:
    """Fraction of the total weight carried by the single largest sample."""
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    return 0.0 if total == 0.0 else float(w.max() / total)
