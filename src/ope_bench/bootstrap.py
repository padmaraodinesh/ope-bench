"""Paired nonparametric bootstrap for ratio estimators.

The reward model is held fixed across resamples (it is cross-fitted once per
replication), so DM and DR intervals ignore model-fitting variance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ope_bench.estimators import RatioTerms


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper


def resample_counts(rng: np.random.Generator, n: int, n_boot: int) -> np.ndarray:
    """(n_boot, n) matrix: how often each logged row appears in each resample."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)


def bootstrap_values(terms: RatioTerms, counts: np.ndarray) -> np.ndarray:
    return (counts @ terms.numerator) / (counts @ terms.denominator)


def bootstrap_deltas(terms: RatioTerms, rewards: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Resampled (target estimate - logged mean reward), paired on the same rows."""
    n = rewards.shape[0]
    return bootstrap_values(terms, counts) - (counts @ rewards) / n


def percentile_interval(point: float, draws: np.ndarray, alpha: float) -> Interval:
    """Two-sided (1 - 2*alpha) percentile interval; its lower end is a (1 - alpha) one-sided bound."""
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return Interval(point, float(lo), float(hi))
