"""Off-policy value estimators expressed as ratios of per-sample sums.

Every estimator returns per-sample ``numerator`` and ``denominator`` terms and
its value is ``sum(numerator) / sum(denominator)``. Plain averages use a
denominator of ones; SNIPS uses the importance weights. Writing them this way
lets one bootstrap routine handle all of them, including the self-normalised
ratio, without refitting anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ope_bench.simulator import LoggedData

ESTIMATORS: tuple[str, ...] = ("dm", "ips", "snips", "clipped-ips", "dr", "clipped-dr")
NEEDS_REWARD_MODEL = frozenset({"dm", "dr", "clipped-dr"})


@dataclass(frozen=True)
class RatioTerms:
    numerator: np.ndarray
    denominator: np.ndarray

    @property
    def value(self) -> float:
        return float(self.numerator.sum() / self.denominator.sum())


def clip_weights(weights: np.ndarray, cap: float) -> np.ndarray:
    """Cap importance weights at ``cap`` (the bias-for-variance trade)."""
    if cap <= 0:
        raise ValueError(f"clip cap must be positive, got {cap}")
    return np.minimum(weights, cap)


def ips_terms(data: LoggedData, cap: float | None = None) -> RatioTerms:
    w = data.weights if cap is None else clip_weights(data.weights, cap)
    return RatioTerms(w * data.rewards, np.ones(data.n))


def snips_terms(data: LoggedData) -> RatioTerms:
    w = data.weights
    return RatioTerms(w * data.rewards, w)


def dm_terms(data: LoggedData, q: np.ndarray) -> RatioTerms:
    _check_q(data, q)
    return RatioTerms(np.sum(data.target_probs * q, axis=1), np.ones(data.n))


def dr_terms(data: LoggedData, q: np.ndarray, cap: float | None = None) -> RatioTerms:
    _check_q(data, q)
    w = data.weights if cap is None else clip_weights(data.weights, cap)
    q_logged = q[np.arange(data.n), data.actions]
    direct = np.sum(data.target_probs * q, axis=1)
    return RatioTerms(direct + w * (data.rewards - q_logged), np.ones(data.n))


def estimator_terms(name: str, data: LoggedData, q: np.ndarray | None = None, cap: float = 20.0) -> RatioTerms:
    """Dispatch by estimator name. ``q`` is required for dm, dr and clipped-dr."""
    if name in NEEDS_REWARD_MODEL and q is None:
        raise ValueError(f"estimator {name!r} needs reward-model predictions q")
    if name == "dm":
        return dm_terms(data, q)  # type: ignore[arg-type]
    if name == "ips":
        return ips_terms(data)
    if name == "snips":
        return snips_terms(data)
    if name == "clipped-ips":
        return ips_terms(data, cap=cap)
    if name == "dr":
        return dr_terms(data, q)  # type: ignore[arg-type]
    if name == "clipped-dr":
        return dr_terms(data, q, cap=cap)  # type: ignore[arg-type]
    raise ValueError(f"unknown estimator {name!r}; choose from {', '.join(ESTIMATORS)}")


def _check_q(data: LoggedData, q: np.ndarray) -> None:
    if q.shape != data.target_probs.shape:
        raise ValueError(f"q has shape {q.shape}, expected {data.target_probs.shape}")
