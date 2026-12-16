"""Deployment decision rules applied to an estimated improvement over the logging policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    naive_deploy: bool
    gated_deploy: bool


def naive_decision(delta_estimate: float) -> bool:
    """Deploy whenever the point estimate of the improvement is positive."""
    return delta_estimate > 0.0


def gated_decision(delta_lower_bound: float, margin: float = 0.0) -> bool:
    """Deploy only if the lower confidence bound of the improvement clears ``margin``."""
    return delta_lower_bound > margin


def decide(delta_estimate: float, delta_lower_bound: float, margin: float = 0.0) -> Decision:
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    return Decision(naive_decision(delta_estimate), gated_decision(delta_lower_bound, margin))
