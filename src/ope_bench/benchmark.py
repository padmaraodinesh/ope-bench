"""Seeded replication study: estimator error, CI coverage and deploy-decision rates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ope_bench.bootstrap import bootstrap_deltas, bootstrap_values, percentile_interval, resample_counts
from ope_bench.diagnostics import effective_sample_size, max_weight_share
from ope_bench.estimators import ESTIMATORS, NEEDS_REWARD_MODEL, estimator_terms
from ope_bench.gate import decide
from ope_bench.reward_model import fit_predict_q
from ope_bench.simulator import BanditEnvironment, ScenarioConfig


@dataclass(frozen=True)
class BenchmarkSettings:
    reps: int = 200
    n_boot: int = 200
    alpha: float = 0.05
    clip_cap: float = 20.0
    margin: float = 0.0
    seed: int = 0
    estimators: tuple[str, ...] = ESTIMATORS

    def __post_init__(self) -> None:
        if self.reps < 1:
            raise ValueError("reps must be >= 1")
        unknown = set(self.estimators) - set(ESTIMATORS)
        if unknown:
            raise ValueError(f"unknown estimators: {sorted(unknown)}")


@dataclass
class BenchmarkResult:
    config: ScenarioConfig
    settings: BenchmarkSettings
    true_target_value: float
    true_logging_value: float
    per_rep: pd.DataFrame
    weights: pd.DataFrame

    @property
    def true_delta(self) -> float:
        return self.true_target_value - self.true_logging_value

    def summary(self) -> pd.DataFrame:
        """One row per estimator: error metrics, interval coverage and deploy rates."""
        df = self.per_rep
        truth = self.true_target_value
        grouped = df.groupby("estimator", sort=False)
        out = pd.DataFrame(
            {
                "mean": grouped["estimate"].mean(),
                "bias": grouped["estimate"].mean() - truth,
                "std": grouped["estimate"].std(ddof=1),
                "rmse": grouped["estimate"].apply(lambda s: float(np.sqrt(np.mean((s - truth) ** 2)))),
                "coverage": grouped["covers_truth"].mean(),
                "naive_deploy": grouped["naive_deploy"].mean(),
                "gated_deploy": grouped["gated_deploy"].mean(),
            }
        )
        return out.reindex(list(self.settings.estimators))

    def spotlight(self, estimator: str = "ips") -> pd.DataFrame | None:
        """All estimators on the first replication where ``estimator`` naively recommends a worse policy."""
        if self.true_delta >= 0:
            return None
        df = self.per_rep
        hits = df[(df["estimator"] == estimator) & df["naive_deploy"]]
        if hits.empty:
            return None
        rep = int(hits["rep"].iloc[0])
        cols = ["estimator", "delta", "delta_lower", "naive_deploy", "gated_deploy"]
        return df.loc[df["rep"] == rep, cols].assign(rep=rep).reset_index(drop=True)


def run_replication(
    env: BanditEnvironment,
    rng: np.random.Generator,
    settings: BenchmarkSettings,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    data = env.sample_logs(rng)
    q = None
    if NEEDS_REWARD_MODEL & set(settings.estimators):
        q = fit_predict_q(data, env.config.n_actions, seed=int(rng.integers(2**31)))
    counts = resample_counts(rng, data.n, settings.n_boot)
    logged_mean = float(data.rewards.mean())

    rows: list[dict[str, object]] = []
    for name in settings.estimators:
        terms = estimator_terms(name, data, q, cap=settings.clip_cap)
        value_ci = percentile_interval(terms.value, bootstrap_values(terms, counts), settings.alpha)
        delta_ci = percentile_interval(
            terms.value - logged_mean, bootstrap_deltas(terms, data.rewards, counts), settings.alpha
        )
        decision = decide(delta_ci.estimate, delta_ci.lower, settings.margin)
        rows.append(
            {
                "estimator": name,
                "estimate": value_ci.estimate,
                "lower": value_ci.lower,
                "upper": value_ci.upper,
                "covers_truth": value_ci.contains(env.target_value),
                "delta": delta_ci.estimate,
                "delta_lower": delta_ci.lower,
                "naive_deploy": decision.naive_deploy,
                "gated_deploy": decision.gated_deploy,
            }
        )
    w = data.weights
    diag = {
        "ess": effective_sample_size(w),
        "max_weight_share": max_weight_share(w),
        "max_weight": float(w.max()),
        "clipped_fraction": float(np.mean(w > settings.clip_cap)),
    }
    return rows, diag


def run_benchmark(config: ScenarioConfig, settings: BenchmarkSettings) -> BenchmarkResult:
    env = BanditEnvironment(config)
    children = np.random.SeedSequence(settings.seed).spawn(settings.reps)
    all_rows: list[dict[str, object]] = []
    diags: list[dict[str, float]] = []
    for rep, child in enumerate(children):
        rows, diag = run_replication(env, np.random.default_rng(child), settings)
        all_rows.extend({**row, "rep": rep} for row in rows)
        diags.append({**diag, "rep": rep})
    return BenchmarkResult(
        config=config,
        settings=settings,
        true_target_value=env.target_value,
        true_logging_value=env.logging_value,
        per_rep=pd.DataFrame(all_rows),
        weights=pd.DataFrame(diags),
    )


def summarize_many(results: Sequence[BenchmarkResult]) -> pd.DataFrame:
    frames = [r.summary().assign(scenario=r.config.name) for r in results]
    return pd.concat(frames).reset_index().set_index(["scenario", "estimator"])
