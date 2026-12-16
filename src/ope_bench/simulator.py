"""Contextual bandit simulator with an exactly computable policy value.

Contexts are drawn uniformly from a fixed finite pool, so the value of any
policy is an exact finite sum and estimator error is measured without Monte
Carlo noise in the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters that fully determine a bandit environment and its two policies.

    ``rare_actions`` are the actions the logging policy almost never takes
    (each gets probability ``rare_prob`` in every context). The target policy
    adds ``target_rare_bonus`` to the score of those actions, which is what
    produces heavy-tailed importance weights. ``rare_reward_shift`` moves the
    true reward of the rare actions up or down on the logit scale.
    """

    name: str
    description: str = ""
    n_contexts: int = 500
    n_actions: int = 10
    dim: int = 5
    n_logs: int = 2000
    rare_actions: tuple[int, ...] = ()
    rare_prob: float = 0.01
    logging_temp: float = 4.0
    target_temp: float = 4.0
    target_rare_bonus: float = 0.0
    rare_reward_shift: float = 0.0
    env_seed: int = 7

    def __post_init__(self) -> None:
        if self.n_contexts < 1 or self.n_actions < 2 or self.dim < 1 or self.n_logs < 2:
            raise ValueError("n_contexts>=1, n_actions>=2, dim>=1 and n_logs>=2 are required")
        if any(a < 0 or a >= self.n_actions for a in self.rare_actions):
            raise ValueError(f"rare_actions {self.rare_actions} out of range for {self.n_actions} actions")
        if len(set(self.rare_actions)) >= self.n_actions:
            raise ValueError("at least one action must not be rare")
        if self.rare_actions and not 0.0 < self.rare_prob * len(self.rare_actions) < 1.0:
            raise ValueError("rare_prob * len(rare_actions) must lie in (0, 1)")


@dataclass(frozen=True)
class LoggedData:
    """Bandit feedback collected by the logging policy."""

    context_idx: np.ndarray
    features: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    logging_propensity: np.ndarray
    target_probs: np.ndarray

    @property
    def n(self) -> int:
        return int(self.actions.shape[0])

    @property
    def weights(self) -> np.ndarray:
        """Importance weights pi(a_i | x_i) / mu(a_i | x_i)."""
        idx = np.arange(self.n)
        return self.target_probs[idx, self.actions] / self.logging_propensity


def softmax(scores: np.ndarray, temp: float) -> np.ndarray:
    z = temp * scores
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class BanditEnvironment:
    """A fixed environment: context pool, mean rewards and both policies."""

    config: ScenarioConfig
    features: np.ndarray = field(init=False)
    mean_reward: np.ndarray = field(init=False)
    logging_policy: np.ndarray = field(init=False)
    target_policy: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        cfg = self.config
        rng = np.random.default_rng(cfg.env_seed)
        self.features = rng.normal(size=(cfg.n_contexts, cfg.dim))
        theta = rng.normal(scale=0.6, size=(cfg.dim, cfg.n_actions))
        bias = rng.normal(scale=0.3, size=cfg.n_actions)
        logits = self.features @ theta + bias
        rare = np.zeros(cfg.n_actions, dtype=bool)
        rare[list(cfg.rare_actions)] = True
        logits[:, rare] += cfg.rare_reward_shift
        self.mean_reward = _sigmoid(logits)

        noisy_view = self.mean_reward + rng.normal(scale=0.05, size=self.mean_reward.shape)
        self.logging_policy = self._logging_from_scores(noisy_view, rare)

        target_scores = self.mean_reward + cfg.target_rare_bonus * rare
        self.target_policy = softmax(target_scores, cfg.target_temp)

    def _logging_from_scores(self, scores: np.ndarray, rare: np.ndarray) -> np.ndarray:
        cfg = self.config
        if not rare.any():
            return softmax(scores, cfg.logging_temp)
        common = softmax(scores[:, ~rare], cfg.logging_temp)
        policy = np.empty_like(scores)
        policy[:, rare] = cfg.rare_prob
        policy[:, ~rare] = common * (1.0 - cfg.rare_prob * rare.sum())
        return policy

    def policy_value(self, policy: np.ndarray) -> float:
        """Exact expected reward of ``policy`` under uniform contexts."""
        if policy.shape != self.mean_reward.shape:
            raise ValueError(f"policy shape {policy.shape} != {self.mean_reward.shape}")
        return float(np.mean(np.sum(policy * self.mean_reward, axis=1)))

    @property
    def logging_value(self) -> float:
        return self.policy_value(self.logging_policy)

    @property
    def target_value(self) -> float:
        return self.policy_value(self.target_policy)

    def sample_logs(self, rng: np.random.Generator, n: int | None = None) -> LoggedData:
        """Collect ``n`` rounds of feedback by running the logging policy."""
        n = self.config.n_logs if n is None else n
        ctx = rng.integers(0, self.config.n_contexts, size=n)
        probs = self.logging_policy[ctx]
        u = rng.random(n)[:, None]
        actions = np.minimum((probs.cumsum(axis=1) < u).sum(axis=1), self.config.n_actions - 1)
        rewards = (rng.random(n) < self.mean_reward[ctx, actions]).astype(float)
        return LoggedData(
            context_idx=ctx,
            features=self.features[ctx],
            actions=actions,
            rewards=rewards,
            logging_propensity=probs[np.arange(n), actions],
            target_probs=self.target_policy[ctx],
        )
