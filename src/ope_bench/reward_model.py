"""Cross-fitted reward model q(x, a) used by the direct method and doubly robust."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from ope_bench.simulator import LoggedData


def action_features(features: np.ndarray, actions: np.ndarray, n_actions: int) -> np.ndarray:
    """One-hot action plus context-by-action interactions (a separate linear model per action)."""
    n, d = features.shape
    onehot = np.zeros((n, n_actions))
    onehot[np.arange(n), actions] = 1.0
    interactions = (features[:, :, None] * onehot[:, None, :]).reshape(n, d * n_actions)
    return np.hstack([onehot, interactions])


def _predict_all_actions(model: Ridge, features: np.ndarray, n_actions: int) -> np.ndarray:
    n = features.shape[0]
    out = np.empty((n, n_actions))
    for a in range(n_actions):
        out[:, a] = model.predict(action_features(features, np.full(n, a), n_actions))
    return np.clip(out, 0.0, 1.0)


def fit_predict_q(
    data: LoggedData,
    n_actions: int,
    n_folds: int = 2,
    alpha: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Return an (n, n_actions) matrix of out-of-fold reward predictions.

    Each row is predicted by a model that never saw that row, so the doubly
    robust correction term is not shrunk by in-sample overfitting.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2 for cross-fitting")
    rng = np.random.default_rng(seed)
    folds = rng.permutation(data.n) % n_folds
    q = np.empty((data.n, n_actions))
    for k in range(n_folds):
        train, test = folds != k, folds == k
        model = Ridge(alpha=alpha)
        model.fit(action_features(data.features[train], data.actions[train], n_actions), data.rewards[train])
        q[test] = _predict_all_actions(model, data.features[test], n_actions)
    return q
