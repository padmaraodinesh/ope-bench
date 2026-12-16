import numpy as np
import pytest

from ope_bench.diagnostics import effective_sample_size, max_weight_share
from ope_bench.reward_model import fit_predict_q
from ope_bench.scenarios import SCENARIOS, get_scenario
from ope_bench.simulator import BanditEnvironment, ScenarioConfig


def test_policies_are_distributions_and_rare_actions_are_rare() -> None:
    env = BanditEnvironment(get_scenario("heavy-tail"))
    for policy in (env.logging_policy, env.target_policy):
        np.testing.assert_allclose(policy.sum(axis=1), 1.0)
        assert (policy > 0).all()
    np.testing.assert_allclose(env.logging_policy[:, [7, 8, 9]], 0.005)


def test_heavy_tail_target_is_truly_worse_and_win_variant_is_better() -> None:
    worse = BanditEnvironment(get_scenario("heavy-tail"))
    better = BanditEnvironment(get_scenario("heavy-tail-win"))
    assert worse.target_value < worse.logging_value
    assert better.target_value > better.logging_value


def test_exact_value_matches_large_on_policy_rollout() -> None:
    env = BanditEnvironment(get_scenario("light-tail"))
    rng = np.random.default_rng(0)
    data = env.sample_logs(rng, 200_000)
    assert data.rewards.mean() == pytest.approx(env.logging_value, abs=0.005)


def test_propensities_match_logged_actions() -> None:
    env = BanditEnvironment(get_scenario("heavy-tail"))
    data = env.sample_logs(np.random.default_rng(1), 1000)
    np.testing.assert_allclose(data.logging_propensity, env.logging_policy[data.context_idx, data.actions])
    assert data.weights.mean() == pytest.approx(1.0, abs=0.5)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ScenarioConfig(name="bad", rare_actions=(12,))
    with pytest.raises(ValueError):
        ScenarioConfig(name="bad", rare_actions=(1, 2), rare_prob=0.6)
    with pytest.raises(ValueError, match="unknown scenario"):
        get_scenario("nope")
    assert set(SCENARIOS) == {"light-tail", "heavy-tail", "heavy-tail-win"}


def test_ess_formula() -> None:
    assert effective_sample_size(np.ones(50)) == pytest.approx(50.0)
    w = np.array([1.0, 2.0, 3.0])
    assert effective_sample_size(w) == pytest.approx(36.0 / 14.0)
    assert effective_sample_size(np.array([0.0, 0.0, 9.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        effective_sample_size(np.array([1.0, -1.0]))


def test_max_weight_share() -> None:
    assert max_weight_share(np.array([1.0, 1.0, 2.0])) == pytest.approx(0.5)
    assert max_weight_share(np.zeros(3)) == 0.0


def test_reward_model_is_out_of_fold_and_bounded() -> None:
    env = BanditEnvironment(get_scenario("light-tail"))
    data = env.sample_logs(np.random.default_rng(2), 600)
    q = fit_predict_q(data, env.config.n_actions, seed=0)
    assert q.shape == (600, env.config.n_actions)
    assert q.min() >= 0.0 and q.max() <= 1.0
    with pytest.raises(ValueError):
        fit_predict_q(data, env.config.n_actions, n_folds=1)
