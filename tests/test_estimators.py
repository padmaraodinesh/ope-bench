import numpy as np
import pytest

from ope_bench.estimators import (
    ESTIMATORS,
    clip_weights,
    dm_terms,
    dr_terms,
    estimator_terms,
    ips_terms,
    snips_terms,
)
from ope_bench.reward_model import fit_predict_q
from ope_bench.scenarios import get_scenario
from ope_bench.simulator import BanditEnvironment, LoggedData


@pytest.fixture(scope="module")
def light_env() -> BanditEnvironment:
    return BanditEnvironment(get_scenario("light-tail"))


def test_ips_is_unbiased_on_light_tail(light_env: BanditEnvironment) -> None:
    rng = np.random.default_rng(123)
    estimates = np.array([ips_terms(light_env.sample_logs(rng, 500)).value for _ in range(400)])
    standard_error = estimates.std(ddof=1) / np.sqrt(estimates.size)
    assert abs(estimates.mean() - light_env.target_value) < 3 * standard_error


def test_snips_is_self_normalised(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(1), 300)
    w = data.weights
    terms = snips_terms(data)
    assert terms.value == pytest.approx(np.sum(w * data.rewards) / np.sum(w))
    scaled = snips_terms(
        LoggedData(
            data.context_idx,
            data.features,
            data.actions,
            data.rewards,
            data.logging_propensity * 0.5,
            data.target_probs,
        )
    )
    assert scaled.value == pytest.approx(terms.value)


def test_snips_of_constant_reward_is_that_constant(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(2), 300)
    const = LoggedData(
        data.context_idx, data.features, data.actions, np.full(data.n, 0.37), data.logging_propensity, data.target_probs
    )
    assert snips_terms(const).value == pytest.approx(0.37)
    assert ips_terms(const).value != pytest.approx(0.37)


def test_dr_equals_dm_when_correction_vanishes(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(3), 400)
    q = fit_predict_q(data, light_env.config.n_actions)
    q[np.arange(data.n), data.actions] = data.rewards
    assert dr_terms(data, q).value == pytest.approx(dm_terms(data, q).value)


def test_dr_equals_dm_with_zero_weights(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(4), 400)
    q = fit_predict_q(data, light_env.config.n_actions)
    tiny = dr_terms(data, q, cap=1e-12).value
    assert tiny == pytest.approx(dm_terms(data, q).value, abs=1e-9)


def test_dr_equals_ips_when_reward_model_is_zero(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(5), 400)
    q = np.zeros_like(data.target_probs)
    assert dr_terms(data, q).value == pytest.approx(ips_terms(data).value)


def test_clipping_caps_weights() -> None:
    w = np.array([0.1, 3.0, 50.0, 400.0])
    clipped = clip_weights(w, 20.0)
    assert clipped.max() == 20.0
    np.testing.assert_array_equal(clipped[:2], w[:2])
    with pytest.raises(ValueError):
        clip_weights(w, 0.0)


def test_clipped_ips_never_exceeds_ips_for_nonnegative_rewards() -> None:
    env = BanditEnvironment(get_scenario("heavy-tail"))
    data = env.sample_logs(np.random.default_rng(6))
    assert ips_terms(data, cap=5.0).value <= ips_terms(data).value


def test_dispatch_covers_all_estimators_and_rejects_bad_input(light_env: BanditEnvironment) -> None:
    data = light_env.sample_logs(np.random.default_rng(7), 200)
    q = fit_predict_q(data, light_env.config.n_actions)
    for name in ESTIMATORS:
        assert np.isfinite(estimator_terms(name, data, q).value)
    with pytest.raises(ValueError, match="needs reward-model"):
        estimator_terms("dr", data, None)
    with pytest.raises(ValueError, match="unknown estimator"):
        estimator_terms("magic", data, q)
    with pytest.raises(ValueError, match="shape"):
        dm_terms(data, q[:, :3])
