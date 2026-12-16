import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ope_bench.benchmark import BenchmarkSettings, run_benchmark
from ope_bench.bootstrap import bootstrap_deltas, bootstrap_values, percentile_interval, resample_counts
from ope_bench.cli import app
from ope_bench.estimators import RatioTerms
from ope_bench.gate import decide, gated_decision, naive_decision
from ope_bench.scenarios import get_scenario


def test_gate_logic() -> None:
    assert naive_decision(0.01) and not naive_decision(-0.01) and not naive_decision(0.0)
    assert gated_decision(0.001) and not gated_decision(-0.001)
    assert not gated_decision(0.01, margin=0.02)
    d = decide(delta_estimate=0.08, delta_lower_bound=-0.2)
    assert d.naive_deploy and not d.gated_deploy
    with pytest.raises(ValueError):
        decide(0.1, 0.05, margin=-1.0)


def test_bootstrap_counts_and_ratio() -> None:
    rng = np.random.default_rng(0)
    counts = resample_counts(rng, 100, 50)
    assert counts.shape == (50, 100)
    np.testing.assert_array_equal(counts.sum(axis=1), 100)
    terms = RatioTerms(np.full(100, 2.0), np.full(100, 4.0))
    np.testing.assert_allclose(bootstrap_values(terms, counts), 0.5)
    np.testing.assert_allclose(bootstrap_deltas(terms, np.full(100, 0.5), counts), 0.0)


def test_percentile_interval() -> None:
    ci = percentile_interval(0.5, np.linspace(0, 1, 1001), alpha=0.05)
    assert ci.lower == pytest.approx(0.05) and ci.upper == pytest.approx(0.95)
    assert ci.contains(0.5) and not ci.contains(0.99)
    with pytest.raises(ValueError):
        percentile_interval(0.5, np.zeros(3), alpha=0.6)


SMALL = BenchmarkSettings(reps=12, n_boot=60, seed=11)


def test_benchmark_is_reproducible_with_seed() -> None:
    cfg = get_scenario("heavy-tail")
    a = run_benchmark(cfg, SMALL)
    b = run_benchmark(cfg, SMALL)
    pd.testing.assert_frame_equal(a.per_rep, b.per_rep)
    c = run_benchmark(cfg, BenchmarkSettings(reps=12, n_boot=60, seed=12))
    assert not np.allclose(a.per_rep["estimate"], c.per_rep["estimate"])


def test_summary_shape_and_ranges() -> None:
    result = run_benchmark(get_scenario("heavy-tail"), SMALL)
    summary = result.summary()
    assert list(summary.index) == list(SMALL.estimators)
    for col in ("coverage", "naive_deploy", "gated_deploy"):
        assert summary[col].between(0, 1).all()
    assert len(result.per_rep) == SMALL.reps * len(SMALL.estimators)
    assert len(result.weights) == SMALL.reps and (result.weights["ess"] < 2000).all()
    assert result.true_delta < 0


def test_gate_rejects_where_naive_ips_ships_a_worse_policy() -> None:
    result = run_benchmark(get_scenario("heavy-tail"), BenchmarkSettings(reps=60, n_boot=100, seed=0))
    s = result.summary()
    assert s.loc["ips", "naive_deploy"] > 0.25
    assert s.loc["clipped-dr", "gated_deploy"] <= 0.05
    spot = result.spotlight("ips")
    assert spot is not None
    ips_row = spot.set_index("estimator").loc["ips"]
    assert ips_row["naive_deploy"] and ips_row["delta"] > 0
    assert not spot.set_index("estimator").loc["clipped-dr", "gated_deploy"]


def test_cli_run_prints_table(tmp_path) -> None:
    out = tmp_path / "rows.csv"
    res = CliRunner().invoke(
        app, ["run", "--scenario", "heavy-tail", "--reps", "5", "--n-boot", "30", "--csv", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "clipped-dr" in res.output and "true gain" in res.output
    assert len(pd.read_csv(out)) == 5 * 6
    bad = CliRunner().invoke(app, ["run", "--scenario", "nope"])
    assert bad.exit_code != 0
