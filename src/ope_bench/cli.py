"""Command-line entry point: ``ope-bench run`` and ``ope-bench scenarios``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ope_bench.benchmark import BenchmarkResult, BenchmarkSettings, run_benchmark
from ope_bench.estimators import ESTIMATORS
from ope_bench.scenarios import SCENARIOS, get_scenario

app = typer.Typer(add_completion=False, help="Off-policy evaluation bench: when does importance sampling mislead?")
console = Console()


@app.command()
def scenarios() -> None:
    """List the built-in scenarios."""
    for cfg in SCENARIOS.values():
        console.print(f"[bold]{cfg.name}[/bold]: {cfg.description}")


@app.command()
def run(
    scenario: str = typer.Option("heavy-tail", help=f"One of: {', '.join(SCENARIOS)}"),
    reps: int = typer.Option(200, min=1, help="Seeded replications (fresh logged dataset each)."),
    n_boot: int = typer.Option(200, min=10, help="Bootstrap resamples per replication."),
    clip: float = typer.Option(20.0, min=1.0, help="Weight cap for clipped-ips and clipped-dr."),
    alpha: float = typer.Option(0.05, min=0.001, max=0.49, help="One-sided level of the gate's lower bound."),
    margin: float = typer.Option(0.0, min=0.0, help="Required improvement for the gate to deploy."),
    seed: int = typer.Option(0, help="Master seed for all replications."),
    estimators: Optional[str] = typer.Option(None, help=f"Comma list from: {', '.join(ESTIMATORS)}"),
    figure: Optional[Path] = typer.Option(None, help="Save the two-panel PNG here."),
    csv: Optional[Path] = typer.Option(None, help="Save per-replication rows here."),
) -> None:
    """Run the replication study for one scenario and print the results table."""
    try:
        config = get_scenario(scenario)
        names = tuple(e.strip() for e in estimators.split(",")) if estimators else ESTIMATORS
        settings = BenchmarkSettings(
            reps=reps, n_boot=n_boot, alpha=alpha, clip_cap=clip, margin=margin, seed=seed, estimators=names
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    start = time.perf_counter()
    result = run_benchmark(config, settings)
    elapsed = time.perf_counter() - start
    _print_result(result, elapsed)

    if figure is not None:
        from ope_bench.plotting import plot_result

        console.print(f"figure: {plot_result(result, figure)}")
    if csv is not None:
        csv.parent.mkdir(parents=True, exist_ok=True)
        result.per_rep.to_csv(csv, index=False)
        console.print(f"per-replication rows: {csv}")


def _print_result(result: BenchmarkResult, elapsed: float) -> None:
    cfg, s, w = result.config, result.settings, result.weights
    console.print(f"[bold]{cfg.name}[/bold] - {cfg.description}")
    console.print(
        f"true value: new policy {result.true_target_value:.4f}, logging {result.true_logging_value:.4f}, "
        f"true gain {result.true_delta:+.4f}"
    )
    console.print(
        f"weights: median ESS {w['ess'].median():.1f} of n={cfg.n_logs}, "
        f"median max-weight share {w['max_weight_share'].median():.1%}, "
        f"median max weight {w['max_weight'].median():.0f}, "
        f"{w['clipped_fraction'].mean():.2%} of rows above cap {s.clip_cap:g}"
    )
    deploy_label = "FPR" if result.true_delta < 0 else "power"
    table = Table(title=f"{s.reps} replications, {s.n_boot} bootstrap resamples, alpha={s.alpha} ({elapsed:.1f}s)")
    for col in ("estimator", "mean", "bias", "std", "RMSE", f"{1 - 2 * s.alpha:.0%} CI cover"):
        table.add_column(col, justify="right")
    table.add_column(f"naive {deploy_label}", justify="right")
    table.add_column(f"gated {deploy_label}", justify="right")
    for name, row in result.summary().iterrows():
        table.add_row(
            str(name),
            f"{row['mean']:.4f}",
            f"{row['bias']:+.4f}",
            f"{row['std']:.4f}",
            f"{row['rmse']:.4f}",
            f"{row['coverage']:.1%}",
            f"{row['naive_deploy']:.1%}",
            f"{row['gated_deploy']:.1%}",
        )
    console.print(table)

    spot = result.spotlight("ips")
    if spot is not None:
        console.print(
            f"Replication {int(spot['rep'].iloc[0])}: plain IPS says ship a policy that is truly worse "
            f"({result.true_delta:+.4f})."
        )
        for _, r in spot.iterrows():
            verdict = "DEPLOY" if r["gated_deploy"] else "reject"
            console.print(
                f"  {r['estimator']:>12}  gain {r['delta']:+.4f}  lower bound {r['delta_lower']:+.4f}  gate: {verdict}"
            )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
