"""README figure: estimate spread per estimator and deploy rates with and without the gate."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ope_bench.benchmark import BenchmarkResult  # noqa: E402

NAIVE_COLOR = "#257de0"
GATED_COLOR = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"


def plot_result(result: BenchmarkResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(result.settings.estimators)
    df = result.per_rep
    summary = result.summary()
    rate_kind = "false-positive" if result.true_delta < 0 else "true-positive"

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.patch.set_facecolor("white")

    deltas = [df.loc[df["estimator"] == n, "delta"].to_numpy() for n in names]
    ax_l.boxplot(
        deltas,
        vert=False,
        widths=0.55,
        showfliers=False,
        medianprops={"color": TEXT, "linewidth": 2},
        boxprops={"color": TEXT_MUTED},
        whiskerprops={"color": TEXT_MUTED},
        capprops={"color": TEXT_MUTED},
    )
    rng = np.random.default_rng(0)
    for i, d in enumerate(deltas, start=1):
        ax_l.scatter(d, i + rng.uniform(-0.18, 0.18, d.size), s=8, color=TEXT_MUTED, alpha=0.35, linewidths=0)
    ax_l.axvline(result.true_delta, color=TEXT, linewidth=1.6, linestyle="--")
    ax_l.axvline(0.0, color=TEXT_MUTED, linewidth=1, linestyle=":")
    ax_l.text(result.true_delta, len(names) + 0.62, f" true gain {result.true_delta:+.3f}", color=TEXT, fontsize=9)
    ax_l.set_yticks(range(1, len(names) + 1), names)
    ax_l.set_ylim(0.4, len(names) + 0.9)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("estimated gain over logging policy (per replication)", color=TEXT)
    ax_l.set_title("Estimate spread across replications", color=TEXT, loc="left")

    y = np.arange(len(names))
    h = 0.36
    naive = summary["naive_deploy"].to_numpy()
    gated = summary["gated_deploy"].to_numpy()
    ax_r.barh(y - h / 2, naive, height=h - 0.02, color=NAIVE_COLOR, label="deploy if estimate > 0")
    ax_r.barh(y + h / 2, gated, height=h - 0.02, color=GATED_COLOR, label="deploy if lower bound > 0")
    for yi, v in zip(y - h / 2, naive):
        ax_r.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=8, color=TEXT)
    for yi, v in zip(y + h / 2, gated):
        ax_r.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=8, color=TEXT)
    ax_r.set_yticks(y, names)
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, max(1.0, float(naive.max()) + 0.1))
    ax_r.set_xlabel(f"share of replications that deploy ({rate_kind} rate)", color=TEXT)
    ax_r.set_title("Deploy decisions", color=TEXT, loc="left")
    ax_r.legend(loc="lower right", frameon=False, fontsize=9)

    for ax in (ax_l, ax_r):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_MUTED)

    s = result.settings
    fig.suptitle(
        f"{result.config.name}: {s.reps} replications, n={result.config.n_logs} logs each, "
        f"clip cap {s.clip_cap:g}, one-sided {1 - s.alpha:.0%} bootstrap bound",
        color=TEXT,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
