"""Matplotlib visualizations (300 DPI) for the benchmark.

All functions use the non-interactive Agg backend and save directly to PNG, so
they run headless on the benchmark box. The six charts map onto the design
doc's "Visualization Requirements" section.
"""

from __future__ import annotations

import math
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmark.metrics import RequestCacheMetrics, rolling_hit_rate  # noqa: E402

DPI = 300


def _style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": DPI,
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _ttfts(records: Sequence[RequestCacheMetrics]) -> list[float]:
    return [r.ttft_ms for r in records if not math.isnan(r.ttft_ms)]


# --------------------------------------------------------------------------- #
# 1. TTFT CDF comparison (APC on vs off), log-x
# --------------------------------------------------------------------------- #
def plot_ttft_cdf(
    series: dict[str, Sequence[RequestCacheMetrics]],
    path: str,
    title: str = "TTFT CDF — APC on vs off",
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, records in series.items():
        ttfts = sorted(_ttfts(records))
        if not ttfts:
            continue
        y = np.arange(1, len(ttfts) + 1) / len(ttfts)
        ax.plot(ttfts, y, label=label, linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("TTFT (ms, log scale)")
    ax.set_ylabel("Cumulative fraction of requests")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. Cache hit rate over time (all scenarios)
# --------------------------------------------------------------------------- #
def plot_hit_rate_over_time(
    series: dict[str, Sequence[RequestCacheMetrics]],
    path: str,
    title: str = "Cumulative cache hit rate vs request index",
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, records in series.items():
        idx, rates = rolling_hit_rate(records)
        if idx:
            ax.plot(idx, [r * 100 for r in rates], label=label, linewidth=2)
    ax.set_xlabel("Request index (arrival order)")
    ax.set_ylabel("Cumulative block hit rate (%)")
    ax.set_ylim(-2, 102)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. Multi-turn TTFT heatmap (x=user, y=turn)
# --------------------------------------------------------------------------- #
def plot_multiturn_heatmap(
    records: Sequence[RequestCacheMetrics],
    path: str,
    title: str = "Multi-turn TTFT (ms) by user and turn",
) -> None:
    _style()
    users = sorted({r.user_id for r in records if r.user_id >= 0})
    turns = sorted({r.turn_number for r in records})
    if not users or not turns:
        return
    u_index = {u: i for i, u in enumerate(users)}
    t_index = {t: i for i, t in enumerate(turns)}
    grid = np.full((len(turns), len(users)), np.nan)
    for r in records:
        if r.user_id in u_index:
            grid[t_index[r.turn_number], u_index[r.user_id]] = r.ttft_ms

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdYlGn_r")
    ax.set_xlabel("User id")
    ax.set_ylabel("Turn number")
    ax.set_yticks(range(len(turns)))
    ax.set_yticklabels(turns)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("TTFT (ms)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. Prefix length vs TTFT improvement (scatter + regression) + hit-rate axis
# --------------------------------------------------------------------------- #
def plot_prefix_vs_ttft(
    prefix_lengths: Sequence[int],
    ttft_improvement_pct: Sequence[float],
    hit_rates: Sequence[float],
    path: str,
    title: str = "Shared prefix length vs TTFT improvement & hit rate",
) -> None:
    _style()
    fig, ax1 = plt.subplots(figsize=(7, 5))
    x = np.asarray(prefix_lengths, dtype=float)
    y = np.asarray(ttft_improvement_pct, dtype=float)

    ax1.scatter(x, y, color="tab:blue", s=60, zorder=3, label="TTFT improvement")
    if len(x) >= 2:
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax1.plot(xs, np.polyval(coef, xs), "--", color="tab:blue", alpha=0.7)
    ax1.set_xlabel("Shared system prompt length (tokens)")
    ax1.set_ylabel("TTFT improvement vs APC off (%)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(
        x, [h * 100 for h in hit_rates], "o-", color="tab:red", label="hit rate"
    )
    ax2.set_ylabel("Steady-state block hit rate (%)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(0, 100)
    ax2.grid(False)

    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 5. Eviction pressure curve
# --------------------------------------------------------------------------- #
def plot_eviction_pressure(
    pressure_ratio: Sequence[float],
    hit_rates: Sequence[float],
    path: str,
    ttft_p99: Sequence[float] | None = None,
    title: str = "Cache thrashing: hit rate vs prefix diversity",
) -> None:
    _style()
    fig, ax1 = plt.subplots(figsize=(7, 5))
    x = np.asarray(pressure_ratio, dtype=float)
    ax1.plot(x, [h * 100 for h in hit_rates], "o-", color="tab:blue", linewidth=2,
             label="hit rate")
    ax1.axvline(1.0, color="grey", linestyle=":", alpha=0.7)
    ax1.text(1.02, 5, "capacity", rotation=90, color="grey", fontsize=9)
    ax1.set_xlabel("distinct prefixes / cache capacity")
    ax1.set_ylabel("Block hit rate (%)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(-2, 102)
    if ttft_p99 is not None:
        ax2 = ax1.twinx()
        ax2.plot(x, ttft_p99, "s--", color="tab:red", alpha=0.8, label="p99 TTFT")
        ax2.set_ylabel("p99 TTFT (ms)", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax2.grid(False)
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. Eviction policy comparison (LRU vs FreqLRU vs OPT)
# --------------------------------------------------------------------------- #
def plot_eviction_policy_comparison(
    pressure_labels: Sequence[str],
    policy_hit_rates: dict[str, Sequence[float]],
    path: str,
    title: str = "Eviction policy hit rate (simulated)",
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(8, 5))
    n_levels = len(pressure_labels)
    policies = list(policy_hit_rates.keys())
    width = 0.8 / max(1, len(policies))
    x = np.arange(n_levels)
    for i, pol in enumerate(policies):
        vals = [v * 100 for v in policy_hit_rates[pol]]
        bars = ax.bar(x + i * width, vals, width, label=pol)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels(pressure_labels)
    ax.set_xlabel("Pressure level")
    ax.set_ylabel("Cache hit rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Helper: APC on/off TTFT bar chart with % improvement annotations (exp1)
# --------------------------------------------------------------------------- #
def plot_ttft_improvement_bars(
    scenarios: Sequence[str],
    ttft_off: Sequence[float],
    ttft_on: Sequence[float],
    path: str,
    metric: str = "p95",
    title: str = "TTFT: APC off vs on",
) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(scenarios))
    width = 0.38
    b1 = ax.bar(x - width / 2, ttft_off, width, label="APC off", color="tab:gray")
    b2 = ax.bar(x + width / 2, ttft_on, width, label="APC on", color="tab:green")
    ax.bar_label(b1, fmt="%.0f", fontsize=8)
    ax.bar_label(b2, fmt="%.0f", fontsize=8)
    for i in range(len(scenarios)):
        if ttft_off[i] and not math.isnan(ttft_off[i]) and ttft_off[i] > 0:
            imp = 100 * (ttft_off[i] - ttft_on[i]) / ttft_off[i]
            ymax = max(ttft_off[i], ttft_on[i])
            ax.annotate(
                f"{imp:+.0f}%",
                (x[i], ymax),
                textcoords="offset points",
                xytext=(0, 12),
                ha="center",
                fontweight="bold",
                color="tab:green" if imp > 0 else "tab:red",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel(f"{metric} TTFT (ms)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
