"""Metrics dataclasses and aggregation for the KV-cache benchmark.

This module is deliberately free of any ``vllm`` import so that result files
(CSV / JSON) can be loaded and analysed on a machine without a GPU.

Two record types are produced during a run:

* :class:`RequestCacheMetrics` — one row per request (per turn for multiturn).
* :class:`CacheSnapshotMetrics` — one row per ~1s engine snapshot.

The aggregation helpers compute the statistics the experiments report:
percentile TTFT, throughput, rolling-window hit rate, warm-up detection and a
Mann-Whitney U significance test between two TTFT distributions.
"""

from __future__ import annotations

import csv
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

DEFAULT_BLOCK_SIZE = 16


# --------------------------------------------------------------------------- #
# Record types
# --------------------------------------------------------------------------- #
@dataclass
class RequestCacheMetrics:
    """Per-request KV-cache + latency metrics."""

    request_id: str
    arrival_time: float
    prompt_len: int
    output_len: int
    num_prompt_blocks: int  # total blocks needed for the prompt
    num_cached_blocks: int  # blocks served from cache (hits)
    num_computed_blocks: int  # blocks that had to be computed (misses)
    cache_hit_rate: float  # num_cached_blocks / num_prompt_blocks
    ttft_ms: float  # time to first token
    total_latency_ms: float
    workload_type: str  # "random" | "shared_prompt" | "multiturn"
    turn_number: int = 0  # multiturn: which turn (0 for single-turn workloads)
    user_id: int = -1  # multiturn: which simulated user (-1 otherwise)
    apc_enabled: bool = True
    is_warmup: bool = False
    config_label: str = ""  # free-form tag (e.g. prefix length, N distinct)

    @staticmethod
    def from_tokens(
        *,
        request_id: str,
        arrival_time: float,
        prompt_len: int,
        output_len: int,
        num_cached_tokens: int,
        ttft_ms: float,
        total_latency_ms: float,
        workload_type: str,
        block_size: int = DEFAULT_BLOCK_SIZE,
        turn_number: int = 0,
        user_id: int = -1,
        apc_enabled: bool = True,
        is_warmup: bool = False,
        config_label: str = "",
    ) -> "RequestCacheMetrics":
        """Build a record from raw token counts (the engine's native units)."""
        num_prompt_blocks = max(1, math.ceil(prompt_len / block_size))
        # Cache hits are always reported on block-aligned token counts.
        num_cached_blocks = min(num_prompt_blocks, num_cached_tokens // block_size)
        num_computed_blocks = num_prompt_blocks - num_cached_blocks
        hit_rate = num_cached_blocks / num_prompt_blocks if num_prompt_blocks else 0.0
        return RequestCacheMetrics(
            request_id=request_id,
            arrival_time=arrival_time,
            prompt_len=prompt_len,
            output_len=output_len,
            num_prompt_blocks=num_prompt_blocks,
            num_cached_blocks=num_cached_blocks,
            num_computed_blocks=num_computed_blocks,
            cache_hit_rate=hit_rate,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            workload_type=workload_type,
            turn_number=turn_number,
            user_id=user_id,
            apc_enabled=apc_enabled,
            is_warmup=is_warmup,
            config_label=config_label,
        )


@dataclass
class CacheSnapshotMetrics:
    """Engine-wide KV-cache state, sampled on a fixed interval (~1s)."""

    timestamp: float
    gpu_cache_blocks_total: int
    gpu_cache_blocks_used: int
    gpu_cache_blocks_free: int
    gpu_cache_usage_pct: float
    cpu_cache_blocks_used: int
    cache_hit_rate_last_10s: float  # rolling token-level hit rate
    throughput_tok_s: float
    active_requests: int
    num_eviction_events: int = 0  # cumulative block evictions observed
    apc_enabled: bool = True
    config_label: str = ""


# --------------------------------------------------------------------------- #
# CSV I/O
# --------------------------------------------------------------------------- #
def write_csv(path: str, records: Sequence) -> None:
    """Write a list of dataclass records to ``path`` as CSV."""
    if not records:
        # Still emit an empty file so downstream code can rely on its existence.
        open(path, "w").close()
        return
    fields = [f.name for f in dataclasses.fields(records[0])]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow(dataclasses.asdict(rec))


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #
def _percentile(values: Sequence[float], pct: float) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.percentile(values, pct))


def measured(records: Iterable[RequestCacheMetrics]) -> list[RequestCacheMetrics]:
    """Drop warm-up requests — these are excluded from reported statistics."""
    return [r for r in records if not r.is_warmup]


def ttft_summary(records: Sequence[RequestCacheMetrics]) -> dict:
    """Mean and p50/p95/p99 TTFT (ms) over the supplied records."""
    ttfts = [r.ttft_ms for r in records if not math.isnan(r.ttft_ms)]
    if not ttfts:
        return {"count": 0, "mean": float("nan"), "p50": float("nan"),
                "p95": float("nan"), "p99": float("nan")}
    return {
        "count": len(ttfts),
        "mean": float(np.mean(ttfts)),
        "p50": _percentile(ttfts, 50),
        "p95": _percentile(ttfts, 95),
        "p99": _percentile(ttfts, 99),
        "std": float(np.std(ttfts)),
    }


def throughput_summary(records: Sequence[RequestCacheMetrics]) -> dict:
    """Aggregate request/s and token/s based on wall-clock arrival span."""
    if len(records) < 2:
        return {"requests_per_s": float("nan"), "tokens_per_s": float("nan"),
                "wall_clock_s": 0.0}
    arrivals = [r.arrival_time for r in records]
    completions = [r.arrival_time + r.total_latency_ms / 1000.0 for r in records]
    span = max(completions) - min(arrivals)
    span = span if span > 0 else float("nan")
    total_out = sum(r.output_len for r in records)
    total_prompt = sum(r.prompt_len for r in records)
    return {
        "requests_per_s": len(records) / span,
        "output_tokens_per_s": total_out / span,
        "total_tokens_per_s": (total_out + total_prompt) / span,
        "wall_clock_s": span,
    }


def hit_rate_summary(records: Sequence[RequestCacheMetrics]) -> dict:
    """Block-level cache hit rate (request-weighted and token-weighted)."""
    if not records:
        return {"mean_per_request": float("nan"), "token_weighted": float("nan")}
    per_req = float(np.mean([r.cache_hit_rate for r in records]))
    cached_blocks = sum(r.num_cached_blocks for r in records)
    total_blocks = sum(r.num_prompt_blocks for r in records)
    token_weighted = cached_blocks / total_blocks if total_blocks else 0.0
    return {"mean_per_request": per_req, "token_weighted": token_weighted}


def rolling_hit_rate(
    records: Sequence[RequestCacheMetrics],
) -> tuple[list[int], list[float]]:
    """Cumulative block hit rate as a function of request index (warm-up curve).

    Returns ``(request_index, cumulative_hit_rate)``. Records are taken in
    arrival order. This is the curve used for the "hit rate over time" chart;
    the cumulative form makes the warm-up ramp legible.
    """
    ordered = sorted(records, key=lambda r: r.arrival_time)
    idx: list[int] = []
    rates: list[float] = []
    cached = 0
    total = 0
    for i, r in enumerate(ordered):
        cached += r.num_cached_blocks
        total += r.num_prompt_blocks
        idx.append(i)
        rates.append(cached / total if total else 0.0)
    return idx, rates


def windowed_hit_rate(
    records: Sequence[RequestCacheMetrics], window: int = 50
) -> tuple[list[int], list[float]]:
    """Sliding-window (by request count) block hit rate."""
    ordered = sorted(records, key=lambda r: r.arrival_time)
    idx: list[int] = []
    rates: list[float] = []
    from collections import deque

    win: deque = deque()
    cached = total = 0
    for i, r in enumerate(ordered):
        win.append(r)
        cached += r.num_cached_blocks
        total += r.num_prompt_blocks
        if len(win) > window:
            old = win.popleft()
            cached -= old.num_cached_blocks
            total -= old.num_prompt_blocks
        idx.append(i)
        rates.append(cached / total if total else 0.0)
    return idx, rates


def detect_warmup_period(
    records: Sequence[RequestCacheMetrics],
    window: int = 25,
    tol: float = 0.05,
    min_stable: int = 3,
) -> int:
    """Detect the warm-up length: #requests until the windowed hit rate stabilises.

    We slide a window over arrival-ordered requests and look for the first index
    after which the windowed hit rate stays within ``tol`` of the final
    steady-state hit rate for ``min_stable`` consecutive windows. Returns the
    request index at which the cache is considered "warm" (0 if it never
    stabilises above zero — e.g. the random workload).
    """
    idx, rates = windowed_hit_rate(records, window=window)
    if not rates:
        return 0
    steady = rates[-1]
    if steady < tol:  # no meaningful caching (e.g. random workload)
        return 0
    stable_run = 0
    for i, r in enumerate(rates):
        if abs(r - steady) <= tol:
            stable_run += 1
            if stable_run >= min_stable:
                return max(0, i - min_stable + 1)
        else:
            stable_run = 0
    return len(rates)


def mann_whitney_ttft(
    ttft_a: Sequence[float], ttft_b: Sequence[float]
) -> dict:
    """Mann-Whitney U test between two TTFT distributions (APC on vs off).

    Returns the U statistic, two-sided p-value, the median shift and the
    rank-biserial effect size. Falls back gracefully if scipy is unavailable.
    """
    a = [x for x in ttft_a if not math.isnan(x)]
    b = [x for x in ttft_b if not math.isnan(x)]
    if len(a) < 2 or len(b) < 2:
        return {"u_statistic": float("nan"), "p_value": float("nan"),
                "significant": False, "median_a": float("nan"),
                "median_b": float("nan"), "effect_size": float("nan")}
    try:
        from scipy.stats import mannwhitneyu

        u, p = mannwhitneyu(a, b, alternative="two-sided")
        effect = 1.0 - (2.0 * u) / (len(a) * len(b))  # rank-biserial correlation
        return {
            "u_statistic": float(u),
            "p_value": float(p),
            "significant": bool(p < 0.05),
            "median_a": float(np.median(a)),
            "median_b": float(np.median(b)),
            "effect_size": float(effect),
        }
    except ImportError:
        return {"u_statistic": float("nan"), "p_value": float("nan"),
                "significant": False, "median_a": float(np.median(a)),
                "median_b": float(np.median(b)), "effect_size": float("nan")}


def summarize_run(
    records: Sequence[RequestCacheMetrics],
    snapshots: Sequence[CacheSnapshotMetrics] | None = None,
) -> dict:
    """Full summary dict for a single run (already warm-up-filtered upstream)."""
    summary = {
        "num_requests": len(records),
        "ttft_ms": ttft_summary(records),
        "throughput": throughput_summary(records),
        "hit_rate": hit_rate_summary(records),
        "warmup_period_requests": detect_warmup_period(records),
    }
    if snapshots:
        usages = [s.gpu_cache_usage_pct for s in snapshots]
        summary["gpu_cache_usage_pct"] = {
            "mean": float(np.mean(usages)) if usages else float("nan"),
            "max": float(np.max(usages)) if usages else float("nan"),
        }
        summary["total_eviction_events"] = max(
            (s.num_eviction_events for s in snapshots), default=0
        )
    return summary
