"""Experiment 4 — Custom Eviction Policy (simulation).

vLLM's block manager is not easily swappable, so we evaluate an alternative
policy as a *shadow-cache simulation* over the same prefix-access trace used in
the eviction-pressure experiment, and compare three policies:

  * LRU                — vLLM's default.
  * FrequencyAwareLRU  — evict the lowest ``score = access_count * recency_weight``
                         (recency_weight decays with age). A simplified LFU-LRU
                         hybrid in the spirit of TinyLFU.
  * OPT (Belady)       — offline optimal; evict the entry reused farthest in the
                         future. Upper bound on achievable hit rate.

Note on the trace: a *uniform* round-robin over N>capacity prefixes is the
pathological scan case that defeats every online policy equally (and even OPT
badly), so it cannot distinguish policies. Real prefix popularity is skewed
(a few system prompts dominate), so we drive the simulation with a Zipfian
popularity trace. That is exactly the regime where frequency-awareness helps,
which is the point of the experiment.

This experiment is pure Python and needs no GPU — it reads the cache capacity
discovered by Experiment 3 (``exp3_eviction_pressure_summary.json``) if present,
otherwise falls back to a default capacity.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from collections import OrderedDict, defaultdict, deque

import numpy as np

from experiments.common import ensure_dir, save_summary, seed_everything


# --------------------------------------------------------------------------- #
# Trace generation
# --------------------------------------------------------------------------- #
def zipf_trace(num_requests: int, num_distinct: int, seed: int, s: float = 1.1) -> list[int]:
    """Zipfian popularity trace over ``num_distinct`` prefix ids."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_distinct + 1)
    weights = 1.0 / np.power(ranks, s)
    weights /= weights.sum()
    return rng.choice(num_distinct, size=num_requests, p=weights).tolist()


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
def simulate_lru(trace: list[int], capacity: int) -> float:
    cache: "OrderedDict[int, bool]" = OrderedDict()
    hits = 0
    for item in trace:
        if item in cache:
            hits += 1
            cache.move_to_end(item)
        else:
            if len(cache) >= capacity:
                cache.popitem(last=False)  # evict least-recently-used
            cache[item] = True
    return hits / len(trace) if trace else 0.0


class FrequencyAwareLRU:
    """Evict the entry with the lowest ``access_count * recency_weight``.

    ``recency_weight = decay ** age`` where ``age`` is the number of accesses
    since the entry was last touched, so a frequently-but-long-ago-used entry
    eventually loses to a recently-used one — an LFU/LRU hybrid (TinyLFU-ish).
    """

    def __init__(self, capacity: int, decay: float = 0.98):
        self.capacity = capacity
        self.decay = decay
        self.count: dict[int, int] = {}
        self.last_idx: dict[int, int] = {}

    def _score(self, item: int, now: int) -> float:
        age = now - self.last_idx[item]
        return self.count[item] * (self.decay ** age)

    def run(self, trace: list[int]) -> float:
        hits = 0
        for idx, item in enumerate(trace):
            if item in self.count:
                hits += 1
                self.count[item] += 1
                self.last_idx[item] = idx
            else:
                if len(self.count) >= self.capacity:
                    victim = min(self.count, key=lambda k: self._score(k, idx))
                    del self.count[victim]
                    del self.last_idx[victim]
                self.count[item] = 1
                self.last_idx[item] = idx
        return hits / len(trace) if trace else 0.0


def simulate_freq_aware_lru(trace: list[int], capacity: int, decay: float = 0.98) -> float:
    return FrequencyAwareLRU(capacity, decay).run(trace)


def simulate_opt(trace: list[int], capacity: int) -> float:
    """Belady's optimal offline policy (upper bound)."""
    future: dict[int, deque] = defaultdict(deque)
    for i, item in enumerate(trace):
        future[item].append(i)
    cache: set[int] = set()
    hits = 0
    for item in trace:
        future[item].popleft()
        if item in cache:
            hits += 1
            continue
        if len(cache) >= capacity:
            victim = max(
                cache, key=lambda x: future[x][0] if future[x] else float("inf")
            )
            cache.discard(victim)
        cache.add(item)
    return hits / len(trace) if trace else 0.0


# --------------------------------------------------------------------------- #
# Experiment driver
# --------------------------------------------------------------------------- #
def _load_capacity(output_dir: str, default_capacity: int) -> tuple[int, int]:
    path = os.path.join(output_dir, "exp3_eviction_pressure_summary.json")
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
        cap = int(data.get("capacity_prefixes", default_capacity))
        nreq = int(data.get("num_requests_per_level", 0))
        print(f"[exp4] using capacity={cap} from {path}")
        return cap, nreq
    print(f"[exp4] {path} not found; using default capacity={default_capacity}")
    return default_capacity, 0


def run(args) -> dict:
    from benchmark import viz

    ensure_dir(args.output_dir)
    seed_everything(args.seed)

    capacity, _ = _load_capacity(args.output_dir, args.default_capacity)
    multipliers = args.multipliers
    num_requests = args.sim_requests

    policies = {
        "LRU": simulate_lru,
        "FrequencyAwareLRU": simulate_freq_aware_lru,
        "OPT (offline)": simulate_opt,
    }
    policy_hit_rates: dict[str, list[float]] = {p: [] for p in policies}
    pressure_labels: list[str] = []
    summary = {
        "experiment": "exp4_custom_eviction",
        "capacity_prefixes": capacity,
        "sim_requests": num_requests,
        "zipf_s": args.zipf_s,
        "levels": [],
    }

    for mult in multipliers:
        n_distinct = max(1, int(round(mult * capacity)))
        trace = zipf_trace(num_requests, n_distinct, seed=args.seed, s=args.zipf_s)
        label = f"{mult:g}x"
        pressure_labels.append(label)
        level = {"multiplier": mult, "num_distinct": n_distinct, "hit_rates": {}}
        for name, fn in policies.items():
            hr = fn(trace, capacity)
            policy_hit_rates[name].append(hr)
            level["hit_rates"][name] = hr
        # Improvement of FreqLRU over LRU, and gap to OPT.
        lru = level["hit_rates"]["LRU"]
        freq = level["hit_rates"]["FrequencyAwareLRU"]
        opt = level["hit_rates"]["OPT (offline)"]
        level["freq_vs_lru_abs_gain"] = freq - lru
        level["freq_pct_of_opt"] = (freq / opt) if opt > 0 else float("nan")
        summary["levels"].append(level)
        print(
            f"[exp4] {label}: LRU={lru:.3f} Freq={freq:.3f} OPT={opt:.3f} "
            f"(Freq +{(freq-lru)*100:.1f}pp over LRU, {freq/opt*100 if opt else 0:.0f}% of OPT)"
        )

    save_summary(
        os.path.join(args.output_dir, "exp4_custom_eviction_summary.json"), summary
    )
    viz.plot_eviction_policy_comparison(
        pressure_labels,
        policy_hit_rates,
        os.path.join(args.output_dir, "exp4_eviction_policy_comparison.png"),
    )
    return summary


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--multipliers",
        nargs="+",
        type=float,
        default=[2.0, 5.0, 10.0],
        help="N = multiplier * capacity (3 pressure levels)",
    )
    p.add_argument("--sim-requests", type=int, default=20000)
    p.add_argument("--zipf-s", type=float, default=1.1, help="Zipf skew parameter")
    p.add_argument(
        "--default-capacity",
        type=int,
        default=20,
        help="cache capacity (prefixes) if exp3 summary is absent",
    )
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
