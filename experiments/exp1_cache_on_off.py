"""Experiment 1 — APC On vs Off.

For each of the three workload scenarios, run the engine twice with
``enable_prefix_caching`` False then True (a fresh engine each time, so no cache
state leaks between runs). Report mean / p50 / p95 / p99 TTFT, throughput, GPU
cache usage and cache hit rate, with a Mann-Whitney U test on the TTFT
distributions.

Honest-baseline expectation:
  * random        -> ~0% TTFT change (no shareable prefixes)
  * shared_prompt -> large TTFT reduction at steady state (2048-token prompt)
  * multiturn     -> later turns much faster than turn 1
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio

from experiments.common import (
    base_arg_parser,
    ensure_dir,
    save_records,
    save_snapshots,
    save_summary,
    scaled,
    seed_everything,
)

SCENARIOS = ["random", "shared_prompt", "multiturn"]


def make_factory(scenario: str, args):
    from workloads.multiturn_chat import MultiTurnChatWorkload
    from workloads.random_workload import RandomWorkload
    from workloads.shared_system_prompt import SharedSystemPromptWorkload

    def factory(vocab_size: int):
        if scenario == "random":
            return RandomWorkload(
                seed=args.seed,
                vocab_size=vocab_size,
                block_size=args.block_size,
                num_requests=scaled(500, args.scale),
            )
        if scenario == "shared_prompt":
            return SharedSystemPromptWorkload(
                seed=args.seed,
                vocab_size=vocab_size,
                block_size=args.block_size,
                system_prompt_len=2048,
                num_requests=scaled(500, args.scale),
            )
        if scenario == "multiturn":
            return MultiTurnChatWorkload(
                seed=args.seed,
                vocab_size=vocab_size,
                block_size=args.block_size,
                num_users=scaled(50, args.scale, minimum=4),
                num_turns=10,
            )
        raise ValueError(scenario)

    return factory


async def run(args) -> dict:
    from benchmark.metrics import mann_whitney_ttft
    from benchmark.runner import EngineConfig, log_environment, run_single
    from benchmark import viz

    ensure_dir(args.output_dir)
    seed_everything(args.seed)
    env = log_environment()

    scenarios = args.scenarios if getattr(args, "scenarios", None) else SCENARIOS
    summary: dict = {"experiment": "exp1_cache_on_off", "env": env, "scenarios": {}}
    results: dict[str, dict] = {}

    for scenario in scenarios:
        factory = make_factory(scenario, args)
        scenario_results = {}
        for apc in (False, True):
            cfg = EngineConfig(
                model=args.model,
                enable_prefix_caching=apc,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                seed=args.seed,
                block_size=args.block_size,
                enforce_eager=args.enforce_eager,
            )
            label = f"{scenario}_apc{'on' if apc else 'off'}"
            res = await run_single(cfg, factory, label=label, warmup_n=args.warmup)
            scenario_results["on" if apc else "off"] = res
        results[scenario] = scenario_results

        off, on = scenario_results["off"], scenario_results["on"]
        # Persist raw rows (both runs tagged by apc_enabled).
        save_records(
            os.path.join(args.output_dir, f"exp1_{scenario}_requests.csv"),
            off.records + on.records,
        )
        save_snapshots(
            os.path.join(args.output_dir, f"exp1_{scenario}_snapshots.csv"),
            off.snapshots + on.snapshots,
        )

        mw = mann_whitney_ttft(
            [r.ttft_ms for r in off.measured_records],
            [r.ttft_ms for r in on.measured_records],
        )
        off_s, on_s = off.summary(), on.summary()
        p95_off = off_s["ttft_ms"]["p95"]
        p95_on = on_s["ttft_ms"]["p95"]
        improvement = (
            100 * (p95_off - p95_on) / p95_off if p95_off and p95_off > 0 else float("nan")
        )
        summary["scenarios"][scenario] = {
            "apc_off": off_s,
            "apc_on": on_s,
            "p95_ttft_improvement_pct": improvement,
            "mann_whitney_ttft": mw,
        }

        # Per-scenario TTFT CDF.
        viz.plot_ttft_cdf(
            {
                "APC off": off.measured_records,
                "APC on": on.measured_records,
            },
            os.path.join(args.output_dir, f"exp1_{scenario}_ttft_cdf.png"),
            title=f"TTFT CDF — {scenario} (APC on vs off)",
        )

    # Cross-scenario charts.
    save_summary(os.path.join(args.output_dir, "exp1_cache_on_off_summary.json"), summary)

    viz.plot_hit_rate_over_time(
        {sc: results[sc]["on"].measured_records for sc in scenarios},
        os.path.join(args.output_dir, "exp1_hit_rate_over_time.png"),
    )
    if "multiturn" in results:
        viz.plot_multiturn_heatmap(
            results["multiturn"]["on"].measured_records,
            os.path.join(args.output_dir, "exp1_multiturn_ttft_heatmap.png"),
        )
    viz.plot_ttft_improvement_bars(
        scenarios,
        [summary["scenarios"][sc]["apc_off"]["ttft_ms"]["p95"] for sc in scenarios],
        [summary["scenarios"][sc]["apc_on"]["ttft_ms"]["p95"] for sc in scenarios],
        os.path.join(args.output_dir, "exp1_ttft_improvement_bars.png"),
        metric="p95",
    )
    return summary


def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=None,
        help="subset of scenarios to run (default: all)",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
