"""Experiment 2 — Prefix Length Sweep.

Use the shared-system-prompt scenario and sweep the system prompt length over
[64, 128, 256, 512, 1024, 2048] tokens. For each length, run APC off (baseline)
and APC on, then report:

  * steady-state block hit rate (≈ prefix_len / total_prompt_len)
  * TTFT improvement % vs the APC-off baseline at the same length
  * time-to-steady-state (warm-up requests until the hit rate stabilises)

The headline chart plots hit rate (left axis) and TTFT improvement % (right
axis) against prefix length.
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

DEFAULT_PREFIX_LENGTHS = [64, 128, 256, 512, 1024, 2048]


def make_factory(prefix_len: int, num_requests: int, args):
    from workloads.shared_system_prompt import SharedSystemPromptWorkload

    def factory(vocab_size: int):
        return SharedSystemPromptWorkload(
            seed=args.seed,
            vocab_size=vocab_size,
            block_size=args.block_size,
            system_prompt_len=prefix_len,
            num_requests=num_requests,
        )

    return factory


async def run(args) -> dict:
    from benchmark.metrics import detect_warmup_period, hit_rate_summary
    from benchmark.runner import EngineConfig, log_environment, run_single
    from benchmark import viz

    ensure_dir(args.output_dir)
    seed_everything(args.seed)
    env = log_environment()

    lengths = args.prefix_lengths or DEFAULT_PREFIX_LENGTHS
    num_requests = scaled(250, args.scale)

    summary = {"experiment": "exp2_prefix_length_sweep", "env": env, "sweep": []}
    all_records = []
    all_snapshots = []
    plot_lengths, plot_improve, plot_hit = [], [], []
    on_series_for_warmup = {}

    for plen in lengths:
        factory = make_factory(plen, num_requests, args)
        runs = {}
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
            label = f"prefix{plen}_apc{'on' if apc else 'off'}"
            runs["on" if apc else "off"] = await run_single(
                cfg, factory, label=label, warmup_n=args.warmup
            )
        off, on = runs["off"], runs["on"]
        all_records += off.records + on.records
        all_snapshots += off.snapshots + on.snapshots

        off_p95 = off.summary()["ttft_ms"]["p95"]
        on_p95 = on.summary()["ttft_ms"]["p95"]
        off_mean = off.summary()["ttft_ms"]["mean"]
        on_mean = on.summary()["ttft_ms"]["mean"]
        improve_p95 = (
            100 * (off_p95 - on_p95) / off_p95 if off_p95 and off_p95 > 0 else float("nan")
        )
        improve_mean = (
            100 * (off_mean - on_mean) / off_mean
            if off_mean and off_mean > 0
            else float("nan")
        )
        hr = hit_rate_summary(on.measured_records)["token_weighted"]
        warmup_req = detect_warmup_period(on.measured_records)

        summary["sweep"].append(
            {
                "prefix_len": plen,
                "hit_rate": hr,
                "ttft_improvement_p95_pct": improve_p95,
                "ttft_improvement_mean_pct": improve_mean,
                "time_to_steady_state_requests": warmup_req,
                "apc_off_p95_ttft_ms": off_p95,
                "apc_on_p95_ttft_ms": on_p95,
            }
        )
        plot_lengths.append(plen)
        plot_improve.append(improve_p95)
        plot_hit.append(hr)
        on_series_for_warmup[f"prefix={plen}"] = on.measured_records

    save_records(os.path.join(args.output_dir, "exp2_prefix_sweep_requests.csv"), all_records)
    save_snapshots(
        os.path.join(args.output_dir, "exp2_prefix_sweep_snapshots.csv"), all_snapshots
    )
    save_summary(
        os.path.join(args.output_dir, "exp2_prefix_length_sweep_summary.json"), summary
    )

    viz.plot_prefix_vs_ttft(
        plot_lengths,
        plot_improve,
        plot_hit,
        os.path.join(args.output_dir, "exp2_prefix_vs_ttft.png"),
    )
    viz.plot_hit_rate_over_time(
        on_series_for_warmup,
        os.path.join(args.output_dir, "exp2_warmup_curves.png"),
        title="Warm-up: hit rate vs request index per prefix length",
    )
    return summary


def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument(
        "--prefix-lengths",
        nargs="+",
        type=int,
        default=None,
        help=f"prefix lengths to sweep (default {DEFAULT_PREFIX_LENGTHS})",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
