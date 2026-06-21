"""Experiment 3 — Eviction Pressure (cache thrashing).

Constrain the KV cache (small ``gpu_memory_utilization``) and drive traffic
with ``N`` distinct system prompts cycled round-robin across requests, where
``N`` is a multiple of the number of prefixes that fit in cache. As ``N`` grows
past capacity, distinct prefixes evict each other (LRU), the hit rate collapses
and TTFT variance rises — the motivation for smarter eviction (Experiment 4).

The cache is constrained with ``num_gpu_blocks_override`` (``--cache-blocks``)
rather than by lowering ``gpu_memory_utilization``: on a 12 GB card the 3B
weights leave too little headroom for a low utilization to allocate any cache at
all. Overriding the block count gives a precise, reproducible capacity. We
derive the capacity in *prefixes* and sweep the pressure multipliers; the
capacity / N values are saved so Experiment 4 can replay the same access trace.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import math

from experiments.common import (
    base_arg_parser,
    ensure_dir,
    save_records,
    save_snapshots,
    save_summary,
    scaled,
    seed_everything,
)

DEFAULT_MULTIPLIERS = [0.5, 1.0, 2.0, 5.0, 10.0]


def make_factory(system_prompt_len, num_distinct, num_requests, args):
    from workloads.shared_system_prompt import SharedSystemPromptWorkload

    def factory(vocab_size: int):
        return SharedSystemPromptWorkload(
            seed=args.seed,
            vocab_size=vocab_size,
            block_size=args.block_size,
            system_prompt_len=system_prompt_len,
            num_requests=num_requests,
            num_distinct_prompts=num_distinct,
        )

    return factory


async def run(args) -> dict:
    from benchmark.metrics import hit_rate_summary, ttft_summary
    from benchmark.runner import EngineConfig, log_environment, run_single
    from benchmark import viz

    ensure_dir(args.output_dir)
    seed_everything(args.seed)
    env = log_environment()

    sys_len = args.system_prompt_len
    blocks_per_prefix = max(1, math.ceil(sys_len / args.block_size))

    # Constrain the cache directly with num_gpu_blocks_override rather than by
    # starving total GPU memory: on a 12 GB card the 3B weights (~5.8 GiB) leave
    # too little headroom for a low gpu_memory_utilization to even allocate a
    # cache. Overriding the block count gives a precise, reproducible capacity
    # without OOM, which is exactly what this experiment needs.
    num_gpu_blocks = args.cache_blocks
    capacity_prefixes = max(1, num_gpu_blocks // blocks_per_prefix)
    num_requests = scaled(400, args.scale, minimum=50)
    print(
        f"[exp3] cache_blocks(override)={num_gpu_blocks} blocks/prefix={blocks_per_prefix} "
        f"=> capacity≈{capacity_prefixes} prefixes; requests/level={num_requests}"
    )

    multipliers = args.multipliers or DEFAULT_MULTIPLIERS
    summary = {
        "experiment": "exp3_eviction_pressure",
        "env": env,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "num_gpu_blocks": num_gpu_blocks,
        "constrained_via": "num_gpu_blocks_override",
        "blocks_per_prefix": blocks_per_prefix,
        "capacity_prefixes": capacity_prefixes,
        "system_prompt_len": sys_len,
        "num_requests_per_level": num_requests,
        "levels": [],
    }
    all_records, all_snapshots = [], []
    ratios, hitrates, p99s = [], [], []

    for mult in multipliers:
        n_distinct = max(1, int(round(mult * capacity_prefixes)))
        factory = make_factory(sys_len, n_distinct, num_requests, args)
        cfg = EngineConfig(
            model=args.model,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            seed=args.seed,
            block_size=args.block_size,
            enforce_eager=args.enforce_eager,
            num_gpu_blocks_override=num_gpu_blocks,
        )
        res = await run_single(
            cfg, factory, label=f"pressure_{mult}x", warmup_n=args.warmup
        )
        all_records += res.records
        all_snapshots += res.snapshots

        hr = hit_rate_summary(res.measured_records)["token_weighted"]
        tt = ttft_summary(res.measured_records)
        evictions = max((s.num_eviction_events for s in res.snapshots), default=0)
        ratio = n_distinct / capacity_prefixes

        summary["levels"].append(
            {
                "multiplier": mult,
                "num_distinct_prefixes": n_distinct,
                "pressure_ratio": ratio,
                "hit_rate": hr,
                "ttft_p99_ms": tt["p99"],
                "ttft_std_ms": tt.get("std", float("nan")),
                "eviction_events": evictions,
            }
        )
        ratios.append(ratio)
        hitrates.append(hr)
        p99s.append(tt["p99"])

    save_records(os.path.join(args.output_dir, "exp3_eviction_requests.csv"), all_records)
    save_snapshots(
        os.path.join(args.output_dir, "exp3_eviction_snapshots.csv"), all_snapshots
    )
    save_summary(
        os.path.join(args.output_dir, "exp3_eviction_pressure_summary.json"), summary
    )

    viz.plot_eviction_pressure(
        ratios,
        hitrates,
        os.path.join(args.output_dir, "exp3_eviction_pressure_curve.png"),
        ttft_p99=p99s,
    )
    return summary


def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument(
        "--cache-blocks",
        type=int,
        default=1024,
        help="force the GPU KV cache to this many blocks (num_gpu_blocks_override) "
        "to induce eviction pressure without starving GPU memory",
    )
    parser.add_argument("--system-prompt-len", type=int, default=512)
    parser.add_argument(
        "--multipliers",
        nargs="+",
        type=float,
        default=None,
        help=f"N = multiplier * capacity (default {DEFAULT_MULTIPLIERS})",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
