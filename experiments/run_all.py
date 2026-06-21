"""Run all experiments with a single command.

    python experiments/run_all.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --experiments all \
        --output-dir results/

Experiments run in order (exp4 reads exp3's discovered cache capacity). Each
experiment creates and tears down its own engine(s), so APC on/off never share
cache state. Use ``--scale`` to shrink request counts for a quick smoke run.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import asyncio
import time

from experiments.common import base_arg_parser

ALL = ["exp1", "exp2", "exp3", "exp4"]


def _ns(base: argparse.Namespace, **extra) -> argparse.Namespace:
    d = vars(base).copy()
    d.update(extra)
    return argparse.Namespace(**d)


async def run_all(args) -> None:
    from experiments import (
        exp1_cache_on_off,
        exp2_prefix_length_sweep,
        exp3_eviction_pressure,
        exp4_custom_eviction,
    )

    selected = ALL if "all" in args.experiments else args.experiments
    print(f"[run_all] running: {selected}")
    t_start = time.monotonic()

    if "exp1" in selected:
        print("\n" + "=" * 70 + "\nEXPERIMENT 1 — APC on vs off\n" + "=" * 70)
        await exp1_cache_on_off.run(_ns(args, scenarios=None))

    if "exp2" in selected:
        print("\n" + "=" * 70 + "\nEXPERIMENT 2 — prefix length sweep\n" + "=" * 70)
        await exp2_prefix_length_sweep.run(_ns(args, prefix_lengths=None))

    if "exp3" in selected:
        print("\n" + "=" * 70 + "\nEXPERIMENT 3 — eviction pressure\n" + "=" * 70)
        await exp3_eviction_pressure.run(
            _ns(args, cache_blocks=1024, system_prompt_len=512, multipliers=None)
        )

    if "exp4" in selected:
        print("\n" + "=" * 70 + "\nEXPERIMENT 4 — custom eviction (simulation)\n" + "=" * 70)
        exp4_custom_eviction.run(
            _ns(
                args,
                multipliers=[2.0, 5.0, 10.0],
                sim_requests=20000,
                zipf_s=1.1,
                default_capacity=20,
            )
        )

    mins = (time.monotonic() - t_start) / 60.0
    print(f"\n[run_all] all done in {mins:.1f} min. Results in {args.output_dir}/")


def main():
    parser = base_arg_parser(__doc__)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        choices=ALL + ["all"],
        help="which experiments to run",
    )
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
