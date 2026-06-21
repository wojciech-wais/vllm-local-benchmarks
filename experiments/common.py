"""Shared helpers for the experiment scripts: CLI args, seeding, and saving.

Every experiment script starts with a small ``sys.path`` bootstrap so it can be
run directly (``python experiments/expN_....py``) and still import the project
packages.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_on_path() -> None:
    root = project_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id (FP16)")
    p.add_argument("--output-dir", default="results", help="where to write CSV/JSON/PNG")
    p.add_argument("--seed", type=int, default=0, help="seed for all RNGs")
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="fraction of GPU memory for the KV cache + weights",
    )
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        help="disable CUDA graphs (faster startup, slightly slower decode)",
    )
    p.add_argument("--warmup", type=int, default=50, help="warm-up requests to discard")
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="scale request counts down for quick runs (e.g. 0.2)",
    )
    return p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def scaled(n: int, scale: float, minimum: int = 1) -> int:
    return max(minimum, int(round(n * scale)))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _json_default(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    raise TypeError(f"not serializable: {type(o)}")


def save_summary(path: str, data: dict) -> None:
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=_json_default)
    print(f"[save] {path}")


def save_records(path: str, records) -> None:
    from benchmark.metrics import write_csv

    write_csv(path, records)
    print(f"[save] {path} ({len(records)} rows)")


def save_snapshots(path: str, snapshots) -> None:
    from benchmark.metrics import write_csv

    write_csv(path, snapshots)
    print(f"[save] {path} ({len(snapshots)} rows)")
