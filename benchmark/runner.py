"""Benchmark orchestrator.

Drives a workload against a freshly-created, cache-instrumented engine with
Poisson arrival pacing and a warm-up phase, then returns the collected records.

Key design points the design doc calls for:

* Each engine configuration gets a brand-new engine (``run_single`` creates and
  shuts down one engine), so APC=on and APC=off never share cache state.
* Arrivals follow a Poisson process at the workload's target rate.
* The first ``warmup_n`` submitted requests are flagged ``is_warmup`` and
  excluded from reported statistics (but kept in the raw CSV).
* All RNGs are seeded from the workload seed for reproducibility.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from benchmark.metrics import (
    CacheSnapshotMetrics,
    RequestCacheMetrics,
    measured,
    summarize_run,
)
from workloads.base_workload import BaseWorkload, Session


# --------------------------------------------------------------------------- #
# Poisson arrival gate
# --------------------------------------------------------------------------- #
class PoissonGate:
    """Releases successive ``acquire()`` calls at a Poisson rate ``lambda``.

    Arrival slots are assigned sequentially under a lock (so inter-arrival gaps
    are exponential); the actual sleep happens outside the lock so many sessions
    can be in flight concurrently.
    """

    def __init__(self, rate: float, rng: np.random.Generator):
        self.rate = max(rate, 1e-6)
        self.rng = rng
        self._next: float | None = None
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._next is None:
                self._next = now
            scheduled = self._next
            gap = float(self.rng.exponential(1.0 / self.rate))
            self._next = scheduled + gap
        delay = scheduled - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)


# --------------------------------------------------------------------------- #
# Engine configuration + run result
# --------------------------------------------------------------------------- #
@dataclass
class EngineConfig:
    model: str
    enable_prefix_caching: bool
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    seed: int = 0
    dtype: str = "float16"
    block_size: int = 16
    enforce_eager: bool = False
    num_gpu_blocks_override: int | None = None
    max_num_seqs: int | None = None


@dataclass
class RunResult:
    label: str
    apc_enabled: bool
    records: list[RequestCacheMetrics]
    snapshots: list[CacheSnapshotMetrics]
    num_gpu_blocks: int
    workload_desc: dict = field(default_factory=dict)

    @property
    def measured_records(self) -> list[RequestCacheMetrics]:
        return measured(self.records)

    def summary(self) -> dict:
        s = summarize_run(self.measured_records, self.snapshots)
        s["label"] = self.label
        s["apc_enabled"] = self.apc_enabled
        s["num_gpu_blocks"] = self.num_gpu_blocks
        s["workload"] = self.workload_desc
        return s


# --------------------------------------------------------------------------- #
# Workload driver
# --------------------------------------------------------------------------- #
async def drive_workload(
    engine,
    workload: BaseWorkload,
    *,
    warmup_n: int,
    rate: float | None = None,
    max_concurrency: int | None = None,
) -> None:
    """Submit every session of ``workload`` to ``engine`` with Poisson pacing."""
    rate = rate if rate is not None else workload.arrival_rate
    gate = PoissonGate(rate, np.random.default_rng(workload.seed + 7))
    sessions: list[Session] = workload.build_sessions()
    counter = {"n": 0}
    sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None

    async def drive(session: Session) -> None:
        req = session.first()
        while req is not None:
            await gate.acquire()
            idx = counter["n"]
            counter["n"] += 1
            is_warmup = idx < warmup_n
            if sem is not None:
                await sem.acquire()
            try:
                final, _ = await engine.submit(
                    req.prompt_token_ids,
                    max_tokens=req.max_tokens,
                    workload_type=workload.workload_type,
                    turn_number=req.turn_number,
                    user_id=req.user_id,
                    is_warmup=is_warmup,
                    config_label=req.config_label,
                )
            finally:
                if sem is not None:
                    sem.release()
            full = list(req.prompt_token_ids) + list(final.outputs[0].token_ids)
            req = session.advance(full)

    await asyncio.gather(*(drive(s) for s in sessions))


# --------------------------------------------------------------------------- #
# Single-engine run (create -> run -> shutdown)
# --------------------------------------------------------------------------- #
async def run_single(
    engine_cfg: EngineConfig,
    workload_factory: Callable[[int], BaseWorkload],
    *,
    label: str,
    warmup_n: int = 50,
    rate: float | None = None,
    max_concurrency: int | None = None,
) -> RunResult:
    """Create a fresh engine, run the workload, shut down, and return results.

    ``workload_factory`` receives the engine's vocabulary size and returns the
    workload. Building the workload from the engine's own tokenizer keeps random
    token prompts valid while remaining identical across APC on/off runs (same
    seed + same vocab => byte-identical token sequences).
    """
    from engine.cache_instrumented_engine import CacheInstrumentedEngine

    engine = await CacheInstrumentedEngine.create(
        model=engine_cfg.model,
        enable_prefix_caching=engine_cfg.enable_prefix_caching,
        gpu_memory_utilization=engine_cfg.gpu_memory_utilization,
        max_model_len=engine_cfg.max_model_len,
        dtype=engine_cfg.dtype,
        seed=engine_cfg.seed,
        block_size=engine_cfg.block_size,
        enforce_eager=engine_cfg.enforce_eager,
        num_gpu_blocks_override=engine_cfg.num_gpu_blocks_override,
        max_num_seqs=engine_cfg.max_num_seqs,
        config_label=label,
    )
    async with engine:
        # Ensure the cache starts cold for this configuration.
        try:
            await engine.engine.reset_prefix_cache()
        except Exception:
            pass
        vocab_size = await engine.get_vocab_size()
        workload = workload_factory(vocab_size)
        t0 = time.monotonic()
        await drive_workload(
            engine,
            workload,
            warmup_n=warmup_n,
            rate=rate,
            max_concurrency=max_concurrency,
        )
        elapsed = time.monotonic() - t0
        result = RunResult(
            label=label,
            apc_enabled=engine_cfg.enable_prefix_caching,
            records=list(engine.records),
            snapshots=list(engine.snapshots),
            num_gpu_blocks=engine.num_gpu_blocks,
            workload_desc=workload.describe(),
        )
    print(
        f"[runner] '{label}': {len(result.records)} requests in {elapsed:.1f}s "
        f"(apc={engine_cfg.enable_prefix_caching}, gpu_blocks={result.num_gpu_blocks})"
    )
    return result


# --------------------------------------------------------------------------- #
# Environment logging
# --------------------------------------------------------------------------- #
def log_environment() -> dict:
    """Log vLLM version and GPU memory at experiment start; return as a dict."""
    info: dict = {}
    try:
        import vllm

        info["vllm_version"] = vllm.__version__
    except Exception as e:  # pragma: no cover
        info["vllm_version"] = f"unknown ({e})"
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_total_mem_gb"] = round(props.total_memory / 1e9, 2)
            free, total = torch.cuda.mem_get_info()
            info["gpu_free_mem_gb"] = round(free / 1e9, 2)
    except Exception as e:  # pragma: no cover
        info["gpu"] = f"unknown ({e})"
    print(f"[env] {info}")
    return info
