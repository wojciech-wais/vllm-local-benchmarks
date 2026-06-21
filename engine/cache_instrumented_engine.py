"""Cache-instrumented wrapper around vLLM's V1 ``AsyncLLM`` engine.

The default vLLM API does not expose per-request prefix-cache hit counts or a
clean time-series of GPU KV-cache occupancy. This wrapper adds both by:

1. Registering a custom :class:`vllm.v1.metrics.loggers.StatLoggerBase` that
   captures ``SchedulerStats`` every engine step — in particular
   ``kv_cache_usage``, ``prefix_cache_stats`` (token-level queries/hits) and
   ``kv_cache_eviction_events``. The logger lives in *this* process (the engine
   front-end), so we can read its latest values at any time.
2. Measuring time-to-first-token by streaming ``engine.generate`` and reading
   ``RequestOutput.num_cached_tokens`` for the per-request hit count.
3. Running a background asyncio task that samples a
   :class:`CacheSnapshotMetrics` roughly once per second.

The mental model (paged attention + prefix-hash block tree + LRU eviction) is
described in the project README.
"""

from __future__ import annotations

# IMPORTANT: apply the CUDA platform fix *before* importing anything from vllm.
from engine import platform_fix  # noqa: F401  (side-effecting, must precede vllm)

import asyncio
import gc
import inspect
import time
from collections import deque
from typing import Any

from benchmark.metrics import (
    DEFAULT_BLOCK_SIZE,
    CacheSnapshotMetrics,
    RequestCacheMetrics,
)

from vllm import AsyncEngineArgs, SamplingParams, TokensPrompt
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.loggers import StatLoggerBase


class _CaptureStatLogger(StatLoggerBase):
    """A no-op-logging StatLogger that simply records the latest cache stats.

    vLLM calls :meth:`record` once per engine step (in the front-end event
    loop). We keep the most recent scheduler snapshot plus a short rolling
    history of prefix-cache token queries/hits for a windowed hit rate.
    """

    def __init__(self, vllm_config, engine_index: int = 0):
        self.cache_config = vllm_config.cache_config
        self.block_size = self.cache_config.block_size or DEFAULT_BLOCK_SIZE
        # num_gpu_blocks is filled in after memory profiling, so read it lazily.
        self.latest_kv_usage: float = 0.0  # fraction 0..1
        self.latest_running: int = 0
        self.cum_evictions: int = 0
        # rolling window of (monotonic_time, queries_tokens, hits_tokens)
        self._prefix_history: deque[tuple[float, int, int]] = deque()

    # -- StatLoggerBase interface ------------------------------------------- #
    def record(
        self,
        scheduler_stats=None,
        iteration_stats=None,
        mm_cache_stats=None,
        engine_idx: int = 0,
    ) -> None:
        if scheduler_stats is None:
            return
        now = time.monotonic()
        self.latest_kv_usage = float(scheduler_stats.kv_cache_usage)
        self.latest_running = int(scheduler_stats.num_running_reqs)

        ps = scheduler_stats.prefix_cache_stats
        # prefix_cache_stats is a per-interval delta (reset after each snapshot).
        if ps is not None and ps.queries:
            self._prefix_history.append((now, int(ps.queries), int(ps.hits)))

        ev = scheduler_stats.kv_cache_eviction_events
        if ev:
            # one event == one evicted block.
            self.cum_evictions += len(ev)

    def log(self) -> None:  # called periodically by the engine; we stay quiet.
        pass

    def log_engine_initialized(self) -> None:
        pass

    # -- helpers ------------------------------------------------------------ #
    @property
    def num_gpu_blocks(self) -> int:
        return int(self.cache_config.num_gpu_blocks or 0)

    def rolling_token_hit_rate(self, window_s: float = 10.0) -> float:
        now = time.monotonic()
        while self._prefix_history and now - self._prefix_history[0][0] > window_s:
            self._prefix_history.popleft()
        q = sum(item[1] for item in self._prefix_history)
        h = sum(item[2] for item in self._prefix_history)
        return h / q if q else 0.0


class CacheInstrumentedEngine:
    """Async wrapper that produces :class:`RequestCacheMetrics` /
    :class:`CacheSnapshotMetrics` for a single engine configuration.

    Use as an async context manager so the engine is always shut down (which
    terminates the EngineCore subprocess and frees GPU memory) and the snapshot
    task is stopped::

        async with await CacheInstrumentedEngine.create(...) as eng:
            await eng.submit(prompt_token_ids, max_tokens=128, ...)
    """

    def __init__(
        self,
        engine: AsyncLLM,
        logger: _CaptureStatLogger,
        *,
        apc_enabled: bool,
        block_size: int,
        config_label: str,
    ):
        self.engine = engine
        self.logger = logger
        self.apc_enabled = apc_enabled
        self.block_size = block_size
        self.config_label = config_label

        self.records: list[RequestCacheMetrics] = []
        self.snapshots: list[CacheSnapshotMetrics] = []

        self._req_counter = 0
        self._completed_output_tokens = 0
        self._snapshot_task: asyncio.Task | None = None
        self._snapshot_stop = asyncio.Event()

    # -- construction ------------------------------------------------------- #
    @classmethod
    async def create(
        cls,
        *,
        model: str,
        enable_prefix_caching: bool,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
        dtype: str = "float16",
        seed: int = 0,
        block_size: int = DEFAULT_BLOCK_SIZE,
        tensor_parallel_size: int = 1,
        enforce_eager: bool = False,
        max_num_seqs: int | None = None,
        num_gpu_blocks_override: int | None = None,
        config_label: str = "",
        **extra: Any,
    ) -> "CacheInstrumentedEngine":
        holder: dict[str, _CaptureStatLogger] = {}

        def _factory(vllm_config, engine_index: int = 0) -> _CaptureStatLogger:
            lg = _CaptureStatLogger(vllm_config, engine_index)
            holder["logger"] = lg
            return lg

        engine_args = AsyncEngineArgs(
            model=model,
            enable_prefix_caching=enable_prefix_caching,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            seed=seed,
            block_size=block_size,
            tensor_parallel_size=tensor_parallel_size,
            enforce_eager=enforce_eager,
            disable_log_stats=False,  # required: our StatLogger needs stats
            num_gpu_blocks_override=num_gpu_blocks_override,
            **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}),
            **extra,
        )
        engine = AsyncLLM.from_engine_args(engine_args, stat_loggers=[_factory])
        logger = holder["logger"]
        return cls(
            engine,
            logger,
            apc_enabled=enable_prefix_caching,
            block_size=block_size,
            config_label=config_label,
        )

    # -- context management ------------------------------------------------- #
    async def __aenter__(self) -> "CacheInstrumentedEngine":
        self.start_monitoring()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    def start_monitoring(self, interval_s: float = 1.0) -> None:
        if self._snapshot_task is None:
            self._snapshot_stop.clear()
            self._snapshot_task = asyncio.create_task(self._snapshot_loop(interval_s))

    async def aclose(self) -> None:
        # Stop the snapshot collector.
        self._snapshot_stop.set()
        if self._snapshot_task is not None:
            try:
                await self._snapshot_task
            except asyncio.CancelledError:
                pass
            self._snapshot_task = None
        # Fully restart-safe shutdown: terminate EngineCore + free GPU memory.
        try:
            self.engine.shutdown()
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- engine metadata ---------------------------------------------------- #
    async def get_vocab_size(self) -> int:
        # get_tokenizer() is sync in some vLLM versions, async in others.
        tok = self.engine.get_tokenizer()
        if inspect.isawaitable(tok):
            tok = await tok
        return int(tok.vocab_size)

    @property
    def num_gpu_blocks(self) -> int:
        return self.logger.num_gpu_blocks

    # -- request submission ------------------------------------------------- #
    async def submit(
        self,
        prompt_token_ids: list[int],
        *,
        max_tokens: int,
        workload_type: str,
        turn_number: int = 0,
        user_id: int = -1,
        is_warmup: bool = False,
        config_label: str | None = None,
    ) -> tuple[Any, RequestCacheMetrics]:
        """Submit one request, stream it, and record per-request metrics.

        Returns ``(final RequestOutput, RequestCacheMetrics)``.
        """
        self._req_counter += 1
        req_id = f"{workload_type}-{self._req_counter}"
        prompt = TokensPrompt(prompt_token_ids=list(prompt_token_ids))
        sampling = SamplingParams(
            max_tokens=max_tokens,
            min_tokens=max_tokens,  # force fixed output length (with ignore_eos)
            ignore_eos=True,
            temperature=0.0,  # greedy for reproducibility
        )

        arrival_mono = time.monotonic()
        arrival_wall = time.time()
        first_token_mono: float | None = None
        final = None

        async for out in self.engine.generate(prompt, sampling, req_id):
            if (
                first_token_mono is None
                and out.outputs
                and len(out.outputs[0].token_ids) > 0
            ):
                first_token_mono = time.monotonic()
            final = out

        end_mono = time.monotonic()
        assert final is not None, "engine produced no output"

        out0 = final.outputs[0]
        output_len = len(out0.token_ids)
        prompt_len = len(prompt_token_ids)
        num_cached_tokens = int(getattr(final, "num_cached_tokens", 0) or 0)
        ttft_ms = (
            (first_token_mono - arrival_mono) * 1000.0
            if first_token_mono is not None
            else float("nan")
        )
        total_ms = (end_mono - arrival_mono) * 1000.0

        rec = RequestCacheMetrics.from_tokens(
            request_id=req_id,
            arrival_time=arrival_wall,
            prompt_len=prompt_len,
            output_len=output_len,
            num_cached_tokens=num_cached_tokens,
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            workload_type=workload_type,
            block_size=self.block_size,
            turn_number=turn_number,
            user_id=user_id,
            apc_enabled=self.apc_enabled,
            is_warmup=is_warmup,
            config_label=config_label if config_label is not None else self.config_label,
        )
        self.records.append(rec)
        self._completed_output_tokens += output_len
        return final, rec

    # -- snapshot loop ------------------------------------------------------ #
    async def _snapshot_loop(self, interval_s: float) -> None:
        last_t = time.monotonic()
        last_out = self._completed_output_tokens
        while not self._snapshot_stop.is_set():
            try:
                await asyncio.wait_for(
                    self._snapshot_stop.wait(), timeout=interval_s
                )
            except asyncio.TimeoutError:
                pass

            now = time.monotonic()
            dt = now - last_t
            out_now = self._completed_output_tokens
            tput = (out_now - last_out) / dt if dt > 0 else 0.0

            usage_frac = self.logger.latest_kv_usage
            total_blocks = self.logger.num_gpu_blocks
            used = int(round(usage_frac * total_blocks))

            self.snapshots.append(
                CacheSnapshotMetrics(
                    timestamp=time.time(),
                    gpu_cache_blocks_total=total_blocks,
                    gpu_cache_blocks_used=used,
                    gpu_cache_blocks_free=max(0, total_blocks - used),
                    gpu_cache_usage_pct=usage_frac * 100.0,
                    cpu_cache_blocks_used=0,  # V1 prefix caching is GPU-only here
                    cache_hit_rate_last_10s=self.logger.rolling_token_hit_rate(10.0),
                    throughput_tok_s=tput,
                    active_requests=self.logger.latest_running,
                    num_eviction_events=self.logger.cum_evictions,
                    apc_enabled=self.apc_enabled,
                    config_label=self.config_label,
                )
            )
            last_t, last_out = now, out_now
