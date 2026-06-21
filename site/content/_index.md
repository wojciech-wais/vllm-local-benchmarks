---
title: "vLLM KV Cache Optimizer"
---

## How prefix caching works {#background}

vLLM's paged attention stores the KV cache in fixed-size **blocks** (16 tokens
each). Every block is hashed by chaining over its parent, so a prompt becomes a
path through a **prefix tree of block hashes**:

```
hash(block_i) = hash( hash(block_{i-1}) + token_ids_in_block_i )

                          ┌── [sys blk0] ─ [sys blk1] ─ … ─ [sys blkK]
 root (empty prefix) ─────┤        (shared system prompt — computed ONCE)
                          │                                  │
                          │                     ┌─ userA q ──┤  unique tails,
                          │                     └─ userB q ──┘  computed per req
```

When a request arrives the scheduler walks its prompt block-by-block and looks
each hash up in the GPU block pool. A **hit** reuses the block's KV directly and
skips that prefill compute — which is what cuts TTFT; a **miss** computes the
block and inserts it. When the pool fills, blocks are reclaimed by **LRU**. Any
requests sharing a prefix — the same system prompt, RAG context, or conversation
history — get those blocks for free after the first request pays for them.

This benchmark makes that effect, *and its limits*, measurable. Each experiment
restarts the engine from scratch (a fresh `AsyncLLM`), so APC-on and APC-off
never share cache state; the first 50 requests are discarded as warm-up; all
RNGs are seeded. A custom `StatLogger` captures per-step cache occupancy and
token-level hit/query counts, and per-request TTFT is measured by streaming
generation.

> **Setup.** 1× RTX 3060 (12 GB) · Qwen2.5-3B-Instruct · FP16 · vLLM V1 ·
> 500 requests per workload (50 users × 10 turns for multi-turn) · whole suite
> runs in ~49 minutes.

## Experiment 1 — APC on vs off {#exp1}

Each of three workloads is run twice — prefix caching disabled, then enabled.

| Scenario | Hit rate (on) | TTFT off → on | Improvement | Throughput (tok/s) | Mann-Whitney |
|---|---|---|---|---|---|
| **Random** | 0.000 | p95 565 → 588 ms | ~noise | 592 → 592 | **p = 0.90, not significant** |
| **Shared prompt (2048 tok)** | 0.952 | p95 247 276 → 362 ms | **99.9 %** | 161 → 591 | p = 1e-148 |
| **Multi-turn (10 turns)** | 0.576\* | p50 1 675 → 119 ms | **92.9 %** | 211 → 269 | p = 3e-43 |

The **random** workload is the honesty check: with nothing to share, the hit
rate is 0.000 and the TTFT difference is statistically insignificant. A benchmark
that showed APC "winning" here would be lying.

{{< figure src="images/exp1_random_ttft_cdf.png" alt="Random workload TTFT CDF" caption="Random workload — the APC-on and APC-off TTFT distributions sit on top of each other (Mann-Whitney p=0.90)." >}}

The **shared system prompt** is the dramatic case. At 5 rps the uncached
2048-token prompts catastrophically saturate the 3060 (prefill queues push p95
TTFT to ~247 s), while APC reuses 95 % of prompt blocks, holds p95 TTFT at
362 ms, and lifts throughput **3.7×**.

{{< figure src="images/exp1_shared_prompt_ttft_cdf.png" alt="Shared prompt TTFT CDF" caption="Shared system prompt — a near-two-order-of-magnitude TTFT shift on a log x-axis." >}}

{{< figure src="images/exp1_ttft_improvement_bars.png" alt="p95 TTFT off vs on across scenarios" caption="p95 TTFT off vs on across all three scenarios, with the percentage improvement annotated." >}}

{{< figure src="images/exp1_hit_rate_over_time.png" alt="Cumulative hit rate over time" caption="Cumulative block hit rate vs request index (APC on): shared prompt warms almost instantly to ~0.95; random stays flat at zero." >}}

## The multi-turn eviction wall {#multiturn}

\*The aggregate multi-turn hit rate (0.576) and a flat *p95* hide the real story.
The per-turn breakdown (APC on) shows exactly what happens:

| Turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Hit rate | 0.867 | 0.892 | 0.915 | 0.926 | 0.935 | 0.941 | 0.590 | 0.000 | 0.000 |
| p50 TTFT (ms) | 95 | 93 | 111 | 108 | 116 | 117 | 152 | 6 665 | 9 135 |

For **turns 1–6 the hit rate climbs monotonically (0.87 → 0.94)** exactly as
predicted, holding TTFT near 100 ms against a 1 675 ms uncached baseline. Then at
**turns 7–9 the cache overflows**: 50 concurrent conversations, each grown to
~2 700 tokens, exceed the ~110 k-token GPU cache, so the oldest conversation
prefixes are evicted before reuse and TTFT jumps to multiple seconds.

{{< figure src="images/exp1_multiturn_ttft_heatmap.png" alt="Multi-turn TTFT heatmap" caption="TTFT by user (x) and turn (y). Solid green through turn 7, then a sharp green→red band at turn 8 — the eviction wall arriving mid-conversation." >}}

This is the same cache-thrashing failure that Experiment 3 isolates — here it
shows up *inside* a realistic workload, and it is why a benchmark must look past
the aggregate to the per-turn and tail behaviour.

## Experiment 2 — Prefix length sweep {#exp2}

Sweeping the shared system prompt from 64 to 2048 tokens, APC on vs off:

| Prefix tokens | Hit rate | p95 TTFT improvement | mean TTFT improvement |
|---:|---:|---:|---:|
| 64   | 0.378 | 26.2 % | 21.6 % |
| 128  | 0.549 | 49.1 % | 38.1 % |
| 256  | 0.709 | 74.4 % | 63.9 % |
| 512  | 0.829 | 97.5 % | 95.0 % |
| 1024 | 0.907 | 99.6 % | 99.5 % |
| 2048 | 0.951 | 99.7 % | 99.7 % |

Hit rate tracks `prefix_len / (prefix_len + query_len)` almost exactly, and TTFT
improvement scales right along with it — longer shared prefixes mean more prompt
blocks served from cache and proportionally less prefill compute.

{{< figure src="images/exp2_prefix_vs_ttft.png" alt="Prefix length vs TTFT improvement and hit rate" caption="Shared-prefix length vs p95 TTFT improvement (left axis, with regression) and steady-state hit rate (right axis)." >}}

{{< figure src="images/exp2_warmup_curves.png" alt="Warm-up curves per prefix length" caption="Cumulative hit rate vs request index for each prefix length — the cache is warm within the first request after the 50-request warm-up phase." >}}

## Experiment 3 — Eviction pressure {#exp3}

The cache is constrained to 1024 blocks (≈ 32 prefixes of 512 tokens) via
`num_gpu_blocks_override`, then driven with `N` distinct prefixes cycled
round-robin:

| Distinct prefixes | Pressure (N / capacity) | Hit rate | p99 TTFT | TTFT std |
|---:|---:|---:|---:|---:|
| 16  | 0.5× | **0.832** | 211 ms | 27 ms |
| 32  | 1.0× | 0.000 | 39 343 ms | 10 337 ms |
| 64  | 2.0× | 0.000 | 39 347 ms | 10 338 ms |
| 160 | 5.0× | 0.000 | 39 361 ms | 10 339 ms |
| 320 | 10.0× | 0.000 | 39 350 ms | 10 339 ms |

While the working set fits (0.5×) the hit rate is 0.83 and p99 TTFT is a tidy
211 ms. The instant distinct prefixes reach capacity, uniform round-robin reuse
becomes a sequential scan that LRU handles worst-possible — every prefix is
evicted just before its next use, the hit rate falls to 0, and p99 TTFT explodes
~186× to 39 s.

{{< figure src="images/exp3_eviction_pressure_curve.png" alt="Eviction pressure curve" caption="The cliff: block hit rate (blue) collapses and p99 TTFT (red) explodes exactly at the capacity line." >}}

## Experiment 4 — A smarter eviction policy {#exp4}

vLLM's block manager isn't swappable, so an alternative policy is evaluated as a
shadow-cache simulation on a **Zipfian** prefix-popularity trace (realistic skew,
unlike the pathological uniform scan above), comparing LRU, a frequency-aware
LRU/LFU hybrid, and offline-optimal:

| Pressure | LRU | FrequencyAwareLRU | OPT (offline) | Freq vs LRU | Freq % of OPT |
|---:|---:|---:|---:|---:|---:|
| 2×  | 0.827 | 0.850 | 0.921 | +2.2 pp | 92 % |
| 5×  | 0.670 | 0.707 | 0.822 | +3.7 pp | 86 % |
| 10× | 0.590 | 0.632 | 0.758 | +4.1 pp | 83 % |

With realistic popularity skew, LRU is no longer catastrophic (hot prefixes stay
resident), but `FrequencyAwareLRU` still recovers **2–4 pp** of hit rate and
reaches **83–92 % of offline-optimal** — a concrete prototype of something
better, evicting the lowest `access_count × recency_weight` score.

{{< figure src="images/exp4_eviction_policy_comparison.png" alt="Eviction policy hit-rate comparison" caption="Simulated hit rate of LRU vs FrequencyAwareLRU vs OPT across three pressure levels." >}}

## Key findings {#findings}

- **The benchmark is honest** — random traffic yields a 0.000 hit rate and no
  significant TTFT change (p = 0.90).
- **A 2048-token shared prompt cut p95 TTFT by 99.9 %** (247 s → 362 ms) and
  raised throughput 3.7× at steady state.
- **Multi-turn TTFT dropped 92.9 % at p50**, with per-turn hit rate climbing
  0.87 → 0.94 — until 50 concurrent conversations overflowed the cache and the
  eviction wall appeared at turn 8.
- **Hit rate scales with prefix length** from 0.38 (64 tok) to 0.95 (2048 tok).
- **Naive LRU falls off a cliff** once distinct prefixes exceed capacity; a
  frequency-aware policy recovers 2–4 pp and reaches 83–92 % of optimal.

The throughline: **cache hit rate is a means to an end** (TTFT and cost), not a
goal in itself — every chart maps hit rate back to latency and throughput.

## Limitations {#limitations}

- Single model instance — no cross-model / cross-process block sharing.
- FP16 only; quantized KV cache (`kv_cache_dtype=fp8`) is deliberately out of
  scope to isolate cache effects.
- GPU-only prefix caching; no CPU offload/swap.
- The custom eviction policy is a trace simulation, not a live vLLM policy swap.
- Synthetic token prompts with controlled prefixes — perfect for isolating cache
  mechanics, not a model of real tokenizer/text statistics.

## What's next {#next}

- Quantized KV cache (FP8) experiment: hit-rate vs accuracy/throughput trade-off.
- Radix-tree vs flat-hash prefix lookup comparison.
- Promote `FrequencyAwareLRU` from simulation to a real block-manager policy and
  validate the predicted gains online; explore TinyLFU-style admission control.

## Reproduce {#reproduce}

```bash
# CUDA 12.8 box (e.g. RTX 3060 on driver 570): isolated cu128 stack
python -m venv .venv-cu128
.venv-cu128/bin/pip install "torch==2.10.0+cu128" \
    --index-url https://download.pytorch.org/whl/cu128
.venv-cu128/bin/pip install "vllm==0.19.1" numpy pandas scipy matplotlib \
    --extra-index-url https://download.pytorch.org/whl/cu128

.venv-cu128/bin/python experiments/run_all.py \
    --model Qwen/Qwen2.5-3B-Instruct --experiments all \
    --warmup 50 --enforce-eager --output-dir results/
```

Full source, the instrumented engine, all four experiments and the raw CSV/JSON
data are in the [GitHub repository](https://github.com/wojciech-wais/vllm-local-benchmarks).
