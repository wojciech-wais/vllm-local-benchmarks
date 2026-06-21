# vLLM KV Cache Optimizer — Prefix Caching Benchmark

📊 **Live results site:** https://wojciech-wais.github.io/vllm-local-benchmarks/
(Hugo site in [`site/`](site/), auto-deployed to GitHub Pages on push to `main`).

A rigorous benchmarking suite that measures the **real-world impact of vLLM's
automatic prefix caching (APC)** on time-to-first-token (TTFT), throughput and
GPU KV-cache utilization across three production-shaped workloads. The suite is
built around vLLM's paged-attention block management, prefix-hash block lookup
and LRU eviction — and treats cache hit rate as a *means to an end* (TTFT and
cost), not a goal in itself.

```
┌──────────────┐   token-id prompts    ┌───────────────────────────────┐
│  Workloads   │ ────────────────────► │ CacheInstrumentedEngine        │
│  random      │                       │  • wraps vLLM V1 AsyncLLM       │
│  shared_prompt│  Poisson arrivals    │  • custom StatLogger           │
│  multiturn   │ ◄──── replies ─────── │  • per-request TTFT + hits      │
└──────────────┘                       │  • 1 s cache snapshots          │
                                       └───────────────┬───────────────┘
                                                       │ RequestCacheMetrics
                                                       │ CacheSnapshotMetrics
                                       ┌───────────────▼───────────────┐
                                       │ metrics.py  →  CSV / JSON      │
                                       │ viz.py      →  PNG (300 DPI)   │
                                       └───────────────────────────────┘
```

---

## 1. Background — how vLLM prefix caching works

vLLM's paged attention stores the KV cache in fixed-size **blocks** (default
**16 tokens** per block). Each block is identified by a hash chained over its
parent:

```
hash(block_i) = hash( hash(block_{i-1}) + token_ids_in_block_i )
```

This turns every prompt into a path through a **prefix tree of block hashes**:

```
                          ┌── [sys blk0] ── [sys blk1] ── ... ── [sys blkK]
 root (empty prefix) ─────┤            (shared system prompt — computed ONCE)
                          │                                   │
                          │                      ┌── userA q ─┤   (unique tails,
                          │                      └── userB q ─┘    computed per req)
```

When a request arrives, the scheduler walks its prompt **block by block** and
looks up each block hash in the GPU block pool:

* **Hit** — the block already exists → its KV is reused directly, *no
  recomputation*. The prefill for those tokens is skipped, which is what cuts
  TTFT.
* **Miss** — the block is computed during prefill and inserted into the pool.

When the pool is full, blocks are reclaimed by **LRU**, with priority kept for
longer/shared prefixes. So any requests sharing a prefix — the same system
prompt, the same RAG context, the same conversation history — get the shared
blocks *for free* after the first request pays to compute them.

The whole benchmark is designed to make that effect (and its limits)
**measurable and honest**.

### How the metrics are extracted

The default vLLM API does not surface per-request hit counts or a clean cache
time-series, so `engine/cache_instrumented_engine.py`:

1. registers a custom `StatLoggerBase` that captures `SchedulerStats` every
   engine step — `kv_cache_usage`, `prefix_cache_stats` (token-level
   queries/hits) and `kv_cache_eviction_events`;
2. streams `engine.generate(...)` to time **TTFT** and reads
   `RequestOutput.num_cached_tokens` for the per-request hit count
   (`num_cached_blocks = num_cached_tokens // block_size`);
3. runs a background task sampling a `CacheSnapshotMetrics` ~once per second.

---

## 2. Workloads (`workloads/`)

Prompts are generated **as token-id sequences** (not text) so we have exact
control over length and over which prefixes are byte-for-byte identical — the
only thing that determines a cache hit. All RNGs are seeded.

| Scenario | File | Sharing | Arrival | Expected hit rate |
|---|---|---|---|---|
| **Random** | `random_workload.py` | none | 5 rps Poisson | ~0% (honest baseline) |
| **Shared system prompt** | `shared_system_prompt.py` | fixed system prompt | 5 rps Poisson | `sys_len / total_len` |
| **Multi-turn chat** | `multiturn_chat.py` | growing history, per user | 3 rps Poisson | grows with turn # |

The **multi-turn** workload is genuinely stateful: turn *k+1*'s prompt is
`turn_k_prompt + the_reply_vLLM_actually_generated + new_user_message`, so it
reuses the exact tokens vLLM cached on the previous turn.

---

## 3. Experiments (`experiments/`)

Run everything with one command:

```bash
python experiments/run_all.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --experiments all \
    --output-dir results/
```

Each experiment is also independently runnable, e.g.:

```bash
python experiments/exp1_cache_on_off.py --model Qwen/Qwen2.5-3B-Instruct
python experiments/exp2_prefix_length_sweep.py --prefix-lengths 256 1024 2048
python experiments/exp3_eviction_pressure.py --eviction-gpu-util 0.5
python experiments/exp4_custom_eviction.py     # pure simulation, no GPU needed
```

Useful flags (all experiments): `--seed`, `--scale 0.2` (shrink request counts
for a quick smoke run), `--gpu-memory-utilization`, `--enforce-eager`,
`--warmup`.

| Exp | What it does | Key output |
|---|---|---|
| **1 — APC on/off** | each scenario run with APC False then True (fresh engine each) | TTFT CDF, p95 bar chart w/ % improvement, Mann-Whitney U |
| **2 — Prefix sweep** | shared prompt over `[64..2048]`, APC on vs off per length | hit rate + TTFT-improvement vs prefix length, warm-up curves |
| **3 — Eviction pressure** | small cache + `N = {0.5,1,2,5,10}×capacity` distinct prefixes | hit-rate cliff + p99-TTFT vs prefix diversity |
| **4 — Custom eviction** | shadow-cache sim: LRU vs FrequencyAwareLRU vs OPT | policy hit-rate comparison across 3 pressure levels |

**Between APC=on and APC=off the engine is fully restarted** (a new
`AsyncLLM` / EngineCore process), so cache state never leaks between runs. The
first `--warmup` (default 50) requests are flagged and excluded from reported
statistics but kept in the raw CSV.

### Output files (per experiment, in `results/`)

* `{exp}_*_requests.csv` — per-request metrics (`RequestCacheMetrics`)
* `{exp}_*_snapshots.csv` — 1 s cache time-series (`CacheSnapshotMetrics`)
* `{exp}_*_summary.json` — aggregated statistics
* `{exp}_*.png` — charts at 300 DPI

---

## 4. Experiment results

Measured on the target box — **1× RTX 3060 (12 GB), Qwen2.5-3B-Instruct, FP16,
vLLM 0.19.1 (CUDA 12.8 build), `enforce_eager`**. Full scale: **500 requests per
workload** (random/shared), **50 users × 10 turns** (multi-turn), 50-request
warm-up discarded, all RNGs seeded. Whole suite ran in **~49 min**.

### Experiment 1 — APC on vs off

| Scenario | Block hit rate (on) | TTFT off → on | Improvement | Throughput off → on (tok/s) | Mann-Whitney |
|---|---|---|---|---|---|
| **Random** | 0.000 | p95 565 → 588 ms | ~noise | 592 → 592 | **p=0.90, not significant** |
| **Shared prompt (2048 tok)** | 0.952 | p95 **247 276 → 362 ms** | **99.9 %** | 161 → 591 | p=1e-148, significant |
| **Multi-turn (10 turns)** | 0.576* | p50 **1 675 → 119 ms** | **92.9 %** (p50) | 211 → 269 | p=3e-43, significant |

* **Random is the honesty check**: hit rate 0.000 and the TTFT difference is
  statistically insignificant (p=0.90). APC neither helps nor hurts when there is
  nothing to share. ✓
* **Shared system prompt** is the dramatic case: at 5 rps the 2048-token prompts
  catastrophically saturate the 3060 *without* caching (prefill queues blow p95
  TTFT to ~247 s), while APC reuses 95 % of prompt blocks and holds p95 TTFT at
  362 ms — and throughput **3.7×'s** (161 → 591 tok/s).
* **Multi-turn is the most instructive result.** \*The aggregate hit rate (0.576)
  and a flat *p95* hide what is really happening; the per-turn breakdown
  (APC on) tells the story:

  | Turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | Hit rate | 0.867 | 0.892 | 0.915 | 0.926 | 0.935 | 0.941 | 0.590 | 0.000 | 0.000 |
  | p50 TTFT (ms) | 95 | 93 | 111 | 108 | 116 | 117 | 152 | 6 665 | 9 135 |

  For **turns 1–6 the hit rate climbs monotonically (0.87 → 0.94)** exactly as
  predicted, holding TTFT near 100 ms against a 1 675 ms uncached baseline
  (**+92.9 % at p50**). Then at **turns 7–9 the cache overflows**: 50 concurrent
  conversations, each grown to ~2 700 tokens, exceed the ~110 k-token GPU cache,
  so the oldest conversation prefixes are evicted before reuse — hit rate
  collapses and TTFT jumps to multiple seconds. The multi-turn heatmap shows this
  as a clean green→red band at turn 8. **This is the eviction wall from
  Experiment 3 arriving mid-conversation** — and the reason a benchmark must look
  past the aggregate to the per-turn (and tail) behaviour.

### Experiment 2 — Prefix length sweep (shared prompt, APC on vs off)

| Prefix tokens | Block hit rate | p95 TTFT improvement | mean TTFT improvement |
|---:|---:|---:|---:|
| 64   | 0.378 | 26.2 % | 21.6 % |
| 128  | 0.549 | 49.1 % | 38.1 % |
| 256  | 0.709 | 74.4 % | 63.9 % |
| 512  | 0.829 | 97.5 % | 95.0 % |
| 1024 | 0.907 | 99.6 % | 99.5 % |
| 2048 | 0.951 | 99.7 % | 99.7 % |

Hit rate tracks `prefix_len / (prefix_len + query_len)` almost exactly, and TTFT
improvement scales right along with it — longer shared prefixes mean more prompt
blocks served from cache and proportionally less prefill compute. (Time-to-
steady-state registers as 0 requests: the 20-request warm-up phase already
populates the system-prompt blocks, so the measured window is warm from its
first request.)

### Experiment 3 — Eviction pressure (cache constrained to 1024 blocks ≈ 32 prefixes)

| Distinct prefixes | Pressure (N / capacity) | Block hit rate | p99 TTFT | TTFT std |
|---:|---:|---:|---:|---:|
| 16  | 0.5× | **0.832** | 211 ms | 27 ms |
| 32  | 1.0× | 0.000 | 39 343 ms | 10 337 ms |
| 64  | 2.0× | 0.000 | 39 347 ms | 10 338 ms |
| 160 | 5.0× | 0.000 | 39 361 ms | 10 339 ms |
| 320 | 10.0× | 0.000 | 39 350 ms | 10 339 ms |

The cliff is brutal and exactly the point: while the working set fits (0.5×),
hit rate is 0.83 and p99 TTFT is a tidy 211 ms with low variance (27 ms). The
instant the number of distinct prefixes reaches cache capacity, **uniform
round-robin reuse becomes a sequential scan that LRU handles worst-possible** —
every prefix is evicted just before its next use, hit rate falls to 0, and p99
TTFT explodes ~186× (211 ms → 39 s) with variance to match. This is the same
wall the full-scale multi-turn run hit at turn 8, and the motivation for a
smarter policy.

### Experiment 4 — Custom eviction policy (simulation, capacity = 32 from exp3)

Replaying a **Zipfian** prefix-popularity trace (realistic skew, unlike the
pathological uniform scan above) through three shadow caches:

| Pressure | LRU | FrequencyAwareLRU | OPT (offline) | Freq vs LRU | Freq % of OPT |
|---:|---:|---:|---:|---:|---:|
| 2×  | 0.827 | 0.850 | 0.921 | +2.2 pp | 92 % |
| 5×  | 0.670 | 0.707 | 0.822 | +3.7 pp | 86 % |
| 10× | 0.590 | 0.632 | 0.758 | +4.1 pp | 83 % |

With realistic popularity skew, LRU is no longer catastrophic (hot prefixes stay
resident), but a frequency-aware policy still recovers **2–4 pp** of hit rate and
reaches **83–92 % of offline-optimal** — the concrete "what I'd build next."

1. **TTFT CDF (APC on vs off)** — `exp1_<scenario>_ttft_cdf.png`
   _Interpretation: …_
2. **Cache hit rate over time** — `exp1_hit_rate_over_time.png`
   _Interpretation: …_
3. **Multi-turn TTFT heatmap** — `exp1_multiturn_ttft_heatmap.png`
   (green diagonal = conversations warming up)
   _Interpretation: …_
4. **Prefix length vs TTFT improvement** — `exp2_prefix_vs_ttft.png`
   _Interpretation: …_
5. **Eviction pressure curve** — `exp3_eviction_pressure_curve.png`
   _Interpretation: …_
6. **Eviction policy comparison** — `exp4_eviction_policy_comparison.png`
   _Interpretation: …_

### Key findings (measured, RTX 3060 / Qwen2.5-3B, full scale)

* **The benchmark is honest.** On the random workload APC produces a hit rate of
  0.000 and **no statistically significant TTFT change** (Mann-Whitney p=0.90).
* **A 2048-token shared prompt cut p95 TTFT by 99.9 %** (247 s → 362 ms) at steady
  state — hit rate 0.952 (≈ `2048/(2048+~96)`) — while **throughput rose 3.7×**
  (161 → 591 tok/s).
* **Multi-turn TTFT dropped 92.9 % at p50** (1675 → 119 ms), with per-turn hit
  rate climbing 0.87 → 0.94 across turns 1–6 — until 50 concurrent conversations
  overflowed the cache at turn 8 and the hit rate collapsed, showing the eviction
  wall *inside* a realistic workload.
* **Hit rate scales with prefix length** from 0.38 (64 tok) to 0.95 (2048 tok),
  and TTFT improvement tracks it 26 % → 99.7 %.
* **Naive LRU falls off a cliff** once distinct prefixes exceed cache capacity
  (hit rate 0.83 → 0.00, p99 TTFT 211 ms → ~39 s). Under realistic Zipfian
  popularity, **FrequencyAwareLRU recovers 2–4 pp over LRU and reaches 83–92 %
  of offline-optimal** — a concrete prototype of something better.

---

## 5. Limitations — what this benchmark does **not** measure

* **Cross-model / cross-process block sharing** — only a single model instance.
* **Quantized KV cache** — runs are FP16 only; FP8 (`kv_cache_dtype`) changes
  block size economics and is deliberately out of scope to isolate cache
  effects.
* **CPU offload / swap** — V1 prefix caching here is GPU-only; the
  `cpu_cache_blocks_used` snapshot field is reported as 0.
* **Eviction-event counter** — vLLM only emits `kv_cache_eviction_events` when
  its `kv_cache_metrics` observability flag is enabled, so the snapshot
  `num_eviction_events` reads 0 in these runs. Eviction is instead evidenced
  directly by the hit-rate collapse and TTFT-variance explosion in Experiment 3.
* **Custom eviction is a simulation**, not a live vLLM policy swap — it replays
  the access trace through a shadow cache (LRU / FrequencyAwareLRU / OPT). The
  simulation uses a **Zipfian** prefix-popularity trace, because a uniform
  round-robin over `N > capacity` is a pathological scan that defeats *every*
  online policy equally and so cannot distinguish them.
* **Synthetic prompts** — random token ids with controlled prefixes. This
  perfectly isolates cache mechanics but does not model real tokenizer/text
  statistics or output-length variability (outputs are fixed-length, greedy).

---

## 6. What I'd do next

_Template — left for the author to expand:_

* **Quantized KV cache experiment** — repeat exp1/exp2 with `kv_cache_dtype=fp8`
  and measure the hit-rate vs accuracy/throughput trade-off.
* **Radix tree vs flat hash** prefix lookup comparison.
* **Production eviction policy design** — promote `FrequencyAwareLRU` from
  simulation to a real vLLM block-manager policy and validate the predicted
  hit-rate gains online; explore admission control (TinyLFU doorkeeper).

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # vLLM 0.23.0 + numpy/pandas/scipy/matplotlib
```

Target hardware: 1× NVIDIA RTX 3060 (12 GB), `tensor_parallel_size=1`, FP16,
Qwen2.5-3B-Instruct or Llama-3.2-3B-Instruct. The full suite is tuned to run in
well under 60 minutes; use `--scale` to go faster.

### Environment notes

* **CUDA platform auto-detect fix** — on a box where `amdsmi` is installed it
  can falsely report a ROCm device, making vLLM detect both `cuda` and `rocm`
  and abort. `engine/platform_fix.py` drops the rocm plugin before vLLM
  resolves its platform; it is imported automatically by the `engine` package.
  Disable it with `VLLM_KVOPT_NO_PLATFORM_FIX=1` on a real ROCm machine.
* **Driver / torch mismatch** — a live model run needs the NVIDIA driver to
  support the CUDA version the installed `torch` was built against. If
  `torch.cuda.is_available()` is `False`, update the driver (or install a torch
  build matching your driver) before running exp1–exp3. Exp4 is pure Python and
  runs anywhere.

## Reproducing on this box (CUDA 12.8 driver)

This machine's NVIDIA driver is **570.211.01 (CUDA 12.8 max)**, but the default
`pip install vllm` pulls a **CUDA 13.0** build that the driver can't run. The
experiments above were produced from an isolated CUDA-12.8 virtual environment:

```bash
python -m venv .venv-cu128
.venv-cu128/bin/pip install "torch==2.10.0+cu128" \
    --index-url https://download.pytorch.org/whl/cu128
.venv-cu128/bin/pip install "vllm==0.19.1" numpy pandas scipy matplotlib \
    --extra-index-url https://download.pytorch.org/whl/cu128
# vLLM 0.19.1 is the newest release whose wheel links libcudart.so.12 (CUDA 12.x)
# and its V1 metrics API is identical to 0.23.0 for the hooks this suite uses.

.venv-cu128/bin/python experiments/run_all.py \
    --model Qwen/Qwen2.5-3B-Instruct --experiments all \
    --warmup 50 --enforce-eager --output-dir results/
# full scale (500 req/workload) finishes in ~49 min on one RTX 3060.
# add --scale 0.4 for a faster (~20 min) smoke run.
```

(The `engine` package is version-agnostic: `get_tokenizer()` is awaited only when
the installed vLLM returns a coroutine. On a box with a ≥580 driver, the pinned
`requirements.txt` stack — vLLM 0.23.0 / CUDA 13 — works unchanged.)

The metrics math, the three workload generators (prefix-sharing, determinism,
multi-turn growth), the visualizations and the eviction simulation (exp4) are
also validated without a GPU.
