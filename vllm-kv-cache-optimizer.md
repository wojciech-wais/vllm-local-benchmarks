# Project: vLLM KV Cache Optimizer – Prefix Caching Benchmark

## Goal
Build a rigorous benchmarking suite that measures the real-world impact of
vLLM's prefix caching (automatic prefix caching / APC) on TTFT, throughput,
and GPU memory utilization across three workload scenarios that represent
common production patterns. The project demonstrates deep understanding of
paged attention block management, prefix hash-based cache lookup, and LRU
eviction policy – the exact area Kimchi owns as "unrealized throughput".

## Hardware & Environment
- OS: Ubuntu
- GPUs: 2x NVIDIA RTX 3060 (use only 1 for this project, tensor_parallel_size=1)
- Python 3.10+
- vLLM latest stable
- Suggested model: Qwen2.5-3B-Instruct or Llama-3.2-3B-Instruct in FP16
- Do NOT use quantization – isolate cache effects only

## Background: How vLLM Prefix Caching Works
(Implement with this mental model – it should be reflected in the README)

vLLM's paged attention divides KV cache into fixed-size blocks (default 16
tokens per block). Each block is identified by a hash computed over:
  hash(block) = hash(parent_block_hash + token_ids_in_block)

This creates a prefix tree of block hashes. When a new request arrives, the
scheduler walks its prompt token-by-token in block-sized chunks and checks
if each block hash already exists in the block pool. On a hit, the block is
reused directly – no recomputation needed. On a miss, the block is computed
and inserted into the pool. Eviction is LRU with priority to longer prefixes.

This means: requests sharing a common prefix (same system prompt, same
conversation history, same RAG context) get their shared blocks for free
after the first request computes them.

## Project Structure

vllm-kvcache-optimizer/
├── engine/
│   └── cache_instrumented_engine.py  # Engine wrapper exposing cache metrics
├── workloads/
│   ├── base_workload.py              # Abstract workload class
│   ├── random_workload.py            # Scenario 1: no sharing
│   ├── shared_system_prompt.py       # Scenario 2: fixed system prompt
│   └── multiturn_chat.py             # Scenario 3: growing conversation history
├── benchmark/
│   ├── runner.py                     # Benchmark orchestrator
│   └── metrics.py                    # Metrics dataclasses and aggregation
├── experiments/
│   ├── exp1_cache_on_off.py          # APC enabled vs disabled comparison
│   ├── exp2_prefix_length_sweep.py   # Impact of shared prefix length
│   ├── exp3_eviction_pressure.py     # Cache thrashing under memory pressure
│   └── exp4_custom_eviction.py       # Custom eviction policy experiment
├── results/                          # Auto-generated: CSVs + PNG charts
└── README.md

## Part 1: Cache-Instrumented Engine (cache_instrumented_engine.py)

Wrap `AsyncLLMEngine` to expose KV cache metrics not available in the default
API. Extract the following per-request and per-iteration:

Per-request cache metrics:
```python
@dataclass
class RequestCacheMetrics:
    request_id: str
    arrival_time: float
    prompt_len: int
    output_len: int
    num_prompt_blocks: int          # total blocks needed for prompt
    num_cached_blocks: int          # blocks found in cache (hits)
    num_computed_blocks: int        # blocks that needed computation (misses)
    cache_hit_rate: float           # num_cached / num_prompt_blocks
    ttft_ms: float                  # time to first token
    total_latency_ms: float
    workload_type: str              # "random" | "shared_prompt" | "multiturn"
    turn_number: int                # for multiturn: which turn (0 for others)
```

Per-snapshot engine metrics (collect every 1 second):
```python
@dataclass
class CacheSnapshotMetrics:
    timestamp: float
    gpu_cache_blocks_total: int
    gpu_cache_blocks_used: int
    gpu_cache_blocks_free: int
    gpu_cache_usage_pct: float
    cpu_cache_blocks_used: int
    cache_hit_rate_last_10s: float   # rolling window
    throughput_tok_s: float
    active_requests: int
```

Access block-level cache state via vLLM's `BlockSpaceManagerV2` or equivalent
V1 scheduler internals. If direct access is blocked, use vLLM's
`/metrics` Prometheus endpoint as fallback (parse `vllm:cache_config_info`
and `vllm:gpu_cache_usage_perc`).

## Part 2: Workload Implementations

### Scenario 1 – Random Workload (random_workload.py)
Baseline: zero cache reuse expected.

- Generate 500 requests, each with a unique random prompt
- Prompt length: uniform(256, 512) tokens, generated from random word sequences
- Output length: fixed 128 tokens
- Arrival: 5 rps Poisson
- Expected cache hit rate: ~0% (only incidental block collisions)
- Purpose: establish baseline TTFT and throughput without any caching benefit

### Scenario 2 – Shared System Prompt (shared_system_prompt.py)
Models RAG pipelines and chat assistants with a fixed system prompt.

- Use a fixed system prompt of configurable length: 256 / 512 / 1024 / 2048 tokens
  (generate a realistic-looking system prompt: "You are a helpful assistant.
  Here are the relevant documents: [lorem ipsum passage of appropriate length]")
- Generate 500 requests, each = system_prompt + unique user query (64–128 tokens)
- Arrival: 5 rps Poisson
- With APC enabled: after the first request, ALL subsequent requests should
  hit the system prompt blocks entirely from cache
- Expected cache hit rate at steady state: system_prompt_len / total_prompt_len
- Vary system prompt length to show hit rate and TTFT reduction scale together

### Scenario 3 – Multi-Turn Chat (multiturn_chat.py)
Models a conversation where history grows with each turn.

- Simulate 50 concurrent "users", each having a 10-turn conversation
- Turn structure:
  - Turn 1: system_prompt (512 tok) + user_message_1 (64 tok)
  - Turn 2: system_prompt + user_message_1 + assistant_reply_1 + user_message_2
  - Turn N: all previous history + new user message
  - Prefix grows by ~128-256 tokens per turn on average
- All turns from the same user share a common prefix (their conversation history)
- Interleave turns across users at 3 rps total
- Key metric: cache hit rate as a function of turn number (should grow monotonically)
- Measure TTFT improvement per turn: turn 8 should be significantly faster than turn 1

## Part 3: Experiments

### Experiment 1 – APC On vs Off (exp1_cache_on_off.py)
For each of the three workload scenarios, run twice:
- `enable_prefix_caching=False` (baseline)
- `enable_prefix_caching=True`

Collect for each run:
- Mean and p50/p95/p99 TTFT
- Total throughput (requests/s and tokens/s)
- GPU memory usage over time
- Cache hit rate (for APC=True runs)

Output: side-by-side bar charts with % improvement annotations.

Expected results to highlight in README:
- Random: ~0% TTFT improvement (proves the benchmark is honest)
- Shared prompt (2048 tok): 60-80% TTFT reduction at steady state
- Multi-turn turn 8+: 70%+ TTFT reduction vs turn 1

### Experiment 2 – Prefix Length Sweep (exp2_prefix_length_sweep.py)
Use Scenario 2 (shared system prompt). Sweep system prompt length:
[64, 128, 256, 512, 1024, 2048] tokens.

For each length, measure with APC=True:
- Cache hit rate (should be proportional to prefix_len / total_prompt_len)
- TTFT improvement % vs APC=False baseline
- Time-to-steady-state: how many requests until cache is "warm"

Output: line chart with dual y-axis: hit rate (left) and TTFT improvement %
(right) vs prefix length. Show the warm-up period per configuration.

### Experiment 3 – Eviction Pressure (exp3_eviction_pressure.py)
Test cache behavior when number of unique prefixes exceeds available blocks.

Setup:
- Use a small `gpu_memory_utilization=0.5` to constrain cache size
- Generate traffic with N distinct system prompts cycling through requests,
  where N = 2x, 5x, 10x the estimated number of cacheable prefixes in memory
- Measure: cache hit rate degradation vs N, eviction rate, TTFT variance

Goal: show that when cache thrashes (many distinct prefixes competing for
limited blocks), hit rate collapses and TTFT variance increases – motivating
smarter eviction policies.

### Experiment 4 – Custom Eviction Policy (exp4_custom_eviction.py)
Implement an alternative eviction policy and compare to vLLM's default LRU.

Implement `FrequencyAwareLRU`: evict the block that has the lowest score
where `score = access_count * recency_weight`. This is a simplified LFU-LRU
hybrid (similar to TinyLFU concept).

Since vLLM's block manager is not easily swappable, implement this as a
simulation layer:
- Intercept block allocation/deallocation events
- Maintain a shadow cache with your policy
- Simulate what hit rate your policy would have achieved on the same trace
- Compare simulated hit rates: LRU vs FrequencyAwareLRU vs Optimal (OPT, offline)

Output: hit rate comparison chart across the eviction pressure scenario from
Experiment 3. This is the "What I'd do next" section made concrete.

## Part 4: Metrics Aggregation and Reporting (metrics.py, runner.py)

`runner.py` orchestrates all experiments with a single CLI command:
python experiments/run_all.py
--model Qwen/Qwen2.5-3B-Instruct
--experiments all
--output-dir results/

text

For each experiment save:
- `results/{exp_name}_requests.csv` – per-request metrics
- `results/{exp_name}_snapshots.csv` – time-series cache snapshots
- `results/{exp_name}_summary.json` – aggregated statistics
- `results/{exp_name}_*.png` – charts at 300 DPI

`metrics.py` must implement:
- Rolling window hit rate computation (10s window)
- Warm-up period detection (first N requests until hit rate stabilizes)
- Statistical significance check between APC=True and APC=False TTFT
  distributions (use Mann-Whitney U test via scipy)

## Part 5: Visualization Requirements

Produce the following charts (matplotlib, 300 DPI, clean style):

1. **TTFT CDF comparison** – per scenario, APC on vs off, log-scale x-axis
2. **Cache hit rate over time** – all three scenarios on one chart,
   x=request_index, y=rolling hit rate
3. **TTFT heatmap (multi-turn)** – x=user_id, y=turn_number, color=TTFT_ms
   (should show green diagonal as conversation warms up)
4. **Prefix length vs TTFT improvement** – scatter + regression line
5. **Eviction pressure curve** – x=num_distinct_prefixes/cache_capacity,
   y=hit_rate, showing cliff where cache starts thrashing
6. **Eviction policy comparison** – bar chart: LRU vs FreqLRU vs OPT hit rates
   across 3 pressure levels

## Technical Constraints & Notes

- Use `AsyncLLMEngine` Python API directly (not HTTP server)
- Each experiment must be independently runnable:
  `python experiments/exp1_cache_on_off.py --model <model>`
- Between APC=True and APC=False runs, restart the engine completely to avoid
  cross-contamination of cache state
- Add warm-up phase (50 requests) before measuring – discard warm-up metrics
- Seed all random number generators for reproducibility (`--seed` CLI argument)
- Log vLLM version and GPU memory at experiment start
- Total runtime for all experiments should be under 60 minutes on RTX 3060
  with Qwen2.5-3B (tune request counts if needed)
- Include `requirements.txt` with pinned versions

## README Must Cover

1. **Background**: explain paged attention block hashing and prefix tree in 
   plain language with a diagram (ASCII art acceptable)
2. **Experiment results**: embed the 6 charts with 2-3 sentence interpretation each
3. **Key findings**: quantitative summary (e.g. "2048-token shared prompt reduced
   p99 TTFT by 71% at steady state")
4. **Limitations**: what this benchmark does NOT measure (cross-request
   block sharing across different models, quantized KV cache impact, etc.)
5. **What I'd do next**: template section – leave blank for author to fill with:
   - quantized KV cache experiment (FP8 kv_cache_dtype)
   - radix tree vs flat hash comparison
   - production eviction policy design

## Success Criteria

A senior ML inference engineer should be able to:
1. Run all experiments with one command and get reproducible results
2. Look at the TTFT heatmap and immediately understand why multi-turn
   conversations get faster over time
3. Look at the eviction pressure chart and understand why naive LRU breaks
   down at high prefix diversity – and why the author already has a prototype
   of something better
4. See that the author treats cache hit rate as a means to an end (TTFT, cost)
   not as a goal in itself
