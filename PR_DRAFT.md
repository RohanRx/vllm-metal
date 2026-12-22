<!-- DRAFT, not submitted. Title: [Perf] Use grouped KV cache for Gemma 4 E2B/E4B -->
<!-- markdownlint-disable -->
## Contributor intent

### 1. What outcome do you want to achieve?

Fit more long-context requests in the same KV budget on Gemma 4 E2B/E4B. On E2B at 32k context, the same pool holds 2.3x to 2.7x more tokens. This is a capacity change, not a decode speedup.

### 2. Does this PR break anything (behavior, API, config, model support)?

No API or config changes. Gemma 4 E2B/E4B now use grouped KV allocation by default on MLX. `--disable-hybrid-kv-cache-manager` restores the dense layout.

One behavior change: with prefix caching on, the second request to share a prefix no longer hits the cache (main reused 2,992 of 3,014 tokens). Later requests hit as before. Other grouped models already behave this way.

Under KV pressure, more requests now run at once, so TTFT drops but each request decodes more slowly (numbers below). `--max-num-seqs` limits this.

## Purpose

- **Before:** `ModelCachePolicy._uses_grouped_attention()` excluded every model with a YOCO cache mapping, so sliding-window layers on E2B/E4B kept KV for the whole context.
- **After:** those models use window groups, and sliding layers release blocks outside the 512-token window.

Why this is safe:
- Only cache-owning layers emit a KV spec. Shared layers read their owner's group.
- YOCO fast prefill already reduces each KV group (`reduced_kv_groups` in `attention/yoco.py`).
- The kernels read the current token plus the previous 511, which is exactly what `SlidingWindowManager` retains.
- The KV offloading connector refuses window groups, so shared-KV models stay dense when offloading is requested.

`docs/configuration.md` already describes grouped allocation for models that mix full and sliding-window attention, so it is unchanged.

Related: #1637 proposes changing the speculative-decoding condition in the same function. The changes are independent.

## Test Plan

**Model / checkpoint:** `mlx-community/gemma-4-e2b-it-4bit`

**Hardware / macOS:** Apple M1, 16 GB, macOS 27.2.1

**vLLM Metal commit:** `21a8975` on `c11c48b`. Python-only change; native artifacts come from the `0.35.0.dev20261221101335` wheel built from `c11c48b`. vLLM 0.35.0, MLX 0.32.5.

```sh
vllm serve mlx-community/gemma-4-e2b-it-4bit --max-model-len 32768 \
  --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --kv-cache-memory-bytes 671088640 --no-enable-prefix-caching
```

## Test Result

Capacity reported at startup, 640 MiB KV pool, 32k context:

| `--max-num-batched-tokens` | main | this PR | gain |
|---:|---:|---:|---:|
| 2048 | 36,400 tokens (1.11x) | 85,112 tokens (2.60x) | 2.3x |
| 512 | 36,400 tokens (1.11x) | 99,676 tokens (3.04x) | 2.7x |

Serving, ABBA order (main, change, change, main), one server start per run. Twelve 8,192-token prompts, six at a time, 512 MiB KV pool. Each cell shows both runs:

| Metric | main | this PR |
|---|---:|---:|
| Peak requests running | 3 / 3 | 6 / 6 |
| p50 TTFT (s) | 50.6 / 50.5 | 23.9 / 23.9 |
| p99 TTFT (s) | 72.8 / 73.0 | 70.7 / 70.9 |
| p50 TPOT (ms) | 381 / 358 | 816 / 707 |
| p99 TPOT (ms) | 659 / 666 | 1051 / 1121 |
| p50 E2EL (s) | 68.9 / 66.1 | 73.8 / 73.9 |
| p99 E2EL (s) | 100.7 / 99.8 | 144.2 / 133.6 |
| Total throughput (tok/s) | 644 / 642 | 659 / 660 |

This is a trade-off, not a speedup. Twice as many requests run at once, so median TTFT halves, but TPOT roughly doubles and p99 E2EL rises by about 39%. Throughput is about flat because the M1 GPU is already saturated.

The slowdown comes from the higher concurrency, not from the grouped layout. With both sides capped at three requests (`--max-num-seqs 3`, six prompts), they match:

| Metric | main | this PR |
|---|---:|---:|
| p50 TTFT (s) | 20.5 / 20.7* | 20.5 / 20.5 |
| p50 TPOT (ms) | 203 / 204* | 203 / 203 |
| p99 TPOT (ms) | 600 / 502* | 498 / 498 |
| Total throughput (tok/s) | 639 / 633* | 639 / 637 |

\* The Mac swapped out about 1.3 GB during this run. The other seven runs had no swap-outs while measuring. No run had failed requests or preemptions. Other apps were open.

```sh
vllm serve mlx-community/gemma-4-e2b-it-4bit --served-model-name bench \
  --generation-config vllm --max-model-len 9216 --max-num-seqs 6 \
  --max-num-batched-tokens 2048 --kv-cache-memory-bytes 536870912 \
  --no-enable-prefix-caching

vllm bench serve --model mlx-community/gemma-4-e2b-it-4bit \
  --served-model-name bench --backend openai --endpoint /v1/completions \
  --dataset-name random --random-input-len 8192 --random-output-len 64 \
  --random-range-ratio '{"input": 0, "output": 0.5}' --num-prompts 12 \
  --num-warmups 1 --request-rate inf --max-concurrency 6 --ignore-eos \
  --temperature 0 --seed 713 --percentile-metrics ttft,tpot,e2el \
  --metric-percentiles 50,99
```

At 8k context with an 8192-token batch budget, vLLM's planner gives no gain and no loss (calculated, not measured).

Correctness:

| Check | Result |
|---|---|
| Six prompts of 1.8k to 4.1k tokens vs native mlx-lm, one per request | 3 EXACT, 3 TOP_K_MATCH, 0 FAIL (same on main) |
| Same prompts, three per request | 4 EXACT, 2 TOP_K_MATCH, 0 FAIL (same on main) |
| Long prompts, mixed prefill/decode batches, image requests | Same tokens as main |
| Prefix caching, cached vs uncached | 3 EXACT, 1 TOP_K_MATCH, 0 FAIL (main: 4 EXACT) |
| Null block overwritten with garbage | Outputs bit-identical, so released blocks are not read |
| `--kv-offloading-size 0.5` | Starts and serves with the dense layout |

- `pytest -m "not slow" tests/ .github/scripts/test_parity.py`: 6,902 passed, 78 skipped
- `ruff check`, `ruff format --check`, `mypy vllm_metal`: pass
- The new planning test fails on main, and the offloading test fails without the guard.

Not run: `scripts/test.sh` and the wheel build (no Xcode on this Mac), shellcheck, slow tests, the default 40-prompt parity set, E4B, audio and video input.

AI assistance (Claude Code) was used for the code, tests, measurements and this description.

## Checklist

- [ ] I have described the purpose and any compatibility impact.
- [ ] I have included relevant validation results and noted checks not run.
- [ ] I have updated documentation where needed.

Before marking this PR ready for review, the author must manually check both human checklist items.

- [ ] I (a human) have written or reviewed the code in this PR to the best of my ability.
- [ ] I (a human) understand the code changes and can explain their behavior and design choices.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
