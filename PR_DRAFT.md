<!-- DRAFT, not submitted. Title: [Perf] Use grouped KV cache for Gemma 4 E2B/E4B -->
<!-- markdownlint-disable -->
## Contributor intent

### 1. What outcome do you want to achieve?

Fit more long-context requests in the same KV budget on Gemma 4 E2B/E4B. On E2B at 32k context, the same pool holds 2.3x to 2.7x more tokens. This is a capacity change; no latency gain is claimed.

### 2. Does this PR break anything (behavior, API, config, model support)?

No API or config changes. Gemma 4 E2B/E4B now use grouped KV allocation by default on MLX. `--disable-hybrid-kv-cache-manager` restores the dense layout.

One behavior change: with prefix caching on, the second request to share a prefix no longer hits the cache (main reused 2,992 of 3,014 tokens). Later requests hit as before. Other grouped models already behave this way.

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

Six concurrent 8,192-token prompts, 512 MiB pool, batch budget 2048: peak running requests went from 3 to 6, with no preemptions.

**TODO before opening: swap-free ABBA `vllm bench serve` results.** The only serving run so far was a single pass on a Mac that was using swap, so its latency is not reported.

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
