# Strata → Deltafin: further decode levers

Scope: the Strata mechanisms that `strataRamTierCpuAssist.md` does **not** cover (that plan already owns the online
RAM tier with eviction, CPU-assisted expert compute and huge pages / page locking). Ranked by expected value for a
CUDA host whose VRAM holds well under one token's expert set.

Status: **plan.** Every Deltafin claim is cited to code; every Strata number is that project's own measurement on the
hardware named with it. Nothing here has been measured on Deltafin yet.

## 0. The structural difference

Strata assumes **every expert fits in RAM** (24,576 small experts); its bottleneck is VRAM and PCIe. K3 is 92 layers ×
896 experts × 17,547,264 B ≈ 1.4 TB (`experts.rs:30-36`, `routing.rs:11`), so even a large host RAM holds a small
fraction of it. Strata's mechanisms carry over only where they do not assume the whole bank is resident.

---

## 1. CUDA expert cache: frequency-aware admission instead of admit-all LRU — bit-exact

### Current state

- The cache is a single global LRU over per-layer strata (`provider_cuda_moe.cpp:587-593`, `evict_global_lru` at
  `:821`).
- **Every miss is admitted** (`resident`, `:917-933`): upload, evict the global LRU until under capacity, insert.
- Capacity comes from the residency envelope (`plan_cuda_expert_cache_budget`, `engine.rs:7887`) and is capped at
  `CUDA_EXPERT_CACHE_MAX_EXPERTS = 92 * 16` (`provider.rs:401`): exactly one token's expert set, never more.
- Telemetry already exists: startup prints `[native] CUDA expert cache: N experts` (`engine.rs:1766`), and `--stats`
  prints `[phases] expert plans: H cache hits, M misses read+uploaded` (`engine.rs:6830-6835`, `:7432`). Each plan
  covers one tile's expert union, so reuse across rows of one verify window is not counted as a hit; H is
  essentially cross-pass reuse. What is **not** counted: evictions, and whether a miss was for an expert that was
  evicted only recently (the direct signature of LRU thrash).

### Why LRU is suspected to collapse here

On a 16 GB card the cache holds roughly 500–600 experts; one token touches 92 × 16 ≈ 1,470 (layer, expert) entries.
Between two uses of the same expert on consecutive tokens, about 1,470 × (1 − h) other entries are inserted. When that
exceeds capacity, LRU evicts every entry before its reuse: the classic loop-larger-than-cache pathology. The
self-consistent cross-token hit rate is then near **0%**, apart from reuse inside one verify window.

### Measured (2026-10-18, Windows CUDA reference host, 16 GB card)

`deltafin run --device cuda --max-new 24 --stats`, `K3_UAG_DRAFT=off K3_DSPARK=off` (T=1, int8 spine, binary of
c12ecb9). Startup: `CUDA expert cache: 393 experts (6.42 GiB)`, `resident spine prefix 0 layers`.

| | Value |
|---|---|
| Cache hits after the prompt chunk | **1,032, then unchanged for all 23 decode tokens** |
| Misses per decode token | **1,472 = 92 × 16, i.e. every routed expert** |
| Decode, tokens 2→24 | 11.92 s/token |
| of which `expert_read_prefetch` | 6.78 s (57%) |
| `bind_upload` | 2.17 s (18%) |
| `expert_kernel` | 1.77 s (15%) |
| `attention_resident` | 0.69 s (6%) |
| Bytes per decode token | spine 54.45 GB + experts 25.8 GB |

The cross-token hit rate is exactly **0%**: the LRU collapse predicted above, confirmed. The 6.42 GiB of VRAM the cache
holds buys nothing during decode.

### What a frequency-aware cache could reach

From `k3-meta/expert_heat.v1.bin` (466 passes, so in-sample and optimistic), the share of routed mass held by the
hottest N experts:

| N | 393 (today's capacity) | 1,472 (ABI cap) | 4,000 | 11,000 (~190 GB, a RAM tier) | 20,000 |
|---|---|---|---|---|---|
| Routed mass | **9.0%** | 22.2% | 39.6% | 66.2% | 81.8% |

At today's capacity a static hot set would save about 9% of expert read + upload, roughly **0.6 s of 11.9 s (~5%)**.
The larger lever is the same ranking applied to host RAM (66% at ~190 GB), i.e. `strataRamTierCpuAssist.md` plan A,
which today is rejected on CUDA (`engine.rs:6811-6815`). A second option the data opens: since the cache returns
nothing, its 6.42 GiB could go to resident spine layers instead (resident prefix is 0 while the spine streams
54 GB/token).

### What Strata does

- Seeds VRAM residency from an offline routing profile (`--expert-profile`).
- Keeps a short-horizon decayed usage counter; an adapt round promotes experts with count ≥ 2 and evicts ones below
  0.5 (at decay 0.7), capped at N swaps per round (`generate.cpp:677-707`, `:9697-9857`, `:14268-14301`).
- Observed decode hit rate on a Q8_0 run with a ~12 GB expert cache: **34–43%** per request.

### Plan

1. **Measure first:** run `deltafin run --stats` on a CUDA host and read the `expert plans` line against the startup
   capacity. Optionally add an eviction count and a "ghost hit" count (a miss on an expert evicted within the last
   `capacity` evictions) to make the thrash diagnosis direct.
2. **Seed from `expert_heat`:** the persistent heat histogram (`expert_heat.rs`) already ranks experts; fill the cache
   with the top-capacity entries at startup.
3. **Gate admission:** admit a miss only if it is hotter than the coldest resident by a margin (Strata's
   `adapt_min_gain 1.5`); otherwise compute it from the transient upload without caching it.

Residency never changes which kernel computes an expert, so every step is bit-exact.

### Implemented and measured (2026-10-18)

Same host and settings as above (T=1, no drafters, int8 spine), HEAD binary. Every arm produced byte-identical text.

**`K3_CUDA_EXPERT_CACHE=0`** (new ceiling on the VRAM cache; the freed VRAM goes to 11 resident spine layers,
6.61 GiB). ABBA, 24 tokens, decode over tokens 2→24:

| Arm | s/token |
|---|---|
| `auto` (393-expert LRU) | 11.81, 12.60 (mean 12.21) |
| `0` | 10.69, 10.97 (mean **10.83, −11.3%**) |

Cost: the prompt chunk loses its 1,032 intra-prefill hits, so the first token takes ~53 s instead of 41–50 s.

**`K3_CUDA_EXPERT_TIER=on`** (the host-RAM pin tier on the CUDA path; tier misses upload from RAM through a new
scattered-span form of the planned-finish ABI). 96 tokens, all arms on top of `K3_CUDA_EXPERT_CACHE=0`, s/token per
window:

| Tokens | no tier | 30 GiB tier, fully page-locked | 180 GiB tier, 32 GB page-locked |
|---|---|---|---|
| 2→24 | 10.02 | **9.55** | 12.00 (filling) |
| 24→48 | 10.03 | **9.67** | 9.97 |
| 48→72 | 11.36 | **10.87** | 11.88 |
| 72→96 | 11.48 | **11.04** | 11.99 |

- The small locked tier wins **~4%** in every window; expert disk reads fall by ~7 GB/token and the kernel time is
  unchanged (direct DMA).
- The large tier loses at steady state. Its pageable spans upload synchronously (+1.4–1.8 s/token of kernel time)
  and it displaces the Windows file cache, which was already acting as a RAM tier for the spine and the other
  experts: effective expert-read throughput fell from 4.7 to 3.5 GB/s.
- Page-locking 86 GiB of tier failed: a later device allocation returned CUDA out-of-memory. The commit limit (RAM +
  page file, 291 GB here) is the likely bound, not the 204 GB "shared GPU memory" figure, but this is unproven.
  `K3_CUDA_EXPERT_TIER_PIN_GB` (default 32) caps the locked share, and with `K3_EXPERT_PIN_GB=auto` the CUDA tier is
  capped at it, since only the locked part pays. Locked spans go to the hottest heat ranks first.

Combined, against the original default: ~12.2 → ~10.4 s/token over the first 48 tokens (**~−15%**).

Open: whether a larger locked share (48–64 GB, with a larger page file) keeps paying; the tier admission still sizes
from free RAM rather than free commit; expert demand rises from 25.8 to 30.7 GB/token after token 48 in every arm,
which exceeds 92 × 16 spans and is unexplained.

---

## 2. Copy/compute overlap on the CUDA path — bit-exact, opt-in

- Uploads run on the current stream (`provider_cuda_moe.cpp:855`), serialised with the expert kernels.
- CUDA planning refuses both the scattered prefetch reader and the pin tier (`engine.rs:6806-6815`).
- Strata lands its tier swaps on a copy stream, holding each layer's plan until that layer's copies arrive
  (`STRATA_ADAPT_OVERLAP`). Measured: RTX A4000 **+5.6% to +8.3%**, Tesla P100 +4.4%, but RTX 5070 on Windows
  **−2.6%** and an RTX 5090 Laptop **−21%**. It is per-machine, so it must ship opt-in and be measured locally.

---

## 3. CPU thread count and placement — expected bit-exact, verify

- `K3_GEMV_THREADS` defaults to `min(available, 4)` off Linux (`engine.rs:5814`); no thread affinity exists anywhere
  in the tree.
- Strata pins one pool worker per physical core and moves every other thread to spare CPUs (`--aux-cpus`): solo
  decode **+10%** (0.90 ratio off/auto), with involuntary context switches of the host thread falling from ~43k to
  ~3k. Linux only.
- First step: a `K3_GEMV_THREADS` sweep on the Windows host. Before changing the default, confirm the CPU reduction
  order does not depend on the thread count.

---

## 4. Cost-based draft width and lookup arbitration — output-identical

- After a full match DSpark/EAGLE jump straight to `max_drafts` (`dspark_runtime.rs:1500-1535`); `TODO.md` §11 notes
  that cost and acceptance favour 4–5 (worth ~5%) and asks for an online width-by-cost controller.
- Strata's `DraftPolicy` (`src/spec/draft_policy.cpp`) keeps an EMA of measured round time per window size and of
  acceptance, and picks the size that maximises expected tokens per millisecond. That is the requested controller.
- Deltafin's n-gram drafter runs only as a fallback when no slot/Qwen proposal exists (`engine.rs:3748`). Strata
  picks prompt lookup over its MTP drafts when the suffix match is long (priors 0.75/0.88/0.93/0.96 by match-length
  bucket, then learned), and can chain lookup tokens after the MTP's drafts (`--lookup-chain`). Code edits **+6–11%**
  in Strata; with Deltafin's large fixed verify cost a long lookup match should be worth relatively more.

---

## 5. Prefill: per-chunk expert union — bit-exact, TTFT only

Strata reads prompts in chunks of up to 8,192 tokens, loading each chunk's expert union once. This is the direct
answer to `TODO.md` §18 (prefill re-reads each layer's experts 8×).

---

## 6. EXPDEC-style grouped expert kernel — bit-exact, small

For T > 1 verify windows Strata stages a group's activations in shared memory with the default kernel's summation
tree, bitwise identical (`docs/EXPERTDEC.md`): gate/up kernel −11% to −23%, end to end **+1.1%**. Worth it only once
the CUDA MoE kernel is on the critical path.

---

## 7. Not to adopt

| Strata mechanism | Why not |
|---|---|
| `STRATA_ROUTE_TAIL_SKIP` (+13–15%) | drops routed experts; changes output |
| Default CPU/GPU share | different rounding; oracle-gated opt-in only (see `strataRamTierCpuAssist.md` §3.3) |
| `STRATA_FS_SLOTS` | slower on every box measured (0.91–1.00) |
| `STRATA_DMA_BATCH` | no end-to-end gain established |
| Experimental speed projection | a refusal-direction projection, not an optimisation |

## 8. Order

1. §3 thread sweep (cheap) and §1 step 1 telemetry (decides §1's value).
2. §1 steps 2–3.
3. §4.
4. §2, §5, §6 as measurements justify.
