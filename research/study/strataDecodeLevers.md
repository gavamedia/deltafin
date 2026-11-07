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

### Estimated from the heat histogram (2026-10-19): not worth building here

Before steps 2–3, the persisted histogram (`k3-meta/expert_heat.v1.bin`, 3,885 passes on the reference host) gives
the best case of a heat-seeded static cache: the share of each token's routed experts that the top-N experts by heat
cover, in sample (the held-out share was ~10 points lower at 40 GB in BRAINSTORM-SPEED.md).

| Top N by heat | 100 | 200 | 393 | 786 | 1,500 | 2,345 | 3,647 |
|---|---|---|---|---|---|---|---|
| Share of routed experts | 5.2 % | 9.3 % | 15.2 % | 23.3 % | 32.9 % | 40.8 % | 49.8 % |

393 experts is what the 16 GB card's envelope holds. With the calibrated RAM tier on, those same hot experts are
already page-locked in host RAM, so a VRAM hit saves one ~0.5 ms upload of a 16.7 MB span, not a disk read: ~220 hits
are ~0.1 s/token, about 1 %, against the ~11 % the same VRAM earns as resident spine layers. Frequency-aware admission
therefore stays unbuilt for cards below one token's expert set; it matters for the 48–96 GB cards that keep their
cache, which this host cannot measure.

---

## 2. Copy/compute overlap on the CUDA path — bit-exact, opt-in

- Uploads run on the current stream (`provider_cuda_moe.cpp:855`), serialised with the expert kernels.
- CUDA planning refuses both the scattered prefetch reader and the pin tier (`engine.rs:6806-6815`).
- Strata lands its tier swaps on a copy stream, holding each layer's plan until that layer's copies arrive
  (`STRATA_ADAPT_OVERLAP`). Measured: RTX A4000 **+5.6% to +8.3%**, Tesla P100 +4.4%, but RTX 5070 on Windows
  **−2.6%** and an RTX 5090 Laptop **−21%**. It is per-machine, so it must ship opt-in and be measured locally.

### Implemented and measured (2026-10-19): spine staging, `K3_CUDA_SPINE_STAGE`

The per-layer profile on the reference host (saved calibration, last token) put the serial spine upload at ~30 ms of
a ~95 ms layer, next to ~40 ms of expert reads and ~16 ms of expert kernels, so the spine upload was the overlap
target rather than the expert copies. New ABI `deltafin_provider_stage_spine_layer_v1`: a thread waits for the next
layer's read and uploads it outside the session lock; the bind of that layer and generation publishes the staged slot
instead of uploading. Only fully quantized transient layers stage (exact-BF16 matrices prepare through the session's
shared projector); the planner reserves a second transient layer of VRAM.

The first version ran the whole upload on a side stream. Output stayed byte-identical but decode fell to 14.2–15.2
s/token (from 8.7–9.2), with 100–200 ms stalls inside attention: the side stream's allocator pool cannot reuse the
compute stream's cached blocks, and K3's layers differ in size, so it kept growing segments in a nearly full card.
The kept version allocates on the compute stream and moves only the copies to the side stream, each after an event on
the compute stream (so no queued kernel can still read reused memory). ABBA, 24 tokens, all four outputs identical:

| Order | on | off | off | on |
|---|---|---|---|---|
| s/token | 10.238 | 9.033 | 8.717 | 9.783 |

On −11 %. The upload left `bind_upload` (60 s per run) but reappeared as `read_wait` (43–46 s): the next layer's read
itself ends only ~8 ms before the current layer does, so staging can hide just that sliver, while the side-stream
copies slowed the expert reads (+15 s) and kernels (+6 s) through the shared link. On this host the spine read sets
the pace. Reading through the file cache instead (`K3_SPINE_STREAM_NOCACHE=off`) changed nothing (8.84/9.08 vs
8.84/9.14): on Windows the streaming policy is a no-op, the reads already come from the file cache. Staging stays
opt-in, and `deltafin calibrate` offers it as `cuda-spine-stage` for hosts whose spine reads keep ahead.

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
5. §9: startup probes and `deltafin calibrate` (tier, spine and expert readers) done; spine readers plateau from 8 to 32.
6. §2: spine staging implemented, −11 % on the reference host, opt-in and calibrated.
7. §1: estimated at ~1 % on a 16 GB card with the tier on; not built.

---

## 9. Machine calibration

The levers above are measured on one Windows host with a 16 GB card. Several of them (§1's cache-or-spine split, the
host tier's locked share, §2, §3) turn on the machine, so their defaults should follow the machine too.

### What Strata does

- **Startup probes, every start.** `probe_pcie_h2d_gbps` copies 4 × 256 MiB from pinned memory and keeps the fastest
  burst: a disturbance only ever slows a correctly timed copy. The PCIe share of the missed experts scales with it
  (`pcie_frac_for_gbps`). On a hybrid CPU, `measure_pool_affinity` times the pack's own experts on all cores against
  P-cores only. A short cold read probe catches drives too slow for direct I/O.
- **Online refinement.** `PcieAuto` re-derives the PCIe share from the CPU pool's measured rate after 48, 96 and 96
  more windows, in 0.05 steps, then stops, so noise cannot keep moving it.
- **Offline calibration** (`setup --calibrate`, `tools/calibrate.py`, 15–30 minutes). Settings that a running engine
  can switch are swept inside one engine, 3 rounds in alternating order, median per value. Settings that need a restart
  are measured once per start, and a start that fails counts as a losing candidate. A winner is kept only if it beats the
  default by more than 3 % in an interleaved re-measurement; the adaptive tier is measured with 512-token answers
  because it takes that long to settle. Results are saved under a hardware key (GPU, VRAM, CPU, RAM, model, context)
  and reapplied on reinstall; a setting that did not win goes back to the default, so an old choice never lingers.

Deltafin already has the measuring half (`deltafin benchmark`: interleaved arms, exact-output oracle, durable
evidence) but nothing chooses, saves or reapplies a winner, and it had no startup probes.

### Implemented: startup rules and probes

- **Cache or spine** (`K3_CUDA_EXPERT_CACHE=auto`). The cache is one global admit-all LRU and the 92 layers run in
  order, so between two uses of an expert on consecutive tokens the rest of the token's ~1,472 entries are inserted. A
  cache smaller than that evicts every entry before its reuse; `auto` now keeps the cache only when the envelope holds
  the full 1,472 and otherwise gives the VRAM to the spine. A card too small for one token's experts (~24 GiB) cannot
  hold the 54 GB int8 spine either, so the released VRAM always finds spine layers. On the reference host the default
  start now plans 0 experts and 11 resident spine layers, identical to the measured `=0` arm, with byte-identical
  output. A 48–96 GB card keeps its cache. Only the small-card branch is measured; the large-card branch is the
  unchanged old behaviour.
- **Link probe** (new ABI `deltafin_provider_cuda_link_probe_v1`): Strata's best-of-4 bursts of 256 MiB, from pinned
  and from pageable memory, printed at every CUDA start (~0.3 s). Reference host: **33.8 GB/s pinned, 8.8 GB/s
  pageable**. It is diagnostic for now; no plan reads it yet.
- **Commit warning.** Windows charges every device allocation to the system commit as well (Strata issue #60: with a
  small or still-growing page file a CUDA allocation fails with VRAM free). A CUDA start warns when the free commit is
  below the card's memory plus 8 GiB.

### The locked-tier bound is not commit

The 86 GiB OOM of §1 was first blamed on the commit limit. The logs rule that out: a 150 GiB tier with 30 GiB locked
ran, and only the run with all 86.5 GiB locked failed. Sampling the Windows GPU counters during a new 70 GB arm:

| Measured | Value |
|---|---|
| Locked tier reached | 53.5 GiB (3,274 spans), **no failure**, output byte-identical |
| GPU process "Shared Usage" | grew with the locked tier, to 60.3 GB |
| Dedicated VRAM | +3.9 MB per GB locked (10.96 → 11.12 GB over 50 GB), ~4 GB headroom left |
| DXGI non-local budget | 218.6 GB |

So page-locked host memory is counted as the GPU's shared memory, but neither the commit limit, nor the non-local
budget, nor VRAM headroom explains a bound between 53.5 and 86.5 GiB. `K3_CUDA_EXPERT_TIER_PIN_GB` stays a measured
ceiling (default 32) and is the first candidate for the offline calibration below.

### Implemented: `deltafin calibrate`

`deltafin calibrate [--knob NAME] [--rounds N] [--max-new N] [--warmup-steps N] [--device D] [--dry-run]` runs
`deltafin run` as a child once per value and round, with Strata's rules: alternating order (the direction flips each
round), median of the steady decode s/token after the warmup steps, a value must beat the default by 3 %, a value
whose start fails loses, and a completion that differs from the default's is a hard error. The winners go to
`k3-meta/calibration.v1.json` under a host key (OS, device, VRAM and RAM rounded to GiB, CPU count); a knob whose
default wins has its settings removed. Every start reads the file, prints what it applied, and an explicit environment
value still wins. Only settings on a whitelist are ever read back. `deltafin benchmark` was not reused because it
does not run on Windows; the event-stream measurement is shared with it.

The first knob is `cuda-tier`: off, or on with 32 / 48 / 64 GB locked. Reference host, 3 rounds × 48 tokens, 8
warmup steps (~1.9 h):

| Value | Round 1 | Round 2 | Round 3 | Median |
|---|---|---|---|---|
| off (default) | 10.572 | 11.328 | 11.575 | 11.328 |
| on, 32 GB | 10.417 | 10.188 | 10.911 | 10.417 |
| on, 48 GB | 10.312 | 10.169 | 10.455 | 10.312 |
| on, 64 GB | 10.022 | 9.653 | 10.185 | **10.022** (−11.5 %) |

The order 64 < 48 < 32 < off holds in each round, although the default alone moved 9.5 % between rounds. A 1-round,
10-token smoke run had picked 48 GB (9.23 vs 9.47); short runs pick noise. The 64 GB arm started with 59.6 GiB of
pin candidates and ran, so the locked bound on this host lies between ~60 and 86.5 GiB; values above 64 are not
offered.

Then the reader counts, measured on top of the saved tier (3 rounds × 48 tokens each, ~2.6 h). Reads move bytes only,
and every run reproduced the reference completion:

| Knob | auto (here 4) | 2 | 8 |
|---|---|---|---|
| `K3_SPINE_READ_THREADS` | 10.162 | 13.331 | **8.709** (−14.3 %) |
| `K3_EXPERT_READ_THREADS` (spine at 8) | 8.666 | 9.367 | **8.341** (−3.8 %) |

Both orders held in every round. A second pass offered 16 as well (3 rounds each, ~3.3 h):

| Knob | auto (here 4) | 2 | 8 | 16 |
|---|---|---|---|---|
| `K3_SPINE_READ_THREADS` | 9.698 | 12.370 | 8.029 | **7.719** (−20.4 %) |
| `K3_EXPERT_READ_THREADS` (spine at 16) | 8.041 | 8.846 | **7.770** (−3.4 %) | 7.845 |

The saved set is now tier on, 64 GB locked, 16 spine and 8 expert readers: 7.77 s/token against the 11.33 of the
first default arm (−31 %; the default itself drifted ~0.5 s/token between sessions, so the in-session gains are the
reliable numbers). Output never changed.

The spine reader limit was then raised from 16 to 32 (readers share the queues and the two arena slots, so a reader
costs a thread, not memory) and the spine knob rerun with auto / 8 / 16 / 24 / 32:

| auto | 8 | 16 | 24 | 32 |
|---|---|---|---|---|
| 10.399 | 9.011 | **8.771** | 9.080 | 8.893 |

From 8 up the values lie within 3.5 % of each other and swap places between rounds: a plateau, not a trend. 16
stays the saved value, and the earlier 3.9 % gain of 16 over 8 was at the edge of the noise. Every arm of this session
was ~1 s/token slower than the same setting in the previous one (8.77 vs 7.72 for 16), which is why each knob compares
within one session only. The limit stays at 32; the calibration offers auto / 8 / 16 / 32. `K3_GEMV_THREADS` was skipped: on CUDA the experts run on
the device, so the CPU expert threads sit idle. Switching knobs inside a running engine, as Strata's `strata_tune`
does, would save the ~2 min of load and first token per run.

## 10. CUDA expert prefetch from the previous token — bit-exact, opt-in

Measured 2026-10-20. With the spine upload unhideable (§2), the next serial cost per layer is the expert miss read
(~40–60 ms of ~95 ms). CUDA had refused speculative expert reads, and PILOT hints exist only on CPU/MPS, so the
remaining predictor is the previous token's routes at the next layer. A 40-token router trace first: prev-token recall
38.9 %; of the 1,244 routed experts per token outside the 3,647 hottest (the tier's candidates), it predicts 36.7 %.

`K3_CUDA_EXPERT_PREFETCH=on`: after layer L's demand read and before its kernels, the governor (prev-token only, no
PILOT) admits L+1's prediction; experts the tier holds are dropped, the rest go to a page-locked one-expert prefetch
arena. L+1's miss plan takes a settled hit's span instead of reading it, cancels queued losers and drains running ones
after its demand read. ABBA, 40 tokens, decode over tokens 20–40, all outputs identical:

| Order | off | on | on | off |
|---|---|---|---|---|
| s/token | 9.229 | 9.325 | 8.089 | 8.057 |

No gain. The prefetch read 236 GB but demand reads fell only from 569 to 531 GB. A per-layer count showed why: once the
tier has filled, only 3–10 misses per layer are outside it, the prediction minus the tier leaves 1–9 experts, and
0–2 of them hit. What repeats from the previous token is the hot set, which the tier already holds; what comes from
disk is the cold tail the previous token does not predict. It stays opt-in (a host without a tier, or one whose
streaming reads really bypass the page cache, is where it can pay) and `deltafin calibrate` offers it as
`cuda-expert-prefetch`. A predictor of the cold tail would have to look at the current hidden state, i.e. PILOT on
CUDA (its recall on CPU/MPS is ~50 % on average), at a gain bounded by the NVMe idle time inside a layer.
