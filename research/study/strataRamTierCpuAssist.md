# Strata → Deltafin: online RAM expert tier + CPU-assisted expert compute

Scope: two mechanisms borrowed from **Strata** (a C++/CUDA/HIP engine that runs Qwen3.8-Flash-Next when the model
does not fit in VRAM), ported to Deltafin's native runtime. Both serve one goal: **use system RAM as fully as
possible**, so the accelerator has resident work to do instead of waiting on the disk.

Status: **plan, nothing implemented.** Every Deltafin claim below is cited to code; every Strata number is a
measurement from that project, on hardware named with it. No number here has been measured on Deltafin yet.

Sources: Strata `tools/calibrate.py`, `src/program/generate.cpp`, `src/core/expert_source.cpp`,
`src/core/verify.cpp`, `src/core/pinned.cu`; Deltafin `native/deltafin/src/{engine,expert_heat,storage}.rs`,
`native/deltafin/src/provider*.cpp`, `tools/fused_gemv*.c`.

---

## 0. The thesis

Deltafin's decode is expert-read-bound: **60.5%** of a chat token's time is expert reads, against 17% resident
attention, 10% bind/upload and 6% expert kernel (`TODO.md`). A token streams **54 GB of spine + 32 GB of experts**,
against a measured SSD ceiling of **7.29 GB/s** (`TODO.md` §9). The accelerator is not short of work; it is short of
**resident bytes**.

The two mechanisms are one system, not two:

- **A. Online adaptive RAM tier** decides *which* experts are resident, and keeps re-deciding as the conversation
  moves. Today Deltafin's tier is frozen at startup and can never evict (`expert_heat.rs:517-520`).
- **B. CPU-assisted expert compute** gives the CPU a share of a layer's experts **from that tier**. It only works if
  the bytes are already in RAM; without A it would have to read them from disk, which is the very cost it is meant
  to avoid.

A alone reduces disk reads. B alone cannot help. Together they convert idle CPU cores into progress on the critical
path.

### The economics

| | Value | Source |
|---|---|---|
| One expert span | 17,547,264 B | `experts.rs:36` |
| Time to read one span at the measured SSD ceiling (7.29 GB/s) | **~2.4 ms** | derived from `TODO.md` §9 |
| Strata CPU-pool cost per expert | **32–37 µs** (RTX 3060 box), 84–97 µs (P100 box), 97–115 µs (A4000 box) | Strata `DETAILS.md:1835-1839` |
| Deltafin's own CPU MXFP4 kernels | present, `tools/fused_gemv.c:404` `mxfp4_gemv_rows2`, persistent pool in `fused_gemv_batch.c` | code |

An expert already in RAM, computed on the CPU, is therefore **24–68× cheaper than reading it from disk**. Even a
slow CPU pool wins by a wide margin. The whole plan is about making sure the bytes are in RAM when it matters.

---

## 1. Current state in Deltafin

### 1.1 The RAM tier exists, but it is a one-way funnel

`K3_EXPERT_PIN_GB` ("budget for the permanent learned-expert RAM tier on CPU/Metal", `docs/CONFIGURATION.md:23`)
is admitted after the Qwen drafter and the resident spine (`engine.rs:1667-1732`, binary search at
`engine.rs:3363-3396`), auto-sized as `min(roster_bytes, free − 8 GiB)` (`expert_heat.rs:499`, `:505-515`).

The tier's own doc comment states the limitation exactly (`expert_heat.rs:517-520`):

> "The candidate roster is frozen at construction, so residency can only grow toward `candidate_count × span_bytes
> ≤ budget` and **no eviction logic exists**. Promotion is sticky: an expert enters only when an authoritative read
> already produced its authenticated bytes."

Consequences:

- The roster is planned **once**, from the startup snapshot (`engine.rs:1430`).
- `maybe_promote` (`expert_heat.rs:590-626`) inserts only while `resident.len() < candidate_count`; a test asserts
  that a later slab "cannot replace residents" (`:941-945`).
- An expert can therefore **never leave**, and a new candidate can **never be admitted** mid-run.
- Once the arena fills, the tier stops adapting. It holds whatever was read first, not what the conversation uses.

Measured effect of the tier as it stands: **+15–19%** at a ~2 GB roster (`TODO.md` §10). `TODO.md` §10 also records
the open question: only ~2 GB was ever measured, while `auto` would now pin up to ~27 GiB on a quiet host — and
`auto` has never been A/B'd against a 2–4 GB cap.

### 1.2 Counters are long-horizon, not conversation-horizon

| | Value | Where |
|---|---|---|
| Live counters | `deltas: Box<[AtomicU32]>`, integer, +1 per presence per mailbox | `expert_heat.rs:96`, `:150-182` |
| Stored histogram | `heats: Box<[f32]>`, `total_weight: f64` | `expert_heat.rs:76-77` |
| Half-life | `HALF_LIFE_PASSES = 8192.0` | `:53` |
| Ramp / floor | `MIN_WEIGHT_PASSES = 256`, `FLOOR_MULT = 2.0` | `:56`, `:60` |
| Merge | `factor = 0.5^(weight/8192)`, then add deltas | `:233-240` |
| Persistence | `k3-meta/expert_heat.v1.bin`, 48 B header + f32 payload + SHA-256, flushed every 64 passes and on `Drop` | `:66-71`, `:241-266`, `engine.rs:2463`, `:1160` |

An 8192-pass half-life is a **long-term profile**: right for choosing the startup roster, wrong for following a
conversation. Strata keeps both horizons separately (see §2.2).

### 1.3 The CPU is a whole-run fallback, never a co-processor

- The expert backend is resolved **once per engine run** (`resolve_expert_backend`, `engine.rs:2800-2830`) and
  frozen per layer plan on the C++ side: *"Freeze CPU or CUDA before returning a miss list to the Rust reader. No
  backend decision occurs after caller-owned I/O begins."* (`provider_runtime.cpp:7754-7758`).
- It is **never per-expert**. A CUDA failure falls back **whole layer** (`provider_moe.cpp:2181-2220`).
- The CUDA path already splits by **storage** — cache-resident vs disk-missing (`provider_runtime.cpp:7764-7776`) —
  but both sides then run **on the GPU**.
- **CPU and GPU never work on the same layer concurrently.** A layer is spine → routes → experts → commit, and the
  next spine layer depends on the commit. The only overlaps today are disk-I/O pipelines
  (`SpinePipeline`, `ExpertDrain`/`TileExpertDrain`, `engine.rs:6304`, `:6349`).
- `K3_GEMV_THREADS` is 1..=32, default `min(available, 8)` on Linux / 4 elsewhere (`engine.rs:5798-5816`).

### 1.4 What the CPU reduction already guarantees

`execute_cpu` accumulates in explicit canonical order with **no atomics and no reordering**
(`provider_moe.cpp:1026-1031`):

```cpp
for (std::size_t edge = 0; edge < kMoeRouteTopK; ++edge) {
  // Ordered, in-place fp32 accumulation mirrors the accepted Python path;
  // no atomic or expert-major reordering participates in this reduction.
  outputs[edge].mul_(weights[edge]);
  combined[0].add_(outputs[edge]);
}
```

Expert byte order is canonical ascending and preserved by `assemble_expert_spans` (`engine.rs:6209-6213`), and
`finish_expert_tile` "owns the authoritative route, the weights, and the single ordered reduction"
(`provider_target_sequence.cpp:380-383`). **This is the contract mechanism B must not break.**

### 1.5 The physical layer is missing entirely

Verified absent from the tree: `MEM_LARGE_PAGES`, `MAP_HUGETLB`, `MADV_HUGEPAGE`, `mlock`, `VirtualLock`,
`cudaHostRegister` on the tier spans. The tier's memory is a plain heap allocation:

- `PageAlignedSpan` = `std::alloc::alloc` with 16 KiB (macOS) / 64 KiB (else) alignment
  (`expert_heat.rs:425-460`, `storage.rs:35-41`) — **not page-locked**.
- The only memory advice in the repo is `posix_fadvise(..., POSIX_FADV_DONTNEED)` (`storage.rs:4383-4388`,
  `expert_scale4.rs:464-469`, `legacy_npz.rs:1131`) — release, never read-ahead.

---

## 2. Mechanism A — online adaptive RAM tier

### 2.1 Slot map and eviction (the core change)

Replace the `resident: HashMap` with a fixed arena plus a slot map, mirroring Strata's complement arena
(`expert_source.cpp:3443-3447`, `:3469-3479`):

```
slot_of[(layer, expert)] -> Option<usize>   // like Strata's complement_offsets_
arena: Box<[PageAlignedSpan]>               // fixed capacity, sized once from the budget
```

Eviction becomes an **ownership swap inside the fixed arena**: the incoming expert takes the victim's slot, the
victim's entry is dropped. No reallocation, no growth.

### 2.2 A second, short-horizon decayed counter

Add alongside the existing 8192-pass histogram:

```
usage: Box<[f32]>   // layers × experts
```

- `+1.0` per routed `(token, expert)` entry, incremented where `deltas` is incremented today
  (`expert_heat.rs:150-182`; Strata's equivalent is `expert_source.cpp:3820-3822`).
- Once per adapt round: `for v in usage { *v *= K3_PIN_DECAY }` (Strata: `generate.cpp:9855`, `:10139`).

**Convergence matters.** Strata documents that a count converges to `1/(1−decay)` × recent routing, which is why
its thresholds are 2.0 (hot) and 0.5 (cold) at `decay = 0.7` (steady state 3.33×). If Deltafin picks a different
decay, **the thresholds must be scaled with it**. Express them as `K3_PIN_HOT` / `K3_PIN_COLD` rather than
hard-coding 2.0 / 0.5.

### 2.3 Promotion must be demand-driven, not speculative — this is Deltafin-specific

In Strata the evicted expert **stays in RAM** (the complement arena), so the CPU can compute it while the swap
flies (`generate.cpp:9795-9807`, `expert_source.cpp:3443-3447`). **In Deltafin the tier *is* the RAM copy**: an
eviction means the expert is gone and must be re-read from disk.

That is precisely the trap `TODO.md` §9 already measured: **prefetch read 311 GB while demand read only 228 GB**,
and on a saturated SSD "every mispredicted speculative read costs time directly".

**Therefore the Deltafin variant is not Strata's swap loop.** It is:

> When an expert is read from disk **anyway** (a natural miss), promote it into the tier and evict the **coldest**
> resident of the same layer.

This costs **zero extra disk reads**. Deltafin's `maybe_promote` already implements the promotion half — it simply
has nowhere to put the newcomer once the arena is full. **Adding eviction is the whole fix.**

Strata's speculative round remains available as an opt-in refinement, but it should be gated on measured disk
idle time, and it should default off.

### 2.4 Parameters (the manual knobs requested)

| Parameter | Default | Meaning |
|---|---|---|
| `K3_EXPERT_PIN_GB` | `auto` | existing ceiling |
| `K3_PIN_HEADROOM_GB` | `8` | **new.** RAM left to the system. `1` lets the tier take the rest |
| `K3_PIN_POLICY` | `sticky` | **new.** `sticky` = today's behaviour (byte-identical default); `adaptive` = eviction on |
| `K3_PIN_DECAY` | `0.7` | **new.** decay of the short-horizon counter |
| `K3_PIN_HOT` / `K3_PIN_COLD` | `2.0` / `0.5` | **new.** promote / evict thresholds, scaled by decay |
| `K3_PIN_SWAPS` | `96` | **new.** max evictions per round (speculative mode only) |
| `K3_PIN_ADAPT_EVERY` | `4` | **new.** passes per adapt round (speculative mode only) |

`K3_PIN_POLICY` defaults to `sticky`, so the default path stays byte-identical — the project's standing rule for a
new feature.

### 2.5 Constraints to respect

1. **The tier is CPU/Metal only today** — explicitly rejected for CUDA (`engine.rs:6811-6815`). Enabling it on
   NVIDIA is separate work; the CUDA path has its own VRAM cache with a 2 GiB / 20% headroom rule.
2. **Admission order must not regress.** The tier is admitted only after the Qwen drafter and a fully-fitting spine
   (`engine.rs:1667-1674`). Eviction changes the tier's *contents*, never its *size*, so this ordering is
   untouched — but the A/B must confirm the drafter is still admitted.
3. **Bit-exactness requires that residency never changes the compute engine.** Mechanism A only moves bytes
   between tiers, so as long as the same backend computes an expert regardless of where its bytes came from, A is
   bit-exact. Verify this explicitly on both the Metal and CUDA paths before claiming it.

---

## 3. Mechanism B — CPU-assisted expert compute

### 3.1 Extend the existing two-way split to three-way

Do not build a new architecture. Deltafin already splits a layer by storage (`provider_runtime.cpp:7764-7776`).
Add a third category:

| Category | Today | After |
|---|---|---|
| Cache-resident | GPU | GPU |
| Disk-missing | GPU (after upload) | GPU |
| **Pin-tier resident** | *(does not exist)* | **CPU, on the existing pthread pool** |

The CPU set is drawn from the pin tier — bytes already in RAM, no disk read. The GPU takes the remainder. The two
sets are **disjoint**, and `assemble_expert_spans` already preserves canonical ID order exactly
(`engine.rs:6209-6213`).

### 3.2 The join contract

- `execute_positions_plan_t1` takes a **skip mask** for the expert indices the CPU owns.
- The CPU computes them on a helper thread, concurrently with the GPU's work for that layer, using the existing
  pool (`tools/fused_gemv_batch.c`; per-expert entry `mxfp4_gemv_rows2`, `tools/fused_gemv.c:404`).
- The join happens in `execute_cpu`'s canonical loop (`provider_moe.cpp:1026-1031`) — **no atomics, no
  expert-major reordering**.

### 3.3 The exactness gate — this cannot be skipped

Strata documents that its own GPU/CPU split is **not bit-exact**: *"whether a swapped-in expert ran on the GPU or
the CPU (they round differently)"* (`generate.cpp:14247-14248`), KL 0.0011–0.0015 across share changes
(`DETAILS.md:1841-1843`).

Deltafin's rule does not admit that on the default path. But Deltafin already owns the gate: `deltafin benchmark
--arm ... --expect-text` **rejects any arm whose exact token/text oracle does not match** (`docs/PERFORMANCE.md`).

**Therefore: implement B as an opt-in arm (`K3_CPU_EXPERTS=0` by default) and measure it with that harness.** If
output IDs match on a corpus, it is admissible on the same standard that already admitted the non-weight-exact
int8 spine (`TODO.md` §13). If they do not, it stays off.

### 3.4 Parameters and auto-fit

| Parameter | Default | Meaning |
|---|---|---|
| `K3_CPU_EXPERTS` | `0` | **new.** how many of a layer's 16 routed experts the CPU takes |
| `K3_CPU_EXPERT_FRACTION` | `0.0` | **new.** proportional variant |

Auto-fit, following Strata's formula `share = L/(L+1.85R)` (`generate.cpp:2014-2016`, `:2151`), where:

- **L** = the measured disk read rate. Deltafin already reports it: `[stats] disk:` gives effective GB/s
  (`TODO.md` §9).
- **R** = the CPU pool's µs per missed expert. Strata prints its own reading ("the CPU pool takes %.0f us per
  missed expert", `generate.cpp:9444`); Deltafin should print the same.

---

## 4. Physical layer — huge pages and page locking

This is the other half of "use system RAM maximally", and it is entirely absent today (§1.5).

Strata's TLB argument (`pinned.cu:9-10`): at 4 KiB pages, *"every 3 MB expert costs ~750 TLB misses"*. Deltafin's
span is 17.5 MB → ~4,284 pages per expert → 16 experts × 92 layers ≈ **~6.3 million page translations per token**.
With 2 MiB pages that becomes ~12,400.

Implementation, following Strata:

- **Linux**: `mmap(MAP_HUGETLB | MAP_HUGE_2MB)`, falling back to a 2 MiB-aligned anonymous mapping with
  `MADV_HUGEPAGE` (`pinned.cu:241-314`).
- **Windows**: `VirtualAlloc(MEM_LARGE_PAGES)` after enabling `SeLockMemoryPrivilege`, falling back to 4 KiB
  (`pinned.cu:101-146`). Strata notes the fallback is *"the EXPECTED outcome on a desktop"* — so measure, do not
  assume.
- **Page locking**: the arena must be page-locked for the copy engine to reach full bandwidth
  (`pinned.hpp:3-4`). Deltafin already uses `cudaHostRegister` for CUDA upload arenas
  (`provider_cuda_moe.cpp:93`) but not for the tier spans.

---

## 5. Phased plan

Each phase is independently measurable with the existing harness (`deltafin benchmark --arm --reps
--expect-text`), which rejects any arm whose oracle fails.

| Phase | Change | Exactness | What it is measured against |
|---|---|---|---|
| **1** | Huge pages + page locking for the tier arena | bit-exact | `--stats` disk GB/s and bytes/token; decode s/token |
| **2** | Eviction in the promotion path (`K3_PIN_POLICY=adaptive`) | bit-exact | tier hit rate, disk bytes/token, `--stats` |
| **3** | Short-horizon decayed counter + `K3_PIN_HEADROOM_GB` | bit-exact | same, over a long multi-turn conversation |
| **4** | `K3_CPU_EXPERTS=N`, CPU from the tier, canonical join | **oracle-gated** | `benchmark --arm --expect-text` |

Phases 1–3 are bit-exact and are the safe wins; they are also exactly what "maximise system RAM usage" means in
practice. Phase 4 is the largest potential win and the only one that needs the accuracy gate.

Phase 3 should also settle `TODO.md` §10's open question — `auto` versus a 2–4 GB cap — because with eviction the
tier's *size* and its *contents* become separable for the first time.

---

## 6. What not to do

- **Do not fill RAM with speculative prefetch.** Strata measured and **left it off**: `STRATA_FS_SLOTS` =
  **0.91–0.98 (slower)**. This agrees with Deltafin's own PILOT result (311 GB prefetch vs 228 GB demand, gate off
  by default). Promotion must be demand-driven.
- **Do not enable the swap while the disk is saturated.** Deltafin's own measurement: *"on a saturated SSD every
  mispredicted speculative read costs time directly"* (`TODO.md` §9).
- **Do not assume the CPU always wins.** Strata's `STRATA_PCIE_BALANCE` measured **+5.6%** on an A4000 but
  **−1.6%** on an RTX 3060 and **−1.3%** on a P100 — per-machine. On Apple silicon the CPU and GPU share memory
  bandwidth, so CPU compute competes with the GPU; that is the machine where the least is expected from phase 4.
- **Do not change the admission order.** The drafter outranks pins, and a fully-fitting spine outranks pins
  (`engine.rs:1667-1674`).

---

## 7. Open questions

1. Does residency change the compute engine on the Metal path (i.e. is phase 2 really bit-exact there)? Verify
   before claiming it.
2. What is Deltafin's CPU pool cost per expert, measured? Strata's 32–37 µs is a different engine on a different
   model; the number must be taken locally, and it feeds the phase-4 auto-fit.
3. Does the pin tier's admission change if the arena becomes mutable? The size is unchanged, so it should not —
   but the A/B must confirm the drafter still fits.
4. `TODO.md` §10: does `auto` (up to ~27 GiB) beat a 2–4 GB cap once eviction exists? Today only ~2 GB has ever
   been measured.
5. On CUDA, would a CPU share compete with the existing cache-resident / disk-missing split
   (`provider_runtime.cpp:7764-7776`), or replace part of it?

---

## Appendix — reference points

**Strata**

| Mechanism | Where |
|---|---|
| Adaptive tier options and defaults | `generate.cpp:677-707` (`adapt_every 4`, `adapt_decay 0.7`, `adapt_min_gain 1.5`, `adapt_swaps 96`) |
| Decay application | `generate.cpp:9855`, `:10139`, `:15512` |
| Swap selection and global cap | `generate.cpp:9697-9857`, `:9722-9723` |
| `STRATA_RAM_ADAPT` rule (≥2 hot, <0.5 cold, one pair per layer) | `generate.cpp:14268-14301` |
| Complement arena, slot ownership swap | `expert_source.cpp:3443-3447`, `:3469-3479` |
| Usage counters | `expert_source.cpp:3820-3822` |
| Miss split (PCIe vs CPU) | `expert_source.cpp:3875`, `:3909-3910` |
| Three-way per-layer overlap, flags A/B | `verify.cpp:2765-2863`, `:3038-3070`, `:1944-2019` |
| Huge pages / page locking | `pinned.cu:9-10`, `:101-146`, `:241-314` |
| Calibration pattern (for the auto-fit values) | `tools/calibrate.py:49`, `:52`, `:166`, `:172-178` |

**Deltafin**

| Mechanism | Where |
|---|---|
| Tier frozen, no eviction | `expert_heat.rs:517-520` |
| Sticky promotion | `expert_heat.rs:590-626`, `:941-945` |
| Heat constants | `expert_heat.rs:47`, `:53`, `:56`, `:60`, `:96` |
| Auto pin budget | `expert_heat.rs:499`, `:505-515` |
| Arena allocation (not page-locked) | `expert_heat.rs:425-460`, `storage.rs:35-41` |
| Admission order | `engine.rs:1667-1732`, `:3363-3396` |
| Tier read-path partition | `engine.rs:6534-6551`, `:6214-6235`, `:6569` |
| Backend frozen per layer plan | `provider_runtime.cpp:7754-7758` |
| Storage split (resident vs missing) | `provider_runtime.cpp:7764-7776` |
| Canonical CPU reduction | `provider_moe.cpp:1026-1031` |
| CPU MXFP4 kernels | `tools/fused_gemv.c:404`, `tools/fused_gemv_batch.c` |
| Thread policy | `engine.rs:5798-5816` |
