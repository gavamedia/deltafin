# Configuration

Normal operation needs no environment overrides. The most useful controls are:

| Setting | Default | Meaning |
|---|---|---|
| `--device` / `K3_DEV` | `auto` | `mps`, `cuda`, `cuda:N` or `cpu`, with capability-gated auto selection |
| `--expert-backend` / `K3_MOE` | `auto` | `metal`, `cuda` or `cpu`, with capability-gated auto selection |
| `--spine` / `K3_SPINE` | `auto` | `auto` and `bf16` mean original weights; `int8` is explicit and non-weight-exact |
| `K3_EXPERT_SCALE4` | `auto` | `auto`, `off` or `require` for complete lossless scale4 sidecars |
| `K3_DSPARK` | `auto` | mode of the chat/server proposal slot: `auto` (proposes only while live timing shows a win), `off`, or force-qualified `on`. It applies to whichever drafter fills the slot (EAGLE-3.1 or DSpark); K3 verification is never bypassed |
| `K3_EAGLE3` | `auto` | the EAGLE-3.1 hidden-state chain drafter (`k3-draft-eagle3/`, `lightseekorg/kimi-k3-eagle3.1-mla`). `auto` puts it in the slot instead of DSpark whenever it is installed; `off` leaves the slot to DSpark; `on` refuses to start without it. Admitted by pinned SHA-256; needs about 3.5 GiB of provider memory, against DSpark's 6.8 GiB |
| `K3_DSPARK_MAX_CONTEXT` | `8192` | bounded DSpark draft-state context; full K3 continues above it. EAGLE-3.1 tracks K3's admitted context, up to 131,072 tokens |
| `K3_UAG_DRAFT` | `auto` | optional Qwen raw-completion policy: `auto`, `off` or `on` |
| `K3_SPEC_DEPTH` | `8` | ceiling on draft tokens verified per pass (1-8). The adaptive policy already starts narrow and widens only on evidence, so a lower ceiling just truncates its longer proposals: a 128 GB M4 Max measured `4` at -35% (public issue #25). Leave it unset |
| `K3_PILOT_GATE` | `off` | adaptive admission for PILOT speculative expert reads: `on` gates each layer's reads on trailing measured recall, `measure` scores without suppressing, `off` restores the ungoverned scheduler (see docs/PILOT-GATE.md) |
| `K3_PILOT_GATE_THRESHOLD` | `0.10` | trailing recall below which a layer's speculative reads stop, in `[0,1)` |
| `K3_PILOT_GATE_WARMUP` | `16` | scored samples per layer before the gate may suppress or redirect |
| `--reasoning-effort` / `K3_REASONING_EFFORT` | template default (`max`) | chat thinking depth: `low`, `high` or `max`; the server's per-request `reasoning_effort` field overrides it |
| `K3_TRACE` / `K3_TRACE_PATH` | `off` | native router trace mode and path; CLI flags are preferred |
| `K3_EXPERT_STREAM_NOCACHE` | `auto` | page-cache treatment for streaming expert reads: `auto` purges on the memory-tight macOS reference host and keeps the kernel file cache warm elsewhere; `1`/`0` force either behavior |
| `K3_EXPERT_HEAT` | `on` | persistent expert-heat histogram (`k3-meta/expert_heat.v1.bin`) accumulated from authoritative routes during ordinary runs; advisory, never affects routing |
| `K3_EXPERT_PIN_GB` | `auto` | budget for the permanent learned-expert RAM tier on CPU/Metal. `auto` sizes it at startup to exactly the qualifying histogram roster, capped by live free memory minus an 8 GiB headroom — off while history is thin (< 256 passes) or memory is tight. A decimal-GB value is an explicit ceiling; `0` forces it off. The budget is a ceiling, never a reservation: the tier is admitted only after the Qwen drafter and the resident spine are planned, so it can never push out the drafter, a spine that fits completely, or a prefix requested with `K3_PROVIDER_RESIDENT_LAYERS`. A spine that only partly fits may give way to pins (measured +15–19% against +0.23% for the same bytes as spine). A clamped roster is reported at startup. Candidates are promoted only when a route naturally reads them |
| `K3_CUDA_EXPERT_CACHE` | `auto` | ceiling, in experts (`0`-`1472`), on the CUDA VRAM expert cache. `auto` keeps the cache only when the VRAM envelope holds one token's whole routed set (1,472 experts, ~24 GiB); a smaller cache is one global LRU that evicts every entry before its reuse (0 cross-token hits measured on a 16 GB card), so `auto` gives that VRAM to resident spine layers instead (11% faster decode measured) and says so at startup. An explicit count keeps a cache of at most that size. The cache is budgeted before resident spine layers, so VRAM a lower ceiling leaves unused goes to the resident spine prefix. Changes where bytes live, never which bytes are computed |
| `K3_CUDA_EXPERT_TIER` | `off` | `on` lets the learned host-RAM expert tier (`K3_EXPERT_PIN_GB`) serve the CUDA backend: a tier-resident miss uploads from RAM instead of being read from disk. Same bytes, same kernel, so output is unchanged. With `K3_EXPERT_PIN_GB=auto` the tier is capped at `K3_CUDA_EXPERT_TIER_PIN_GB`, because pageable spans upload slowly and crowd out the file cache (180 GiB measured slower than none; a fully locked 30 GiB ~4% faster on a 255 GB Windows host). Opt-in while it is measured |
| `K3_CUDA_EXPERT_TIER_PIN_GB` | `32` | how much of that tier, in decimal GB, is page-locked so its uploads are direct DMAs; the rest stays pageable. A hard ceiling: on Windows, locking too much host memory makes later CUDA allocations fail (on a 255 GB host 86 GiB failed at startup, and 41 GiB failed in `--chat` at the first draft verifies while 24 GiB ran; neither the commit limit nor the DXGI non-local budget explains the bound, so it is not derived at startup). `0` locks none |
| `K3_CUDA_SPINE_STAGE` | `off` | `on` uploads each streamed spine layer on a CUDA side stream as soon as its read lands, while the layer before it still computes, and publishes it at its bind. Same bytes, so output is unchanged; costs one more transient layer of VRAM. Fully quantized layers only. Its first version started a thread per layer, and LibTorch's OpenMP kept a worker team alive after each one (77,000 threads after 40 tokens), so it measured 11 % slower over 24 tokens and twice as slow over 150. With one stager thread, on a 16 GB Windows card it gains when a pass verifies several rows and not otherwise: a 150-token essay with n-gram drafts (0.87 passes per token) ran 8 % faster in an off/on/on/off series (10.06 against 10.95 s/token), while one-row decode over 48 tokens broke even (8.45 against 8.47). The next layer's read (about 0.6 GB, some 85 ms) must land before its upload can start; a one-row layer computes too briefly for that, so the hidden upload reappears as waiting for the read (1.6 s/token against 0.85). The side-stream copies also slow GPU expert uploads slightly. It stays opt-in, and `deltafin calibrate`, whose runs decode one row per pass, measures only the one-row case |
| `K3_CUDA_EXPERT_PREFETCH` | `off` | `on` reads the next layer's likely expert misses during the current layer on CUDA: the previous token's routes there, minus what the host tier holds, into page-locked one-expert slots, gated per layer by their measured recall (`K3_PILOT_GATE_THRESHOLD`, `K3_PILOT_GATE_WARMUP`). A hit's span replaces its demand read; same bytes, so output is unchanged. With the RAM tier on, a 16 GB Windows card gained nothing (what repeats from the previous token is already in the tier), so it ships opt-in and `deltafin calibrate` measures it |
| `K3_CUDA_EXPERTS` | `gpu` | where a CUDA run with an automatic expert backend computes the routed experts: `gpu` uploads each missed expert over PCIe and runs the CUDA kernel; `cpu` computes them on the CPU expert pool (`K3_GEMV_THREADS`) from host memory while the spine stays on the GPU. Most misses are already in the OS file cache, so the CPU skips an upload. On a 16 GB Windows card with a 24-CPU host, 24 pool threads were 8 % faster over 48 tokens but 2 % slower over 150: the CPU pin tier copies the hot experts out of the file cache (136 GiB by then), which leaves the cache less room. A short calibration run therefore favors `cpu` more than a long session will. The pool may round differently from the GPU kernel, so `deltafin calibrate` keeps `cpu` only when it reproduces the GPU completion exactly. An explicit `--expert-backend` wins |
| `K3_GEMV_THREADS` | `4` (`8` on Linux), at most the CPU count | threads of the CPU expert pool (1-32) |
| `KMP_BLOCKTIME` | `0` | how long LibTorch's Intel OpenMP workers spin, in ms, waiting for more work after a parallel region before they sleep. Its own default of 200 kept about 13 cores of a 24-CPU host spinning through a whole CUDA run, which the readers and the CPU expert pool then lacked, so Deltafin sets 0 unless the variable is already set |
| `K3_LOAD_SAMPLE_MS` | `1000` | sampling period, in ms (at least 50), of the `--stats` `[load]` line. Over the decode it reports the GPU's busy share (NVML), PCIe traffic as a mean and a p90 (the driver averages ~20 ms windows, so one sample sees a burst or nothing), the process's CPU cores and the host's CPU share, and how much of what the process read came from the model drive rather than the OS file cache. On Windows the drive figure counts every process reading that volume |
| `K3_STORAGE_HOMES` | none | extra drives holding byte-identical copies of model files, as comma-separated `PATH[@GBPS]` entries. Each path is laid out like the model root: `k3-resident-int8/tensors/` and/or `k3-experts/`, any subset (fill one with `deltafin populate-storage-home`). Every read job goes to the drive holding a copy whose queue will finish it soonest, using rates measured from completed reads (`@GBPS` and `primary@GBPS` only seed them). A drive that fails a read is skipped with back-off and the read is retried on another copy. A missing drive is skipped at startup. Only exact-length regular copies no older than their primary are used. Changes where bytes come from, never which bytes |
| `K3_EXPERT_EARLY_DRAIN` | `off` | start each missing expert's matmul as its own bytes land instead of after the layer's whole miss set has been read (single-position Metal decode). Scheduling only — the router still selects the experts, their fp32 weights, and the order they are reduced in, so output cannot depend on disk timing. Off by default because it measured as a clean null on the reference host; see docs/OPTIMIZATIONS.md before turning it on |

The quality guard rejects fewer than 16 experts, non-fp32 target activations and approximation switches. Original BF16 remains the automatic resident authority. Optional paths must validate their device, ABI, shapes, memory and correctness before activation.

## Machine calibration

Some defaults are right for the machine they were measured on and wrong for another. `deltafin calibrate` measures
those settings on this machine and saves the winners in `k3-meta/calibration.v1.json`, under a key made of the
platform, accelerator, card memory, host memory and CPU count. Later starts on a machine with the same key use the
saved values in place of the defaults and say so at startup; an environment variable still overrides a saved value.

Each value is run `--rounds` times (default 3) in alternating order, and the median steady decode speed decides. A
value is kept only when it decodes more than 3% faster than the default; a value whose run fails (for example out of
memory) loses, and so does a value whose completion differs from the first run's; if the default itself does not
reproduce it, the calibration stops. The runs are
ordinary `deltafin run` children with the drafters off, so the time goes to whole starts: about 2 hours for the
`cuda-tier` knob on a 16 GB card at ~10 s/token. The evidence (each run's events and logs) is kept under
`bench-results/calibrate-*`.

| Knob | Settings | Values |
|---|---|---|
| `cuda-experts` | `K3_CUDA_EXPERTS`, `K3_GEMV_THREADS` | gpu (default); cpu with 8, 16 or 24 threads |
| `cuda-tier` | `K3_CUDA_EXPERT_TIER`, `K3_CUDA_EXPERT_TIER_PIN_GB` | off (default); on with 16 or 32 GB page-locked |
| `cuda-spine-stage` | `K3_CUDA_SPINE_STAGE` | off (default), on |
| `cuda-expert-prefetch` | `K3_CUDA_EXPERT_PREFETCH` | off (default), on |
| `spine-read-threads` | `K3_SPINE_READ_THREADS` | auto (default), 8, 16, 32 |
| `expert-read-threads` | `K3_EXPERT_READ_THREADS` | auto (default), 2, 8, 16 |

The knobs run in this order, and each winner is saved before the next knob starts, so the tier and the reader counts are
measured with the chosen expert placement. `auto` in either reader variable asks for the automatic count over a saved one; so does an
explicit `--spine-read-threads` on the command line.

Each run's `--stats` load line is printed under its time, so a calibration also shows where each machine waits.

`deltafin calibrate --dry-run` measures and prints without saving. Delete the file to return to the defaults.
