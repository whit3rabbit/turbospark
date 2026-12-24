# Inferrax comparison: bounded SLRU MoE residency, optimistic GPU routing, and lab plan

December 2026. Technical read of `erfanzar/inferrax` and what transfers to
TurboSpark's MoE runtime and `tslab` evaluator. This page captures the verified
upstream mechanisms, how they fit beside what TurboSpark already ships, which
MoE families benefit most, the offline `tslab` tooling added for evaluation,
and a phased implementation plan with hard gates.

All benchmark numbers attributed to `inferrax` on this page are
`upstream_reported` from its own README and `BENCHMARKS.md` on an Apple M5 Max
(40-core GPU, 18-core CPU, 64 GiB unified memory, macOS 27.3, Metal 4.1 with
NAX `tensor_ops::matmul2d`). They are not TurboSpark measurements, and Metal 4.1
NAX throughput does not transfer 1:1 to M4 Max or Metal 3 hardware.

## Pinned source and license

- Repository: https://github.com/erfanzar/inferrax
- Pinned commit: `e2abe334fa745112e5eb55cbbabbb40c1117104a`
- Commit date: `2026-12-23`
- License: MIT (see `LICENSE` and `vendor/surgecore/README.md` upstream)
- Reimplementation boundary: ideas are reimplemented idiomatically in
  TurboSpark. No code is copied from `inferrax`.
- Pinned lab entries: `crates/lab/pinned/inferrax/` (`expert_cache.json`,
  `resident_moe.json`, `prefill_moe.json`, `dflash_depth.json`), queryable via
  `tslab pinned --repo inferrax`.

## Where TurboSpark already stands

Avoid duplicating mechanisms TurboSpark already ships and has measured:

- **Streamed per-layer slot cache** (`crates/streaming/src/pread_streamer.rs`,
  `expert_cache.rs`): fixed per-layer `AlignedSlot` buffers (`2 MiB`-aligned),
  parallel chunked `pread` on `read_pool`, policies `Lru`, `Lfu`, and
  `LfuDecay` (`TURBOSPARK_EXPERT_CACHE_DECAY`), optional `mlock` slot wiring
  (`TURBOSPARK_EXPERT_SLOTS_WIRED`), and `F_NOCACHE` disk-I/O instrumentation.
- **Mapped residency** (`crates/streaming/src/mapped_experts.rs`,
  `docs/EXPERT_RESIDENCY.md`): read-only `mmap` wrapped via
  `newBufferWithBytesNoCopy` for `Gemma4`, `QwenGdnMoe`, `Llama`, `Qwen3Moe`,
  and `GptOss`, guarded by `model_io::mapped_residency_fits` (`9 GiB` reserve)
  because Metal wires every bound no-copy mapping in full.
- **Whole-table GPU-routed `resident` residency**
  (`docs/EXPERT_RESIDENCY.md`, `docs/INKLING2_PHASE0.md`): supported on
  `Inkling2Loop` and `QwenGdnMoe`. On Qwen 3.6 35B-A3B it removes 40 per-layer
  host waits and wins ~1.8x over streamed on a freed host, while `auto` keeps
  `RESIDENT_AUTO_HEADROOM_BYTES` (5 GiB) headroom and declines when DFlash2
  verify is active.
- **Mistral 5 router-first decode overlap and chunked prefill**
  (`crates/lab/families/mistral_large5.json`): default-on
  `mistral5_decode_overlap` (+17.9% decode, bit-exact) and expert-grouped
  chunked prefill (`mistral5_chunked_prefill`, bit-exact).
- **Qwen4 grouped K-quant MMA prefill and per-row verify state**
  (`docs/QWEN4_EXP.md`): `routed_batch`, `qwen4_grouped_moe`,
  `qwen4_prefill_mma` (+34.4% prefill, KL-bounded), wide weight loads on the
  existing layout, `qwen4_shared_cb`, `qwen4_row_state`, and opt-in MTP.
- **Qwen 3.6 batched prefill and routed overlap** (`docs/BATCHED_PREFILL.md`):
  Steel dense/shared GEMMs and `TURBOSPARK_ROUTED_BATCH_OVERLAP` (+18.9% at
  auto/96 slots, bit-exact).

**The structural gap `inferrax` exposes:** TurboSpark currently has only two
residency extremes:

1. **Per-layer fixed `streamed`**: rigid equal slot count per layer, 40+ host
   round-trips per token for routing and `pread` planning, no cross-layer skew
   redistribution, and LRU/LFU eviction vulnerable to one-pass prefill scans.
2. **All-or-nothing whole-table `resident`**: requires fitting the entire
   expert table (17 GiB to 46+ GiB) plus working-set reserve in wired GPU
   memory. On 36 GiB Macs it is refused or collapses under load for Mistral 5
   95B-A7B, Qwen4 125B, Fish Drama 3, and MiniCPM-V 4.7.

`inferrax` fills the middle: a **hard-bounded global SLRU GPU slab pool** paired
with **optimistic GPU routing against a sparse address table** (aborting on a
miss bit and falling back to the host reader only when a selected expert is
absent), plus **route-only overlapped prefill** whose cache groups stay inside
the 25% probationary SLRU segment.

## Decision table

| # | Mechanism | Inferrax source | Exactness class | Status / decision |
| --- | --- | --- | --- | --- |
| 1 | Bounded global SLRU slab pool (75% protected / 25% probationary, 128 MiB slabs, slice recycling) | `src/experts.rs:76-269` | `bit_exact` (policy only) | **Modelled in lab** (`moe-cache-replay`). Candidate for Phase 1 in `crates/streaming` behind `TURBOSPARK_EXPERT_CACHE_POLICY` |
| 2 | Scan-resistant prefill `get_scan` + `promote_hot` for top-half frequency experts | `src/experts.rs:376-385, 563-588`, `src/qwen4/prefill.rs:369-375` | `bit_exact` | **Modelled in lab** (`global_slru_scan`). Part of Phase 1 |
| 3 | Optimistic sparse-table GPU routing (`ResidentPlane table[experts + 1]`, null sentinels, atomic miss-bit abort) | `src/qwen/mlp.rs:260-360`, `native/resident_moe.metal:11-13, 121-125` | `bit_exact` hit vs miss; `moe_kl` vs host `expf` | **High-value Phase 2 candidate** for `QwenGdnMoe`, `MistralLarge5`, `Qwen4Exp`, `Gemma4`, `Qwen3Moe`, `GptOss`, `MiniMaxM2`, `Deepseek2` |
| 4 | 1-SIMD `resident_select_256` with inline `SharedGate4` + concurrent shared-expert overlap (`k4`/`k2`/`q8`) | `native/resident_moe.metal:37-47, 129-142, 1129-1183, 1457`, `native/resident_moe.inc:58-77, 118-196` | `bit_exact` hit vs miss | Phase 2 companion for `experts == 256, k <= 8` (Qwen 3.6, Qwen4-35B-A3B); generalize for 128/512 |
| 5 | Fused select+match 4-way cross-token expert pairing (`resident_select_match_256`, paired gate/up/down for M=2..8) | `native/resident_moe.metal:144-184, 974-1035, 1279-1355`, `native/resident_moe.inc:325-398` | `bit_exact` | **Measured in lab** (4-way coalesced ratio in `moe-cache-replay`). Phase 3 verify optimization |
| 6 | Rank-ordered combine with `#pragma clang fp contract(off)` (`resident_no_fma_madd`) | `native/resident_moe.metal:440-443, 446-530, 1357-1388` | `bit_exact` | **Adopt as Phase 2 invariant**: keeps hit and miss-fallback paths identical |
| 7 | Route-only prefill + non-blocking selected-only `prefetch_experts_2` overlapped with attention and shared FFN | `src/mistral5.rs:1609-1692`, `src/checkpoint.rs:1188-1219` | `bit_exact` | Phase 3 prefill generalization; extends Mistral 5's decode overlap and Qwen 3.6's routed overlap |
| 8 | Prefill cache-group cap `<= 25%` of budget (probationary segment) + 64-slot wave tiling (`PREFILL_MAX_SLOTS = 8192`) | `src/qwen4/prefill.rs:365, 412`, `src/mistral5.rs:1658`, `src/linear/prefill.rs:8-9` | `bit_exact` | Phase 1/3 design rule to prevent wave self-eviction |
| 9 | Dinkelbach renewal-reward adaptive draft depth (`DepthModel` EWLS + `ema_v[j]` + `sharp` calibration) | `src/dflash2.rs:182-265, 1414-1444, 1475-1495` | `bit_exact` (target verifies) | Phase 3 companion for MoE speculation where `v(j)` is non-flat |
| 10 | Prompt-lookup counter / arithmetic-progression stride extrapolation | `src/scheduler/lookahead.rs:15-72` | `bit_exact` (hints only) | Optional low-risk add-on; evaluate via `tslab hybrid-replay` first |
| 11 | Metal 4 `MTL4CommandQueue`, `MTLResidencySet`, 20 ms yield-poll, 12-format `QuantFormat` + NAX `matmul2d` prefill | `native/mtl4.inc:325-492`, `src/quant.rs:21-60`, `native/prefill.metal:87, 174-266` | `moe_kl` / `dense_kl` | **Deferred to Phase 4** (requires macOS 26+ / M5 NAX hardware to qualify) |

Upstream figures recorded as `upstream_reported` only (Apple M5 Max, 64 GiB,
macOS 27.3, Metal 4.1, greedy, 128 tokens, `phys_footprint`):
- Qwen4-35B-A3B: 182.8 tok/s coding ordinary (11.0-12.5 GiB), 274.9 tok/s with
  MXFP4 DFlash2 (12.51 GiB), vs 81.5 tok/s full-load Apple MLX (19.72 GiB).
- Mistral 5 95B-A7B (46.55 GiB on disk, 512 experts top-10, native MTP):
  25.5 tok/s at 12 GiB cap (16.08 GiB peak), 52.8 tok/s at 16 GiB cap
  (20.32 GiB peak), 91.1 tok/s at 19 GiB cap (23.19 GiB peak), 160.1 tok/s at
  28 GiB cap (24.95 GiB peak, 0 B swap), vs 58.8 tok/s full-load Apple MLX
  (42.62 GiB peak, +5.20 GiB swap).

Note: `inferrax` also drops SafeTensors-to-`.gturbo` repacking and ships an
OpenAI/Anthropic server and Braille HUD. Those are outside this plan; TurboSpark
already owns `.gturbo` intake, `crates/server`, and the macOS app.

## Bounded global SLRU slab pool

In `src/experts.rs`:

- **Intrusive 2-segment SLRU** (`LruNode`, `queues: [Queue; 2]`,
  `MAX_RESIDENT_EXPERTS = 512`):
  - Segment 0 is **probationary** (25% of budget). New misses enter at its tail.
  - Segment 1 is **protected** (target `budget - budget / 4`, i.e. 75%). Only a
    second delivery (`delivered == true`) promotes an entry into segment 1; when
    segment 1 exceeds its target, its head is demoted back to segment 0's tail
    (never evicted immediately).
  - Victims come from segment 0's head first, then segment 1's head.
- **Cross-layer shared budget**: all MoE layers draw from one global byte
  budget instead of each layer reserving an equal rigid slot count. Layers with
  flatter routing or heavier hot sets naturally hold more experts than layers
  whose traffic concentrates on a few experts.
- **Fixed-size Metal slab allocator**:
  - `slab_bytes = 128 MiB` when `budget >= 256 MiB`, `64 MiB` when
    `budget >= 64 MiB`, else `0` (`src/experts.rs:177-179`).
  - Slices are aligned to 256 bytes and recycled through `free_slices` /
    `free_return` (`src/experts.rs:194-224`) once no in-flight command holds an
    `Rc` to the payload.
  - Direct GPU binding accepts 3-range affine `(w, s, b)` or 2-range MXFP4
    `(w, s)` payloads `>= 16384` bytes (`src/experts.rs:304-312`).
- **Background reader pool**: `available_parallelism().clamp(4, 10)` threads
  when `budget >= 256 MiB` (`4` for smaller positive budgets, `1` for zero),
  channel capacity `1024` vs `64` (`src/experts.rs:139-150`).
- **Scan-resistant prefill** (`get_scan` / `touch_scan`,
  `src/experts.rs:376-385, 559-588`): during large prefill passes, entries enter
  segment 1 only while it still has headroom below the 75% target; once full,
  one-pass scan entries stay in segment 0 and cannot demote established hot
  experts. `promote_hot` (`src/experts.rs:249-269`) then promotes the top-half
  frequency experts of a non-trivial layer pass (`src/qwen4/prefill.rs:369-375`).
- **Eviction backoff**: on eviction, `resume_at_hit = hits + 128`
  (`src/experts.rs:327`) disables indirect GPU routing tables while churning;
  `uses_slabs()` bypasses the backoff (`src/experts.rs:597`) and
  `clear_eviction_backoff()` resets it after batched prefill
  (`src/experts.rs:603`).

### Reconciling with TurboSpark's macOS memory lessons

`docs/EXPERT_RESIDENCY.md` and `docs/QWEN4_EXP.md` measured two macOS traps that
a naive slab-pool port would hit:

1. **Unwired large caches compress and stall.** On Qwen4 REAP-288 (36 GiB M4
   Max), growing unwired streamed slots from 48 to 96/128 pushed 5M pages through
   the macOS memory compressor and raised GPU wait from 29 to 47-49 ms/token.
   Wiring those slots (`mlock`) turned -18% into +7% / +17%.
2. **Whole-table `mmap` wires silently and collapses under load.** Metal wires
   every bound no-copy mapping in full even though `phys_footprint` stays flat.
   Drama 3 (16.88 GiB) and Qwen 3.6 (16.88 GiB) collapsed under desktop load when
   the working set filled.

Therefore, TurboSpark's Phase 1 slab pool must:

- Size its budget strictly from **measured free/non-reclaimable memory at open**
  (reusing `gpu::committed_memory_bytes` and `RESIDENT_AUTO_HEADROOM_BYTES`
  from `docs/EXPERT_RESIDENCY.md`), never from `phys_footprint` alone.
- Support optional `mlock` wiring on slab allocations up to the OS wire limit
  (matching `TURBOSPARK_EXPERT_SLOTS_WIRED`), and expose a hard
  `--expert-cache-mib` ceiling for constrained Macs.
- Gate every sizing choice on `host.compressions_delta`, swap growth, and
  `~ballast` pressure sweeps, not just quiet-host hit rates.

## Optimistic sparse-table GPU routing and verify pairing

TurboSpark's `QwenGdnMoe` `resident` mode eliminates 40 host round-trips/token
by assuming 100% of experts are resident in memory. `inferrax` removes that
all-or-nothing requirement:

1. **Sparse GPU address table**: each MoE layer holds
   `ResidentPlane table[experts + 1]` (`src/qwen/mlp.rs:260-360`,
   `native/resident_moe.inc:20-45`). Index `experts` holds the always-resident
   shared expert; absent routed experts hold null pointers. With slabs enabled,
   only the slab buffers (not thousands of individual expert buffers) enter
   `useResources`.
2. **Atomic miss-bit abort**: inside router selection
   (`native/resident_moe.metal:11-13, 121-125`), each selected slot reads
   `table[my_choice]`. If any plane is null, it sets bit 0 of
   `atomic_uint *status` (`resident_error(status, 1u)`). Downstream gate/up,
   down, and combine kernels check `*stop` and return immediately without
   dereferencing null. On return, the host reads `status`:
   - `status == 0`: **optimistic hit**. All layers completed in one command
     buffer with zero host waits, and the host updates SLRU recency via
     `touch_selected` (`src/experts.rs:429-480`).
   - `status & 1 != 0`: **miss fallback**. The GPU already computed `ids` and
     `scores`. The host schedules only the missing selected experts on the
     background reader pool, resolves them, and finishes that layer without
     re-running the router or preceding layers.
3. **1-SIMD selection + inline shared gate**: `resident_select_256`
   (`native/resident_moe.metal:129-142`) runs top-k for `experts == 256, k <= 8`
   in one 32-thread SIMD group with zero barriers and zero threadgroup SRAM,
   optionally computing the 1-row 4-bit `SharedGate4` projection inline
   (`native/resident_moe.metal:37-47`).
4. **Concurrent shared-expert overlap**: while the router selects experts, a
   non-serial compute encoder runs the router-independent shared expert
   (`resident_shared_gate_up_k4` for M=1, `resident_shared_gate_up_k2` for M>=2,
   `resident_shared_gate_up_q8` for 8-bit shared; `native/resident_moe.inc:118-196`).
5. **Cross-token expert pairing for verify (M=2..8)**:
   `resident_select_match_256` (`native/resident_moe.metal:144-184`) fuses
   selection with duplicate-expert linking across tokens in a verify block. Each
   group of up to 4 `(token, rank)` slots sharing an expert reads that expert's
   weight matrix **once** in `resident_paired_gate_up{,_4}` and
   `resident_paired_down{,_r4}` (`native/resident_moe.inc:325-398`).
6. **Exactness invariant across cache states**:
   `docs/EXPERT_RESIDENCY.md` documented that Qwen 3.6's GPU `exp` differs from
   macOS libm `expf` by 1 f16 ulp on 4 of 32,000 weights, causing greedy
   divergence on long generations between host-routed `streamed` and GPU-routed
   `resident`. `inferrax` solves residency-dependence by two rules:
   - Miss fallback reuses the GPU-computed `scores` buffer (never recomputing
     softmax on the host with a different `expf`).
   - `resident_down_combine` and `resident_combine` use
     `#pragma clang fp contract(off)` (`resident_no_fma_madd`,
     `native/resident_moe.metal:440-443`) in strict ascending rank order with
     the shared expert included deterministically.
   - Result: hit and miss paths are **bit-identical** to each other regardless
     of cache size or eviction history (`bit_exact` across cache policies); the
     only numerical delta is once relative to the legacy host `expf` path
     (`moe_kl`).

## Layer-major prefill, overlapped selected-only I/O, and adaptive depth

- **Outer-slab layer-major execution**: `inferrax` processes prompts in outer
  slabs up to `PREFILL_OUTER_MAX = 24576` tokens (`src/linear/prefill.rs:8-9`,
  enabled above `DEFAULT_PREFILL_MIN = 64` at `src/qwen4/prefill.rs:19`),
  running every layer over the entire slab so each MoE expert is fetched from
  storage at most once per slab instead of once per micro-batch.
- **Route-only prefill + overlapped I/O** (`src/mistral5.rs:1609-1692`):
  1. For `p >= 64`, dispatch a fast (~0.8 ms upstream) route-only kernel to
     obtain exact `top_ids` and `top_wts`.
  2. Immediately enqueue non-blocking `prefetch_experts_2`
     (`src/checkpoint.rs:1188-1219`, up to 1024 missing planes) for group 0 on
     the background reader pool.
  3. Execute attention and shared FFN on the GPU while those SSD reads run in
     parallel.
  4. Resolve groups in scan mode (`ensure_experts_resident_2_scan`) when
     `p >= 128 && cache_budget >= 4 * layer_bytes` (`src/mistral5.rs:1695-1701`).
- **25% probationary group cap**: each cache group holds at most
  `max_exp_per_group = ((cache_budget / 4) / bytes_per_expert).clamp(1, experts)`
  (`src/qwen4/prefill.rs:365`, `src/mistral5.rs:1658`) so earlier experts in a
  group never self-evict before the GPU wave consumes them.
- **64-slot wave tiling and lock-free combine**: `prefill_moe_gather_x` packs
  activations contiguously for each wave (`<= PREFILL_MAX_SLOTS = 8192`),
  `prefill_moe_gate_up_u4` / `_down_u4` process 64-slot chunks per expert, and
  `prefill_moe_wave_add` accumulates deterministically without atomics
  (`native/prefill.metal:70-85, 1147-1255, 1369-1404`).
- **Dinkelbach adaptive speculative depth** (`src/dflash2.rs:182-265,
  1414-1444, 1475-1495`): MoE verify cost `v(j)` grows non-linearly with draft
  depth `j` because extra rows pull in extra experts. `DepthModel` learns a
  damped EWLS curve (`decay = 0.92`, outlier rejection `> max(1.75 * lin, 12.0)`)
  blended with per-depth empirical `ema_v[j]`, and `choose_optimal_depth` picks
  `argmax_j [ expected_tokens(j) - rate * (draft_ms + cur_v(j)) ]` with online
  confidence sharpness `sharp` in `[0.5, 2.5]`.
- **Prompt lookup counters** (`src/scheduler/lookahead.rs:15-72`): extends
  3-step arithmetic-progression counters and digit sequences for code/tables
  where lookup hints are free to verify. Test before building with
  `tslab hybrid-replay`.

## Applicability across TurboSpark MoE families

| Family | Typical shape & quant | Current residency / prefill | Primary bottleneck | Highest-leverage Inferrax mechanisms | First `tslab` command |
| --- | --- | --- | --- | --- | --- |
| `QwenGdnMoe` (Qwen 3.6 35B-A3B, Fish Drama 3, MiniCPM-V 4.7) | 256 experts, top-8, INT4 g64 affine (16.9 GiB table) | `streamed`, `mapped`, full-table `resident` (declined w/ DFlash2 or low RAM); Steel + optional `routed_batch_overlap` | Memory-loaded hosts refuse `resident`; DFlash2 verify hits `MAX_PREFILL_EXPERT_BINDINGS = 32` | Global SLRU slab pool + sparse-table GPU routing (`#1, #2, #3, #4`) + 4-way verify pairing (`#5`) for DFlash2 | `tslab workflow moe-survey --model <install>` |
| `Qwen4Exp` (35B-A3B GGUF/MLX, REAP-288, 125B-A6B) | 256/512 experts, top-8/10, K-quant or INT4 | `streamed` (wired auto), grouped K-quant MMA prefill, opt-in MTP + `qwen4_row_state` | Verify rows read extra experts; REAP-288/125B I/O-bound at ~66% decode hit rate | Global SLRU + scan resistance (`#1, #2`), sparse GPU routing (`#3`), route-only overlapped prefill (`#7, #8`), Dinkelbach MTP depth (`#9`) | `tslab moe-cache-replay --model shape:qwen4exp --routes zipf:1.1` |
| `MistralLarge5` (NemoChonk 95B-A7B) | 512 experts, top-10, 2-plane MXFP4 (~49.6 GiB install) | `streamed` (auto capped at 32 slots), `mistral5_decode_overlap`, chunked prefill | Too large for whole-table `resident` on 36 GiB; ~90 ms/token streamed decode | **Biggest fit**: bounded SLRU slab pool (`#1, #2`), 2-plane sparse GPU routing (`#3`), route-only overlapped prefill (`#7, #8`), Dinkelbach MTP depth (`#9`) | `tslab moe-cache-replay --model shape:mistral_large5 --routes zipf:1.1` |
| `Gemma4` (26B-A4B) | 128 experts, top-8, INT4 g64 (12.3 GiB table) | `streamed` / `mapped` (fits 36 GiB calm); chunked prefill | Streamed pays ~32% `pread` + host waits; mapped collapses under pressure | Global SLRU + sparse GPU routing (`#1, #3`) so calm Macs approach mapped speed without wiring 12.3 GiB permanently | `tslab workflow moe-survey --model <install>` |
| `Qwen3Moe` | 128 experts, top-8, INT4/Q4 (48 layers) | `streamed` / `mapped`; no batched routed prefill | Per-layer host sync + I/O; barrier decode attention | Global SLRU (`#1, #2`) + sparse GPU routing (`#3`) + 25%-capped route-only prefill (`#7, #8`) | `tslab workflow moe-survey --model <install>` |
| `Llama` (Mixtral MoE) | 8 experts, top-2 (larger per-expert blobs) | `streamed` / `mapped`; no batched routed prefill | Small expert count means global SLRU adds little; main win is skipping host waits | Sparse GPU routing (`#3`) only if table does not fit `mapped` | `tslab moe-cache-replay --model <install> --routes zipf:0.8` |
| `GptOss` (20B) | MXFP4/GGUF experts | `streamed` / `mapped`; batched pair refuses `mapped` | Streamed sync waits; MXFP4 slab direct binding | 2-plane MXFP4 slab direct binding (`#1`) + sparse GPU routing (`#3`) | `tslab workflow moe-survey --model <install>` |
| `MiniMaxM2` | Sigmoid routing, whole-proj q/k norms | `streamed` (no install on dev host) | Unmeasured; likely I/O + sync | Global SLRU (`#1, #2`) + sparse GPU routing (`#3`) once an install exists | `tslab moe-cache-replay --model shape:minimax_m2 --routes zipf:1.1` |
| `Deepseek2` | MLA + routed MoE | `streamed`, sequential prefill | MLA has no bench; routed experts miss `mapped` and host-wait bypass | Global SLRU (`#1`) + sparse GPU routing (`#3`) after MLA profiling | `tslab moe-cache-replay --model shape:deepseek2 --routes zipf:1.1` |
| `Inkling2Loop` | Full-table `resident` (14.6 GiB) | `resident` when fit, else `streamed` | Fits 36 GiB only with headroom; smaller Macs fall back to streamed | Bounded SLRU slab pool (`#1`) gives 16-24 GiB Macs a GPU-routed tier instead of full fallback | `tslab moe-cache-replay --model shape:inkling2_loop --routes zipf:1.1` |
| `DeepseekV4Flash` | Compressed attention (not wired) | Refused at open | Runtime decode flow not built yet | Design target only; build SLRU-ready interfaces before wiring decode | `tslab moe-cache-replay --model shape:deepseekV4Flash --routes zipf:1.1` |

## Lab evaluation plan (available now)

Four additions landed in `crates/lab` (`tslab`) with this document, with zero
changes to runtime, GPU, or streaming code:

1. **Pinned `inferrax` references**:
   ```sh
   tslab pinned --repo inferrax
   ```
   Lists `inferrax.expert_cache`, `inferrax.resident_moe`,
   `inferrax.prefill_moe`, and `inferrax.dflash_depth` with verified source
   `path:line` refs at `e2abe334fa745112e5eb55cbbabbb40c1117104a`.

2. **Offline MoE cache, optimistic GPU-routing, and verify-sharing replay**
   (`crates/lab/src/moe_cache_replay.rs`, ledger kind `moe_cache_replay`):
   - Compares six policies on equal total expert capacity
     (`slots_per_layer * active_layers`, or `--budget-gib` converted via
     `expert_bytes`): `per_layer_lru`, `per_layer_lfu`,
     `per_layer_lfu_decay32`, `global_lru`, `global_slru` (75/25), and
     `global_slru_scan` (scan-resistant prefill + `promote_hot`).
   - Reports per-phase request hit rate (`prefill`, `decode`), decode
     `optimistic_layer_hit_rate` (fraction of `(token, layer)` calls where ALL
     `top_k` experts hit before any miss), `optimistic_token_hit_rate`
     (fraction of decode tokens where EVERY active layer hits with zero host
     fallback), `missed_layers_mean` / `missed_layers_p90` (layers per decode
     token that still fall back), and per-layer residency spread (`min`/`max`).
   - Carries upstream llama.cpp's ClassLRU and the offline optimum in both
     placements, and warns when the SLRU probationary quarter cannot hold one
     token's routes.
   - Computes multi-token verify-block expert sharing at widths `2, 4, 8`:
     `unique_experts_mean`, `unique_weight_ratio`, and
     `coalesced_4way_groups_mean` / `coalesced_4way_ratio` (matching
     `resident_select_match_256`'s 4-token-per-expert pairing).
   - Works offline with no install or from real router captures:
     ```sh
     tslab moe-cache-replay --model shape:mistral_large5 --routes zipf:1.1 --layer-skew 0.3 --slots 16,32,64,96
     tslab moe-cache-replay --model shape:qwen4exp --routes zipf:1.1 --slots 16,32,64,96
     tslab moe-cache-replay --from-experiment <census-exp> --slots 16,32,64,96
     tslab moe-cache-replay --capture <routes.json> --budget-gib 4,8,12,16,19
     tslab moe-cache-replay --capture a.json --capture b.json --skip 32,36   # two requests, one cache
     ```

3. **Reusable multi-family workflow**:
   ```sh
   tslab workflow moe-survey --model <install> --experiment <name>
   ```
   Chains `capabilities`, `inventory`, `profile`, `expert-census`,
   `moe-cache-replay` (real capture + Zipf fallback), `kernel --bench moe_routed`,
   `kernel --bench moe_kquant` (when applicable), and `report`.

4. **What `moe-cache-replay` proves and does NOT prove**:
   - **Proves** (deterministic CPU replay): relative hit rates, SLRU scan
     resistance, cross-layer skew redistribution, how often optimistic GPU
     routing avoids host fallback at a given cache budget, and how much expert
     weight reuse verify pairing unlocks.
   - **Does NOT prove**: macOS memory-compressor pressure, wired-memory cliffs,
     SSD bandwidth / queue-depth latency, command-buffer encode overhead, or
     numerical parity. Those require real-install `tslab ab`, `~ballast`, the
     memory oracle, and KL/digest gates.

5. **First replay on real captures** (Qwen 3.6, 40 layers, 256 experts, top-8;
   a code and a general prompt as one session, prompt tokens skipped). Hit
   rates only, so nothing here is a speed claim:

   | Policy, 96 slots per layer | Decode hits | Missed layers per token |
   |---|---:|---:|
   | `per_layer_lfu` | 82.1% | 27.6 |
   | `per_layer_lru` | 87.1% | 20.6 |
   | `per_layer_lfu_decay32` | 87.6% | 20.5 |
   | `global_lru` | 88.6% | 20.7 |
   | `global_slru` | 89.0% | 20.4 |
   | `per_layer_oracle` | 93.7% | 13.0 |
   | `global_oracle` | 94.9% | 11.7 |

   - Pooling adds one to two points of hits over a per-layer cache that
     forgets, and no fewer missed layers. Phase 1 needs a stronger reason than
     hit rate on this shape.
   - Even the fewest-misses oracle leaves about 12 of 40 layers falling back
     per token (it minimizes misses, not missed layers, so this is a guide and
     not a floor). Price phase 2 as fewer waits, not as a host-free token.
   - At 16 slots per layer `global_slru` collapses to 5.9% hits: a token routes
     to 320 experts and the probationary quarter holds 160.
   - These captures carry no phase tags, so they cannot test scan resistance.

6. **Phase-tagged captures** (2026-12-23, the same model; chat 50, code 3400,
   reasoning 111 and document 3187 prompt tokens, 511 decode passes each,
   replayed as one session at 96 slots per layer; the reverse order moves
   only the LFU row, down 2.8 points):

   | Policy | Decode hits | Missed layers per token |
   |---|---:|---:|
   | `per_layer_lfu` (engine default) | 81.1% | 26.1 |
   | `per_layer_lru` | 89.0% | 17.8 |
   | `per_layer_lfu_decay32` | 89.6% | 17.5 |
   | `global_lru` | 90.7% | 18.0 |
   | `global_slru` | 91.0% | 17.7 |
   | `global_slru_scan` | 90.9% | 17.7 |
   | `per_layer_oracle` | 95.1% | 10.3 |
   | `global_oracle` | 96.3% | 9.0 |

   - The replay reproduces the engine. Against the runtime's own counters at
     64 slots, `per_layer_lfu` decode hits match to 0.1 point on the short
     prompts and to 0.4 on the long ones.
   - Scan resistance buys nothing here: `global_slru_scan` is within 0.3 points
     of `global_slru` on every prompt and session at 32 slots and up. The
     likely reason is that an answer reuses its prompt's experts (not isolated).
   - Do not read this table as a ranking by speed. Decay, the cheap way to get
     most of the gain, was then timed on the internal SSD and LOST 11.5% of
     decode at 96 slots: it more than doubled physical reads
     (`EXPERT_ROUTING.md`, "The same question on the internal SSD"). A streamed
     slab pool that evicts by recency is exposed to the same cost, so phase 1
     needs a physical-read measurement before it needs a policy.
   - Eight consecutive decode tokens touch 34 experts per layer on average (p90
     45), past `MAX_PREFILL_EXPERT_BINDINGS = 32`.

## Phased implementation roadmap and gates

- **Phase 0 (Lab -- landed)**: Pinned `inferrax` entries, `tslab moe-cache-replay`,
  `moe-survey` workflow, and this design doc. Run `moe-survey` on every
  installed MoE model (`QwenGdnMoe`, `Qwen4Exp`, `MistralLarge5`, `Gemma4`,
  `Qwen3Moe`, `GptOss`) to gather real router captures before writing runtime
  code.
- **Phase 1 (`crates/streaming`)**: Add `ExpertCachePolicy::Slru` / `SlruScan`
  and a bounded global slab pool behind `TURBOSPARK_EXPERT_CACHE_POLICY` and
  `TURBOSPARK_EXPERT_CACHE_MIB` (default off). Support optional `mlock` wiring
  within `RESIDENT_AUTO_HEADROOM_BYTES`.
  - *Gates*: unit tests for 75/25 SLRU, scan resistance, and slab slice
    recycling; `tslab ab` on decode/prefill throughput and
    `host.compressions_delta`; `~ballast` pressure test; memory oracle;
    bit-identical greedy and sampled digests vs `streamed`.
- **Phase 2 (`crates/gpu` + `crates/runtime`)**: Add sparse GPU address table
  `table[experts + 1]` + atomic miss-bit abort (`resident_error`), starting on
  `QwenGdnMoe` and `MistralLarge5` (highest impact: 36 GiB Macs), then
  extending to `Qwen4Exp`, `Gemma4`, `Qwen3Moe`, `GptOss`, `MiniMaxM2`, and
  `Deepseek2`. Enforce `fp contract(off)` rank-ordered combine and reuse GPU
  `scores` on miss fallback.
  - *Gates*: parity tests forcing random hit/miss masks and asserting
    bit-identical output across 0%, 50%, and 100% residency; mutation check
    dropping the null-pointer sentinel or miss-bit check; KL gate (`moe_kl`);
    memory oracle; `~ballast` pressure test proving graceful degradation
    instead of the mapped-residency cliff; paired `tslab ab` win over `streamed`.
- **Phase 3 (`crates/gpu` + `crates/runtime`)**: Generalize route-only
  overlapped prefill with `<= 25%` probationary cache-group waves and 64-slot
  tiling; add 4-way cross-token paired verify (`M=2..8`) so `QwenGdnMoe` +
  DFlash2 can use cached/slab residency without hitting the 32-binding limit;
  evaluate Dinkelbach adaptive depth via `tslab depth-replay` and counter
  extrapolation via `tslab hybrid-replay` before wiring.
  - *Gates*: per-family prefill/verify KL gates, `dflash_generation_gate` /
    `qwen4exp_mtp_gate` losslessness, paired `tslab ab` with `spec_stats=1`.
- **Phase 4 (Future M5 / macOS 26+ hardware)**: Evaluate `MTL4CommandQueue`,
  `MTLResidencySet`, 20 ms yield-poll, and Metal 4.1 NAX grouped MoE prefill
  tiles once M5 / macOS 26+ hardware is available for direct gates.
