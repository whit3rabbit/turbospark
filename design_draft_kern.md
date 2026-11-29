# Non-MoE kernels and the Metal host path (KERN)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 30 KERN entries: attention, TurboQuant KV, GDN, dense and
GGUF multiplies, command-buffer handling and dispatch safety.

State on this branch (turbospark#330):

*   KERN-01 built: every dispatch checks its threadgroup size and panics when
    over the pipeline limit.
*   KERN-11 built: the DFlash2 context-KV write batches its norm and RoPE
    dispatches. It was not run on a DFlash2 install and not timed.
*   KERN-04 priced, not built: Q4_K reads weights at 0.30 to 0.36 of the INT4
    rate, Q8_0 at 0.28 to 0.36.
*   KERN-05: the probe in turbospark#329 ran once and found a stall of about
    200 ms on the first step after 2 s or more of idle (Inkling 2 Mini). This is
    the largest user-visible number in this area. The first-pass notes on this
    branch still list it as not measured.

## The Problem

*   **GGUF decode kernels are slow and untimed in the engine.** The price above
    came from zero weights in a bench. It says the gap is real, not that a
    better kernel exists. The entry's own bar to proceed is two parts: under 75%
    of INT4 (met) and a new arm at 1.25x or better (no new arm yet).
*   **TurboQuant attention is still on the old kernel,** one threadgroup per
    query head with barriers per position, while the FP16 path gained 1.24x to
    1.76x from the rewrite.
*   **Gemma 4 has no shared-KV decode attention,** because that path covers
    head_dim 128 and 256 and Gemma uses 512. Its share of a token is not
    measured.
*   **Reordered kernels cannot be judged.** Bit equality is the only pass rule
    the GDN bench has, so every reordering idea is rejected automatically.
*   **Several host-path ideas have low ceilings** by our own numbers: host
    encode is 0.65 ms of about 50 ms per token on the dense 27B.

## Goals

*   Build wider-unit GGUF multiply kernels only if a bench arm reaches 1.25x,
    with a token's bits not depending on the number of rows per dispatch.
*   Price TurboQuant attention (KERN-02) and Gemma head_dim 512 (KERN-03) with
    bench arms before touching the engine. KERN-02 builds if it is over 5% of
    decode at 16k or slower than the FP16 path, and passes at 1.3x. KERN-03
    builds if over 5% of a token, and passes at 3% decode tok/s.
*   Remove the idle stall (KERN-05) or record why it cannot be removed this way.
*   Add the FP64 oracle and prefix-difference tools (KERN-12, KERN-13). Neither
    was found on turbospark#329.
*   Run KERN-11 on a DFlash2 install: equal accepted stream and equal written K
    rows.
*   No decode-numeric change lands before the teacher-forced decode gate.

## Non-Goals

*   Metal 4 tensor API for prefill or K-quant GEMM (KERN-28, no M4 gain in two
    other engines).
*   GDN fused prework, ReplaySSM and snapshot elision (KERN-20, under 2% by our
    per-dispatch cost).
*   Chunked WY GDN prefill, closed in `ROADMAP.md` item 15.
*   Kernels for families that are not registered (KERN-29 waits).
*   Taking a measured default from one family to another without its own
    quality, memory and paired speed gates.

## Open Questions

*   **KERN-01 panics where the entry asked for a typed `GpuError`.** The code
    comment says no encode method returns a `Result` and FFI entry points catch
    unwinds. Is the panic accepted as final, including in the server process?
*   **Which GGUF installs set the KERN-04 target?** None of the plan's three
    (Qwen3 8B, Mistral 7B Q4_K_M, Gemma UD) is on this Mac.
*   **Is a lossy opt-in kernel wanted at all?** KERN-24 spends accuracy for
    speed.
*   **Duplicates:** this document owns the residency probe (KERN-05, also
    MOEM-09) and spin-poll (KERN-06, whose arm MOEM-10 shares). The DFlash2 GPU
    selector (KERN-27) belongs to SPEC-09.

## Critical User Journeys (CUJs)

### CUJ 1: user runs a GGUF Q4_K_M install

*   **Given**: a dense GGUF install.
*   **When**: a wider-unit kernel ships.
*   **Then**: decode tok/s rises on that install, the KL gate passes, and the
    old kernel can be selected with a switch.

### CUJ 2: app runs on a Mac with a lower thread limit

*   **Given**: a chip whose compiled kernel allows fewer threads than requested.
*   **When**: the dispatch is encoded.
*   **Then**: the run fails with the kernel name and both numbers instead of
    producing wrong text.

## Technical Plan (Architecture)

Order: the idle stall first (measured, user visible), then bench-only pricing,
then kernels behind the decode gate.

```text
1 residency set (KERN-05)          needs only #329's idle-gap probe
2 tooling (KERN-12, 13)            not on #329, build here
3 bench arms (KERN-02, 03, 04)     synthetic shapes, no engine change
4 kernels                          each needs its bench win AND the decode gate
```

Preconditions: turbospark#329 merged. It overlaps this branch in
`crates/gpu/src/context/pass.rs` and `dispatch.rs`, so merge order matters.

### 1. Residency set (KERN-05)

Evidence (turbospark#329, one reading, host timed, Inkling 2 Mini UD-Q4_K_XL):
after 0.5 or 1 s idle the next step takes 42 ms; after 2, 4 or 8 s the first
command buffer waits 180 to 225 ms and the step takes 220 to 260 ms. The cause
is not identified.

Author decision, 2026-11-26: a residency set through raw Objective-C messages.

*   New module `crates/gpu/src/residency.rs`, macOS only. A `ResidencySet` that
    owns the object and releases it on drop (`removeResidencySet:`,
    `endResidency`, `release`).
*   Support check at run time: the device answers
    `newResidencySetWithDescriptor:error:` (macOS 15.0 and later). On macOS 14
    the constructor returns `None` and nothing else changes. The app's floor
    stays `.macOS(.v14)`.
*   Calls: `addAllocation:`, `commit`, `requestResidency`, then
    `addResidencySet:` on the context's command queue.
*   Members: the dense resident weight buffer (`ResidentGpuWeights`), the KV
    buffers and long-lived scratch. **Never** a mapped or streamed expert table:
    requesting residency on one can fault the whole mapping in.
*   Size guard: skip, and say so, when the set would pass
    `recommendedMaxWorkingSetSize`.
*   `crates/gpu/Cargo.toml` declares `objc = "0.2"`. The crate is already in
    `Cargo.lock` through `metal` 0.33, so nothing new is downloaded.
*   This adds an unsafe boundary outside the three the root rules list (ABI,
    mapping, streaming). `crates/gpu/AGENTS.md` records it and its invariants.
*   Knob `TURBOSPARK_RESIDENCY_SET=off|once|request`, default `off`. `once`
    requests residency at open; `request` also at the start of each generation.

Gate, with `tslab idle-gap`: after-gap first step within 20% of the 0.5 s value,
`decode_digest` equal, `phys_footprint` and swap unchanged, steady decode within
the null-run spread.

**Stop rule:** if no arm cuts the stall by at least half, delete the module and
record the negative. The likely reading then is GPU power state, and a heartbeat
would need a new decision. Note the limit of this test: Inkling 2's experts are
not in the set, so on that install the set holds the trunk only.

### 2. Tooling (KERN-12, KERN-13)

Neither was found on the tslab branch. `tslab profile --prefix-diff` replays the
dispatch list as prefixes and diffs the times. The oracle mode in
`crates/lab/src/kernel/gdn_delta.rs` compares each arm with an f64 recurrence,
with tolerance `max(floor, 3x the incumbent's own error)`; a perturbed arm must
fail it.

### 3. GGUF multiplies (KERN-04 and 23)

*   Bench `crates/lab/src/kernel/gguf_gemv.rs`: shapes from Qwen3-30B-A3B Q4_K_M
    attention rows, Mistral 7B Q4_K_M and Gemma UD IQ3_XXS and IQ4_NL. Arms:
    current, unit-wide loads, unroll 2 and 4, two simdgroups per row with mask
    fixup; rows 1, 2, 4 and 8. Real quantized weights, not zeros. Report GB/s
    against INT4 and a stream ceiling.
*   KERN-23, same bench: IQ3_XXS, IQ4_XS, IQ4_NL, IQ2_XXS and the routed IQ3
    phase 1, tables in constant versus threadgroup memory, rows 1 and 4. Adopt a
    variant only at 3% or more.
*   Proceed only if the current kernel is under 75% of INT4 on the same bytes and
    an arm reaches 1.25x.
*   Build as new entry points in `dequant_q4_k.metal` and `dequant_q8_0.metal`,
    with every function constant in the pipeline cache key, and the current
    kernels selectable.
*   Gate: a token's bits do not depend on rows per dispatch; parity with the
    `crates/compute` decoders; KL against the current kernel; real install.

### 4. Attention (KERN-02, KERN-03)

*   Add `tq_barrier` and 512 head_dim arms to
    `crates/lab/src/kernel/attn_decode.rs`.
*   TQ: build if it is over 5% of decode at 16k or slower than the FP16 shared-KV
    path. Pass at 1.3x on the layer kernel at 16k with KL inside the TQ gate.
*   TQ rewrite in `attention_tq.metal`: cache key holds group, simdgroups,
    head_dim, unroll, k bits and v bits. Once it passes it is the default for
    `--kv-bits`, and the barrier kernel stays behind
    `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`.
*   Gemma: build if attention is over 5% of a token at the context users run.
    Pass at 3% decode tok/s with digest and KL gates green and peak footprint
    unchanged.
*   Gemma: extend `attention_decode_gqa_supported` to 512 and raise the per-lane
    limit to 16. Gemma takes the default only after its own quality, memory and
    paired speed gates.

### 5. Everything else

| Entry | Needs | Threshold | Then |
|---|---|---|---|
| KERN-11 | a DFlash2 install | equal stream and K rows | close |
| KERN-06 | GPU-clock-under-CPU-load bench | GPU time up under 5% with one spinner | hybrid wait A/B |
| KERN-07, 16 | existing knob and bench | under 1% cost; 3% gain | record |
| KERN-08 | real K and V rows | error down at 2 and 3 bit | GPU fold |
| KERN-09, 22 | KERN-02 | per entry | design separately |
| KERN-10, 14, 15, 18, 19, 21, 25, 26, 30 | one price each | per entry | design only if cleared |
| KERN-24 | ALU probe: fp16 against fp32 FMA | fp16 clearly faster | opt-in arm, KL at or under 0.01 |
| KERN-17 | verify ladder at 9 to 32 rows | width 9-16 under 1.3x width 8 | two-tile arm |
| KERN-27 | owned by SPEC-09 | | |
| KERN-29 | a registered family | | |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: Heartbeat kernel for the idle stall

*   **Pros**: Works on macOS 14. Acts on GPU power state as well as memory.
*   **Cons**: Costs power and heat while idle.
*   **Reason for Rejection**: Rejected by author: chose a residency set through raw Objective-C messages.
    The counter-evidence stays on record: llama.cpp ships its set with a 5 ms
    heartbeat, and PolyStrata reports a set alone did not help (upstream).

### Alternative B: Residency set through objc2-metal

*   **Pros**: Typed bindings, less hand-written unsafe code.
*   **Cons**: A new dependency and a second Metal binding. An objc2 feature has broken the
    app link before.
*   **Reason for Rejection**: Rejected by author: chose raw messages.

### Alternative C: Find the cause of the stall before designing a fix

*   **Pros**: Cannot build a fix for the wrong mechanism.
*   **Cons**: Slower to a user-visible result.
*   **Reason for Rejection**: Rejected by author. The stop rule in the technical plan covers the risk.

### Alternative D: Typed error from the thread-limit guard (KERN-01)

*   **Pros**: No panic in a server process.
*   **Cons**: Every encode method would have to return a `Result`.
*   **Reason for Rejection**: Not chosen on this branch, which panics. Still an open question above.

### Alternative E: Metal 4 tensor API for prefill

*   **Pros**: Apple-maintained matrix path.
*   **Cons**: No M4 gain in two other engines.
*   **Reason for Rejection**: Closed, D44. The 9 to 24 row verify tile stays open under KERN-17.

### Alternative F: Fuse the GDN decode steps (KERN-20)

*   **Pros**: Fewer dispatches.
*   **Cons**: Estimated under 2% here at our per-dispatch cost.
*   **Reason for Rejection**: Closed by the plan, with a reopen gate of more than 2% by dispatch probe.

### Alternative G: Probe a resident dense and a mapped-expert install before building the residency set

*   **Pros**: Confirms the stall beyond one family.
*   **Cons**: Neither install is on this Mac.
*   **Reason for Rejection**: Rejected by author: build on the single Inkling 2 reading.

## Detailed Implementation Plan

Scope: technical plan sections 1 to 4. Section 5 rows are runs or later designs.
Needs turbospark#329 merged.

### Order

1.  Residency set, then its idle-gap comparison. Apply the stop rule.
2.  Prefix-difference and oracle tooling.
3.  GGUF and attention bench arms.
4.  Kernels, only for arms that won.

### Step 1: residency set

*   `crates/gpu/Cargo.toml` (Modify): `objc = "0.2"` under the macOS target.
    `Cargo.lock` gains no new package.
*   `crates/gpu/src/residency.rs` (Create): `ResidencySet::new(device)` returning
    `None` where unsupported; add, commit, request, attach to queue; detach and
    release on drop; every message inside an autorelease pool.
*   `crates/gpu/src/lib.rs`, `context/device.rs` (Modify): export; the context
    owns the set so it outlives its command buffers.
*   `crates/gpu/src/resident_metal.rs` (Modify): expose the weight buffer for
    membership.
*   `crates/runtime/src/real_forward_open.rs` (Modify): build the set at open for
    resident weights in every family; never add mapped or streamed expert
    buffers; skip when over `recommendedMaxWorkingSetSize` and print why.
*   `crates/runtime/src/families/inkling2/state.rs`, `qwen/state.rs` (Modify):
    list KV and long-lived scratch buffers. Other families add weights only
    until they are measured.
*   `crates/runtime/src/real_forward_traits.rs` (Modify): mode `request` calls
    `requestResidency` when a generation starts (`try_reuse_prefix`).
*   `crates/lab/src/knobs.rs`, `docs/ENV.md` (Modify):
    `TURBOSPARK_RESIDENCY_SET=off|once|request`, default off.
*   `crates/gpu/tests/residency.rs` (Create): construct, add, commit, drop on a
    real device; oversize request refused.
*   `crates/gpu/AGENTS.md`, `docs/LOAD_GUARD.md`, `CHANGELOG.md` (Modify): the
    unsafe boundary and its invariants; the set counts as wired memory.
*   `crates/lab/families/inkling2_loop.json` (Modify): record the comparison.

`real_forward_open.rs` and `inkling2/state.rs` have uncommitted edits in the main
checkout. Those land first.

If no mode halves the stall, delete `residency.rs`, its test, the knob and the
`objc` line, and keep only the recorded finding.

### Step 2: tooling

*   `crates/gpu/src/dispatch_profile.rs` (Modify): replay a recorded dispatch
    list truncated at each barrier group.
*   `crates/lab/src/cli.rs`, `worker.rs`, `trace.rs` (Modify):
    `profile --prefix-diff`; check the sum of differences is within 3% of GPU
    time.
*   `crates/lab/src/kernel/gdn_delta.rs` (Modify): oracle mode with an f64
    recurrence and a deliberately perturbed arm that must fail.
*   `crates/lab/skill/references/commands.md` (Modify).

### Step 3: bench arms

*   `crates/lab/src/kernel/gguf_gemv.rs` (Create), `kernel/mod.rs` (Modify):
    Q4_K, Q8_0, IQ3_XXS, IQ4_XS, IQ4_NL and IQ2_XXS arms on real quantized
    weights, rows 1, 2, 4, 8, including the KERN-23 table-memory arms.
*   `crates/lab/src/kernel/attn_decode.rs` (Modify): `tq_barrier` arm and
    head_dim 512 shapes at positions 4k, 16k, 32k, 64k.
*   `crates/gpu/tests/gemv_format_price.rs` (Modify): share shapes with the bench.

### Step 4a: GGUF kernels (current under 75% of INT4 and an arm at 1.25x)

*   `crates/gpu/src/shaders/dequant_q4_k.metal`, `dequant_q8_0.metal` (Modify):
    add the winning arm as a new entry point.
*   `crates/gpu/src/shaders/dequant_iq.metal` (Modify, only if a KERN-23 arm
    gains 3%): the winning table placement.
*   `crates/gpu/src/dequant_q4_k_gemv.rs`, `dequant_q8_0_gemv.rs` (Modify):
    select it under a switch (default off), constants in the pipeline key.
*   `crates/gpu/tests/dequant_q4_k_gemv_parity.rs`,
    `dequant_q8_0_gemv_parity.rs` (Modify): CPU decoder parity and one row versus
    many rows bit equality.

### Step 4b: attention (each only if its trigger in section 4 is met)

*   `crates/gpu/src/shaders/attention_tq.metal`, `src/attention_tq.rs` (Modify):
    shared-KV TurboQuant kernel, default for `--kv-bits` once it passes; barrier
    kernel kept behind `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`.
*   `crates/gpu/src/shaders/attention.metal`, `src/attention_decode.rs`
    (Modify): head_dim 512 and per-lane limit 16.
*   `crates/gpu/tests/attention_tq_parity.rs`,
    `attention_decode_gqa_parity.rs` (Modify): new shapes, wrapped ring.
*   `docs/SPEEDUP_PLAYBOOK.md`, `docs/TRUBOQUANT.md`, `CHANGELOG.md` (Modify).

The GGUF and Gemma kernels ship behind their switch; making one a default,
which re-freezes rows, needs your approval and that family's gates. The
TurboQuant kernel is the exception: `--kv-bits` is opt-in and no frozen row
moves, so it becomes that path's default when its gate passes.

### Verification Plan

*   **Build and tests**: the four `cargo` commands; `make swift-lib` and
    `make swift-test` for step 1, since the app links the gpu crate; the macOS 14
    path checked by unit-testing the unsupported branch.
*   **Residency success**: after-gap first step within 20% of the 0.5 s value,
    equal digest, unchanged `phys_footprint`, no swap growth, steady decode
    within the null spread.
*   **Kernel success**: KL and parity gates plus paired timing on a real install.
    TurboQuant: 1.3x on the layer kernel at 16k. Gemma: 3% decode tok/s.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| KERN-01 | Central pipeline thread-limit guard on every dispatch | DO-NOW | built on this branch |
| KERN-02 | TurboQuant decode attention: GQA-shared, barrier-free, simdgroup-stripe rewrite | DO-NOW | waits on decode gate |
| KERN-03 | head_dim 512 GQA-shared decode attention (Gemma 4) | DO-NOW | waits on decode gate |
| KERN-04 | GGUF K-quant / Q8_0 / IQ decode GEMV: first measure, then wide-unit kernels | DO-NOW | priced or settled, not built |
| KERN-05 | Residency set and idle-gap probe (GPU allocation eviction, cold-device pass) | DO-NOW | probe built and run once in #329: stall found |
| KERN-06 | Spin-poll on command-buffer completion versus sleep (settle with a paired A/B including a hybrid) | CONTESTED | needs an install not on this Mac |
| KERN-07 | Price precise (safe) math for text decode and the GDN gate transcendentals | DO-NOW | needs an install not on this Mac |
| KERN-08 | TurboQuant norm-correction fold, K/V split and boundary-layer sweep | DO-NOW | needs an install not on this Mac |
| KERN-09 | `--kv-bits` blocks batched prefill and speculative verify: two-source prefill and multi-row quantized attention | QUEUE | queued, not started |
| KERN-10 | Windowed, sink-aware multi-row flash attention for Flint/LFM3 prompt batches | NEEDS-DATA | needs data, not started |
| KERN-11 | DFlash2 context-KV write: batch the per-row norm and rope dispatches | DO-NOW | built, not run on a DFlash2 install |
| KERN-12 | Prefix-difference profiling and function-constant probes for `tslab` | DO-NOW | listed under #329 in the notes; no code found there |
| KERN-13 | Numerical-oracle harness for kernel changes (FP64 reference, nonzero inputs, canary) | DO-NOW | listed under #329 in the notes; no code found there |
| KERN-14 | Command-buffer submission path: unretained references, chunked commit, replayable decode segments | NEEDS-DATA | needs data, not started |
| KERN-15 | Automatic memory-range barrier tracking and graph reorder for the concurrent encoder | NEEDS-DATA | needs data, not started |
| KERN-16 | Attention decode launch geometry sweep and tuner anti-drift procedure | DO-NOW | needs an install not on this Mac |
| KERN-17 | Few-row MMA: 9-24 row verify tile, in-place B loads, per-shape crossover table | QUEUE | waits on decode gate |
| KERN-18 | GDN prefill: re-price share for MoE installs; column-owner staged scan variants | NEEDS-DATA | needs data, not started |
| KERN-19 | Sixteen-bit GDN recurrent state (fp16/bf16, position-keyed stochastic rounding) | NEEDS-DATA | needs data, not started |
| KERN-20 | GDN decode and verify restructurings: fused prework/gnorm, ReplaySSM, snapshot copy elision (priced, decline) | DECLINE | declined |
| KERN-21 | Prefill attention share versus context length, work cap, and mask block map | NEEDS-DATA | needs data, not started |
| KERN-22 | Cheaper-dequant KV formats (affine8, K-only int8, UltraQuant-style FP4) alongside TurboQuant | QUEUE | queued, not started |
| KERN-23 | IQ codebook tables: constant versus threadgroup memory (audits contradict) | CONTESTED | contested, not settled |
| KERN-24 | fp16 accumulation window for K-quant/IQ GEMV (opt-in, quality-costing) | NEEDS-DATA | waits on decode gate |
| KERN-25 | qwen4_exp QSA kernels: O(N^2) top-k, per-head-barrier scoring, indexed attention without GQA sharing | NEEDS-DATA | needs data, not started |
| KERN-26 | Dispatch-count fusion bundle (qk-norm+rope+KV write, sandwich norm, add+RMSNorm, sigmoid-gate, MTP pre-FC norms, HC inject+norm, Inkling conv_mix) | NEEDS-DATA | needs data, not started |
| KERN-27 | DFlash2 candidate selector on the GPU | QUEUE | needs an install not on this Mac |
| KERN-28 | Metal 4 tensor API (`matmul2d`, MPP) on M4 Max | DECLINE | declined |
| KERN-29 | Mamba-2 SSD chunked scan and KDA recurrence (family-conditional) | QUEUE | queued, not started |
| KERN-30 | Chunked no-copy weight wrap beyond `maxBufferLength`; MTP prompt rows on a second queue; CPU matrix-unit co-execution | NEEDS-DATA | needs data, not started |
