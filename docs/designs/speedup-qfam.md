# Quantization, model families and media (QFAM)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 31 QFAM entries: quantization formats and installer
quality, new model families, and a few media items.

These are three different kinds of work. The family and tower intakes are
separate projects, each with its own Phase 0 document, mapping, kernels and
gates per `docs/NEW_MODEL.md`. This design orders them and sets entry criteria.
It does not design each family.

State on this branch: nothing built. QFAM-02 was priced: the 2-bit g128 multiply
reads weights at 0.48 to 0.62 of the INT4 rate. Three entries are declined, two
contested.

## The Problem

*   **There is no way to compare two installs.** Every quant idea is judged by
    KL at equal bytes, and no workflow does that with paired uncertainty. The
    tooling is in turbospark#329.
*   **2-bit decode is kernel bound.** Ternary-Bonsai-27B runs at 12.5 to 13.9
    tok/s on about 100 GB/s of a 546 GB/s line.
*   **The obvious 2-bit fix was tried and did nothing.** Wider packed loads of
    `x` measured the same. A gain needs a different lane mapping, which changes
    rounding, so it waits for the teacher-forced decode gate.
*   **The affine installer likely leaves quality unused** compared with
    imatrix GGUF, with no format change needed to try.
*   **Wanted families that fit 36 GB are not registered:** `lfm2_moe` and
    `mistral3` first.

## Goals

*   Use the `tslab quant-ab` comparison from turbospark#329 (KL, top-1,
    perplexity ratio with paired standard error, bytes). No quant item ships
    without it.
*   Ship a faster 2-bit kernel only if it reaches about 40 tok/s equivalent on
    the real install and passes KL and digest checks. If no arm does, record it.
*   Write Phase 0 documents for `lfm2_moe` and `mistral3` before any code.
*   Run the two cheap tie-breakers: drafter precision (QFAM-09, owned by
    SPEC-17) and the entropy census (QFAM-10, owned by MOEM-17).

## Non-Goals

*   Families that do not fit 36 GB (QFAM-30).
*   3, 5 and 6-bit affine widths (QFAM-28) and INT8-activation prefill
    (QFAM-29).
*   A new rotated-weight format before a CPU error bench justifies it
    (QFAM-24).
*   Extending any family's gate or default by analogy to a similar family.
*   A manifest schema change without the author's approval (QFAM-11).

## Open Questions

*   **Is there a demand signal for the cheap llama-flow families** (QFAM-16)?
    Without one they stay queued.
*   **Does the app or server want `/v1/rerank`** (QFAM-17)?
*   **Which reference machine confirms the 2-bit gap?** The entry asks for a
    local `mlx-lm` run on the same bytes first, and the install is not on disk.
*   **Duplicates owned elsewhere:** QFAM-07 to MOEM-14, QFAM-09 to SPEC-17,
    QFAM-10 to MOEM-17, QFAM-18 to SERV-10, QFAM-22 to MOEM-16.

## Critical User Journeys (CUJs)

### CUJ 1: maintainer judges a quantization change

*   **Given**: a base install, a candidate at the same bytes and a reference.
*   **When**: `quant_ab` runs.
*   **Then**: it prints a pass or fail with the uncertainty, and the bound lives
    in `crates/lab/src/gates.rs` where an experiment cannot edit it.

### CUJ 2: user installs a new family

*   **Given**: a family with a finished Phase 0 document and passing gates.
*   **When**: the user installs it from the catalog.
*   **Then**: it runs through every layer (CLI, server, FFI, app) and matches the
    reference engine within the recorded KL bound.

## Technical Plan (Architecture)

Four independent tracks. Only the first two are designed here.

```text
A 2-bit kernel     bench arms --> real install --> KL + decode gate
B quant quality    quant_ab (#329) --> weighted rounding --> bit plans
C family intake    Phase 0 document --> separate design per family
D media and misc   one design each, when scheduled
```

Preconditions: turbospark#329 merged. Runnable on this Mac today: track A, with
a Ternary-Bonsai-27B install (about 7.6 GB, tight on 13 GiB free), and the
Phase 0 documents.

### A. 2-bit multiply (QFAM-02)

`dequant_int2_gemv_simd` (`crates/gpu/src/shaders/dequant_2bit.metal`) uses one
simdgroup per row and one byte per lane per step.

*   Confirm the gap first with an `mlx-lm` run on the same bytes.
*   New bench `crates/lab/src/kernel/int2_matmul.rs`. Wider packed loads of `x`
    alone are already measured as no gain. Arms: a different lane mapping, group
    scale and bias hoisted out of the byte loop, 2 and 4 rows per simdgroup.
    Then rows 2, 4, 8 and 16 against the batched path.
*   The accumulation order changes, so output is not bit identical: gate by KL
    and the teacher-forced decode gate, and keep the rule that a token's bits do
    not depend on rows per dispatch.
*   Pass: about 40 tok/s equivalent on the real install. The 1-bit kernel gets
    its own gate later.

### B. Installer quality

*   `tslab quant-ab` is built in #329 and has not run on a pair of installs. Its
    perplexity uses the reference's own greedy ids, so add a held-out
    multilingual and code slice before it judges any calibration.
*   Weighted rounding (QFAM-05): a CPU error bench, then an **opt-in** installer
    mode in `crates/repack/src/quantize_on_install.rs`. Byte parity with
    `mx.quantize` is lost by design, so parity-gated families never change
    silently. Pass: KL improvement larger than two paired standard errors.
*   QFAM-06 (statistics tap) only if QFAM-05 wins. QFAM-11 and QFAM-12 follow,
    and QFAM-11 needs approval for the manifest change.

### C. Family intake

A Phase 0 document records, from the real config and tensor headers: layer
pattern, shapes, every constant that can be silently wrong (rope pairing, norm
placement, attention scale), the reference engine on the same bytes, memory
estimate on 36 GB, license, and the list of layers to touch (enum, persisted
string, model-io, runtime, FFI, Swift, catalog, CLI, server, docs, tests).

| Order | Family | Reuses | Main risk |
|---|---|---|---|
| 1 | `lfm2_moe` (QFAM-03) | LFM3 convolution, Flint router, INT4 routed pair | no shared expert mode |
| 2 | `mistral3` (QFAM-04) | llama flow | yarn scaling and attention temperature |
| later | OLMoE, ERNIE (13) | MoE flow | router variants |
| later | GLM-4.7-Flash (14) | deepseek2 flow | needs multi-row MLA prefill first |
| on demand | 16, 17 | llama or Qwen3 flows | wrong constants decode fluently |
| blocked | Gemma 3 vision (15) | Gemma 4 tower code | linear rope scaling refused for 4B and up |
| census first | Gemma E-series (20), Nemotron-H (21) | | new kernels or state |

New documents: `docs/LFM2MOE_PHASE0.md`, `docs/MISTRAL3_PHASE0.md`.

### D. Everything else

| Entry | Needs | Then |
|---|---|---|
| QFAM-08 | baseline decode row, transform bench | drafter on folded trunk, after track A |
| QFAM-19 | two-seed run in the Swift pipeline | cache text encoding; identical PNG per seed |
| QFAM-25 | one tensor conversion test | dequantize at install |
| QFAM-27 | boundary error measurement | pause segmentation first |
| QFAM-23, 24, 26, 31 | one CPU or A/B price each | design only if cleared |
| QFAM-07, 09, 10, 18, 22 | owned elsewhere | |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: Speed up the 2-bit kernel with wider packed loads only

*   **Pros**: Bit identical, small change.
*   **Cons**: Measured 110 to 117 GB/s either way.
*   **Reason for Rejection**: Closed by measurement on this branch.

### Alternative B: Add 3, 5 and 6-bit affine widths (QFAM-28)

*   **Pros**: Finer size and quality steps.
*   **Cons**: New kernels on every path. Upstream found 6-bit no faster than 8-bit.
*   **Reason for Rejection**: Closed by the plan unless `quant-ab` shows a gap uniform 4-bit cannot close.

### Alternative C: INT8-activation prefill (QFAM-29)

*   **Pros**: Large upstream prefill gains on M5.
*   **Cons**: This host has no INT8 matrix units.
*   **Reason for Rejection**: Closed, D45. Revisit on an M5 bench.

### Alternative D: Design a rotated weight format now (QFAM-24)

*   **Pros**: Upstream quality gains at 2 and 3 bit.
*   **Cons**: New format and manifest scheme for widths we mostly cannot install.
*   **Reason for Rejection**: Not chosen: one CPU error bench decides first.

### Alternative E: Serve FP8 releases directly as mxfp8 (QFAM-25)

*   **Pros**: Keeps the source bytes.
*   **Cons**: Needs a dense mxfp8 multiply path.
*   **Reason for Rejection**: Not chosen: dequantize at install, then quantize.

### Alternative F: Design all fitting families together

*   **Pros**: One planning pass.
*   **Cons**: Each family has its own silently wrong constants and its own gates.
*   **Reason for Rejection**: Not chosen: one Phase 0 document per family, in order.

### Alternative G: Require an equal digest for the 2-bit kernel, as the source plan states

*   **Pros**: No frozen row moves.
*   **Cons**: A new lane mapping changes rounding, so no arm is likely to pass.
*   **Reason for Rejection**: Rejected by author: kept the KL and teacher-forced gate.

## Additional Resources

*   [SPEEDUP_PLAYBOOK.md](../SPEEDUP_PLAYBOOK.md): the first pass over all entries
    (2026-11-26) and the prices measured in it.
*   `SPEEDUP-IMPROVE.md`: the source plan with the full text of each entry. A
    working file kept outside the repository.
*   turbospark#329 (lab tooling), merged into `main` on 2026-11-26 as these
    designs were saved, and turbospark#330 (first pass), still open then. Where
    the text says "needs turbospark#329 merged", that is now met; its other
    mentions of the branch describe the same code before the merge.
*   [speedup-spec.md](speedup-spec.md): speculative decoding
*   [speedup-moek.md](speedup-moek.md): MoE compute
*   [speedup-moem.md](speedup-moem.md): MoE streaming and memory
*   [speedup-kern.md](speedup-kern.md): kernels and host path
*   [speedup-serv.md](speedup-serv.md): serving, caching and prefill

## Detailed Implementation Plan

Scope: tracks A, B (first two items) and C's two Phase 0 documents. Everything
else needs its own design.

### Order

1.  Confirm the 2-bit gap with `mlx-lm`, then bench, then kernel.
2.  `quant-ab` corpus and first run, then weighted rounding.
3.  Phase 0 documents (no code, any time).

### Step 1: 2-bit multiply

*   `crates/lab/src/kernel/int2_matmul.rs` (Create), `kernel/mod.rs` (Modify):
    shapes N in {5120, 17408, 24576}, K in {5120, 17408}; arms for the shipped
    kernel, per-group scale hoisting, 2 and 4 rows per simdgroup, and an
    alternative lane mapping; rows 1, 2, 4, 8, 16.
*   `crates/gpu/src/shaders/dequant_2bit.metal` (Modify, only for a winning arm):
    new entry point, shipped kernel kept.
*   `crates/gpu/src/dequant_2bit_gemv.rs`, `dequant_2bit_gemm_batch.rs`
    (Modify): select it under `TURBOSPARK_INT2_GEMV`, default off, constants in
    the pipeline key.
*   `crates/gpu/tests/dequant_2bit_gemv_parity.rs`,
    `dequant_2bit_gemm_parity.rs` (Modify): tolerance parity and row-count
    independence.
*   `crates/lab/src/knobs.rs`, `docs/ENV.md`, `docs/MLX_KERNELS.md`,
    `CHANGELOG.md` (Modify).

Default on, which re-freezes rows, needs your approval.

### Step 2: quantization quality

*   `crates/lab/src/workload.rs` (Modify): held-out multilingual and code slice
    for `quant-ab`.
*   `crates/lab/families/qwen3.json` (Modify): record the first install pair run.
*   `crates/repack/tests/quant_err_probe.rs` (Create): CPU error of weighted
    versus plain rounding on one real layer.
*   `crates/repack/src/quantize_on_install.rs` (Modify, only if the probe and a
    `quant-ab` run both win): opt-in weighted mode; default output stays byte
    equal to `mx.quantize`.
*   `crates/cli/src/bin/model.rs`, `crates/cli/src/bin/model_cmd/mod.rs`
    (Modify): the opt-in flag beside `--quantize`.
*   `crates/catalog` (no change): no catalog row uses the mode.
*   `docs/QUANTIZE.md`, `CHANGELOG.md` (Modify).

The weighted mode needs activation statistics. Until QFAM-06 exists, it reads a
GGUF imatrix, and stops with an error where tensor names do not map.

### Step 3: Phase 0 documents

*   `docs/LFM2MOE_PHASE0.md` (Create).
*   `docs/MISTRAL3_PHASE0.md` (Create).
*   `docs/MODEL_COVERAGE.md` (Modify): link them, and fix the stale `gemma2`
    line after checking `arch_registry.rs`.

Each document holds the items listed in technical plan section C and ends with a
go or no-go.

### Verification Plan

*   **Build and tests**: the four `cargo` commands.
*   **Kernel success**: about 40 tok/s equivalent on a real Ternary-Bonsai-27B
    install, KL within the family gate, teacher-forced decode gate passes.
*   **Quant success**: KL improvement over two paired standard errors on both the
    frozen corpus and the held-out slice. Otherwise record it as declined.
*   **Phase 0 success**: every constant in the document is read from a real
    config or tensor header, with its source.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| QFAM-01 | Install-vs-install quality harness (KL at equal bytes, paired uncertainty) | DO-NOW | built in #329, not run on installs |
| QFAM-02 | 2-bit g128 decode kernel is far below the bandwidth line | DO-NOW | priced or settled, not built |
| QFAM-03 | LFM2.5-24B-A2B (`lfm2_moe`) intake | DO-NOW | intake project, not started |
| QFAM-04 | mistral3 (Mistral-Small-3.x 24B, Devstral-Small-2, Ministral-3) | DO-NOW | intake project, not started |
| QFAM-05 | Importance-weighted affine rounding for the MLX affine installer (offline prototype first) | QUEUE | queued, not started |
| QFAM-06 | In-engine imatrix collection tap | QUEUE | queued, not started |
| QFAM-07 | Sudo-free page-cache eviction via msync(MS_INVALIDATE), and install-walk memory discipline | DO-NOW | eviction built in #329; install walks not wired |
| QFAM-08 | Hadamard-folded installs: baseline row, batched verify, and drafter pairing (Bonsai-2 follow-up) | QUEUE | queued, not started |
| QFAM-09 | Drafter and MTP head precision (contradiction: OMLX 10.10 vs RAPID 7.3 and 8.9) | CONTESTED | contested, not settled |
| QFAM-10 | Lossless rANS or entropy coding of streamed expert blobs (CONTESTED across audits) | CONTESTED | contested, not settled |
| QFAM-11 | Sensitivity-driven bit plan and protection rules (MLX affine path) | QUEUE | queued, not started |
| QFAM-12 | GGUF target-bpw / target-size type selection, role floors, quantize dry-run | QUEUE | queued, not started |
| QFAM-13 | OLMoE-1B-7B and ERNIE-4.5-21B-A3B (small real-MoE families, parameterized router) | QUEUE | intake project, not started |
| QFAM-14 | GLM-4.7-Flash (`glm4_moe_lite`) via the deepseek2 flow, gated by T-row MLA prefill | QUEUE | intake project, not started |
| QFAM-15 | Gemma 3 vision (SigLIP-896, 4x4 pool, non-causal image span) | QUEUE | intake project, not started |
| QFAM-16 | Cheap llama-flow families: olmo2, glm4, smollm3, exaone4, seed-oss, MiniCPM5, K2 Horizon | QUEUE | intake project, not started |
| QFAM-17 | Reranker endpoint (Qwen3-Reranker) and decoder embedders (Qwen3-Embedding) | QUEUE | intake project, not started |
| QFAM-18 | Vision feature cache and image-aware prefix reuse | QUEUE | queued, not started |
| QFAM-19 | Qwen-Image text-embedding (and prefix K/V) cache across seeds | QUEUE | queued, not started |
| QFAM-20 | Gemma 4 E2B / E4B intake (per-layer embeddings, shared-KV) | NEEDS-DATA | intake project, not started |
| QFAM-21 | Nemotron-H (Lightning/Nano 30B-A3B) via a Mamba2 state type | NEEDS-DATA | intake project, not started |
| QFAM-22 | Router-usage-banded expert bits (and size-class slots) | NEEDS-DATA | needs data, not started |
| QFAM-23 | Output-error code refinement and per-expert Gram (GPTQ-like) for the affine path | NEEDS-DATA | needs data, not started |
| QFAM-24 | Our own rotated-weight format (oQh / row-scale Hadamard) at 2-3 bit, MoE folded | NEEDS-DATA | needs data, not started |
| QFAM-25 | FP8 (E4M3 + UE8M0) source intake and lm_head INT8 option | QUEUE | queued, not started |
| QFAM-26 | Embeddings: Metal path and length-sorted token-budget batching | NEEDS-DATA | needs data, not started |
| QFAM-27 | Streaming STT: pause-segmented wrapper and Whisper AlignAtt, Voxtral realtime | QUEUE | queued, not started |
| QFAM-28 | Q6 and 3/5/6-bit affine widths for the MLX path | DECLINE | declined |
| QFAM-29 | INT8-activation (A8) prefill for Q4/Q5/Q8 affine weights | DECLINE | declined |
| QFAM-30 | Decline list: families that do not fit 36 GB | DECLINE | declined |
| QFAM-31 | Image-weight precision A/B (bf16 vs q4/q8) to fill the unmeasured fp16 row | NEEDS-DATA | needs data, not started |

--------------------------------------------------------------------------------

*Drafted with EGM*
