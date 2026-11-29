# MoE compute: router, expert kernels, verify windows, prefill (MOEK)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 14 MOEK entries: the GPU and host work of a
mixture-of-experts (MoE) layer, apart from reading experts from disk.

One structural fact drives the area. On Qwen, Gemma 4, Flint, qwen4_exp,
gptoss and llama MoE, every MoE layer submits a command buffer, waits, ranks
the router logits on the host, binds the expert pointers, and submits a second
command buffer. This happens even when all experts are resident. Inkling 2
resident is the exception: it ranks on the GPU in one command buffer.

State on this branch: nothing built. Eight entries are blocked on tooling, the
decode gate, an install or another session's files. Four need data first, one
is queued, and one is declined (MOEK-14).

## The Problem

*   **The host round trip has never been priced on our main MoE family.** The
    only measurement is Gemma 4 at 32 slots, about 17% of a token across encode
    plus readback, scheduling gap and bind. There is no Qwen 3.6 number.
*   **The fix has a recorded objection.** `docs/KAPITSA_KERNELS.md` row 11
    declined GPU routing because `fast::exp` and host `exp` can round routing
    weights differently and break frozen digests.
*   **Five entries cannot be judged with the current bench.** `moe_routed` uses
    a uniform expert union, which the lab itself calls an upper bound.
*   **Router quality on Flint and qwen4_exp is owed.** The router is forced to
    INT8 from BF16. On Flint the top-6 set agrees 97.27%, and the effect on
    output was not measured.

Expected gains are small. Our history is 340 of 1900 dispatches removed for
2.8% (OMLX 1.1 note), so the plan expects 3 to 10% from the largest item, not
the 20% an audit suggests.

## Goals

*   Measure the per-layer host sync on resident Qwen MoE decode (MOEK-01).
    Above 8% of token time promotes the GPU router. Under 4% declines it.
*   If promoted: a GPU router that gives a bit-equal `decode_digest` on mapped
    residency and at least 3% decode tok/s, with route-rank reduction order
    unchanged.
*   Sweep the routed-expert tile sizes on M4 Max (MOEK-03). Adopt a size only
    at 2% decode or more with an equal digest; otherwise record a negative row.
*   Give `moe_routed` real routes and a rows-per-expert axis (MOEK-04).
*   Report the INT8 router flip rate on Flint per layer (MOEK-08).

## Non-Goals

*   Streamed expert caching and disk reads. See the MOEM design.
*   GPU routing for streamed installs: the host must still read experts from
    disk.
*   Folding the shared expert into the routed kernels (MOEK-14, measured
    slower in `docs/MLX_SERVE_KERNELS.md`).
*   Threadgroup staging of activations, already closed in
    `docs/BATCHED_PREFILL.md`.
*   Any default that drops experts. MOEK-07 is lossy and stays opt-in.

## Open Questions

*   **MOEK-01 needs Qwen3.6-35B-A3B (about 18 GB).** The data volume has 13 GiB
    free and no external drive is mounted. Which space is freed, or which drive
    holds it?
*   **Does MOEK-13 wait?** It is an Inkling 2 item, and the main checkout holds
    uncommitted Inkling 2 changes from another session.
*   **Shared duplicate:** MOEK-10 and SERV-25 are the same last-layer crop. This
    document owns it.

## Critical User Journeys (CUJs)

### CUJ 1: maintainer decides on GPU routing

*   **Given**: a mapped Qwen3.6-35B-A3B install and the tslab sync-tax line.
*   **When**: one profile run is taken on a quiet AC host.
*   **Then**: the number falls above 8%, below 4%, or between, and the document
    states what happens in each case before the run.

### CUJ 2: user runs a resident MoE chat

*   **Given**: all experts resident.
*   **When**: the user decodes a long reply.
*   **Then**: any shipped change gives the same tokens as before and a higher
    measured tok/s.

## Technical Plan (Architecture)

Order: price the host round trip, then decide on GPU routing. The tile sweep and
router precision check are independent.

```text
Today, per MoE layer (mapped residency):
  CB1: attention + router GEMV --> wait --> host top-k, softmax, bind
  CB2: routed experts --> reduce

Target (only if MOEK-01 clears 8% and exp parity holds):
  one CB: attention + router GEMV --> GPU top-k (writes ids, weights)
          --> routed experts indexed by id --> reduce
```

Preconditions: turbospark#329 merged (decode gate, route trace, real routes in
`moe_routed`); a Qwen MoE install of about 18 GB, which does not fit today.

### 1. Price the sync (MOEK-01)

Add a `sync_tax` line to `tslab profile`: per layer,
`(GPU wait - CB1 busy) + router time + bind time`, as a share of the token. The
phase counters already exist (`crates/lab/src/phases.rs`,
`crates/runtime/src/families/qwen/produce.rs`). One run on a quiet AC host.

| Result | Action |
|---|---|
| Over 8% | build section 2 |
| Under 4% | decline MOEK-02, then consider MOEK-09 not worth running |
| 4% to 8% | author decides with the number in hand |

### 2. GPU router (MOEK-02), conditional

**Step A, parity, before any engine change.** Capture router logits
(`TURBOSPARK_ROUTER_LOGITS_LAYER`). Run a selector based on
`router_topk_select_k8` (`crates/gpu/src/shaders/moe.metal`) with
`precise::exp` or a matched polynomial in place of `fast::exp`. Compare ids and
f16 weights bit for bit with `router_topk_gemma4`
(`crates/runtime/src/real_forward_dispatch.rs`).

*   If any weight or id differs and cannot be fixed, **MOEK-02 is dropped**
    (author decision, 2026-11-26). No re-freeze and no second path.
*   Canaries: all-equal logits, exact ties (lowest index wins), NaN, +Inf. The
    host sorts with `total_cmp`, which ranks a positive NaN first, and the
    serial kernel leaves ids at 0 on an all-NaN row. The kernel therefore sets a
    non-finite flag, and a flagged token fails the request with a typed error.

**Step B, bench.** A `decode_chain` arm group in `moe_routed`: (a) host rank
with two command buffers, as today; (b) GPU router and indexed pair in one; (c)
b plus the residual add in the phase 2 epilogue. A selector canary run covers
NaN, +Inf, all-equal and exact ties. If (b) is not faster than (a), stop and
ask before wiring the engine.

**Step C, encode.** The selector writes a `sel` buffer of ids and weights. New
indexed variants of the two routed kernels read the expert id from `sel` and
find the weights at a uniform stride from `expert_offset`, the shape Inkling 2
already uses (`crates/gpu/src/shaders/moe_inkling2.metal`). Dispatches stay
separate with ordinary encoder barriers. No last-threadgroup fusion in the first
version, so no `coherent(device)` hazard.

Files: `crates/gpu/src/moe_decode.rs` and its shaders,
`crates/runtime/src/families/qwen/moe.rs` and `produce.rs`,
`crates/lab/src/knobs.rs` (`TURBOSPARK_QWEN_GPU_ROUTER`).

Scope of the first version: qwen35 and qwen3_6 MoE, mapped residency, plain
decode. Streamed installs keep the host path, because the host must read the
experts. Verify rows and prefill are unchanged. Other families each need their
own gates.

Router trace and expert census still need the ids: read `sel` after completion,
only when tracing is on.

Gate: equal `decode_digest`, a 10k-iteration stale-read stress run,
`mtp_generation_gate`, memory oracle, and at least 3% decode tok/s.

### 3. Tile sweep (MOEK-03)

turbospark#329 has the no-harm-per-bucket rule but no arms for rows per
simdgroup in `crates/lab/src/kernel/moe_routed.rs`. Add arms for 1, 2 and 4 rows
and threadgroup widths 64, 128 and 256, for each of the two routed phases.
Adopt at 2% decode with an equal digest, measured on the mapped qwen36 install
and on Gemma 4 26B-A4B.

### 4. Router precision (MOEK-08)

Offline script over a router dump: INT8, BF16 weights with f32 accumulation, and
f32. Report flips and the k versus k+1 margin per layer. A kernel knob follows
only if flips exceed 1% of tokens and KL moves.

### 5. Everything else

| Entry | Needs | Threshold | Then |
|---|---|---|---|
| MOEK-04 | real captures (tool built in #329) | none | feeds 05, 06, 07, 11 |
| MOEK-05 | `moe_grouped` bench on real routes | compute bound and a bench win | KL probe, then A/B |
| MOEK-06 | verify cost ladder on a routed family | after 02 and 03 | re-price depth |
| MOEK-07 | offline replay with gate weights | under 3% dropped mass at 20% removed | opt-in knob only |
| MOEK-09 | MOEK-01 result | only if 02 is declined | shared expert on its own CB |
| MOEK-10 | prefill A/B | 1.5% at 2048 tokens, equal digest | few-line change or decline |
| MOEK-11, 12, 13 | one bench or sweep each | per entry | record |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: GPU router as default under the KL bound

*   **Pros**: Ships the gain even without bit parity.
*   **Cons**: Changes greedy output on near ties and re-freezes digests.
*   **Reason for Rejection**: Rejected by author: chose to drop MOEK-02 when parity cannot be reached.

### Alternative B: GPU router behind an opt-in switch

*   **Pros**: Keeps the default output unchanged.
*   **Cons**: Two paths to maintain for the same install, with few users on one of them.
*   **Reason for Rejection**: Rejected by author: chose to drop MOEK-02 when parity cannot be reached.

### Alternative C: Hide host routing behind the shared expert (MOEK-09)

*   **Pros**: Small change on an existing seam, no arithmetic change.
*   **Cons**: The gain is capped by the shorter of the two spans, and the round trip
    stays.
*   **Reason for Rejection**: Not chosen as the first design. It is the remaining option if MOEK-01 shows a
    tax and MOEK-02 is dropped.

### Alternative D: Fold the shared expert into the routed kernels (MOEK-14)

*   **Pros**: Fewer dispatches.
*   **Cons**: Measured slower here: the separate chain overlaps the router.
*   **Reason for Rejection**: Closed (`docs/MLX_SERVE_KERNELS.md`).

### Alternative E: Fuse top-k into the last router threadgroup

*   **Pros**: One dispatch fewer per layer.
*   **Cons**: Upstream got under 1%, and stale routing logits on M1 Max.
*   **Reason for Rejection**: Closed, D28. The design keeps separate dispatches with barriers.

### Alternative F: Prune experts ahead of time

*   **Pros**: Removes expert bytes entirely.
*   **Cons**: Quality damage far above the detection floor.
*   **Reason for Rejection**: Closed, D4 (`docs/EXPERT_ROUTING.md`).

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
*   [speedup-moem.md](speedup-moem.md): MoE streaming and memory
*   [speedup-kern.md](speedup-kern.md): kernels and host path
*   [speedup-serv.md](speedup-serv.md): serving, caching and prefill
*   [speedup-qfam.md](speedup-qfam.md): quantization, families and media

## Detailed Implementation Plan

Scope: technical plan sections 1 to 4. Section 5 rows are runs or later designs.
Needs turbospark#329 merged and a Qwen MoE install (about 18 GB).

### Order

1.  Sync-tax line, one profile run, decide by the table in section 1.
2.  Parity harness. Any unfixable mismatch drops MOEK-02 here.
3.  GPU router behind its switch, then its gate.
4.  Tile arms and the router precision script, in any order.

### Step 1: price the sync

*   `crates/lab/src/phases.rs` (Modify): derive `sync_tax` per layer from the
    existing CB1 busy, wait, router and bind counters.
*   `crates/lab/src/report.rs`, `crates/lab/src/report_md.rs` (Modify): print it
    as a share of the token.
*   `crates/runtime/src/families/qwen/produce.rs` (Modify): only if the wait
    wall time is not already recorded separately from GPU busy time.
*   `crates/lab/families/qwen36.json` (Modify): record the number and the
    decision.

### Step 2: parity

*   `crates/gpu/src/shaders/moe.metal` (Modify): selector variant of
    `router_topk_select_k8` using `precise::exp`, writing ids, weights and a
    non-finite flag. The vendored kernels stay as they are.
*   `crates/gpu/src/moe_router_select.rs` (Create), `crates/gpu/src/lib.rs`
    (Modify): host wrapper and export.
*   `crates/gpu/tests/moe_router_select_parity.rs` (Create): ids and f16 weights
    bit equal to the host rule on captured logits plus the four canaries. The
    host rule is restated in the test from `router_topk_gemma4`.

### Step 2b: bench the chain (only if step 2 is exact)

*   `crates/gpu/src/shaders/moe.metal` (Modify): indexed variants of the routed
    phase 1 and phase 2 kernels that read the expert id from `sel`.
*   `crates/gpu/src/moe_router_select.rs` (Modify): encode them.
*   `crates/lab/src/kernel/moe_routed.rs` (Modify): `decode_chain` arms a, b, c
    and a selector canary run (NaN, +Inf, all-equal, exact ties).
*   `crates/lab/skill/references/commands.md` (Modify).

### Step 3: GPU router (only if step 2b arm b beats arm a)

*   `crates/gpu/src/moe_decode.rs` (Modify): encode selector and indexed pair;
    pipeline keys carry top-k and expert stride constants.
*   `crates/runtime/src/families/qwen/moe.rs`,
    `crates/runtime/src/families/qwen/produce.rs`,
    `crates/runtime/src/families/qwen/state.rs`
    (Modify): single command buffer per layer when the switch is on and
    residency is mapped; allocate `sel`; read it back only when tracing. A set
    non-finite flag **fails the request with a typed runtime error** (the host
    path would also fail, at sampling).
*   `crates/lab/src/knobs.rs` (Modify): `TURBOSPARK_QWEN_GPU_ROUTER`, families
    qwen35 and qwen3_6, default off.
*   `crates/runtime/tests/real_forward_qwen3moe.rs` (Modify): digest equality
    switch off and on, and a 10000-token stale-read run (ignored by default).
*   `docs/ENV.md`, `docs/KAPITSA_KERNELS.md` (row 11), `CHANGELOG.md`,
    `crates/gpu/AGENTS.md` (Modify): the switch, why the row changed, the parity
    rule.

Turning the default on is a separate change after the gate passes.

### Step 4: sweeps and precision

*   `crates/lab/src/kernel/moe_routed.rs` (Modify): rows-per-simdgroup 1, 2, 4
    and threadgroup width 64, 128, 256 arms for each routed phase, output hash
    compared with the shipped arm.
*   `crates/gpu/src/shaders/moe.metal` (Modify): function constants those arms
    need; the shipped values remain the default.
*   `scripts/flint_router_precision.py` (Create): flip rate and margin per layer
    for INT8, BF16 with f32 accumulation and f32, from a router dump.
*   `docs/FLINT.md` (Modify): record the result against the owed quality note.
*   `crates/lab/families/gemma4.json` (Modify): the Gemma 4 26B-A4B tile A/B.

### Verification Plan

*   **Build and tests**: the four `cargo` commands; the parity test on real
    Metal.
*   **Gate**: equal `decode_digest`, stale-read run, `mtp_generation_gate`
    (needs a drafter install), `qwen3moe_memory_oracle` and the qwen36 memory
    oracle.
*   **Success**: paired AC `tslab ab` of at least 3% decode on mapped
    Qwen3.6-35B-A3B. Below that, remove the engine change and record it.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| MOEK-01 | Price the per-layer host router sync on resident Qwen MoE decode | DO-NOW | needs an install not on this Mac |
| MOEK-02 | GPU router top-k plus expert-indexed routed pair for mapped residency (kills the per-layer host round trip) | CONTESTED | waits on decode gate |
| MOEK-03 | Per-chip tile sweep for routed-expert decode kernels (rows per simdgroup, threadgroup size) | DO-NOW | no-harm rule in #329; new tile arms not found |
| MOEK-04 | `moe_routed` bench fidelity: real routes, rows-per-expert axis, gate-weight capture | DO-NOW | built in #329, not run on a real capture |
| MOEK-05 | Expert-sorted grouped GEMM for MoE prefill (productionize Kapitsa item 8) | NEEDS-DATA | needs data, not started |
| MOEK-06 | MoE verify window: union cap, per-row router GEMV, and verify cost curve | QUEUE | queued, not started |
| MOEK-07 | Expert reduction as compute policy: top-k cut, tail-rank skip, cumulative-mass prune (lossy, opt-in) | NEEDS-DATA | needs data, not started |
| MOEK-08 | Router precision and selection bias (INT8 router, fp32 logits, `score + bias` ranking) | DO-NOW | needs an install not on this Mac |
| MOEK-09 | Hide host router/bind work behind the shared expert on mapped decode (separate CB queued behind cb1) | CONTESTED | needs an install not on this Mac |
| MOEK-10 | Last-layer row crop before the FFN in prefill | DO-NOW | needs an install not on this Mac |
| MOEK-11 | Phase-1 expert-ordered grid and activation staging for rows sharing an expert (verify and batched prefill) | NEEDS-DATA | needs data, not started |
| MOEK-12 | MoE prefill chunk size as a measured table | NEEDS-DATA | needs data, not started |
| MOEK-13 | Indirect dispatch (skip empty expert threadgroups) for the Inkling 2 grouped pair | NEEDS-DATA | held: another session edits the files |
| MOEK-14 | Fold the shared expert into the routed kernels; standalone epilogue fusions | DECLINE | declined |

--------------------------------------------------------------------------------

*Drafted with EGM*
