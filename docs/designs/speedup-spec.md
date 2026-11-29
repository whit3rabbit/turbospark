# Speculative decoding and drafting (SPEC)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 21 SPEC entries of `SPEEDUP-IMPROVE.md`: which drafter
runs, how many rows it verifies, and which requests may use it.

Shipped today: an MTP head for dense qwen35 27B (block 2, 1.66x, the `auto`
default), DFlash2 (opt-in), and Inkling 2 DSpark (opt-in, the only path with
prompt-copy rounds). No MoE MTP head is wired.

State on this branch: one step is done (SPEC-01a, a test that a point-mass
proposal keeps the target distribution). The runtime still refuses sampled
block drafting. Three entries are declined. The rest are unmeasured.

## The Problem

1.  **Sampled requests lose speculation.** With a block drafter or a copy round,
    any request with temperature above 0 runs sequentially
    (`crates/runtime/src/speculative.rs:231` and `:258`). The recorded reason,
    that the proposal is "undefined", is wrong for a deterministic drafter.
2.  **Draft depth ignores cost.** `speculative_adaptive.rs` reads acceptance
    only and never drops to zero drafts, so a faster decode kernel can turn
    speculation into a loss without anything noticing.
3.  **Round cost and drafter quality are mixed together.** There is no way to
    force an acceptance rate, so a verify or rollback change cannot be priced
    apart from the text that was drafted.
4.  **Several candidate gains rest on other engines' numbers.** Copy drafting
    on Qwen MTP, a smaller draft vocabulary and a confidence gate are claimed
    upstream; our own prompt-lookup replay does not support the first.

The weakest part of this area is the size of the prize. The one exactness item
(SPEC-01) is expected to widen coverage, not raise tok/s: Strata measured about
no gain at temperature 0.3 to 1.0 on an MTP row (upstream claim).

## Goals

*   Decide SPEC-01 with a number: model the sampled DFlash2 or DSpark accept
    rate with a point-mass proposal. Enable it only if the modeled gain over
    sequential is above 5% and the distribution test passes at 1500 seeds on
    3 qualities.
*   Replay a cost-aware depth controller with a zero-draft setting. Adopt it
    only if replay shows more than 3% on prose and on code against the current
    adaptive depth.
*   Finish the synthetic-acceptance mode started in turbospark#329 so that it
    predicts live tok/s within 3%.
*   Every other open entry ends as built, declined with a recorded number, or
    blocked on a named install or tool.

## Non-Goals

*   Lossy verification (SPEC-20, FLy). Speculation stays lossless.
*   Batched multi-request verify (SPEC-19): the server runs one generation at
    a time.
*   A MiniMax M3 drafter or a MoE MTP head (SPEC-21).
*   Grammar-constrained decoding. SPEC-14 waits for it and does not design it.
*   Changing the MTP, DFlash2 or DSpark default without that family's own gate.

## Open Questions

*   **qwen38 DFlash2 is not on this Mac.** SPEC-01b is priced on the Inkling 2
    DSpark install first, which answers the question for Inkling 2 only.
*   **Is SPEC-09 half finished?** Its context-KV half is KERN-11, built on this
    branch but never run on a DFlash2 install. Only the GPU selector half is
    open.
*   **Duplicate:** SPEC-17 and QFAM-09 are the same question. This document owns
    it.

## Critical User Journeys (CUJs)

### CUJ 1: sampled chat on a drafter install

*   **Given**: a DFlash2 or DSpark install and a request with temperature 0.7.
*   **When**: the user sends the request.
*   **Then**: today the run is sequential. If SPEC-01 ships, drafted tokens are
    accepted and the output distribution matches the sequential one.

### CUJ 2: maintainer lands a faster decode kernel

*   **Given**: a speculation default that was tuned before the kernel.
*   **When**: single-token decode gets faster.
*   **Then**: the round cost table is re-measured and the controller lowers the
    depth, possibly to zero, so speculation does not run below plain decode.

## Technical Plan (Architecture)

Order: price sampled drafting, then finish the pricing tool, then replay the
depth controller. Each later step reuses the numbers of the one before.

```text
SPEC-01b price (probe only) --> gain > 5%? --> SPEC-01c runtime + server + FFI + CLI
                                   |
                                   no --> record, keep the refusal
SPEC-04 per-position synthetic rates --> SPEC-03 replay --> controller (only if > 3%)
```

Preconditions: turbospark#329 merged (it holds `tslab spec-rounds` and the
`depth_replay.rs` changes this builds on). Runnable on this Mac today: SPEC-01b
and SPEC-07 on the Inkling 2 DSpark install.

### 1. Sampled block drafting (SPEC-01)

A block drafter picks tokens by a deterministic search. Its proposal
distribution is therefore all mass on the drafted token, which
`ShapedDistribution::point_mass` already builds. The existing accept test
`r * q(x) <= p(x)` and `residual(p, q)` then stay exact: the drafted token is
committed with probability `p(x)`, and otherwise the next token is drawn from
`p` with `x` removed.

```text
draft_block() -> proposals[i]
    sampled?  draft_qs.push(point_mass(proposals[i]))
verify pass -> p_i = shaped_distribution(row i)
    accept if r * q_i(proposal) <= p_i(proposal)
    else draw from residual(p_i, q_i)
```

The refusal's own comment says there is "no q(x)". This design replaces that
statement; it is the claim the tests must prove.

Rules:

*   The drafter must not read verifier randomness. One draw per accept test, so
    `draw_step` advances as it does for the MTP path.
*   Penalty history advances in commit order (already true of the verify loop).
*   Tree drafting stays refused for sampled runs: no multi-candidate rule exists.
*   Copy rounds stay greedy in this step (`speculative.rs:258`).

Files if built: `crates/runtime/src/speculative.rs` (replace the refusal at line
231, push point masses), `crates/server/src/real_model.rs` (the match near line
929 that sends sampled requests to the sequential loop unless the drafter is
MTP), `crates/ffi/src/server_model.rs`, `crates/ffi/src/generate/mod.rs` and
`crates/cli/src/generate/session.rs` (their `is_deterministic()` gates),
`docs/SPECULATIVE_DECODING.md`, `docs/DFLASH2.md`.

Gate: a block-drafter arm beside
`a_sampled_step_drafter_matches_the_sequential_distribution`
(`crates/runtime/tests/speculative.rs:870`), 1500 seeds at 3 draft qualities,
plus the toy case p = {0.5, 0.3, 0.2} with accept rate 0.5. Mutants that accept
everything, or draw the correction without removing `x`, must fail.

Price first with a new probe that drives `draft_block`
(`accept_length_probe.rs` is a prompt-lookup probe and runs no drafter), scoring
position acceptance at temperature 0.3, 0.7 and 1.0. Sampled drafting is then
enabled drafter by drafter. A result on DSpark speaks
for Inkling 2 only. The qwen38 DFlash2 decision waits for that install.

### 2. Synthetic acceptance (SPEC-04)

turbospark#329 already forces a mean committed length
(`tslab spec-rounds --synth-len`) through a probe no server or app path
installs. Remaining: per-position rates, tree and sampled rounds, and time per
phase (draft, verify, accept, rollback). Same containment: probe only, rows
marked unquotable.

### 3. Cost-aware depth (SPEC-03)

A pure policy beside `AdaptiveDepth` in
`crates/runtime/src/speculative_adaptive.rs`:

*   Inputs: a frozen per-install cost table `c(rows)` and a decayed per-position
    acceptance histogram. No live clocks, so greedy runs stay reproducible.
*   Output: depth K in `0..=block` that maximizes expected committed tokens per
    unit cost. K = 0 is plain decode.
*   K = 0 needs a periodic probe round, or acceptance is never observed again
    and the controller cannot leave zero.
*   Acceptance and cost state reset per request.

Replay arms go in `crates/lab/src/depth_replay.rs`. Where the cost table is
stored is not decided here; it is decided only if replay clears 3%.

### 4. Everything else

| Entry | Measurement | Threshold | Then |
|---|---|---|---|
| SPEC-02, 15 | hybrid-replay arms on 3 copy-heavy streams | over 5% committed per cost on all 3 | `copy_draft_max` for the Qwen MTP path |
| SPEC-05 | draft vocabulary coverage, then `lm_head_gather` bench | gather under 0.4x the full head | knob and A/B, including non-Latin text |
| SPEC-06 | draft probability recorded in chain capture | over 3% in replay | confidence gate |
| SPEC-07 | expert union bytes per verify width | break-even width below the current depth | depth cap by residency |
| SPEC-08 | verify arms, compare `decode_digest` | exact scalar not within 3% of MMA8 | prototype the exact kernel |
| SPEC-09 | selector bench (context-KV half already built) | queued behind DFlash2 promotion | GPU selector |
| SPEC-10, 11 | offline accept replay with a cost table | 1.15x (Gemma), 1.25x (small drafter) | design separately |
| SPEC-12, 13, 14 | one matrix cell or census each | per entry | design separately |
| SPEC-16, 17, 18 | one replay or A/B each | per entry | record |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: Keep refusing sampled block drafting

*   **Pros**: No new surface in the rejection path.
*   **Cons**: Every request above temperature 0 on a DFlash2 or DSpark install runs
    sequentially.
*   **Reason for Rejection**: Not chosen yet. It remains the outcome if the price in SPEC-01b is 5% or
    less.

### Alternative B: Sample first, then compare (the colibri form)

*   **Pros**: Same output law, one random draw per committed token, so drafted and
    undrafted runs give the same stream when verify rows are bit equal.
*   **Cons**: A second accept rule beside the one the MTP path already uses.
*   **Reason for Rejection**: Not chosen: point mass reuses the existing accept and residual code. Useful
    later as a diagnostic.

### Alternative C: Pick depth from live clocks, or from acceptance alone (today)

*   **Pros**: Live clocks track the real cost. Acceptance alone is deterministic and
    already built.
*   **Cons**: Live clocks make greedy runs unrepeatable. Acceptance alone cannot see that
    a faster decode kernel made drafting a loss.
*   **Reason for Rejection**: Not chosen: a frozen per-install cost table gives both properties.

### Alternative D: Lossy deferred rejection (SPEC-20)

*   **Pros**: Upstream reports 1.04x to 1.5x on non-Apple hardware.
*   **Cons**: Output no longer matches sequential decode.
*   **Reason for Rejection**: Closed by the plan: it breaks the lossless gate every drafter ships under.

### Alternative E: Speculate across several requests at once (SPEC-19)

*   **Pros**: Would raise throughput if the server batched.
*   **Cons**: Upstream measured 5% to 29% behind plain batching.
*   **Reason for Rejection**: Closed, D21. The server runs one generation at a time.

### Alternative F: Prompt lookup as a standalone drafter

*   **Pros**: No drafter weights.
*   **Cons**: Flat or losing on prose in our replay.
*   **Reason for Rejection**: Closed, D16 (`docs/KAPITSA_KERNELS.md` row 12). Copy drafting on top of MTP
    stays open as SPEC-02.

### Alternative G: Synthetic rates through an environment variable, as the source plan states

*   **Pros**: Usable without a special call path.
*   **Cons**: A shipped process could be started with it.
*   **Reason for Rejection**: Rejected by author: kept the lab-installed probe.

### Alternative H: Price on DFlash2 with a token-histogram check on a real run, as the source plan states

*   **Pros**: Covers the drafter the entry names and checks the distribution on a model.
*   **Cons**: That install is absent, and the named probe file runs no drafter.
*   **Reason for Rejection**: Rejected by author: priced on DSpark with a new probe. No real-run
    histogram check; exactness rests on the scripted distribution test.

## Additional Resources

*   [SPEEDUP_PLAYBOOK.md](../SPEEDUP_PLAYBOOK.md): the first pass over all entries
    (2026-11-26) and the prices measured in it.
*   `SPEEDUP-IMPROVE.md`: the source plan with the full text of each entry. A
    working file kept outside the repository.
*   turbospark#329 (lab tooling), merged into `main` on 2026-11-26 as these
    designs were saved, and turbospark#330 (first pass), still open then. Where
    the text says "needs turbospark#329 merged", that is now met; its other
    mentions of the branch describe the same code before the merge.
*   [speedup-moek.md](speedup-moek.md): MoE compute
*   [speedup-moem.md](speedup-moem.md): MoE streaming and memory
*   [speedup-kern.md](speedup-kern.md): kernels and host path
*   [speedup-serv.md](speedup-serv.md): serving, caching and prefill
*   [speedup-qfam.md](speedup-qfam.md): quantization, families and media

## Detailed Implementation Plan

Scope: technical plan sections 1 to 3. Table rows in section 4 are measurement
runs or later designs and change no files here. Needs turbospark#329 merged.

### Order

1.  Price sampled drafting on Inkling 2 DSpark. Stop at 5% or less.
2.  Runtime, server, FFI and CLI change for the drafter that cleared the price.
3.  Finish synthetic acceptance.
4.  Replay the depth policy. A runtime controller is **not** in this plan: where
    the cost table lives is undecided until replay clears 3%.

### Step 1: price

*   `crates/bench/tests/dspark_accept_probe.rs` (Create): ignored test. Opens an
    Inkling 2 install with DSpark attached, drafts with `draft_block`, and at
    temperature 0.3, 0.7 and 1.0 records the target probability of each drafted
    token under `shaped_distribution` (that is the accept probability for a
    point-mass proposal). Prints expected committed tokens per round by position.
*   `crates/lab/families/inkling2_loop.json` (Modify): record the finding with
    its ledger or log reference, pass or fail.

Round cost for the same install comes from `tslab spec-rounds`. Modeled gain is
expected committed tokens per priced millisecond against the sequential loop.

### Step 2: exact sampled block drafting (only if step 1 is over 5%)

*   `crates/runtime/src/speculative.rs` (Modify): after `draft_block` in a
    sampled run, push one `ShapedDistribution::point_mass(proposal)` per
    proposal into `draft_qs`. Replace the refusal at line 231 with a check that
    the drafter is on the enabled list and the round is a chain; sampled tree
    rounds stay refused with `SpeculationUnavailable`. Copy rounds stay greedy.
*   `crates/runtime/src/producer.rs` (Modify): trait method
    `block_drafter_samples_exactly()`, default false.
*   `crates/runtime/src/real_forward_traits.rs` (Modify): return true only for
    drafters that passed their price and gate (DSpark first). This is the
    per-drafter list; DFlash2 is added by its own later change.
*   `crates/server/src/real_model.rs` (Modify): the match near line 929 lets
    sampled requests speculate when the drafter is MTP or reports the method.
*   `crates/ffi/src/server_model.rs`, `crates/ffi/src/generate/mod.rs`,
    `crates/cli/src/generate/session.rs` (Modify): same rule in place of their
    bare `is_deterministic()` gates, so all entry points agree.
*   `crates/runtime/tests/speculative.rs` (Modify): scripted block drafter arm
    beside the test at line 870 (3 qualities, 1500 seeds), the {0.5, 0.3, 0.2}
    case, a refusal test for sampled trees. Mutants: accept everything; draw the
    correction without removing the drafted token.
*   `crates/runtime/tests/real_forward_inkling2_speculative.rs` (Modify):
    sampled run on a real install completes and reports accepted rounds.
*   `docs/SPECULATIVE_DECODING.md`, `docs/DFLASH2.md`,
    `docs/INKLING2_PHASE0.md`, `CHANGELOG.md` (Modify): remove "undefined", state
    which drafters sample.

### Step 3: synthetic acceptance (on top of #329)

*   `crates/runtime/src/spec_probe.rs` (Modify): accept a per-position rate list
    in place of one mean; allow tree and sampled rounds; record draft, verify,
    accept and rollback times. Keeps its thread-local install.
*   `crates/runtime/src/speculative.rs` (Modify): hooks for the four timings.
*   `crates/lab/src/args.rs`, `crates/lab/src/cli.rs`, `crates/lab/src/worker.rs`
    (Modify): `--synth-rates` beside `--synth-len`; rows stay unquotable.
*   `crates/lab/skill/references/commands.md` (Modify): document the flag.

### Step 4: depth replay

*   `crates/lab/src/depth_replay.rs` (Modify): arms `accept_plus_one`,
    `cost_argmax`, `cost_argmax_k0` (with a probe round every N rounds, N a
    replay axis), `hist_decayed`, and a trap arm fitted on kept positions only.
    Unit tests with a recorded trace where K = 0 is the known best.
*   `crates/lab/skill/references/commands.md` (Modify): list the arms.
*   `docs/SPECULATIVE_DECODING.md` (Modify): record the replay result.

### Verification Plan

*   **Build and tests**: `cargo build --workspace`, `cargo test --workspace`,
    `cargo fmt --check`, `cargo clippy --workspace --tests`; for the FFI change
    `make swift-lib` and `make swift-test`.
*   **Gate**: the distribution test and its mutants; the real-install run;
    `mtp_generation_gate` unchanged (needs an MTP install).
*   **Success**: paired `tslab ab` shows sampled tok/s no lower than sequential
    on any workload and higher on at least one.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| SPEC-01 | Exact sampled speculation for block drafters and copy rounds (point-mass proposal) | DO-NOW | step a done, runtime still refuses |
| SPEC-02 | Prompt-copy drafting on the Qwen MTP installs (greedy first), gated on realized committed-per-ms | NEEDS-DATA | needs an install not on this Mac |
| SPEC-03 | Cost-argmax depth controller with K=0 parking (clock-free, frozen per-install cost table) | DO-NOW | needs an install not on this Mac |
| SPEC-04 | Synthetic-acceptance mode to price rounds independent of text | DO-NOW | partly built in #329 |
| SPEC-05 | MTP draft-only vocabulary (id-prefix or adaptive list) plus idle-head guard; DFlash2 reduced-vocab selector | NEEDS-DATA | needs data, not started |
| SPEC-06 | Draft-probability confidence gate and calibrated acceptance (p_min), with gated-sampling exactness rule | NEEDS-DATA | needs data, not started |
| SPEC-07 | Verify width priced against streamed-expert bytes (and DSpark break-even thresholds) | NEEDS-DATA | needs data, not started |
| SPEC-08 | Exact vs drift-bound verify rows: measure the flip rate and the cost of row-exact verify | NEEDS-DATA | needs data, not started |
| SPEC-09 | DFlash2 draft-phase host overhead: GPU selector and batched context-KV write | QUEUE | needs an install not on this Mac |
| SPEC-10 | Gemma 4 speculation: assistant MTP drafter with KV-shared head, hd512 multi-row verify attention, ring-wrap rollback gate | NEEDS-DATA | needs data, not started |
| SPEC-11 | Generic drafters for head-less dense families (EAGLE-3 or small draft model) | NEEDS-DATA | needs data, not started |
| SPEC-12 | Reopen Bonsai-2 (int2) speculation: stock DFlash2 drafter with folded trunk | QUEUE | queued, not started |
| SPEC-13 | TurboQuant KV with speculative verify (multi-row quantized attention) | QUEUE | queued, not started |
| SPEC-14 | Grammar-forced spans as a verified draft source (jump-forward) and a thinking budget that survives speculation | QUEUE | queued, not started |
| SPEC-15 | Lookup source variants: suffix voting, variable match length, shared n-gram pool | NEEDS-DATA | needs data, not started |
| SPEC-16 | Block verification (joint acceptance) for sampled rounds | NEEDS-DATA | needs data, not started |
| SPEC-17 | MTP head precision (matched vs higher) and per-chip drafter bit width | NEEDS-DATA | needs data, not started |
| SPEC-18 | MTP intake guard: head norm convention and prefill segmentation sensitivity | NEEDS-DATA | needs data, not started |
| SPEC-19 | Batched or ragged multi-request speculative verify | DECLINE | declined |
| SPEC-20 | FLy entropy-gated deferred rejection (lossy) | DECLINE | declined |
| SPEC-21 | DSpark block drafter for MiniMax M3 and MoE MTP head design notes | DECLINE | declined |

--------------------------------------------------------------------------------

*Drafted with EGM*
