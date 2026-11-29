# Prefill, caching, serving and the agent layer (SERV)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 28 SERV entries: correctness of the agent layer, prefix
and turn reuse, request queueing, API fields, and prefill. It also carries one
item that is not among the 145: the Qwen3 and Qwen3-VL follow-up to the Qwen2
batched prefill built on this branch.

State on this branch (turbospark#330):

*   SERV-05 built: the repetition penalty no longer hashes the history. At a
    128K history it takes 145 us instead of 1660 us.
*   SERV-18 half built: `n > 1` and strict `json_schema` now get a 400.
    `logit_bias` and `logprobs` are not built.
*   SERV-21 priced: greedy `select` is 0.7 ms, under the plan's bar, so no GPU
    argmax.
*   Dense llama flow: Qwen2 prefill is 5x to 6x faster on one install.
*   SERV-01, 02 and 03 are applied but **uncommitted in the main checkout**,
    mixed with other sessions' work.

## The Problem

*   **Three correctness fixes are not in any commit.** Until they land, they can
    be lost or swept into an unrelated commit.
*   **SERV-01 is partial.** Stop strings still fire inside thinking for Harmony,
    Gemma, Muse and Inkling 2.
*   **Prefix reuse has a narrow contract test.** Edit, regenerate, branch and
    different-document cases are not covered. Every cache item depends on it.
*   **Chat turns redo work.** Inkling 2 likely re-prefills each turn (not
    measured). Image chats always do. The single turn snapshot sits inside the
    last user message, so editing it forces a full prefill.
*   **Qwen3 and Qwen3-VL still multiply the weights once per prompt token** (by
    reading the code; only Qwen2 was measured).
*   **Scheduling claims cannot be tested.** The server queue is strict first in,
    first out, and the open-loop load bench is in turbospark#329.

## Goals

*   Land SERV-01 to 03 as their own commits and finish SERV-01 for the four
    remaining channel formats.
*   Extend the turn-snapshot gate to 7 conversation cases with token equality
    (SERV-04) before any cache change.
*   Give Qwen3 and Qwen3-VL a batched prefill default only after the exact
    gate, KL probe, memory reading and paired timing on a real install.
*   Reuse is exact: any restored state gives the same tokens as a cold prefill,
    and each captured field has a mutant that fails the test.
*   Price Inkling 2 checkpoint bytes and restore time before building SERV-06.

## Non-Goals

*   KV chunk-shift reuse after a mid-prompt edit (SERV-27, lossy).
*   Lossy prompt compression as a default (SERV-22).
*   A grammar engine before the author approves a new dependency (SERV-16).
*   Multi-slot batched decode (SERV-15) before queue ordering is measured.
*   Conversation state on disk without opt-in, 0600 files and a wipe path
    (SERV-24).

## Open Questions

*   **Who commits SERV-01 to 03?** They are in the main checkout beside
    Inkling 2 changes from another session.
*   **Is a grammar dependency acceptable** (llguidance or xgrammar)?
*   **Is more than one client per server a real use?** SERV-13 and SERV-14 only
    matter if so.
*   **Duplicates:** this document owns the vision feature cache (SERV-10, also
    QFAM-18). The last-layer crop (SERV-25) belongs to MOEK-10.

## Critical User Journeys (CUJs)

### CUJ 1: user edits the last message

*   **Given**: a long chat on a dense Qwen install with turn snapshots on.
*   **When**: the user edits and resends the last message.
*   **Then**: the earlier turns are reused and the reply matches a cold run token
    for token.

### CUJ 2: coding agent writes a file

*   **Given**: a tool that takes a string argument.
*   **When**: the model writes JSON text or `123` into it, or quotes a tool call
    inside a code fence.
*   **Then**: the client receives the string as a string, and the quoted call is
    not executed.

## Technical Plan (Architecture)

Order: land the uncommitted fixes, finish them, then the contract test that all
caching depends on. Prefill and API work run beside that chain.

```text
land SERV-01..03 --> SERV-01 other channels
SERV-04 contract gate --> SERV-06 (price) / 07 --> 08 --> 24
Qwen3 batched prefill      (independent)
SERV-18 logit_bias, logprobs (independent)
SERV-23 load bench --> 13 --> 14
```

Preconditions: turbospark#329 also edits `crates/server/src/handler/mod.rs` and
`crates/tokenizer/src/structured_decoder/mod.rs`, both of which are also dirty
in the main checkout. Those conflicts are resolved once, before new serving
work.

### 1. Stop strings outside Think channels (SERV-01)

The uncommitted fix gives `TokenSink` (`crates/runtime/src/token_sink.rs`) an
`in_thinking` flag seeded from the rendered prompt and flipped by the think
marker tokens; only answer text reaches the stop matcher. Harmony, Gemma, Muse
and Inkling 2 frame channels differently. Generalize the flag to "is this token
in the answer channel", answered by each dialect's existing structured decoder,
so the sink and the splitter cannot disagree. Each dialect gets a test that a
stop inside reasoning does not fire and the same stop in the answer does.

A stop string that **contains the whole think-close marker** is refused with a
400 on a thinking model (author decision, 2026-11-26). A stop made of part of
the marker is accepted and matches answer text only.

Real-install check: thinking-on Qwen 3.8 and Gemma 4, a prompt whose thought
contains `10` or `</execute_bash>` with that string as the stop; the answer is
not empty and the stop still fires in the answer. Also count trips on a
20-prompt coding suite with agent-style stop lists.

### 2. Qwen3 and Qwen3-VL batched prefill

`batched_by_default` and `matrix_by_default`
(`crates/runtime/src/families/llama/prefill_batched.rs`) admit `Qwen2Dense`
only. Add one family per change, after:

*   the exact 16-row arm is bit identical on a real install;
*   the matrix arm passes the KL probe (mean under 1e-3 nats, top-1 at least
    99%), prompt end and teacher-forced decode;
*   a peak footprint reading and that family's own ceiling. Qwen2 went from
    653 to 666 MiB against a 660 MiB oracle ceiling and got a separate one;
*   interleaved timing.

A Qwen3 4-bit install of a few GB fits this Mac.

### 3. logit_bias and logprobs (SERV-18 remainder)

Put the bias map into `ShapingConfig` (`crates/selection/src/shaping.rs`),
which gives up `Copy` for it (author decision, 2026-11-26), so every path that
shapes a distribution gets it, including both sides of sampled
speculative acceptance. A greedy pick must see it too. `logprobs` are the
model's own log probabilities: a log-softmax of the raw logits, before bias,
penalties, temperature and truncation, and the docs say so (author decision,
2026-11-26; this departs from the source plan, which takes them from
`shaped_distribution` and would report 0.0 at temperature 0). A request asking
for them runs the sequential loop (author decision, 2026-11-26). Empty bias
leaves output unchanged. Files: `crates/selection`, then the field parsing in
`crates/server/src/handler/plan.rs`, `api-reference/http/text.md`.

### 4. Prefix reuse chain (SERV-04, 06, 07, 08)

*   Gate: extend `crates/bench/tests/turn_snapshot_gate.rs` to seven pairs
    (initial, continue, continue again, edit last, regenerate, branch earlier,
    different document), comparing tokens and logits, and sweeping the cut
    offset against chunk size. `chats/edit-last-turn.chat.json` from #329 is the
    first input.
*   Inkling 2 (SERV-06 step a): a CPU reference replay with one mutant per
    captured field. Then bytes and save and restore time. Build after that.
*   Placement (SERV-07): compare three arms on the same chat replay, which are
    today's cut at prompt length minus 8, a previous-turn boundary, and a point
    learned from observed divergence. Pick by restored tokens and turn 2+ time
    to first token, with equal output. Cap points by bytes.
*   Parked state (SERV-08): design only once more than one entry per
    conversation exists.

Turn snapshots stay opt-in until the gate passes on a real install.

### 5. Queueing (SERV-23, 13, 14)

#329 adds `tslab serve-bench`. With it, compare first in first out against
shortest remaining prompt with a deferral limit of 8 in
`crates/server/src/queue.rs`. Proceed to hand-off between sessions (SERV-14)
only if ordering alone misses most of the contended time to first token.

### 6. Everything else

| Entry | Needs | Threshold | Then |
|---|---|---|---|
| SERV-09 | refusal rate on long replies | material | partial ring checkpoint |
| SERV-10 | two-turn image chat arm | per entry | feature cache first, KV reuse later |
| SERV-11, 12, 15, 20, 22, 26, 28 | one price each | per entry | design only if cleared |
| SERV-16 | dependency approval | author | tool-call-only grammar |
| SERV-17 | approval, it changes what executes | first-call success up | assistant-turn prefill |
| SERV-19 | SERV-01 landed | author | budget with forced close |
| SERV-21 | priced: below bar | | closed |
| SERV-24 | 04, 07, 14 and a privacy review | | design separately |
| SERV-25 | owned by MOEK-10 | | |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: Add cache points before extending the contract test

*   **Pros**: Faster user-visible gain.
*   **Cons**: A missed field gives fluent wrong text.
*   **Reason for Rejection**: Not chosen: SERV-04 comes first.

### Alternative B: Apply logit_bias as a separate mask when picking the token

*   **Pros**: Smaller change.
*   **Cons**: The proposal side of sampled speculative acceptance would not see it.
*   **Reason for Rejection**: Not chosen: the bias goes into `ShapingConfig`.

### Alternative C: Reuse KV across a mid-prompt edit by shifting it (SERV-27)

*   **Pros**: Saves prefill after an edit.
*   **Cons**: Lossy, and unusable on recurrent or ring caches, which most of our families
    use.
*   **Reason for Rejection**: Closed by the plan. Placement of checkpoints (SERV-07) covers the common
    edit exactly.

### Alternative D: Move sampling to the GPU (SERV-21)

*   **Pros**: Removes host work per token.
*   **Cons**: Greedy `select` costs 0.7 ms on a 25 ms token, below the 3% bar.
*   **Reason for Rejection**: Closed by measurement on this branch.

### Alternative E: Adaptive or time-based prefill chunks

*   **Pros**: Better short-request latency under contention.
*   **Cons**: Upstream fixed 512 matched it, and one long request lost 13.2%.
*   **Reason for Rejection**: Closed, D22. Reopen if the server ever overlaps requests.

### Alternative F: Paged KV block table with offload and preemption

*   **Pros**: Supports many sessions.
*   **Cons**: A large rewrite for a one-generation server.
*   **Reason for Rejection**: Closed, D47.

### Alternative G: Keep `ShapingConfig` Copy and pass the bias separately, or as a capped array

*   **Pros**: No ripple from losing `Copy`.
*   **Cons**: A separate argument can be silently left empty; a capped array grows every
    config and rejects long lists.
*   **Reason for Rejection**: Rejected by author: chose to drop `Copy` on the config.

### Alternative H: Compute logprobs inside the speculative loop

*   **Pros**: Those requests keep the speedup.
*   **Cons**: New code in rejection and rollback, plus host work per token.
*   **Reason for Rejection**: Rejected by author: chose to run them sequentially.

### Alternative I: Post-shaping logprobs, as the source plan states, or after bias and penalties only

*   **Pros**: Post-shaping is exactly what was sampled above temperature 0.
*   **Cons**: Post-shaping shows 0.0 and no alternatives at temperature 0.
*   **Reason for Rejection**: Rejected by author: chose the model's own log probabilities.

### Alternative J: Accept an overlapping stop and ignore it inside reasoning, or refuse more of them

*   **Pros**: Ignoring keeps every request working; a wider refusal is stricter.
*   **Cons**: Ignoring never tells the client; refusing any substring rejects stops such
    as `>`.
*   **Reason for Rejection**: Rejected by author: refuse only stops containing the whole marker.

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
*   [speedup-qfam.md](speedup-qfam.md): quantization, families and media

## Detailed Implementation Plan

Scope: technical plan sections 1 to 5. Section 6 rows are runs or later designs.

### Order

0.  Commit SERV-01 to 03 from the main checkout, and settle their conflicts with
    turbospark#329. This is your action or a session working in that checkout.
1.  SERV-01 for the other formats.
2.  Qwen3 batched prefill (independent).
3.  logit_bias and logprobs (independent).
4.  Turn-snapshot gate, then cache work.
5.  Queue comparison.

### Step 1: stop strings in every reply format

*   `crates/tokenizer/src/structured_decoder/mod.rs`,
    `crates/tokenizer/src/structured_decoder/harmony.rs`,
    `crates/tokenizer/src/structured_decoder/muse.rs`
    (Modify): `is_answer_channel()` read after each token, plus seeding from the
    prompt for formats whose template opens a reasoning frame.
*   `crates/runtime/src/token_sink.rs` (Modify): own a decoder for channel state
    only; replace the think-marker scan with it. Tool-call text keeps today's
    stop behaviour.
*   `crates/server/src/handler/plan.rs`, `crates/cli/src/generate/session.rs`,
    `crates/ffi/src/generate/mod.rs` (Modify): refuse a stop string that contains
    the whole think-close marker on a thinking dialect (400 from the server, an
    error from CLI and FFI). Tests for refused and accepted strings.
*   `crates/bench/tests/stop_in_thinking_probe.rs` (Create): ignored real-install
    check on Qwen 3.8 and Gemma 4, plus the 20-prompt trip count.
*   `crates/runtime/tests/raw_completion.rs`,
    `crates/runtime/tests/speculative.rs` (Modify): for
    Harmony, Gemma, Muse and Inkling 2, a stop inside reasoning does not fire and
    the same stop in the answer does. Mutation: remove the channel check.
*   `docs/TOOL_CALLING.md`, `CHANGELOG.md` (Modify).

### Step 2: Qwen3, then Qwen3-VL

*   `crates/runtime/src/families/llama/prefill_batched.rs` (Modify): add one
    family to `batched_by_default`, and to `matrix_by_default` only after the KL
    probe.
*   `crates/runtime/tests/real_forward_qwen3_batched.rs` (Create): bit equality
    of the exact arm on a real install, mirroring the Qwen2 test.
*   `crates/bench/tests/qwen3_prefill_arm_probe.rs` (Create): KL, teacher-forced
    decode, timing and footprint, mirroring the Qwen2 probe.
*   `crates/bench/tests/qwen3_dense_memory_oracle.rs` (Modify): only to add a
    separate batched ceiling. If the reading passes the existing ceiling, **ask
    before adding one.**
*   `docs/SPEEDUP_PLAYBOOK.md`, `docs/BATCHED_PREFILL.md`, `docs/ENV.md`,
    `CHANGELOG.md` (Modify).

### Step 3: logit_bias and logprobs

*   `crates/selection/src/shaping.rs` (Modify): remove `Copy`; add a shared,
    validated bias list (finite, within -100 to 100) with a `with_logit_bias`
    builder.
*   `crates/selection/src/choose.rs`, `crates/selection/src/penalty.rs`,
    `crates/selection/src/distribution.rs` (Modify):
    apply the bias in `select` and `shaped_distribution`; ids outside the
    vocabulary are an error.
*   `crates/selection/src/logprobs.rs` (Create), `crates/selection/src/lib.rs`
    (Modify): chosen and top-N log probabilities from raw logits; non-finite
    input is an error.
*   `crates/selection/tests/logprobs.rs` (Create): against a hand-computed case,
    including temperature 0 returning non-trivial values.
*   `crates/selection/tests/logit_bias.rs` (Create): empty bias leaves output
    unchanged; greedy and sampled picks honor it; -100 bans.
*   Every crate that copies the config by value (Modify): the compiler lists
    them. Users today are `runtime`, `server`, `ffi`, `cli`, `bench`, `lab` and
    `invocation`.
*   `crates/server/src/handler/plan.rs` (Modify): parse `logit_bias`, `logprobs`
    and `top_logprobs`; drop their warnings; 400 on malformed values.
*   `crates/server/src/handler/mod.rs`, `crates/server/src/handler/exec.rs`,
    `crates/server/src/completions.rs`, `crates/server/src/response.rs`,
    `crates/server/src/model.rs`, `crates/server/src/real_model.rs` (Modify): **a request with
    `logprobs` runs the sequential loop**; return OpenAI-shaped entries from a
    log-softmax of the raw logits, documented as pre-shaping.
*   `crates/runtime/src/raw_completion.rs`, `crates/runtime/src/config.rs`,
    `crates/runtime/src/token_sink.rs`
    (Modify): carry per-token log probabilities out when requested.
*   `crates/server/src/handler/tests.rs`,
    `crates/server/tests/chat_completions.rs` (Modify): fields, errors, streaming
    and non-streaming.
*   `api-reference/openapi/openapi.yaml`,
    `api-reference/openapi/text.openapi.yaml`,
    `api-reference/openapi/turbospark.openapi.yaml`, `docs/openapi/openapi.yaml`,
    `docs/openapi/text.openapi.yaml`, `docs/openapi/turbospark.openapi.yaml`, `api-reference/http.md`,
    `api-reference/http/text.md`, `CHANGELOG.md` (Modify).

### Step 4: prefix reuse

*   `crates/bench/tests/turn_snapshot_gate.rs` (Modify): the seven pairs, token
    and logit comparison, cut-offset sweep.
*   `crates/runtime/tests/inkling2_checkpoint_replay.rs` (Create): CPU reference
    replay with one mutant per captured field (SERV-06 step a).
*   `crates/lab/chats/regenerate.chat.json`, `branch.chat.json` (Create): inputs
    for the placement comparison.

Building a checkpoint (SERV-06, 07, 08) needs its own plan after these results.

### Step 5: queue comparison

*   `crates/server/src/queue.rs` (Modify): shortest-remaining-prompt order with a
    deferral limit of 8, behind a server flag, default first in first out;
    tests for starvation and queued cancel.
*   `crates/server/src/args.rs` (Modify): the flag.
*   `crates/server/AGENTS.md` or `.claude/docs/modules/server.md` (Modify).

### Verification Plan

*   **Build and tests**: the four `cargo` commands, `make swift-lib`,
    `make swift-test`.
*   **Prefill success**: exact arm bit identical; matrix arm mean KL under 1e-3
    nats and top-1 at least 99%; prefill faster, interleaved.
*   **API success**: unchanged output with no bias and no logprobs.
*   **Queue success**: at least 30% lower short-request time to first token with
    at most 10% long-request slowdown on `tslab serve-bench`.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| SERV-01 | User stop strings fire inside the thinking channel | DO-NOW | applied, uncommitted in main checkout |
| SERV-02 | Rescue tier has no markdown-fence masking, and no rejected-call notice | DO-NOW | applied, uncommitted in main checkout |
| SERV-03 | Qwen XML tool parser coerces values without the tool schema | DO-NOW | applied, uncommitted in main checkout |
| SERV-04 | Replay-divergence and contract matrix for prefix reuse (agent turns, tool calls, edit/regenerate/branch/other-document) | DO-NOW | needs an install not on this Mac |
| SERV-05 | Quadratic or per-token host cost in the sampler penalty path | DO-NOW | built on this branch |
| SERV-06 | Inkling 2 prompt-end checkpoint (prompt_len - 1) plus shared-prefix pin | QUEUE | held: another session edits the files |
| SERV-07 | Checkpoint placement and selection policy for GDN families (user-turn, previous-turn boundary, shared static prefix, learned junction) | QUEUE | queued, not started |
| SERV-08 | Parked-state memory policy: supersede rule, byte budget, side-request protection, newest never evicted | QUEUE | queued, not started |
| SERV-09 | Window-ring (SWA) partial checkpoint so rewind is not capped by chunk slack | NEEDS-DATA | needs data, not started |
| SERV-10 | Vision-feature cache and image-aware prefix reuse | QUEUE | queued, not started |
| SERV-11 | Qwen4_exp (Flash-Next) batched GEMM prompt chain with layer-major expert reads | NEEDS-DATA | needs data, not started |
| SERV-12 | Prefill chunk size as a measured per-family table and per-request clamp | NEEDS-DATA | needs data, not started |
| SERV-13 | Queue ordering by remaining prompt tail (with deferral bound) and a priority lane | QUEUE | queued, not started |
| SERV-14 | Chunk-boundary or token-boundary hand-off between two live sessions | QUEUE | queued, not started |
| SERV-15 | Multi-slot batched decode / n>1 in the server | NEEDS-DATA | needs data, not started |
| SERV-16 | Grammar-constrained decoding, starting with tool-call-only lazy grammar | QUEUE | queued, not started |
| SERV-17 | Forced `tool_choice` by assistant-turn prefill | QUEUE | queued, not started |
| SERV-18 | Reject enabled-but-unsupported API fields instead of warn-and-ignore, and add cheap sampler features (logit_bias, logprobs) | DO-NOW | half built: 400s done, logit_bias and logprobs open |
| SERV-19 | Thinking-token budget with forced close | QUEUE | queued, not started |
| SERV-20 | Exact-period repetition loop guard with a single-token block | NEEDS-DATA | needs data, not started |
| SERV-21 | Host sampler cost: f64 exp pass, device-side sampling | CONTESTED | priced or settled, not built |
| SERV-22 | Lossy long-prompt compression (PFlash, SpecPrefill, KVA) | NEEDS-DATA | needs data, not started |
| SERV-23 | Server-path (HTTP/SSE) bench kind, open-loop load, soak harness | QUEUE | bench and soak built in #329, partial |
| SERV-24 | Persistent prefix cache, pinned warm-start system-prompt KV, warm endpoint, validated persisted checkpoints | QUEUE | queued, not started |
| SERV-25 | Last-layer row crop before the FFN in prefill | NEEDS-DATA | needs an install not on this Mac |
| SERV-26 | Host prompt plane: cache render+tokenize, tokenize only the tail past the last added token | NEEDS-DATA | needs data, not started |
| SERV-27 | KV chunk-shift reuse after a mid-prompt edit (n_cache_reuse) | DECLINE | declined |
| SERV-28 | Global-KV growth in steps / charge the true peak (Inkling 2) | NEEDS-DATA | held: another session edits the files |

--------------------------------------------------------------------------------

*Drafted with EGM*
