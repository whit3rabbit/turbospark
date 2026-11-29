# MoE expert streaming and memory (MOEM)

*   **Author:** whit3rabbit
*   **Status:** Draft
*   **Date:** 2026-11-26

--------------------------------------------------------------------------------

## Overview

This design covers the 21 MOEM entries: which experts stay in the slot cache,
how they are read, how much memory the cache takes, and the lab arms that make
those choices measurable.

State on this branch: nothing built. The open tslab pull request
(turbospark#329) holds tooling for the replay, slot-curve, ballast and eviction
entries, with the measurements not run. No io-free arm (MOEM-04) was found on
it. One entry is declined, two are contested.

Scope of the payoff: on a 36 GB host the Qwen3.6-35B and Gemma 4 tables are
served from the page cache. Reducing reads only pays on cold or
larger-than-RAM installs.

## The Problem

*   **Every miss is admitted, and prompt reads train the cache.**
    `crates/streaming/src/expert_cache.rs` counts decode and prefill plans
    alike. A long prompt can evict the experts decode will want.
*   **Slot count is static.** `expert_cache_policy.rs` never reads live memory,
    and the point where a bigger cache starts to swap is not measured here.
*   **The ceiling of read-side work is unknown.** No arm skips the reads, so
    prefetch, keep-alive and overlap ideas cannot be bounded.
*   **Smaller Macs are untested.** There is no way to see what `auto` does on
    16 or 24 GB.
*   **A replay win is not a result.** An LFU decay arm raised the hit rate and
    lost 17 to 50% decode at `auto`.

The strongest argument against this whole area: the installs it helps are the
ones this host mostly cannot hold, and no MoE install other than Inkling 2 Mini
is on disk today.

## Goals

*   Report the io-free ceiling (MOEM-04). If cold minus fake is under about 10%
    of cold, drop MOEM-07 and MOEM-10.
*   Replay admission and eviction policies (MOEM-01). A real arm is built only
    if it beats both the engine LFU and ClassLRU by about 3 points of
    re-read-miss reduction at the shipped `auto` slot count.
*   Replay prompt-training policies (MOEM-02). Proceed if the hit rate over the
    first 16 decode tokens gains more than 5 points at 16 to 96 slots, and check
    a multi-turn replay before any default.
*   Publish a slot-count curve with swap and compressor columns (MOEM-05).
*   Every residency change keeps `decode_digest` equal per arm.
*   Every other open entry ends as built, declined with a number, or blocked on
    a named install or tool.

## Non-Goals

*   A second drive for expert reads (MOEM-20), unless a pread microbenchmark
    shows over 20%.
*   Warm next-layer prefetch, closed with measured bytes of 1.03x to 1.85x.
*   Whole-install `F_NOCACHE` as a production mode.
*   Expert dropping as a default (MOEM-11).
*   A new on-disk store of expert use counts without a separate privacy review
    (MOEM-03).

## Open Questions

*   **Which install is the cold test bed?** The plan names qwen4exp on an
    external SSD. No external drive is mounted.
*   **Does Inkling 2 Mini reach the disk-bound regime** at 16 to 32 slots on
    this host, or does the page cache hide the reads?
*   **Duplicates owned here:** entropy coding (MOEM-17, also QFAM-10), banded
    bits (MOEM-16, also QFAM-22), msync eviction (MOEM-14, also QFAM-07).
*   **Duplicates owned elsewhere:** the idle-gap residency probe (MOEM-09)
    belongs to KERN-05; verify width by streamed bytes (MOEM-12) belongs to
    SPEC-07.

## Critical User Journeys (CUJs)

### CUJ 1: cold first reply after a long prompt

*   **Given**: a streamed MoE install that does not fit the page cache.
*   **When**: the user sends an 8K prompt and reads the first 64 tokens.
*   **Then**: a shipped policy change raises the hit rate over those tokens,
    keeps the output identical, and is confirmed by a paired cold run.

### CUJ 2: maintainer tests a smaller Mac

*   **Given**: the 36 GB host and a memory-ballast arm with abort limits.
*   **When**: a run is taken at 8 or 12 GiB of ballast.
*   **Then**: the ledger records the slot count `auto` picked, and the row is
    marked as modeled, never copied into `docs/BENCHMARKS.md`.

## Technical Plan (Architecture)

Order: bound the prize, replay policies on traces, and change the engine only
for a policy that beats both baselines.

```text
route trace (#329) --> replay arms --> clears its entry's bar?
                                            | yes                  | no
                                            v                      v
io-free ceiling --> is there time to win? --> engine knob      record, stop
                                            --> paired cold + warm A/B
```

Preconditions: turbospark#329 merged. Runnable on this Mac today: the io-free
arm and replays on Inkling 2 Mini, if that install turns out to be disk bound at
16 to 32 slots.

### 1. io-free ceiling (MOEM-04)

No such mode was found on the tslab branch, so it is built here. In
`crates/streaming/src/pread_streamer.rs`, a lab-only probe marks misses resident
without reading them. It follows the pattern #329 uses for synthetic
acceptance: a thread-local runtime probe that only the lab worker installs. No
environment variable reaches it from the server or the app. Output is wrong by
construction, so rows are unquotable and never feed a digest comparison.

Report tok/s for fake, warm and cold. Stop rule: if cold minus fake is under
10% of cold, drop MOEM-07 and MOEM-10.

### 2. Replay arms (MOEM-01, MOEM-02, MOEM-08)

`scripts/expert_policy_replay.py` already gains an `admit:` arm in #329. Add:

*   `expected` (decayed expected reuse) and `epoch_admit`.
*   Prompt training modes: (a) today, (b) prefill misses inserted at the
    eviction end and not counted, (c) recency-ordered misses. The prompt
    boundary comes from the positions #329 adds to the trace.
*   A train-on-A, evaluate-on-B mismatch variant.

Bars: admission and eviction arms need about 3 points of re-read-miss reduction
over both LFU and ClassLRU. Prompt-training arms need more than 5 points of hit
rate on the first 16 decode tokens, on a trace of one long prefill plus 64
decode tokens, plus a multi-turn replay before any default.

Layer-major prefill pricing is already built in #329
(`prefill_bank_replay.py --layer-major`); it needs a long-prompt capture.

### 3. Engine policy, conditional on section 2

*   Prompt training: `ExpertCache::plan_if_possible`
    (`crates/streaming/src/expert_cache.rs:165`) takes a `CacheUse` argument,
    `Decode` or `Prefill`. `Prefill` skips the use-count increment and ranks its
    own misses first for eviction. The value is passed down from the streamer.
*   Admission: knob `expert_admit`. Bounce slots belong to the `protected` set
    and count in the memory oracle.

Both are residency only: slot order stays router rank order, and
`decode_digest` must be equal per arm. The A/B is interleaved, ABBA, cold and
warm, reporting tok/s and physical MiB per token.

### 4. Memory arms (MOEM-05, MOEM-06, MOEM-14)

Built in #329 (`slot-curve` workflow, `~ballast:GIB`,
`streaming::evict_file_pages` and `~cold`). The work is running them. The
ballast arm has never run with a model, and this Mac has rebooted from memory
pressure before: one resident run at a time, abort on swap growth.

### 5. Everything else

| Entry | Needs | Threshold | Then |
|---|---|---|---|
| MOEM-03 | seeded-count replay | a gain in the first 256 tokens | privacy review before any file is written |
| MOEM-07 | MOEM-04, next-layer hit curve | cold gain above noise | hint-only read-ahead knob |
| MOEM-09 | owned by KERN-05 | | |
| MOEM-10 | MOEM-04 | exposed gap is large | paired A/B with power capture |
| MOEM-11, 12 | gate weights, union census | per entry | opt-in only for 11 |
| MOEM-13 | exposed pread after shared overlap | per entry | hit and miss launches |
| MOEM-15, 16 | slot curve, replay | per entry | design separately |
| MOEM-17 | one-hour entropy census | a shipped format at or below 0.80 | else record declined |
| MOEM-18, 19, 21 | one probe each | per entry | record |

## Alternatives Considered

"Rejected by author" marks a choice you made while this was drafted. "Not
chosen" is a drafting choice covered by approval of the technical plan.
"Closed" cites an earlier record; D numbers are rows of the declined register in
`SPEEDUP-IMPROVE.md`, and upstream results there were not reproduced here.

### Alternative A: Build the io-free arm behind a cargo feature

*   **Pros**: The code cannot exist in a shipped binary.
*   **Cons**: The lab needs a separately built worker.
*   **Reason for Rejection**: Not chosen: turbospark#329 contains synthetic acceptance with a runtime probe
    only the lab installs, and this follows it. The weaker containment is the
    price.

### Alternative B: Change the cache policy on hit rate alone

*   **Pros**: Replay is quick and needs no GPU.
*   **Cons**: An LFU decay arm raised hit rate and lost 17% to 50% decode.
*   **Reason for Rejection**: Closed (`docs/EXPERT_ROUTING.md`). Replay only gates a paired A/B.

### Alternative C: Warm next-layer prefetch

*   **Pros**: Hides read latency when misses are common.
*   **Cons**: 1.03x to 1.85x total bytes at 70.6% recall.
*   **Reason for Rejection**: Closed, D1. A cold sweep is still owed (MOEM-07).

### Alternative D: Entropy-code the expert blobs

*   **Pros**: Fewer bytes read.
*   **Cons**: About 10% saving on INT4 g64, plus a decode step before the kernel.
*   **Reason for Rejection**: Closed for that format, D5. A census may reopen it for other formats
    (MOEM-17).

### Alternative E: Shrink arbitrary cache slots during a long prompt

*   **Pros**: Frees the most memory.
*   **Cons**: Slot indices are bound into argument buffers and protect sets.
*   **Reason for Rejection**: Not chosen: if MOEM-15 is built, it loans a fixed trailing region.

### Alternative F: Bypass the page cache for every read

*   **Pros**: Predictable cold behaviour.
*   **Cons**: Loses 25% to 35% on this 36 GB host.
*   **Reason for Rejection**: Closed (`docs/EXPERT_ROUTING.md`).

### Alternative G: The io-free arm only in a debug or lab build, as the source plan requires

*   **Pros**: Cannot be reached from a shipping binary.
*   **Cons**: A separately built lab worker.
*   **Reason for Rejection**: Rejected by author: kept the runtime probe. This is weaker containment than
    the source plan asks for.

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
*   [speedup-kern.md](speedup-kern.md): kernels and host path
*   [speedup-serv.md](speedup-serv.md): serving, caching and prefill
*   [speedup-qfam.md](speedup-qfam.md): quantization, families and media

## Detailed Implementation Plan

Scope: technical plan sections 1 to 4. Section 5 rows are runs or later designs.
Needs turbospark#329 merged.

### Order

1.  io-free arm and one ceiling reading. Apply the 10% stop rule.
2.  Replay arms on captured traces.
3.  Engine changes, each only for the arm that won.
4.  Slot curve and ballast runs (no code).

### Step 1: io-free arm

*   `crates/streaming/src/lab_probe.rs` (Create), `crates/streaming/src/lib.rs`
    (Modify): thread-local `install` and `take`, no environment variable, same
    shape as `runtime/src/spec_probe.rs`.
*   `crates/streaming/src/pread_streamer.rs` (Modify): with the probe installed,
    executing a plan skips the reads and still commits the plan.
*   `crates/lab/src/worker.rs`, `crates/lab/src/args.rs`,
    `crates/lab/src/cli.rs` (Modify): arm flag
    `~fake-io` installs the probe.
*   `crates/lab/src/gates.rs`, `integrity.rs` (Modify): a run with it is
    unquotable, refused by every gate and digest compare.
*   `crates/streaming/tests/lab_probe.rs` (Create): reads counted as zero with
    the probe, unchanged without it; a second thread is unaffected.
*   `crates/lab/skill/references/commands.md` (Modify): document the arm.

### Step 2: replay

*   `scripts/expert_policy_replay.py` (Modify): `expected` and `epoch_admit`
    arms; `--prefill-mode current|evict-first|recency`; train-on-one-trace,
    evaluate-on-another.
*   `scripts/test_expert_policy_replay.py` (Modify): one hand-computed trace per
    new arm.
*   `docs/EXPERT_ROUTING.md` (Modify): the results, wins and losses.

Win rules, one per entry:

*   Admission and eviction (MOEM-01): beats both engine LFU and ClassLRU by about
    3 points of re-read-miss reduction at the shipped `auto` slot count.
*   Prompt training (MOEM-02): hit rate over decode tokens 1 to 16 gains more
    than 5 points at 16 to 96 slots. Also report tokens 1 to 64, bytes read, and
    a multi-turn replay; a multi-turn loss blocks a default.

### Step 3a: prompt reads do not train the cache (only if replay wins)

*   `crates/streaming/src/expert_cache.rs` (Modify): `CacheUse` (`Decode`,
    `Prefill`) on `plan_if_possible`. `Prefill` skips use counts and the halving
    schedule, and ranks its misses first for eviction.
*   `crates/streaming/src/pread_streamer.rs` (Modify): the streamer holds the
    current use, with a setter, and passes it to the cache. Family call sites
    stay unchanged.
*   `crates/runtime/src/producer.rs` (Modify): `set_cache_use`, default no-op.
*   `crates/runtime/src/real_forward_traits.rs` (Modify): forward to the
    streamer.
*   `crates/runtime/src/raw_completion.rs`,
    `crates/runtime/src/raw_completion_chunked.rs`,
    `crates/runtime/src/speculative.rs` (Modify): set `Prefill` around prompt feeding and restore
    `Decode` on every exit path, including errors and cancel.
*   `crates/lab/src/knobs.rs` (Modify): `TURBOSPARK_EXPERT_PREFILL_TRAINS`,
    default keeps today's behaviour.
*   `crates/runtime/tests/raw_completion.rs` (Modify): mode restored after a
    cancelled prefill.

### Step 3b: admission (only if an admit arm wins)

*   `crates/streaming/src/expert_cache.rs` (Modify): the winning admit rule with
    the margin and bounce count replay selected; bounce slots join `protected`.
*   `crates/lab/src/knobs.rs`, `docs/ENV.md` (Modify): knob `expert_admit`,
    default off.
*   `crates/model-io/src/expert_cache_policy.rs` (Modify): charge bounce slots in
    the footprint estimate.

Both 3a and 3b also update `CHANGELOG.md` and `docs/EXPERT_ROUTING.md`.

### Verification Plan

*   **Build and tests**: the four `cargo` commands; the two Python test files.
*   **Gate**: `decode_digest` equal per arm; memory oracle for the family run.
*   **Prompt-training success**: time to the first 32 decode tokens after an 8K
    prompt on a streamed install, with a primer pass.
*   **Success**: interleaved ABBA, cold and warm, higher tok/s or fewer physical
    MiB per token with warm tok/s not lower. A replay win alone ships nothing.

## Entry ledger

Every entry in this area. "Plan" is the disposition in `SPEEDUP-IMPROVE.md` (a working file
outside the repository, which holds the full entry text). "State" is from the first pass
recorded in `docs/SPEEDUP_PLAYBOOK.md` on this branch, 2026-11-26, corrected where the
tslab branch (turbospark#329) showed otherwise. The Mac holds Inkling 2 Mini installs and
had 13 to 14 GiB free.

| Id | Entry | Plan | State |
|---|---|---|---|
| MOEM-01 | Admission and eviction arms for the slot cache (frequency-gated admit with bounce slot, hysteresis swap, expected-reuse EMA, epoch admit, ClassLRU decode A/B) | DO-NOW | admit arm in #329, no capture replayed |
| MOEM-02 | Prompt reads must not train the decode cache; prompt-end recency wave order | DO-NOW | trace positions in #329, policy arms not found |
| MOEM-03 | Persist and seed expert use counts across launches (and heat-ordered preload) | QUEUE | queued, not started |
| MOEM-04 | Timing-only "io-free ceiling" arm for streamed decode and prefill | DO-NOW | listed under #329 in the notes; no code found there |
| MOEM-05 | Slot-count curve in pairs, live-availability sizing, and a compressor canary | DO-NOW | workflow built in #329, curve not measured |
| MOEM-06 | Memory-ballast arm to emulate a 16/24 GB Mac on the 36 GB host | DO-NOW | built in #329, never run with a model |
| MOEM-07 | Cold-regime read-ahead: hint-only announce sweep, two-priority queue with cancel and promote | QUEUE | queued, not started |
| MOEM-08 | Price layer-major prefill, expert-major chunks and bigger prefill chunks on one trace | DO-NOW | replay built in #329, no long-prompt capture |
| MOEM-09 | Idle-gap probe for GPU allocation eviction, then residency set | DO-NOW | probe built in #329, see KERN-05 |
| MOEM-10 | GPU clock keep-alive while expert reads are slow (disk-bound installs only) | CONTESTED | contested, not settled |
| MOEM-11 | Cache-conditional expert dropping in decode (lossy, opt-in) | NEEDS-DATA | needs data, not started |
| MOEM-12 | Price speculative verify width by streamed expert-union bytes (cap depth by residency) | NEEDS-DATA | needs data, not started |
| MOEM-13 | Overlap resident-hit routes with in-flight miss reads | QUEUE | queued, not started |
| MOEM-14 | Sudo-free page-cache eviction (`msync(MS_INVALIDATE)`), file-age hygiene and load-window pressure metrics | DO-NOW | built and tested in #329 |
| MOEM-15 | Prefill-time slot loan or shrink-and-restore (elastic cache) | NEEDS-DATA | needs data, not started |
| MOEM-16 | Router-usage-banded bits and size-class slots for banded packs | NEEDS-DATA | needs data, not started |
| MOEM-17 | Lossless entropy coding of streamed expert blobs (rANS) | CONTESTED | contested, not settled |
| MOEM-18 | Is the load guard over-conservative? Measured admission headroom | NEEDS-DATA | needs data, not started |
| MOEM-19 | SSD interference of snapshot spill with expert reads | NEEDS-DATA | needs data, not started |
| MOEM-20 | Second drive for expert reads (bandwidth-weighted split) | DECLINE | declined |
| MOEM-21 | Chunked no-copy wrap for installs over `maxBufferLength` (probe) | NEEDS-DATA | needs data, not started |

--------------------------------------------------------------------------------

*Drafted with EGM*
