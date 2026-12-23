# Expert residency: the slot cache is a copy nothing asked for

The routed experts of an MoE install can be read IN PLACE out of an `mmap`
instead of being `pread`-copied into a pinned slot. On the real Gemma 4 install
that is **84% less counted memory and 35% more decode throughput, with
byte-identical output**.

This page records what was measured, what it costs, and why the `pread`
streamer stays.

## The two paths

```text
STREAMED (default)
  packed_experts/layer_NN.bin --pread--> AlignedSlot --wrap--> MTLBuffer --> kernel
     (page cache)              memcpy      (pinned)    no copy    reads in place

MAPPED (TURBOSPARK_EXPERT_RESIDENCY=mapped)
  packed_experts/layer_NN.bin --mmap--> MTLBuffer --> kernel
     (page cache)              no copy    no copy     reads in place
```

Nothing downstream of the streamer ever wanted the copy. `crates/gpu`'s
`moe_decode.rs` header has always said the decode kernels read expert weights
in place from "streamer slots **or any other page of memory**" through the
`RoutedBlobs` argument buffer, and `RoutedBlobsBuffer::bind` has always taken
`(buffer, offset)` pairs. The slot cache exists because the streamer copies.

So the change is one expression at the dispatch site: a blob reference becomes
`(mapped_layer_buffer, expert_offset)` instead of `(slot_buffer, 0)`. No kernel
changed, no argument buffer changed, no shader changed.

## Measured

Apple M4 Max, 36 GB, macOS 26.5.2. Real `~/models/gemma4.gturbo` (Gemma 4
26B-A4B, 128 experts of 3.2 MiB over 30 layers, 12.3 GB expert table).

**RE-MEASURED 2026-08-29** on AC. The original capture (2026-08-23) predates
`--prefill-chunk` becoming the default on 2026-08-26, so it described a
configuration nobody runs; the superseded pair was 3,721 -> 606 MiB and
51.9 -> 69.8 tok/s. Both halves reproduced within drift, and the conclusion is
unchanged.

### Memory

`/usr/bin/time -l`'s `peak memory footprint` line, which IS `phys_footprint`.
Slot count `auto`, resolving to 32 on this machine -- recorded because a frozen
peak is a peak at ONE context window and ONE slot count (AGENTS.md Gotcha 58),
and the protocol's own runs pin 16 rather than 32.

| | streamed | mapped |
|---|---:|---:|
| peak phys_footprint | 3,652 MiB | **559 MiB** |
| maximum resident set size | 3,448 MiB | 432 MiB |

Two runs of each arm, and this is the reproducible half: the streamed peak read
3,652.5 and 3,652.0 MiB (0.01% apart) and the mapped 560.9 and 557.5 (0.6%).

The 3,093 MiB difference is the slot cache, and the arithmetic says so rather
than the label: `32 slots x 30 layers x 3.2 MiB` is 3,072 MiB.

### Throughput

Interleaved pairs after a discarded warmup, greedy, 400 new tokens.
Interleaved rather than batched because run-to-run spread here is wider than
many single changes (CLAUDE.local.md's standing rule) -- and on this capture
that rule is what made the number readable at all.

| pair | streamed tok/s | mapped tok/s | ratio |
|---|---:|---:|---:|
| 1 | *35.668* | 69.660 | *1.95* |
| 2 | 53.240 | 69.678 | 1.31 |
| 3 | 53.725 | 68.740 | 1.28 |
| 4 | 53.804 | 67.778 | 1.26 |
| 5 | *47.752* | 68.456 | *1.43* |
| 6 | 54.335 | 70.003 | 1.29 |

**1.28x decode**, from the four pairs in roman type: 1.31 / 1.28 / 1.26 / 1.29,
spread 3.8%. Median 53.8 tok/s streamed against 68.7 mapped.

**THE TWO ITALICISED PAIRS ARE EXCLUDED AND THE REASON IS IN THE STREAMED
COLUMN, NOT THE RATIO.** Pair 1's streamed arm reads 35.668 against a 53.2-54.3
cluster and pair 5's reads 47.752; the mapped column is flat across all six
(67.8-70.0, 3.2%). So both excluded ratios are a depressed DENOMINATOR rather
than a better numerator, which is what a ratio column alone cannot show and a
mean over all six would have hidden -- it would read 1.42x, higher than any
clean pair.

**Pair 1 is the trap this page already recorded, reproduced.** The first
measurement of this feature read 1.99x and was wrong, because its streamed arm
paid a cold GPU and a cold page cache (AGENTS.md Gotcha 20); pair 1 here reads
1.95x for the same reason, one warmup being enough for the GPU and not for the
page cache after the mapped footprint runs. The 2x figure should not be quoted.

**THE MACHINE WAS NOT QUIET AND THAT BIASES THIS UPWARD, not down.** Another
session was compiling throughout (two `rustc` at ~33%, load average ~4.5), and
the reproducibility gate this capture opened with -- three identical streamed
arms, `crates/bench` Gotcha 23 -- FAILED it at 52.2 / 46.8 / 43.8, a 19% spread.
Interleaving is what rescued it, and it licenses the RATIO rather than the
absolute rows. The direction of the residual bias is knowable: CPU contention
depresses throughput, the streamed arm does `pread` (CPU work) where the mapped
arm does none, so contention costs the streamed arm more and 1.28x is a ceiling
on the honest figure rather than a floor. Re-measure on a genuinely idle machine
before tightening it.

The mapped arm's own stability across all six pairs is a result in itself: no
`pread` means no cache-warming variance, which is the same property the phase
counters show directly below.

### Byte-identity

**A THREE-WAY comparison per sampling mode, not on-vs-off** (2026-08-29). An
on-vs-off comparison inside ONE binary cannot say the default path did not
move: both of its arms carry whatever the change did. The third arm is a
binary built from the commit before this landed, which is the only one that
can (`crates/runtime` Gotcha 22 set the precedent for the MXFP4 pair).

| arm | greedy | sampled |
|---|---|---|
| PRE-CHANGE binary | `cf23477ee3eb8fa753322c93544ee517` | `3b02cc85dccc90f8e985eb7ed525d168` |
| post-change, seam off | `cf23477ee3eb8fa753322c93544ee517` | `3b02cc85dccc90f8e985eb7ed525d168` |
| post-change, mapped | `cf23477ee3eb8fa753322c93544ee517` | `3b02cc85dccc90f8e985eb7ed525d168` |

Both modes are run, because greedy is `argmax` and `argmax` is invariant under
every monotone transform of the distribution -- it stays byte-identical to
correct through bugs that destroy sampling entirely (AGENTS.md Gotcha 16).

That identity is expected STRUCTURALLY rather than hoped for: the same bytes
reach the same kernels in the same order. The routed slots are still dispatched
in the router's own ranking in both modes, which is what keeps output stable
across residency modes for exactly the reason it is stable across slot counts
(AGENTS.md Gotcha 27).

### The mapped arm is proven to have ENGAGED

Byte-identity is necessary and NOT sufficient, and on this feature the
insufficiency is the whole hazard: a seam that silently did nothing would also
be byte-identical, and would then be measured as the streamed engine and
reported under the mapped label. That is not hypothetical --
`TURBOSPARK_ROUTED_BATCH` shipped with exactly that failure on the MoE `llama`
family (`crates/runtime` Gotcha 22).

`TURBOSPARK_PHASES=1` on the same install and prompt, 60 new tokens, settles it:

| | streamed | mapped |
|---|---:|---:|
| expert io (`pread`) | 605.6 ms (32.3% of the run) | **0.0 ms (0.0%)** |
| expert cache | 19,200 requests, 15,078 hits (78.5%), 4,122 misses | 19,200 requests, 19,200 hits (100%), 0 misses |

Zero `pread` time and a 100% hit rate are what "every expert is already
addressable" looks like from the counters, and neither is reachable by a mode
that quietly fell through to the streamer.

## The footprint result, stage by stage

`crates/bench/tests/mapped_expert_probe.rs` maps the whole 12.3 GB table as 30
per-layer files and samples `phys_footprint` at four points:

| stage | phys_footprint | delta |
|---|---:|---:|
| baseline | 31.9 MiB | |
| after `mmap` of 12.3 GB | 31.9 MiB | +0.0 |
| after 30 `newBufferWithBytesNoCopy` wraps | 34.8 MiB | +2.9 |
| after ONE GPU expert read | 174.1 MiB | +139.2 |
| after one expert on each of 30 layers | 174.2 MiB | +0.1 |

**The last row is the one that settles it.** That sweep faulted in ~96 MiB of
fresh file-backed pages across 30 separate mappings, read by the GPU, and moved
the counter by 0.1 MiB. The +139.2 above it is one-time MSL pipeline
compilation, not pages -- the sweep reuses the same pipeline and pays nothing.

This refutes AGENTS.md Gotcha 19 as it stood ("`newBufferWithBytesNoCopy` makes
Metal pin the range"). That claim was never measured, and it already
contradicted Gotcha 40 and the 2026-08-18 recommendation-engine work; two
entries disagreed with it and it survived anyway.

## What it costs, and why the streamer stays

**Pages nobody is charged for are pages the OS may evict.** The slot cache's
virtue is that it PINS a bounded working set. A mapping hands residency to the
kernel, which is right on a machine that can hold the table and wrong on one
that cannot. `crates/streaming` Gotcha 3 is explicit that on a cold or
memory-tight machine this path is genuinely disk-bound.

**A cold mapping pays its faults up front.** The very first mapped run on this
install read `prefill=21tok/74.77s` against the streamed arm's 2.53s, because
it faulted 12.3 GB in from disk. Warm, the same prefill reads 1.48-1.60s
against 0.97-1.06s -- still ~50% slower, because a page fault costs more than a
memcpy from an already-warm page cache. That per-page cost is paid ONCE; decode
over 400 tokens is where the 1.35x comes from. So the trade is a one-time
fault cost for a permanently faster steady state, and it is a bad trade for a
process that opens a model, emits ten tokens and exits.

Both of those are why this is a MODE and not a replacement, and why it must
resolve DOWN to the streamer rather than up.

**The streamed arm's cold cost is set by its slot count, measured 2026-10-12.**
On the same Gemma 4 install with the page cache purged and `F_NOCACHE` set
(1.00x physical), streamed decode was 10.6, 16.0 and 39.2 tok/s at 16, 32
and 64 slots, against 45.6, 50.8 and 52.3 warm. That is the streamed side of
the cold-or-memory-tight trade named above. The mapped arm was NOT measured
under the cold condition, so this page still has no cold comparison between
the two modes. See `docs/EXPERT_ROUTING.md` for the table and its caveats.

## This does not contradict upstream, it extends it

`DEVIATIONS.md` records a Swift finding that bounded `pread` BEATS `mmap` for
cold experts, 2.79 against 9.88 ms, and that is why this port took the pread
path. That result reproduces here: the first mapped run on a cold page cache
prefills in 74.8s against 2.5s.

What upstream measured was COLD LATENCY. What is new is the WARM steady state
(1.35x decode, because a fault is paid once and a memcpy is paid every token)
and the MEMORY axis, which that experiment did not look at at all. Both
findings are correct and they are about different operating points, which is
why both paths ship rather than one replacing the other.

## Status

- **Implemented for FOUR of the five MoE flows since 2026-08-30**: Gemma 4
  (the original), `qwen` (`QwenGdnMoe`), `llama` (both `Llama` and
  `Qwen3Moe`, which share one flow), and `gptoss`. Each family's
  per-token routed encoder(s) carry the same fork Gemma 4's does: skip the
  plan/`pread` and read straight out of the mapping when
  `self.mapped.buffers[layer].is_some()`, otherwise the unchanged streamed
  path. `mapped_residency_refusal` (`real_forward_init.rs`) is the single
  whitelist gate, still a pure function of the family, and now admits
  `Gemma4 | QwenGdnMoe | Llama | Qwen3Moe | GptOss`. Verified on real
  installs: `~/.turbospark/models/qwen3moe.gturbo` (the `llama` flow's
  `Qwen3Moe` half, 128 experts/48 layers) and
  `~/.turbospark/models/gptoss-20b.gturbo` both reproduce byte-identical
  greedy output between the streamed and mapped arms, and
  `TURBOSPARK_PHASES=1` shows the same fingerprint Gemma 4's own capture
  does: `expert io (pread): 0.0 ms (0.0%)` and a 100% cache hit rate.
  `qwen`'s own family (`QwenGdnMoe`) was verified on the synthetic fixture
  (`crates/runtime/tests/mapped_expert_residency_qwen.rs`) and, since
  2026-10-15, on two real installs whose tables do not fit what the GPU will
  keep wired. See "Mapped residency wires the table" below: both are now
  refused by the fit guard.
  **Only `DeepseekV4Flash` remains refused**, and it stays refused for an
  unrelated reason: compressed attention is not wired at all yet
  (`crates/runtime/src/real_forward_init.rs::validate_arch_config`), so no
  install of that family can open regardless of residency mode.
- **`TURBOSPARK_ROUTED_BATCH=1` and this mode cannot be combined, on every
  family that has a batched routed driver.** Gemma 4's own conflict lives at
  `families/gemma4/moe_batch.rs`; the same guard was added to
  `families/gptoss/moe_batch.rs` (its MXFP4 batched pair) and
  `families/qwen/moe_batch.rs` (its batched VERIFY pass, reachable only
  through a synthetic MoE+MTP fixture since no published MoE conversion of
  that architecture carries an ingestible speculative head). `llama` needs no
  such guard: it has no batched-routed-prefill driver at all, so there is no
  second seam to reconcile. Every guard binds one buffer per CACHE SLOT
  (`MoePrefillRoute::slot` indexes that array) and this mode has no slot
  cache: it has one buffer per layer plus a per-expert offset, and the
  experts to bind are the SUB-BATCH's union, which changes inside the layer
  loop. Serving both means re-binding per sub-batch rather than per layer,
  which is a change to that driver rather than a branch in it. Deleting the
  refusal was measured rather than reasoned about on Gemma 4: the run trips
  `assert!(!blobs.is_empty() ...)` in `gpu::moe_prefill_batch`'s argument
  encoder, a plain `assert!` that aborts in release, naming neither seam.
  The refusal is at the DRIVER rather than at `open` because
  `set_routed_batch_prefill` can flip that seam after open; confirmed firing
  by name on the real gptoss install (both seams named in the error).
- The DEFAULT chunked-prefill path is unaffected and needs no second arm:
  with `TURBOSPARK_ROUTED_BATCH` unset, Gemma 4's chunked driver runs its routed
  half through `encode_gemma4_layer_routed_moe` -- the same function the
  sequential decode path uses, and the one carrying the mapped branch.
- Behind `TURBOSPARK_EXPERT_RESIDENCY=mapped`, off by default, an A/B seam in
  the shape `TURBOSPARK_ROUTED_BATCH` and `TURBOSPARK_BATCHED_GEMV` already have:
  both arms must produce identical tokens, so it is a seam first and a feature
  second.
- The measurement harnesses remain pinned: `turbospark-bench`, the memory
  oracles and the quality gates must not sense a knob that moves prefill and
  footprint by this much (AGENTS.md Gotcha 35). User-facing CLI, server and
  C ABI opens may use the policy because their resolved mode is reported and
  the same mode is used for admission sizing.
- Every frozen row in `crates/bench` is a STREAMED row and stands unchanged. A
  mapped row is a new row, not a re-freeze.
- **The VISION TOWER has its own mapped arm since 2026-08-30, behind its OWN
  seam, `TURBOSPARK_VISION_RESIDENCY=mapped`, never `TURBOSPARK_EXPERT_RESIDENCY`.**
  Reusing the routed variable would move the tower silently for anyone A/Bing
  routed residency, which is the exact silent-ignore failure
  `mapped_residency_refusal`'s own doc comment exists to prevent, one seam
  over. There is no per-family refusal function for it either: the tower is
  family-agnostic (any install with `arch.vision.is_active()` runs the same
  code), so the only gate is whether the tower opens at all, and
  `MappedExpertLayer::open`'s `layout.num_layers > 0` precondition is
  trivially satisfied by the tower's own `packed_vision/` layout, which is
  always exactly one "layer" of `depth` blocks.

  The shape differs from the routed case in one way that matters: the
  routed arm maps ONE `MetalBuffer` PER LAYER (`MappedResidency::buffers`
  is a `Vec`), while the tower has only one pseudo-layer, so
  `VisionTower` maps a SINGLE buffer over the WHOLE tower and
  `block::encode_block` gained a `base: u64` parameter
  (`mapped_layer.expert_offset(n)`) added to every `roles.at(role)` call, since
  a block's twelve named sub-tensor roles are offsets relative to the START of
  that one block's own blob -- true for the pread arm because
  `slot_buffers[slot]` wraps exactly one pread'd block starting at 0, and
  false for the mapped arm's buffer, which wraps every block concatenated. The
  pread call site passes `base = 0`, a no-op addition, which is what makes the
  change verifiable as byte-identical rather than merely argued.

  Landed in two steps, per this page's own rule for isolating causes: first
  the mapping alone with the per-block `commit_and_wait` unchanged for both
  arms, then a second step dropping that wait for the MAPPED arm only (the
  pread arm keeps it; it is what makes the synchronous `pread` into the next
  slot safe with no fence). The mapped arm has no pread step and no
  per-block-overwritten slot, so the wait there was pure CPU-side
  serialization; correctness rests on the same commit-order guarantee this
  page's own routed rows already rely on. The wait is NOT dropped when a
  per-block host readback is requested (`run_with_stages`'s cross-engine
  capture, or `TURBOSPARK_VISION_OVERFLOW`), since those need the GPU to have
  actually finished before reading `s.x` from the host -- both still
  `commit_and_wait` per block, unchanged.

  Verified on the synthetic fixture
  (`crates/runtime/tests/mapped_vision_residency.rs`): both arms produce
  byte-identical `VisionEmbedding` rows on the same image, AND
  `RealForwardRunner::vision_residency_is_mapped()` (`None` before the first
  image, `Some(bool)` after) proves the mapped arm actually engaged rather
  than silently falling through to pread -- mutation-checked, and the
  engagement mutation reddens ONLY that assertion while leaving the
  byte-identity one green, which is exactly the silent-fallback failure the
  accessor exists to catch. No real-install run yet; see Not done.

## Mapped residency wires the table (2026-10-15)

The first real `QwenGdnMoe` mapped runs collapsed. Fish Audio Drama 3's trunk
(40 layers, 16.88 GiB table, 2.38 GiB resident) decoded at 8.6 s per frame
mapped against 48 ms streamed. MiniCPM-V 4.7's trunk (15.94 GiB table, 4.54
GiB resident) decoded text at 0.155 tok/s mapped against 11.2 streamed. A
`sample` showed the Metal queue thread blocked inside
`IOGPUCommandQueueSubmitCommandBuffers`.

`crates/bench/tests/mapped_residency_cycle_probe.rs` reproduces it without a
model. It maps every layer file as one no-copy buffer and times one INT4
GEMV per submission while walking the first n layers in order, as a decode
does. Apple M4 Max, 36 GiB, Drama 3's trunk:

| Held during the walk | Last fast n (GiB mapped) | First slow n (GiB mapped) | Slow pass |
| --- | ---: | ---: | ---: |
| nothing, calm host | 40 (16.88) | none | |
| nothing, parallel compiles at load 16 to 17 | 35 (14.77) | 40 (16.88) | 70 to 179 ms |
| 16 GiB of incompressible memory | 25 (10.55) | 30 (12.66) | 156 to 160 ms |

A fast pass is 0.09 to 0.16 ms. Mapping only the first 128 or 192 experts of
every layer keeps all 40 buffers fast (8.4 and 12.7 GiB), and every variant
reads the same four experts per layer. So the limit is the bytes bound, not
the buffer count and not the pages read.

**The GPU wires every bound no-copy mapping in full.** On a calm host, total
wired memory rose from 5.4 to 22.7 GiB within two seconds of the probe
binding all 40 layers, and fell back to 5.5 GiB when it exited. That is the
whole table, and `phys_footprint` never sees it, which is why the footprint
table above reads the mapping as free. Wired memory is capped near Metal's
`recommendedMaxWorkingSetSize` (28.08 GiB here, 78% of RAM) and is shared
with everything else on the machine. Past it the driver unwires a layer, the
next pass that binds it re-wires all of it (about 2.6 GB/s), and an in-order
walk misses on every layer. Under that pressure a slow Drama run held only
10.5 to 12.3 GB wired in total. Gemma 4's 12.3 GB table left enough room on
this host, which is why its rows above held.

**The guard.** `model_io::mapped_residency_fits` admits mapped residency only
when resident weights plus the expert table plus `MAPPED_WIRED_RESERVE_BYTES`
(10 GiB until 2026-12-12, now 9 GiB: 5.4 GiB wired at idle here, plus the
rest of the process and a margin; the change and its risk are in the Qwen 3.6
section) fit in the working set. `runtime::real_forward_init` applies it in
both `open_expert_streamers` and `resolve_expert_residency_for_install`, so
admission and the open agree. Mapped asked for by name (the flag or
`TURBOSPARK_EXPERT_RESIDENCY=mapped`) past it is refused with the reason, and
`auto` resolves down to streamed. Drama 3 (19.26 GiB) and MiniCPM-V 4.7
(20.48 GiB) are refused on this machine.

The trade is deliberate. On a calm host Drama 3 decoded mapped at 29.5 ms per
frame, faster than streamed, and the guard gives that up. The same install
collapses 180 times under ordinary background load, and nothing at open time
can tell which host it will get. The guard cannot make mapped residency safe
under arbitrary pressure either: with 16 GiB held elsewhere, the walk
collapsed at 12.66 GiB, under Gemma 4's table. It only refuses installs that
are marginal even on a quiet machine.

Decided 2026-10-15: past the budget, mapped residency asked for by name stays
refused. Allowing it with a warning was the alternative, and it was declined
because the collapse depends on load the open cannot see.

## Landed since: the flag, the mode-first budget, and the eviction probe
(2026-09-11, ROADMAP P1 item 3)

- **`--expert-residency auto|streamed|mapped`** exists on `turbospark-check`
  and `turbospark-server` (`model_io::ExpertResidency`, resolved by the ONE
  resolver `runtime::resolve_expert_residency`, which the open, all front
  ends' `committed_breakdown_with_residency` sizing and the startup lines all
  share so the budget arithmetic and the allocation cannot disagree about
  which mode was chosen). `Auto` defers to the
  `TURBOSPARK_EXPERT_RESIDENCY=mapped` seam when set. Otherwise it selects
  mapped only when the minimum streamed cache does not fit the measured
  headroom budget, and only for a family already wired for mapped access;
  ordinary installs retain the streamed default. Under mapped residency the
  committed breakdown budgets ZERO slot bytes, which is the whole
  3-GiB-per-open difference between the two arms.
- **The eviction probe ran** (`crates/bench/tests/
  mapped_residency_eviction.rs`, real gemma4, Apple M4 Max, battery): a
  DIRTY allocation of the full 30.9 GB budget (physical minus resident
  minus a 6 GB reserve) never pushed the kernel past Nominal -- macOS
  absorbed it in compressed memory -- and the decode DURING that pressure
  read 66.2 tok/s against the 62.9 warm window (105%, within jitter), with
  +169 faults against the warm window's +0. After release, 62.6 tok/s
  (99.5% of warm). The honest reading is NARROW: on this machine, the
  strongest pressure this bounded probe can induce does not evict a HOT
  expert mapping (a decode touching all 30 layers' experts every token
  keeps them hot, and eviction targets idle clean pages), so no
  mid-decode cliff was observable. It is NOT a statement about exhaustion
  (the kernel never reached Warn) or about a COLD mapping after idle --
  the cold-prefill numbers above already cover that half. `auto` therefore
  still resolves down to streamed; flipping it up would want a probe that
  reaches real pressure (a bigger machine's workload or a lower reserve)
  and a doc update saying so.

## Resident experts (2026-11-21)

A third mode, `resident`: the family copies every expert into its own GPU
buffers at open, routes on the GPU and reads the selected experts in place,
so a token needs no host round trip per layer. Inkling 2 and, since
2026-12-12, `QwenGdnMoe` (reading the mapped buffers in place; `auto` takes
it only with headroom at open and no DFlash2 drafter; see the Qwen 3.6
section) have the flow
(`runtime::resident_residency_supported`); other families refuse an explicit
request by name. `auto` picks it there when the resident weights,
the whole expert table and the mapped reserve fit Metal's working set
(`model_io::mapped_residency_fits`, the same wiring bound; the Mini needs
3.0 + 14.6 + 9 GiB of a 36 GB M4 Max's 28.1 GiB), and otherwise falls to
the streamed rule. The streamer is still opened, at top-k slots, and never
read. Measurements and the exactness caveat are in
`docs/INKLING2_PHASE0.md` and `crates/lab/families/inkling2_loop.json`.

## Qwen 3.6 35B-A3B: mapped residency and GPU routing (2026-12-11, 2026-12-12)

Question: llama.cpp and Splash keep every expert in GPU memory and route on
the GPU. Should `QwenGdnMoe` get a `resident` flow like Inkling 2's?

**Verdict: the lever is real and the host decides whether it is usable.**
The install (`~/models/qwen36-35b-a3b-dflash2.gturbo`, 40 layers, 256 INT4
g64 experts of 1.69 MiB, 16.88 GiB table, 1.74 GiB resident) is the same
table size as Drama 3's trunk above. With desktop memory freed, mapped
decodes about 1.2x faster than streamed with an identical greedy stream, and
the remaining wall time is mostly the 40 per-layer host syncs. GPU routing
(`--expert-residency resident`, built 2026-12-12, section below) removes
them: about 101 tok/s against 55 streamed, 1.8x, with a greedy stream that
differs from streamed only through routing-weight rounding. Under ordinary
desktop memory load, mapped collapses and even streamed loses a third of its
speed. Since the pressure test, `auto` picks resident only with headroom
measured at open and no DFlash2 drafter (section below). The reserve was
lowered from 10 to 9 GiB on 2026-12-12 (user decision) so the guard admits
this install, mapped or resident, on a 36 GB Mac.

### Memory-loaded host (2026-12-11)

**Host state, so none of the numbers below is a benchmark.** Apple M4 Max,
36 GB, AC power, CPU quiet (load from the measuring build decayed, no compile
running). Memory was NOT quiet: desktop apps and several agent sessions held
about 2.8 GB of swap and 4.8 GiB of compressor pages, with 0.6 GiB free.
That is this machine's ordinary working state, which is the point: the
collapse below is what a user on it would get. Greedy, `--speculative off`,
one code prompt (52 prompt tokens, 128 new), `TURBOSPARK_PHASES=1`.

| arm | tok/s | expert io (pread) | layer cb1 wait | hit rate | peak footprint |
|---|---:|---:|---:|---:|---:|
| streamed, 96 slots (auto), 3 runs | 35.1 / 35.5 / 38.8 | 14.6 to 15.1 ms/token | 10.2 to 11.6 ms/token | 84.2% | 7.0 GiB |
| streamed, 128 slots | 32.3 | 15.2 ms/token | 13.2 ms/token | 87.4% | 9.1 GiB |
| streamed, 192 slots | 30.4 | 15.6 ms/token | 14.9 ms/token | 89.1% | 13.4 GiB |
| mapped, reserve forced to 9 GiB | about 0.13 (80 tokens in 10 min, stopped) | | | | |

- **Mapped collapsed under this load.** With the reserve lowered by a
  local, uncommitted patch (mapped fits at a 9 GiB reserve:
  16.88 + 1.74 + 9 <= 28.08), the run reproduced the 2026-10-15 collapse.
  Only 8.6 GiB was wired system-wide while it ran, so the driver was not
  holding the table.
- **More resident memory is slower, not faster, on this host, and the loss
  is not in pread.** A second pass with `TURBOSPARK_EXPERT_DISK_IO=1`, run
  ABAB (96, 192, 96, 192 slots; 35.2, 31.4, 35.8, 31.4 tok/s):

  | slots | requested | physical (disk) | pread | layer cb1 wait | GPU busy cb1 |
  |---:|---:|---:|---:|---:|---:|
  | 96 | 85.3 MiB/token | 58.8 to 60.5 MiB/token (0.69 to 0.71x) | 16.6 to 17.3 ms | 11.1 ms | 5.71 ms |
  | 192 | 59.0 MiB/token | 50.1 to 50.3 MiB/token (0.85x) | 14.6 ms | 14.3 ms | 5.84 ms |

  Even at the default, about 70% of the pread bytes come from disk: the page
  cache does not hold the table on this host. 192 slots cut pread by about
  2.3 ms/token and added about 3.2 ms/token of layer sync wait, with the
  same GPU busy time. So the extra cost sits between commit and completion,
  outside measured GPU work. The cause is not established. Residency or
  paging cost that scales with the process's pinned GPU memory under
  pressure would fit, and would hit a design that wires the whole table
  harder. The per-token figures divide by 179 forward passes (prefill
  included), as the phase footer does.

### Memory freed (2026-12-12)

Same machine, binary, prompt and flags, after the MCP servers of about ten
agent sessions, Brave and other desktop apps were closed: 9.6 GiB free, swap
0.6 GB, compressor 0.9 GiB, about 14.4 GiB non-reclaimable (anonymous,
compressor and wired). AC power, load average about 2.9, no compile running.
Still not an idle machine (the Claude app and one agent session were open),
so these are interleaved ratios, not frozen rows. A discarded mapped run
(cold page cache: 58.0 tok/s, prefill 7.5 s) and a discarded streamed run
came first, then four pairs in ABBA order. Mapped uses the 9 GiB reserve
patch; streamed is the default 96 auto slots.

| pair | streamed tok/s | mapped tok/s | ratio |
|---|---:|---:|---:|
| 1 (S then M) | 54.8 | *57.7* | *1.05* |
| 2 (M then S) | 51.0 | 66.2 | 1.30 |
| 3 (S then M) | 55.0 | 64.4 | 1.17 |
| 4 (M then S) | 54.1 | 66.4 | 1.23 |

- **Mapped about 1.2x.** Median 54.5 streamed against 65.3 mapped. Pair 1's
  mapped arm is set apart: its prefill read 2.06 s against 0.60 to 1.33 s
  for the other mapped arms, so its page cache was still warming after the
  streamed runs; its decode is in the table for completeness.
- **Engaged and exact.** Every mapped arm read `expert io (pread): 0.0 ms`
  and a 100% hit rate, and wired memory peaked at 22.3 GiB system-wide (the
  table held). All ten runs, warmups included, produced one greedy output
  digest.
- **Streamed itself is memory-bound under load.** The same streamed arm went
  from 35 to 39 tok/s (loaded) to 51 to 55 tok/s (freed). Its pread fell from
  about 15 to 2.7 to 4.2 ms/token, since the page cache now holds the table.
  Any qwen36 streamed number taken on a loaded host understates the engine.
- **What GPU routing would remove.** Mapped decode is 15.1 ms/token wall
  (66 tok/s) against 6.7 ms/token of GPU busy (cb1 5.5, routed 0.6, final
  0.6). The layer cb1 wait is 9.3 ms/token, so about 8 ms/token is host
  round trips, not GPU work. GPU routing removes those 40 waits. That gap is
  an upper bound on the gain, not a forecast: the submissions it merges also
  carry encode cost.
- **The reserve.** On this host the table held at 22.3 GiB wired, under the
  28.08 GiB working set, while the guard's 10 GiB reserve refuses the
  install by 0.54 GiB. That is one run on one freed host, against the
  loaded-host collapse above and Drama 3's probe. It does not license
  lowering the reserve. Lowering it, or adding an opt-in to go past it, is
  the user's call (decided 2026-10-15: refused by name past the budget).
- **Reserve lowered to 9 GiB (2026-12-12, user decision)** after the
  resident results below. Qwen 3.6 now fits with 0.46 GB of working set to
  spare. Drama 3 (refused by 0.18 GiB) and MiniCPM-V 4.7 (by 1.4 GiB), the
  installs that thrashed, stay refused, and
  `mapped_residency_fits_the_installs_it_was_measured_on` asserts all three.
  `auto` does not move for Qwen 3.6: it maps only when 16 streamed slots
  overrun a quarter of free memory (about 1 GiB of slots here), and never
  picks resident on this family. The accepted risk is the loaded-host
  collapse above: an explicit mapped or resident open on a Mac whose memory
  is already full can run very slowly, and the guard cannot see that.

### GPU routing built: `--expert-residency resident` (2026-12-12)

On `QwenGdnMoe`, `resident` opens the same mapped layer buffers as `mapped`
(no copy, no anonymous footprint) and decode routes on the GPU. The router
GEMV writes logits, `qwen_router_softmax_topk_bind` (`moe.metal`) ranks them
and writes the f16 weights and the `RoutedBlobs` pointers (layer buffer plus
a per-expert offset table the open builds from the mapping's bounds-checked
`expert_offset`), and the unchanged INT4-affine pair reads them. No layer
commits or waits; a token is one command buffer. Prefill keeps the
host-routed mapped arm. An open with `TURBOSPARK_ROUTER_HIST` or the pilot
probe keeps host routing, since those read logits on the host.

Admission is the existing resident decision. At first `auto` never picked
it on this family; since the pressure test below it does under the headroom
rule there. Every number in this subsection up to the memory oracle was
taken before the reserve change, with a local patch setting the same 9 GiB.

**Performance**, same host state as "Memory freed" (the Claude app and one
agent session open, load average about 3), one discarded warmup per arm,
then four rounds in rotated order (SMR, RMS, MRS, SRM), 128 new tokens:

| arm | tok/s, four rounds | median |
|---|---|---:|
| streamed (default) | 54.6, 54.8, 55.8, 56.9 | 55.3 |
| mapped | 64.3, 64.5, 64.7, 68.0 | 64.6 |
| resident (GPU routing) | 99.9, 100.0, 102.2, 102.6 | 101.1 |

1.83x streamed, 1.56x mapped, spread 2.8% on the resident arm. The layer
wait fell from 9.7 to 0.7 ms/token, and the GPU work moved into the one
end-of-token buffer (6.2 ms/token busy over all 179 passes). Wired memory
peaked at 21.4 to 21.8 GiB system-wide, `phys_footprint` at 0.55 GiB: the
table is wired and uncounted, exactly as mapped.

**Exactness: not bit-identical, and the cause is isolated.**

- Selection and padding match the host rule exactly
  (`crates/gpu/tests/qwen_gpu_route_parity.rs`: 4,000 random 256/8 cases,
  ties, and other shapes; the tie-break was mutation-checked).
- Weights: 4 of 32,000 differ from the host by one f16 ulp. The kernel uses
  `precise::exp` and `precise::divide`; the host's macOS libm `expf` is not
  correctly rounded either (1.13 million of the 1.11 billion f32 inputs in
  [-40, 0] miss the correctly rounded value), so no GPU `exp` can be made
  to match it bit for bit.
- 128 new tokens: same greedy digest as streamed and mapped. 400 new tokens,
  on a code and a prose prompt: resident diverges (the code prompt at
  character 855 of 1,092, a near-tie between two equally valid `print`
  lines); streamed and mapped agree with each other and with themselves.
- **Proof the weights are the whole cause:** a temporary diagnostic build
  (reverted, not committed) kept GPU selection, pointers and the single
  command buffer but fed phase 2 host-computed weights. It reproduced the
  streamed 400-token digest on both prompts.
- `crates/runtime/tests/resident_expert_routing_qwen.rs` (synthetic install)
  asserts that resident opens and reports itself, that every decode layer
  takes the GPU arm (`qwen_gpu_routed_layers`), that greedy picks and logits
  track mapped within 2% of the logit scale, and that a DFlash2 drafter is
  refused at open. Mutation-checked: forcing host routing and narrowing the
  DFlash2 refusal each fail it.

So the quality gate this mode can pass is a tolerance gate, not stream
identity.

**KL gate: passes** (`crates/bench/tests/qwen36_resident_kl_gate.rs`,
ignored, 2026-12-12, same host, 9 GiB reserve patch). Reference: streamed,
prompt walked one token at a time, then 64 greedy tokens. Candidate:
resident, same walk, reference tokens teacher-forced, every layer
GPU-routed (asserted). Floor: this family's shipped chunked prefill
(128-token chunks) on streamed, the deviation it already ships. Bounds as
the qwen4_exp gates: pooled median and p90 at most 2x the floor's, top-1 at
most 1 row below. Four 1,100-token fixtures (`inkling2_kl`, two prose, two
code), 65 rows each:

| pooled, 260 rows | median KL | p90 KL | max KL | top-1 |
|---|---:|---:|---:|---:|
| resident (candidate) | 9.73e-5 | 2.04e-3 | 1.42e-2 | 257 |
| floor (chunked prefill) | 1.51e-4 | 3.24e-3 | 1.56e-2 | 256 |

The candidate sits below the floor on every pooled measure (0.65x median,
0.63x p90). No candidate row is bit-equal to the reference, so the drift
is present on every row and small on all of them.

This clears the quality bar; it does not make resident a default. The
memory oracle and a reserve that admits the install are still open.

**DFlash2.** `dflash_batched_verify_opens` now refuses any non-streamed
residency by name at open. The batched verify binds `slot_buffers[layer]`
into a `RoutedBlobsWide` of `gpu::MAX_PREFILL_EXPERT_BINDINGS` (32) entries,
indexed by `MoePrefillRoute::slot`. This drafter verifies blocks of 8 tokens
(`block_size` 8), up to 64 distinct experts per layer, so a per-pass union
does not fit. A resident verify needs routes that carry the expert id, a
kernel that computes the blob address from one layer buffer plus the offset
table built here, and GPU-written routes for all rows of the block.

**Memory oracle** (`qwen36_memory_oracle.rs`, 2026-12-12, shipped 9 GiB
reserve, no override; frozen three-case protocol, 16 slots, 4,096 context).
`real_qwen36_resident_install_peak_footprint_and_throughput_hold` opens
resident by name and runs the shared oracle body (`run_oracle_on_runner`).
Wired memory was sampled from `vm_stat` every second beside each run, idle
about 2.35 GiB. Host: AC, load about 2, 89% memory free, the Claude app
open.

| | streamed | resident |
|---|---:|---:|
| peak `phys_footprint` | 1,588 MiB | 485 MiB |
| system wired, peak above idle | +3.3 GiB | +19.2 GiB |
| steady-state replay growth | +0.00 MiB | +0.00 MiB |
| decode tok/s, short / medium / long | 46.5 / 44.4 / 41.0 | 90.0 / 86.6 / 77.8 |
| long-synthesis prefill (2,940 tokens) | 65.0 s | 28.1 s |

Both pass (every case `endOfTurn`, under the 1,700 MiB ceiling and the 25
tok/s floor); the resident run printed `[engaged] qwen_gpu_routing`. Its
real cost is the wired table: about 19.7 GiB in all against about 4.9 GiB
streamed at 16 slots, which `phys_footprint` does not show.

**Paired performance on the shipped build** (same day and host, HEAD
`dc3542fb`, code prompt, 128 new tokens, one discarded warmup per arm, four
rounds in rotated order SMR, RMS, MRS, SRM):

| arm | tok/s, four rounds | median |
|---|---|---:|
| streamed (96 auto slots) | 53.9, 54.2, 54.1, 55.1 | 54.1 |
| mapped | 64.1, 63.5, 64.4, 64.2 | 64.2 |
| resident | 100.5, 99.8, 100.0, 100.1 | 100.1 |

1.85x streamed and 1.56x mapped, reproducing the earlier set within 1%.
All 15 outputs, warmups included, share one digest. Peak wired system-wide
was 21.8 GiB on mapped and resident, 10.1 to 10.8 GiB on streamed (its
96-slot cache).

### Memory-pressure test: degrades, does not collapse (2026-12-12)

**Not a benchmark: on battery (100%, discharging), on a loaded host**, which
is the point. The question was whether resident collapses under memory
pressure as mapped did on 2026-12-11 (about 0.13 tok/s). Same shipped
binary (`dc3542fb` runtime, 9 GiB reserve), code prompt, 128 new tokens,
greedy, one process at a time. A ballast process held 0, 4 or 8 GiB of
incompressible anonymous memory and re-read every page every 2 s. Each run
had a 180 s hard kill (recorded as collapsed). Start of test: 85% free by
`memory_pressure`, 3.8 GiB wired, 1.3 GiB compressor, 0.6 GB swap, about
6.3 GiB anonymous, load 3.4, Brave, the Claude app and an IDE open. Wired,
swap, compressor and `kern.memorystatus_vm_pressure_level` are the peaks
sampled each second during the run.

| ballast | arm | tok/s | peak wired | swap used | compressor | pressure level | final wait |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | streamed | 34.0 | 10.9 GiB | 0.6 GB | 3.6 GiB | 1 | |
| 0 | resident | 39.1 | 22.4 GiB | 0.6 GB | 4.0 GiB | 1 | 17.5 ms/token |
| 4 GiB | streamed | 30.9 | 10.4 GiB | 0.6 GB | 6.5 GiB | 1 | |
| 4 GiB | resident | 22.1 | 22.4 GiB | 1.7 GB | 8.5 GiB | 2 (warn) | |
| 8 GiB | streamed | 27.0 | 10.9 GiB | 1.7 GB | 8.7 GiB | 1 | |
| 8 GiB | resident | 12.1 | 23.3 GiB | 6.7 GB | 11.1 GiB | 2 (warn) | 55.9 ms/token |

- **No collapse.** Every run finished well inside the kill, and all six
  produced the same text. Resident degrades smoothly: 39, 22, 12 tok/s,
  roughly halving per 4 GiB of ballast. It never approached the mapped
  cliff, so the GPU-routed flow does not turn a short squeeze into a
  hang the way 40 per-layer host waits did.
- **But it degrades much faster than streamed, and loses to it under
  pressure.** Streamed went 34, 31, 27 (its pread grows as the page cache
  shrinks). Resident beat it only at the starting load (1.15x, against
  1.85x on the freed host this morning) and was 0.72x and 0.45x with the
  ballast in place.
- **Where the time goes.** GPU busy is unchanged under pressure (final
  buffer 6.2 ms/token at 0 and 8 GiB, per-layer wait about 1.5 ms). The
  end-of-token wait grows from about 6 (freed host) to 17.5 (loaded) to
  55.9 ms/token (8 GiB): time between commit and completion, outside GPU
  work, which fits the driver re-wiring or paging the table while the
  system compresses and swaps around 19 GiB it cannot touch. Only resident
  pushed the system into the warn pressure level and grew swap (to 6.7 GB
  at 8 GiB), so it also costs the rest of the machine.
- Not tested: a 12 GiB level. Swap was already 6.7 GB at 8 GiB, and a
  heavier squeeze with 19 GiB wired risks the machine (two large resident
  processes at once likely rebooted it in November).

**Recommended `auto` rule: not "resident whenever it fits".** Fits is a
static check against Metal's working set and says nothing about the
memory other processes hold, and the data shows the win reverses with
about 4 GiB of extra pressure. Resident should be picked only when memory
measured at open leaves headroom: on this 36 GB machine, roughly
non-reclaimable memory (anonymous + wired + compressor) plus the resident
need (19.7 GiB here) at most physical memory minus about 5 GiB. That is the
starting load above (about 11.5 + 19.7 = 31 of 36 GiB, a 1.15x win) and
excludes the 4 GiB level (about 35, a 0.72x loss). Provisional: one
machine, one afternoon, a two-point bracket, and the anonymous figure was
read after the runs rather than before each. The freed-host morning run
(about 14.4 GiB non-reclaimable by that note's accounting, 1.85x) does not
sit cleanly on the same line, so the number needs its own sweep on AC
before it becomes code. Even a correct rule at open cannot protect a
session from pressure that arrives later; streamed's gentler curve is the
argument for keeping it the default meanwhile.

**Implemented (2026-12-12, user decision): the headroom rule is `auto`'s.**
`auto` on `QwenGdnMoe` picks resident experts only when all of these hold:

1. They fit the residency guard (resident weights + table + the 9 GiB
   reserve within Metal's working set).
2. Memory held at open by everything else
   (`gpu::committed_memory_bytes`: anonymous + wired pages, plus the
   compressor's bytes, read from `vm.page_pageable_internal_count`,
   `vm.page_wired_count` and `vm.compressor_bytes_used`, which match
   `vm_stat`), plus the resident weights and table, plus
   `model_io::RESIDENT_AUTO_HEADROOM_BYTES` (5 GiB), is within installed
   memory (`model_io::resident_auto_headroom_fits`). On a 36 GB Mac that
   admits up to about 12.4 GiB held elsewhere: the starting load above
   (about 11.4) passes, the 4 GiB level (about 15.4) does not.
3. No DFlash2 drafter will verify (the open refuses resident with one), so
   with this install's drafter attached `auto` stays streamed.

Anything else resolves as before (streamed here). An explicit
`--expert-residency resident` skips 2 and still refuses 3 by name, and
Inkling 2 keeps its fit-only rule. The gates are a pure function
(`model_io::resident_auto_allowed`) with unit tests, mutation-checked on both
the headroom and the verify gate.

**The memory estimates use the same rule.** `model_io::auto_keeps_experts_resident`
is conditions 1 to 3 in one function, called by the open and by `catalog::fit`
(`recommend`, `probe` and the app's estimates), so an estimate counts the table
only where `auto` would keep it. Like the open's admission, the estimates do not
know about a drafter and answer condition 3 as if there were none. The context
ladder of an installed model asks the open's own resolver. No estimate knows
about an explicit `--expert-residency streamed`, so it counts the table for that
open too.

Known limits, kept as they are:

- The 5 GiB is a two-point bracket from one machine. The freed-host
  morning run (1.85x) would itself have been refused at 14.4 GiB held, so
  the rule errs toward streamed. Re-measure on AC and on other memory sizes
  before trusting it there.
- It is read once at open. Pressure that arrives later degrades resident
  (it does not collapse, per the test above) and nothing moves the session
  back to streamed.
- The same install can resolve differently on two opens. Every measuring
  caller pins its residency (`open_with_options` pins streamed), so no
  frozen row depends on it. Admission (`resolve_expert_residency_for_install`)
  reads memory separately and does not know about the drafter, so it can
  report resident for an open that then streams. The context budget then
  charges the whole table (`model_io::CommittedBytes`), so that open gets a
  smaller `auto` window, or a refusal, than streaming needed.
- The verify gate rides on `dflash_batched_verify_opens`. Before
  2026-12-12 it counted only a named drafter block (`Fixed`, `Dflash2`), but
  `--speculative-drafter dflash` at the default `--speculative auto` opens
  the drafter through `DflashDraftPolicy::Auto`. That open never capped the
  slots and failed at the first verify ("batched routed verify needs slot
  indices below 32; this install has 96 slots"), reproduced on `dc3542fb`.
  The predicate now counts `Auto` too
  (`the_auto_drafter_policy_is_held_to_the_verify_bound`), and the real
  install opens streamed with 32 auto slots and generates. A CLI, server or
  app open with no drafter flag builds no drafter (`draft_policies` pins the
  DFlash arm off when `resolve_drafter` picks MTP), so it keeps its full slot
  count and can still pick resident. `open_with_slot_policy` (the steering
  commands) reads `DflashDraftPolicy::Auto` from the environment and does
  build the drafter on a carrying install, so it is capped too.
- The app's Engine pane says Auto keeps experts streamed "for now" when
  Resident fits the GPU but the engine declined it (memory in use or a
  drafter). Its pre-open answer has no drafter, so the drafter case shows
  that line only after an open.

## Not done

- `auto` resolving UP against machine memory. The eviction probe above is
  the measurement this was waiting on, and its answer on this machine is
  "no observable eviction at inducible pressure" -- which removes the
  known-cliff objection without establishing a WIN, so the conservative
  default stands until someone measures the other direction.
- `madvise(MADV_WILLNEED)` on the routed offsets, the mmap analogue of the
  `F_RDADVISE` hinting the pread path uses.
- Frozen mapped-arm memory-oracle rows for any family (every frozen row in
  `crates/bench` is still a STREAMED row, per the Status section above).
- Composing with the BATCHED routed pair (`TURBOSPARK_ROUTED_BATCH=1`), which is
  refused rather than served on every family that has one today. It needs the
  wide argument buffer bound per SUB-BATCH instead of per layer, since the
  union of experts to bind changes inside the layer loop where the slot array
  does not. Worth costing against what it buys: the two seams are the repo's
  two prefill levers and nobody has measured them together, so the win is
  unknown rather than known-small.
- A measurement of what happens when the OS evicts a mapped expert mid-decode,
  which is the failure mode this design accepts and the streamer does not have.
- The mapped arm under the purged cold condition, interleaved with the streamed
  arm at 16, 32 and 64 slots (the streamed half exists in
  `docs/EXPERT_ROUTING.md`; the mapped half does not).
- A real `QwenGdnMoe` install whose table FITS the guard, to verify the arm
  end to end on a mapped decode that the guard admits. The two real installs
  measured (below) are both past it.
- The guard's 9 GiB reserve and its working-set basis come from one 36 GiB
  machine. Another memory size needs its own probe run before the number is
  trusted there.
- A mapped arm that degrades instead of collapsing. One no-copy buffer per
  expert rather than per layer would make an unwired miss cost one expert
  (1.7 MiB on Drama 3), not a whole layer (422 MiB). Unmeasured. The gate is
  `mapped_residency_cycle_probe` with `TURBOSPARK_PROBE_PRESSURE_GIB` set, run
  against both buffer layouts.
