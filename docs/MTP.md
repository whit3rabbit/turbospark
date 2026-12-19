# The multi-token-prediction head: architecture and measured findings

What `Qwen/Qwen3.8-27B`'s `mtp.*` tensors are, how this port runs them, and
every number that was actually measured. All figures are from this machine
(Apple M4 Max, 36 GB, macOS 26.5.2) against `~/models/qwen38-27b-mtp.gturbo`
unless stated.

**This page holds facts. `docs/MTP_SPECULATIVE.md` holds the decision:**
the cost model, `c(M)`, the composed break-even table, and the record of the
two times that page reached the wrong conclusion. Nothing projected or
borrowed appears here; where a number came from a model rather than from a
run, this page does not carry it.

## The head, off real bytes

`crates/repack/tests/mtp_head_network.rs` reads the published safetensors
header, ~114 KB of ranged reads, no download.

| | |
| --- | --- |
| tensors | 15, all in `model-00018-of-00018.safetensors` |
| size at source | 849,398,784 B, BF16 throughout |
| blocks | 1 (`mtp_num_hidden_layers`), FULL attention, not gated-DeltaNet |
| embedding table | none, shared with the trunk |
| output head | none, shared with the trunk |
| size once INT4 group 64 | 238,930,944 B, i.e. 1.5% of the trunk's 15.13 GB |

Its block is a trunk full-attention layer's shape field for field, which is
what lets a draft step reuse `families/qwen/attn.rs` and `dense.rs` with no
new Metal kernel and no new dispatch shape. Verified against the installed
bytes rather than only the published header
(`mtp_head_probe.rs::the_heads_tensors_match_a_trunk_full_attention_layers`);
`hidden` 5120, 24 q heads over 4 kv at `head_dim` 256, `intermediate` 17408:

| tensor | bytes | dtype | trunk layer 3 |
| --- | ---: | ---: | --- |
| `self_attn.q_proj` | 31,457,280 | INT4 | identical |
| `self_attn.k_proj` / `v_proj` | 2,621,440 | INT4 | identical |
| `self_attn.o_proj` | 15,728,640 | INT4 | identical |
| `self_attn.q_norm` / `k_norm` | 512 | BF16 | identical |
| `mlp.gate_proj` / `up_proj` | 44,564,480 | INT4 | identical |
| `mlp.down_proj` | 44,564,480 | INT4 | identical |
| `input_layernorm`, `post_attention_layernorm` | 10,240 | BF16 | identical |

Four tensors have no trunk counterpart: `mtp.fc` (26,214,400 B INT4,
`[5120, 10240]`), `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden` and
`mtp.norm` (10,240 B BF16 each).

`q_proj` is 2x the query width because this family packs `[query; gate]` into
it, so the head inherits the trunk's attention output gate.

## The recurrence

```text
h'  = fc([ pre_fc_norm_embedding(embed(t_i+1)), pre_fc_norm_hidden(h_i) ])
h'  = h' + attn(input_layernorm(h'))          // the head's OWN KV
h'  = h' + ffn(post_attention_layernorm(h'))
out = TRUNK_lm_head(mtp.norm(h'))
```

**Read the indices carefully.** The pair is the trunk's hidden state at `i`
beside the token occupying `i + 1`, and it predicts `i + 2`. The block sits at
position `i`. So a call takes the token the trunk just produced and drafts the
one after it, and the head's rows land contiguously from 0 with no unwritten
row, because `h_0` exists.

**`h_i` is the trunk's post-final-norm state, not its residual stream.** It is
what the trunk's own `lm_head` consumes. The distinction is not a scale that
`pre_fc_norm_hidden` would absorb, because `model.norm` carries a learned
per-channel weight.

Every line above was confirmed by reading the reference implementation rather
than inferred: concat order (embedding first), the pairing, positions from 0,
`full_attention_interval=1` at `layer_idx=0`, and the target's `lm_head`.

## The norm convention, which is the finding that made it work

**All SEVEN of the head's norms are CENTERED**: the checkpoint stores an
offset from unity and the effective scale is `1 + w`. **The trunk's are
plain.** One model, two conventions, which is AGENTS.md Gotcha 50 arriving on
a second family after `muse_glimmer`.

The five whole-vector norms landed first and the per-head `q_norm`/`k_norm`
followed on 2026-08-18, once `rmsnorm_bf16w_perhead_centered` existed to
dispatch. **The pair was worth far more than the 23/24 top-1 suggested**, and
that misreading is recorded below under "What the per-head pair was worth".

Established two ways that are decisive, and one that is only suggestive:

| evidence | reading |
| --- | --- |
| mlx-community's conversion minus this install, elementwise, all seven norms | **+1.00000**, std 0.002 |
| the ORIGINAL published shard | stores the centered form too |
| install's mtp norms, mean abs weight | 0.082, 0.166, 0.206, 0.461, **1.252** |
| install's TRUNK norms, same measure | 0.893 to 1.249 |

The first row is BF16 rounding and nothing else, and it is the proof. The
second assigns blame: the repack is correct and copies verbatim, and it is
mlx-vlm's converter that bakes the `+1` into its published weights.

**The magnitude tell in rows three and four is worth knowing and worth not
trusting alone.** It is striking for four of the five norms, which sit near
zero where the trunk's sit near one -- and it is actively misleading for
`mtp.norm`, whose 1.252 lands inside the trunk's own 0.893 to 1.249 band. A
reader who checked only magnitudes would have cleared the one norm that is
just as centered as its four siblings. The elementwise difference is what
settles every one of them at once.

**Read plainly, this put the true next-next token at median rank 248,308 of
248,320** -- last, not random. The fix dispatches
`gpu::encode_rms_norm_bf16w_centered` for the five whole-vector norms and
`gpu::encode_rms_norm_bf16w_perhead_centered` for `q_norm`/`k_norm`. The first
already existed for `muse_glimmer`; the second is its per-head sibling, added
2026-08-18. The `1 +` is applied on the FP32 accumulator and never baked into
the stored weight: the whole-vector weights sit near zero and BF16's
resolution near 1.0 is 2^-8, so baking would destroy a large fraction of a
0.08 offset.

| | plain | 5 centered | all 7 centered |
| --- | ---: | ---: | ---: |
| rank of true `t[i+2]`, of 248,320 | median 248,308 | median 0 | median **0**, worst **0** |
| top-1 agreement with the trunk | 0/24 | 23/24 | **24/24** |
| pearson against the trunk's distribution | -0.28 | +0.60 | **+0.6453** |

**Baking IS defensible for the per-head pair specifically, and was still not
taken.** Those two weights sit near 0.78 rather than near zero, so the
precision objection above is weak for them; MTPLX bakes `+1.0` into its loaded
weights and is right to. A separate kernel was taken anyway because it is
exact, because it is a 25-line copy of a sibling that already existed, and
because the alternative API -- two optional weight-buffer overrides threaded
through a function the TRUNK also calls -- is larger than the one-enum
parameter the kernel needs.

That parameter is `QkNormConvention::{Plain, Centered}` on
`encode_full_attention_block`. It has exactly two call sites and they
disagree, which is the whole point: the trunk's `self_attn.q_norm.weight` and
the head's are the same name at the same shape resolved by the same code, and
only one of them is centered.

## How this port wires it

`crates/runtime/src/families/qwen/mtp.rs`, behind `TURBOSPARK_MTP_DRAFT=<depth>`.
Unset, the flow allocates nothing and encodes nothing.

**Its KV is its own one-layer cache**, built from a cloned `ArchConfig` at
`num_layers: 1` and `full_attention_layer_mask: vec![1]`. Widening the trunk's
is not available: that one's sizing is what every family's frozen memory
oracle asserts against. About 4 KiB per token here, 16 MiB at a 4,096 window.

**Three invariants, each of which failed silently before it was enforced:**

1. **The cache must be primed over the prompt.**
   `encode_full_attention_block` derives its attention span from the
   `position` argument (`position + 1`), never from the cursor, so a draft at
   decode position P off an empty head attends over P rows nobody wrote. No
   error, finite logits, plausible tokens. `mtp_prime_step` is the draft step
   without the full-vocab head, run once per prompt token.
2. **A step must be taken at the cursor.** Past it reads unwritten rows;
   behind it silently re-drafts history. `mtp_draft_step` refuses both.
3. **The head must be rewound after a rejected draft**, and to a different
   target than the trunk: the trunk rolls back to where the block STARTED and
   replays, while the head goes to where the accepted prefix ENDED and
   continues, because it cannot recompute those rows (the trunk's replay has
   overwritten the `scratch.x` each one needs). Only the caller knows both,
   which is why `rollback` does not reach into the head.

**Ordering.** A draft step reads `h_i` straight out of `scratch.x`, so it must
run between the trunk's readback and the next `produce`. Outside that window
it drafts off the wrong hidden state. Reusing the trunk's scratch is safe for
exactly one reason: `scratch.x` is re-initialised from the embedding at the
top of every token.

**A round takes `depth + 1` steps for `depth` proposals.** The extra step is
taken for its KV row alone, because a round where every proposal is accepted
needs a row the proposal-producing steps do not write, which is the case a
good drafter hits most often.

## Installing a headed checkpoint

Until 2026-09-04 the only way to get `~/models/qwen38-27b-mtp.gturbo` was
`crates/repack/tests/qwen38_checkpoint_network.rs`'s ignored network test, run
by hand. **That is no longer the only way**: `crates/catalog/src/models.json`
now carries a `qwen38-27b-mtp` row beside the headless `qwen38-27b` one, and
`turbospark-model pull qwen38-27b-mtp` produces the install through the
ordinary catalog path, no hand-written test required.

The mechanism is that test's, generalized rather than reimplemented.
`CatalogEntry.mtp` (`crates/catalog/src/entry.rs`) names a repository SEPARATE
from `source.repo` -- the whole reason a row needs one is that `source`'s own
conversion drops the head -- and `stream_mlx` (`crates/catalog/src/stream.rs`)
reads THAT repository's own shard index, finds the shard(s) whose tensors
start with `mtp.`, filters each header down to just those tensors (dropping,
for example, the official repo's bare BF16 `lm_head.weight` that shares the
head's last shard), and merges the result into the same `Gemma4Shards`
registry the trunk streams through. Nothing downstream -- classification,
quantization, the writer -- changes: it is one merged tensor namespace, the
same shape as the hand-written test's fourth `(header, source)` pair.

**Verified against real bytes, not just re-derived from reading the test.** A
fresh `turbospark-model pull qwen38-27b-mtp` wrote a `model_weights.bin` of
15,371,847,680 bytes -- the exact figure this page's "Measured results"
section below reports for the hand-built install -- which is what says the
catalog path and the hand-written walk produce the SAME bytes rather than
merely a plausible install of the same size. `turbospark-check --model
qwen38-27b-mtp` opens it, and at `--temperature 0` speculative decoding
auto-enables (`speculative decoding: on, mtp head (step drafter), block 2`)
with output byte-identical to the same prompt run without a head present.
At a positive temperature the step drafter has speculated since 2026-09-11
through exact rejection sampling, exact IN DISTRIBUTION rather than in
bytes (`docs/SPECULATIVE_DECODING.md`'s sampled section); the startup line
says "any temperature".

**A caller who already has `qwen38-27b` installed does not have to pay for
the trunk a second time.** `--reuse-trunk-from <alias>` (`turbospark-model
pull qwen38-27b-mtp --reuse-trunk-from qwen38-27b`) reads the named install's
resident entries back off its OWN `model_weights.bin`, byte for byte
(`repack::read_resident_entries`), and only fetches the ~239 MB head shard
over the network -- `build_resident_weights_bin_mixed` does not care where a
spec's bytes came from, which is what licenses reusing them at all. Refused
unless the named install's recorded repository and revision match
`qwen38-27b-mtp`'s exactly, so pointing it at an unrelated or differently
pinned install fails loudly rather than grafting the wrong bytes. Scoped to
the `qwen35` dense family: the MoE half's routed experts live entirely
outside `model_weights.bin`, in `packed_experts/`, which this path never
touches.

**Verified against real bytes.** `pull qwen38-27b-mtp --reuse-trunk-from
qwen38-27b --out <dir>` finished in 4m21s against the plain pull's ~30
minutes, and its `model_weights.bin` is BYTE-FOR-BYTE IDENTICAL (`cmp`, not
just equal size) to the one the full network re-stream wrote earlier the
same day. `turbospark-check` opens it and speculative decoding auto-enables
exactly as it does for the fully-streamed install.

### From a GGUF (dense `qwen35` only)

llama.cpp's converter (`conversion/qwen.py`, `_QwenMtpMixin`) writes the head
as one more `blk.<num_layers>.` block: `mtp.fc`, `pre_fc_norm_embedding`,
`pre_fc_norm_hidden` and `norm` become `nextn.{eh_proj,enorm,hnorm,
shared_head_norm}`, and `mtp.layers.0.*` takes ordinary trunk suffixes. The
GGUF walk maps that block back to `mtp.*` (`plan::classify`,
`gguf_names::map_qwen_gdn_dense_mtp_head`) only when it holds exactly the
fifteen tensors `MtpState::REQUIRED` binds. Otherwise the head is skipped
whole and the trunk installs as before. Deeper head blocks and every other
family are still skipped.

**The converter adds 1 to the head's norms too.** Its `+1` rule matches every
name ending `norm.weight` except `linear_attn.norm`, and the rename runs
first, so all seven head norms arrive shifted. The runtime reads the head
centered (the norm convention section above), so the walk subtracts 1 from
those seven only. The trunk's norms keep the shift, as mlx-vlm's do.

Verifying on a K-quant trunk needs batched Q4_K, Q5_K, Q6_K and Q8_0 GEMMs
(`crates/gpu/src/shaders/dequant_kquant_batch.metal`). They are held
bit-identical to the GEMVs a K-quant trunk decodes with
(`dequant_kquant_gemm_parity.rs`), and `speculation_blocker` admits dtypes 6,
7, 8 and 13. A K-quant `ssm_out` cannot keep its blocks (its V-head columns
must be reordered and a 256-element block spans two heads), so the walk
re-encodes it to Q8_0. Q4_K_M and Q6_K files ship `ssm_alpha`/`ssm_beta` as F32, which the
walk narrows to BF16 (1), and the batched GDN verify sends `in_proj_a`/
`in_proj_b` through `encode_gemm_any`, so a batched BF16 GEMM
(`gemv_bf16_batch.metal`, `gemv_bf16_gemm_parity.rs`) is part of the set too.
On a GGUF trunk the gate also scans every projection the verify dispatches,
because these files mix block types per tensor, and a matrix of any other
type (Q3_K, an IQ type) anywhere refuses at open.

**What is verified, and what is not.** A synthetic Q4_K_M-shaped `qwen35`
GGUF (`build_synthetic_qwen35_dense_gguf`) installs with its head, opens with
speculation enabled, drafts, and gives a batched pass bit-identical to
sequential produce (`crates/runtime/tests/gguf_qwen35_mtp.rs`).

On a real file, `unsloth/Qwen3.5-2B-MTP-GGUF` (2026-11-19): its head block
carries exactly the fifteen mapped names. The Q8_0, Q6_K, Q4_K_M and Q4_K_S
files install with the head and speculate, and greedy output was
byte-identical to `--speculative off` on three chat prompts for each. On
Q8_0 the accept-length probe read 0.94 / 0.87 per-position acceptance at
block 2, which says the head works and the norm unshift is right. On Q4_K_S
(Q5_K on `attn_qkv`, `attn_v` and `ffn_down`) the probe is lossless under the
default lazy tape at blocks 2, 4, 8 and 15, sequential and batched, with
0.86 / 0.84 at block 2. The probe ends a batched round as the product loop
does since 2026-11-19; before that it skipped `commit_pending` and diverged
under the lazy tape for reasons unrelated to the dtype.

On the 27B, `netprojects/Qwen3.8-27B-pi-adapted-GGUF` Q4_K_M (a LoRA-adapted
trunk whose llama.cpp head block is the base model's): Q4_K/Q6_K trunk, Q4_K
`ssm_out` re-encoded to Q8_0, all fifteen head tensors ingested. Greedy chat
output was byte-identical with speculation on and off on three prompts, and
the accept-length probe was lossless at blocks 2, 4, 8 and 15 under the
default lazy tape, with 1.00 / 0.94 per-position acceptance and 1.94
accepted per round at block 2. An adapted trunk did not cost the base head
its acceptance on this prompt. The probe's block-2 batched arm measured
2.23x against its own reference, whose 9.18 tok/s is low for this machine,
so the host was likely loaded. Every timing here was a single unwarmed run,
so none of it is a benchmark row.

## Measured results

**Weights.** The installed head against the published BF16 shard,
dequantized exactly as `dequant_int4_gemv_simd` reads it:

| tensor | pearson |
| --- | ---: |
| `mtp.fc` | 0.99239 |
| `self_attn.q_proj` | 0.99589 |
| `mlp.gate_proj` | 0.99600 |
| `mlp.down_proj` | 0.99553 |

Its 15 tensors are also distinct from each other, none zero, and none a byte
copy of the trunk layer they are shaped like.

**Independent structural agreement.** The head adds 238,930,944 bytes to the
install (866 resident entries against the headless install's 851, resident
region 15,371,732,992 against 15,132,802,048). That total is byte-for-byte
what mlx-community's separately-produced INT4 conversion reports, which is a
real agreement rather than a coincidence: same 15 tensors, same affine scheme,
same group size.

**Accept length**, real install, greedy, 256 generated tokens per arm, verified
lossless against a non-speculative reference stream on every block. Measured
2026-08-18 ON AC with all seven norms centered:

| block | accepted/round | committed/round | break-even | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.84 | 2.84 | 1.71 | **1.66x** |
| 4 | 3.20 | 4.20 | 2.86 | **1.47x** |
| 8 | 4.29 | 5.29 | 4.53 | **1.17x** |
| 15 | 4.29 | 5.29 | 7.96 | 0.66x |

Per-position acceptance, block 8:

```text
position  0     1     2     3     4     5     6     7
accept    0.92  1.00  0.93  0.64  0.67  0.83  0.67  0.80
```

**Single-step acceptance is 0.94.** Committed-per-round is the accepted prefix
plus the bonus token every verify yields for free. Blocks 8 and 15 still read
identically, so the chain does still die -- around position 8 now rather than
around position 2 -- and the mechanism is presumably the chaining
approximation the flow is built on (a drafted step past the first feeds the
HEAD's own residual stream in place of a trunk hidden state it cannot have).
Not chased: block 2 is the optimum either way.

### The batched verify, measured end to end

Step 4 replaces the sequential verify with ONE `produce_batched` over the
confirmed token plus every proposal. Measured 2026-08-18 ON AC, same install,
same prompt, 256 generated tokens per arm, reference clock taken from a
SECOND non-speculative run so the cold-GPU pass lands on nobody's denominator
(AGENTS.md Gotcha 20). Reference: 11.49 s, 22.28 tok/s.

| block | verify | rounds | accepted/rd | rollbacks | seconds | MEASURED | projected |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | sequential | 90 | 1.84 | 0 | 12.27 | 0.94x | 1.66x |
| 2 | **batched** | 90 | 1.84 | 9 | 7.95 | **1.44x** | 1.66x |
| 4 | sequential | 61 | 3.20 | 0 | 12.37 | 0.93x | 1.47x |
| 4 | batched | 61 | 3.20 | 28 | 11.15 | 1.03x | 1.47x |
| 8 | sequential | 49 | 4.29 | 0 | 12.92 | 0.89x | 1.17x |
| 8 | batched | 49 | 4.29 | 41 | 16.20 | 0.71x | 1.17x |
| 15 | sequential | 49 | 4.29 | 0 | 13.95 | 0.82x | 0.66x |
| 15 | batched | 49 | 4.29 | 48 | 26.02 | 0.44x | 0.66x |

**Block 2 pays 1.44x on the clock.** That is the deliverable, and it is 13%
under the projection.

**THE ROUNDS AND ACCEPT COUNTS ARE IDENTICAL BETWEEN THE TWO ARMS AT EVERY
BLOCK**, which is stronger evidence of equivalence than the losslessness gate
alone: a batched pass that computed anything different would accept a
different number of proposals long before it changed a committed token.

**The projection is optimistic and it gets worse with the block, which
inverts its shape.** The composite costs a round as one verify pass and has
no term for what a REJECTED round costs. On this family that is not a
rounding error: the gated-DeltaNet state cannot be rewound incrementally, so
a rejection restores a whole-state snapshot and then REPLAYS the accepted
prefix as a second batched pass. The rollback rate is what the block size
really buys:

| block | rounds with a rejection |
| ---: | ---: |
| 2 | 9 of 90 (10%) |
| 4 | 28 of 61 (46%) |
| 8 | 41 of 49 (84%) |
| 15 | 48 of 49 (98%) |

At block 15 essentially every round pays verify(16 rows) plus replay(~5 rows)
for 5.29 committed tokens, against a sequential arm that does 5.29 rows and
never rolls back at all. That is why batching is WORSE than sequential at
blocks 8 and 15 while being much better at 2.

**The sequential arm never rolls back, and that is structural rather than
lucky**: its loop stops at the first rejection, so it has absorbed exactly
the committed tokens when it stops. Only a batched pass can overshoot. Nobody
had modelled that asymmetry either.

So the small-block conclusion now rests on three independent legs: verify
cost scales nearly linearly in M, the accept chain decays, and the rollback
probability rises.

### What the per-head pair was worth

`q_norm`/`k_norm` were left plain for one session, on the reasoning that 23/24
top-1 meant the cost was small. **The measured cost was 21 to 75 percent of
the speedup**, and the "small" reading came from a metric that was already
saturated:

| block | accepted/rd, 5 centered | 7 centered | speedup then | now |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.35 | **1.84** | 1.37x | **1.66x** |
| 4 | 1.94 | **3.20** | 1.03x | **1.47x** |
| 8 | 2.05 | **4.29** | 0.67x | **1.17x** |

Two claims this refutes, both of which were written down as findings:

- **"The chain saturates at ~2.05, so past roughly the sixth proposal this
  head contributes nothing."** That was an artifact of the deviation, not a
  property of the head. The chain now reaches 4.29.
- **"Block 8 loses."** It pays 1.17x.

The reusable part is the metric, not the number. Top-1 agreement over 24
positions cannot distinguish a good drafter from a very good one -- it was
already 23/24 -- while the thing that actually decides the question is
acceptance at positions 3 through 7, which the head-probe's single-step view
never looks at. **A drafter's quality is a CURVE, and a scalar taken at the
top of it saturates before the curve does.** Where a deviation is known to
exist, "measurably small" needs the measurement that would be sensitive to
it, and per-position acceptance was that measurement all along.

**Footprint.** 659.5 MiB against the headless install's 659.4, so the head's
228 MiB of resident weights are not counted. That is AGENTS.md Gotcha 40
holding a fourth time.

**The trunk is unaffected.** With drafting off, `qwen38_quality_gate`
reproduces reference-answer perplexity 4.9432 and both frozen digests exactly.

## What is still deviating

**Nothing known.** All seven norms take the convention the checkpoint stores
them in, and MTPLX's `_RMSNORM_SUFFIXES` -- the only independent enumeration
of that set -- lists exactly those seven.

What is UNMEASURED is different from what is deviating, and two things are:
there is no cross-engine KL for the head against mlx-vlm's drafter (the bisect
compares stage by stage on one step, which is not the same claim), and the
chain's death around position 8 has a plausible cause and no evidence for it.

## GGUF installs and the head

Published GGUFs of this architecture can carry the head (for example
`netprojects/Qwen3.8-27B-pi-adapted-GGUF`: `blk.64.nextn.eh_proj`, `enorm`,
`hnorm`, `shared_head_norm` and a full attention and FFN block, in Q4_K/Q6_K).
The GGUF walk excludes it from the trunk (`nextn_predict_layers` is subtracted
from `block_count`) and reports the tensors as ignored, so a GGUF install has no
head. **Two things are missing, and only one is in the repack.**

1. Intake: mapping `blk.N.nextn.*` and the head block onto the `mtp.layers.0.*`
   names `REQUIRED` lists. Small, and the head's types already have resident
   GEMV kernels.
2. The batched verify: `BATCHED_GEMM_DTYPES` is `[4, 15, 16]`, so a trunk whose
   `q_proj` is Q4_K (dtype 7) resolves speculation to off with "the batched
   verify covers INT4-affine...". Lifting that needs batched Q4_K, Q6_K and Q8_0
   GEMM kernels with their own parity, performance and quality gates.

Until (2) lands, ingesting the head changes nothing a user sees. The MLX route
(`qwen38-27b-mtp`) is the way to speculate today. A head grafted onto a trunk it
was not trained with, such as a LoRA-merged one, should draft with lower
acceptance; that is unmeasured.

## Instruments

| target | what it answers | cost |
| --- | --- | --- |
| `repack/tests/mtp_head_network.rs` | what the head is made of | header only |
| `repack/tests/mtp_quantize_network.rs` | does the quantizer survive real bytes | a few MB |
| `repack/tests/mtp_install_fidelity_network.rs` | do the INSTALLED bytes match the source | a few MB |
| `bench/tests/mtp_head_probe.rs` | what the head predicts, and its tensor shapes | ~9 s |
| `bench/tests/mtp_accept_length_probe.rs` | accept length against break-even | ~4 min |
| `scripts/mtp_bisect.py` | WHICH STAGE diverges, against the published drafter | ~20 s |

```sh
TURBOSPARK_MTP_INSTALL_DIR=~/models/qwen38-27b-mtp.gturbo \
  cargo test -p turbospark-bench --test mtp_accept_length_probe --release -- --ignored --nocapture

TURBOSPARK_MTP_INSTALL_DIR=~/models/qwen38-27b-mtp.gturbo \
  cargo test -p turbospark-bench --test mtp_head_probe --release -- --ignored --nocapture

hf download mlx-community/Qwen3.8-27B-MTP-4bit --local-dir ~/models/qwen38-mtp-ref
TURBOSPARK_MTP_DUMP=/tmp/mtp-dump TURBOSPARK_MTP_INSTALL_DIR=~/models/qwen38-27b-mtp.gturbo \
  cargo test -p turbospark-bench --test mtp_head_probe --release -- --ignored --nocapture dumps_one_draft
uv run --python 3.12 --with numpy scripts/mtp_bisect.py /tmp/mtp-dump ~/models/qwen38-mtp-ref
```

**The accept-length probe asserts a functional drafter and fails rather than
reporting.** Its first run read 0 accepted of 7,168 proposals and would have
printed a tidy table saying "loses", which is a quotable verdict on a question
that was actually a bug. The bar separates drafting from not drafting, never
pays from loses.

**`scripts/mtp_bisect.py` carries its own safetensors reader and its own
dequantizer.** `safetensors.numpy` cannot decode BF16, and borrowing mlx's
loader would weaken the independence the comparison rests on (Gotcha 48). Its
dequantizer was validated against `mx.dequantize` at max absolute difference
9.8e-4 and pearson 0.9999987 before its verdict was believed.

**The dump is taken at position 0 against an empty head cache on purpose.** A
softmax over one key is exactly 1.0, so the block has no RoPE, q/k-norm or
history dependence and is a pure function of `concat`, which is what makes it
recomputable offline.

## Independent confirmation, and the read that should have come first

**MTPLX had already documented the norm convention, and this port found it the
expensive way.** `mtplx/mtp_patch.py` carries `_heal_raw_delta_mtp_norms`,
whose docstring reads: "Raw Qwen3.5 exports store MTP RMSNorm weights
zero-centered (delta convention); mlx-lm's trunk sanitize restores +1.0 but
the MTP tensors are loaded separately and must be restored here", and which
says such a sidecar "poisons every draft". Its `MTPContract` dataclass states
three more of this page's facts as plain fields: `hidden_variant: "post_norm"`,
`concat_order: "embedding_hidden"`, and `mtp_quant_group_size: 64` at
`mode: "affine"`. Its registry names the symptom `mtp_acceptance_collapsed`.

Its empirical detection thresholds bracket what was measured here
independently, which is what makes this confirmation rather than coincidence:

| | MTPLX threshold | measured here |
| --- | --- | --- |
| raw q/k norm mean | "near 0.75" | 0.780, 0.797 |
| healthy q/k norm mean | ">= 1.74" | 1.779, 1.791 |
| raw low-set norms | "below 0.5" | 0.082, 0.166, 0.206, 0.461 |

**Its `_RMSNORM_SUFFIXES` is what said the set was SEVEN**, including
`q_norm`, `k_norm` and `norm.weight`, at a point when this port had centered
five and was reading the per-head pair plainly on the grounds that 23/24 top-1
made it cheap. That list is the reason the pair was treated as a real
requirement rather than as polish, and the measurement above is what settled
how expensive it had been. MTPLX restores all seven by baking `+1.0` into its
loaded weights; this port dispatches a centered kernel instead, for the reasons
in the norm section, but the bake is a legitimate route for those two
specifically and the disagreement is about exactness rather than correctness.

**"TAKE NO MTPLX SOURCE" is a licensing decision, not an instruction not
to read it.** `docs/MTP_SPECULATIVE.md` records that decision (Apache-2.0 NOTICE
obligations in a uniformly MIT repo) and it stands: no code from that project
is in this one, and none is needed, because what was required was a fact about
the checkpoint rather than any expression of it. Conflating the two cost this
port roughly two hours of bisection to rediscover a convention that was one
grep away in the repository whose result the page's first sentence quotes.
Read the prior art; copy none of it.

## Two methodology notes worth keeping

**An A/B run on top of a dominant defect is uninformative, and it does not
announce itself.** While the norms were wrong, swapping `fc`'s concat order
end to end changed nothing, and shifting every RoPE position moved the
correlation from -0.2820 to -0.2818. Both read as "this is not the cause" and
both were really "the output is garbage either way". The reference settled
both questions by inspection in minutes, after two hypothesis-test cycles had
produced no signal. When an experiment's two arms are equally broken, its null
result is evidence about nothing.

**Reading the reference beat measuring it.** mlx-vlm's drafter
(`mlx_vlm/speculative/drafters/qwen3_5_mtp/qwen3_5_mtp.py`, and NOT mlx-lm,
which has no `qwen3_5_mtp` module) settled five design questions at zero cost
and confirmed the priming requirement independently. The same lesson is
recorded for this family's mrope question on 2026-08-14.

## Prefill with the head open (2026-10-11)

The speculative loop used to prefill one token at a time: every prompt token
through the headful `produce` (the 248K-row lm_head included), then
`prime_drafter`. On a dense qwen install with the head open it now takes the
prompt in the chunked driver's 128-token spans instead
(`SpeculativeProducer::prefill_chunk_priming_drafter`). The trunk runs the
batched prefill arm (Steel at a 64-row micro-batch, `docs/BATCHED_PREFILL.md`),
and after each micro-batch the head is primed from the trunk hidden states
that micro-batch left in `scratch.x`, with the next token taken across
micro-batch and chunk boundaries. On the batched arm the whole micro-batch
primes in one command buffer through the same M-row encoders
(`mtp_prime_rows_batched`); the per-token arm, a `TURBOSPARK_MTP_DUMP` run
and `TURBOSPARK_MTP_BATCHED_PRIME=0` prime one row per command buffer. The last prompt position stays
unprimed, as before, and its hidden state is copied to row 0 for the first
draft step. `TURBOSPARK_MTP_CHUNKED_PREFILL=0` restores the token walk.
DFlash2 still prefills token by token: its context write needs aux captures
the chunked driver does not encode.

`crates/runtime/tests/real_forward_qwen35_mtp_chunked.rs` holds the priming
to the token walk: on the INT4 fixture the per-token and scalar batched arms
reproduce the walk's first draft and last trunk logits bit for bit at 1 to
150 prompt tokens, and the Steel arm stays within 1% of the largest logit.
Removing the row-0 copy, priming from the wrong row, or dropping the
cross-chunk lookahead each fails it. On the real `qwen38-27b-mtp` trunk at
block 2, greedy:

| prompt | chunked | token walk |
| ---: | ---: | ---: |
| 1,094 tokens | 10.74 s | 53.08 s |
| 2,727 tokens | 24.59 s | 181.73 s |

Generated text was md5-identical between the two and to the non-speculative
runs, and `mtp_generation_gate` stays lossless at blocks 2 and 4.

Priming one micro-batch per command buffer instead of one row (later the
same day), interleaved against `TURBOSPARK_MTP_BATCHED_PRIME=0` on
`qwen38-27b-mtp-textonly`, block 2, greedy, three rounds on a loaded host:

| prompt | per micro-batch | per row |
| ---: | ---: | ---: |
| 1,094 tokens | 8.80-10.00 s | 10.16-11.12 s |
| 2,727 tokens | 23.67-25.46 s | 24.63-27.79 s |

The headless prefill (`--speculative off`) read 22.98-23.89 s on the same
host and binary, so the head now adds about 0.6 s to a 2,727-token prompt,
where per-row priming added about 3 s (1.0-3.3 s more than per micro-batch,
paired). Output md5 and accepted tokens per
round (1.40 and 1.45) were identical across arms, and `mtp_generation_gate`
stays lossless at blocks 2 and 4. The fixture case covers both priming modes
on the scalar arm; plain q/k norms on the head, a dropped row-0 copy, or
every row's hidden state read from row 0 each fail it.

## The `mistral_large5` head (2026-12-19)

Another family, another head (`families/mistral5/mtp.rs`, transcribed from
jundot/omlx#6567). It is one single-stream layer: NoPE attention with an
indexer of its own, then a latent MoE with its own 512 experts, streamed like
the trunk's. It reads the embedding first and the trunk's row second, where
the Qwen heads do the reverse, and the trunk's row is the one after the final
norm.

- **Installs carry it.** A pull writes the head's residents as
  `language_model.mtp.*` and its experts as one `mtpLayers` entry in
  `packed_experts/layout.json`. An install written before this has none and
  needs another pull.
- **Drafting is opt-in**: `--speculative N --speculative-drafter mtp` or
  `TURBOSPARK_MTP_DRAFT=N`, N up to 15. `auto` leaves it closed, because a
  verify reads every drafted token's experts. `docs/SPEEDUP_PLAYBOOK.md`,
  "Mistral 5 MTP", has the price.
- **A cached row needs no attention and no experts.** Later rows read only its
  K, V and indexer key, all from the layer's input, so each trunk pass caches
  the rows the head is behind by as it starts. Plain decode does the same, and
  a later turn can draft from there.
- **A verify is the chunk driver**, with logits for every row and a copy of the
  recurrent state after each row but the last. Dropping rejected rows swaps a
  buffer and rewinds the KV cursor. Nothing is run again.

`crates/runtime/tests/mistral5_mtp.rs` holds the head to a CPU transcription
of the reference, and the verify, rollback, prefix reuse and both loops to
plain decode, bit for bit, on a synthetic install. Those weights are untrained,
so it says nothing about how often a real draft is accepted.

On the real checkpoint (NemoChonk Nano oQ4e, M4 Max 36 GB, 16 expert slots,
streamed, greedy, 128 tokens per run) every drafted run printed plain decode's
text, as did a 3,047-token prompt past the sparse-attention budget (64 tokens).

Paired on AC, depth 1 helps one prompt of three (tslab experiment
`mistral5-mtp-20261219`, 3 clean pairs each, context 4096, change in decode
tok/s against plain):

| prompt | depth 1 | 95% CI | verdict | adaptive, cap 3 |
|---|---:|---:|---|---|
| reasoning (train problem) | +10.3% | +8.9% to +12.3% | win | +9.5%, 2 clean pairs, inconclusive |
| code (merge two lists) | -8.9% | -17.6% to -7.9% | loss | -2.1%, inside the noise floor |
| short explanation | -3.6% | -6.4% to -2.8% | loss | -15.6%, 2 clean pairs, inconclusive |

The output digest was the same in every run of a prompt. Depth 1 took 97 to
99 MiB more memory. Only the code prompt has a null run behind its floor
(3.4%); the others use the 2% default. These runs did not record acceptance.
`auto` stays closed: the sign depends on the prompt.

Acceptance and depth 2 come from earlier runs, one each and **on battery**, so
their speeds are not a verdict:

| prompt | plain tok/s | depth 1 tok/s | accepted | depth 2 tok/s | accepted, by position |
|---|---:|---:|---:|---:|---:|
| code | 11.8 | 12.0 | 81% | 10.7 | 73%, 73% |
| story | 11.9 | 10.8 | 61% | not run | |
| explanation | 11.6 | 10.3 | 53% | 8.4 | 52%, 42% |

A depth 1 round took about 1.8 plain steps and a depth 2 round about 2.5, so
depth 1 breaks even near 80%. `--speculative adaptive` uses those two costs to
fall back to plain steps. The install all of these ran on got its head from a
one-off graft through the installer's own reader, not a full pull.

## Sources

- Head weights, standalone: `mlx-community/Qwen3.8-27B-MTP-4bit` (31 tensors, INT4 affine group 64)
- Reference implementation: `mlx-vlm` 0.6.14, `speculative/drafters/qwen3_5_mtp/` and `speculative/mtp.py`
- The decision, the cost model and its two reversals: `docs/MTP_SPECULATIVE.md`
- The MoE arm of the same question: `docs/SPECULATIVE_DECODING.md`
