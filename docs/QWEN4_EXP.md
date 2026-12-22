# qwen4_exp (Qwen3.8-Flash-Next): implementation status and evidence

`docs/QWEN4_PHASE0.md` records the checkpoint contract. This page records the
implementation contract: intake, decode, memory policy, real-install
failures, and the evidence that closed them. Read it before changing
`families/qwen4/` or the safetensors write path. Read the Phase 0 page first
when the question is about checkpoint shape rather than runtime behavior.

## Current support state (2026-09-26)

Qwen4Exp is an existing family. The catalog now verifies its REAP-288 MLX
checkpoint and the pinned Swift-1.5 IQ2_XS GGUF as separate artifacts. The
new entry is `qwen4exp-swift-iq2-xs`; its quality and resource rows belong to
that GGUF only.

| Artifact | Support state | Boundary |
| --- | --- | --- |
| Qwen3.8-Flash-Next REAP-288, MLX INT4 | verified | existing Qwen4Exp quality and memory baselines |
| Swift-1.5 Qwen3.8-Flash-Next GSQ-RCO, GGUF IQ2_XS | verified | text-only, pinned GGUF and sidecars, context gates at 2,048 plus QSA probe at 4,096 |
| Swift GGUF Q2_0 | excluded | upstream labels it experimental; the exact install fails this port's generation checks |
| Swift GGUF IQ3_XXS | untested | no install or runtime evidence |

The separate 0.91 GB BF16 vision projector is not part of the text install.
The IQ2_XS quality result is this port's own regression sentinel, not a
Swift-engine parity or factual-accuracy claim. The early activation
investigation used [SlotStream](https://github.com/carloslfu/slotstream) as
its debugging reference; the detailed comparison and resulting fixes are
recorded below.

The IQ2_XS alias is already in the catalog used by the desktop welcome screen
and Model Hub. Those surfaces rank against current fit settings. Its frozen
resource row is for an M4 Max at 2,048 context and 16 slots; the fresh app
defaults to 4,096 context with automatic slots. The measured row alone does
not establish that default fit, so keep the artifact available in All Models
and let the dynamic fit ranking decide whether to show it as Recommended.

## Qwen4-MoE intake and optional PLE (2026-12-03)

transformers PR 51678 adds `qwen4_moe`, whose classes are the `qwen4_exp`
ones renamed and whose weight conversion maps `qwen4_moe_text` onto
`qwen4_exp_text`. Both strings now resolve to this family
(`arch_registry.rs`). Two format points it brings, both handled:

- PLE is optional. `ple_layer_ids` absent, `null`, or `[]` parses to
  `PleConfig::NONE`, and `RealQwen4State` then runs every layer with no PLE
  sublayer (`ple_layer: None`). The guard the old "empty is refused" rule
  gave is kept where the bytes are visible: the writer refuses n-gram shards
  under an inactive `arch.ple`, and the runtime refuses an `ngram_table/`
  store the arch does not declare.
- `layer_types` may spell the QSA layer `indexed_attention` (the reference
  rewrites `full_attention` to it). Accepted for this family only.

No `qwen4_moe` checkpoint is public yet, so this is parser and unit-test
evidence only. The PLE-active path changed from `layer == ple_layer` to
`Some(layer) == ple_layer` and nothing else; the frozen REAP-288 quality
row was NOT re-run for this change (no install on the dev machine at the
time). Re-run it before the next release that ships this.

## Qwen4-35B-A3B on the unsloth GGUF (2026-12-03)

Catalog row `qwen4-35b-a3b-q4kxl`, status `runs`: unsloth's UD-Q4_K_XL
GGUF at `0813a7b7`, tokenizer and template from unsloth's MLX 4-bit repo at
`84151d69`. llama.cpp (#33626), mlx-lm (#2140) and unsloth (#21281) all run
it on the `qwen4exp` graph. The GGUF's `general.architecture` is `qwen4exp`.

Shape: 40 trunk layers plus an MTP block (`blk.40`, ignored). Hidden 2048,
16 query and 2 KV heads of 256, GDN 16 k-heads and 32 v-heads of 128, 256
experts top-8 at width 512, hyper-connection rank 256, indexer 4x128 at
budget 2048 and ratio 4, PLE on layer 2 (`ple.layers = [1]` is zero-based).
The repack test `qwen4_35b_a3b_derives_its_40_layer_trunk_without_the_mtp_head`
pins the derivation against the file's real metadata.

What intake needed:

- llama.cpp writes per-layer arrays (`recurrent_layers`,
  `compress_ratios`) with the MTP block included (41 entries). The head
  entries are accepted only when they describe a full-attention block at the
  trunk's compress ratio.
- llama.cpp #32102 merges three weight pairs per layer:
  `attn_qkv_gate = [attn_qkv | attn_gate]`,
  `ssm_beta_alpha = [ssm_beta | ssm_alpha]` and
  `hc_{attn,ffn}_down_inject = [down | inject]`, each a row concatenation.
  `gguf_checkpoint/defuse.rs` splits them back into the original names
  before planning, as row ranges of the same bytes, with widths from the
  file's metadata.
- `token_embd` is IQ4_NL. That type had a GEMV but no embedding lookup, so
  the first run failed at token 1. `embed_lookup_iq4_nl` now exists, with a
  GPU parity test against the CPU dequantizer. The catalog probe does not
  check embedding-lookup coverage per type, which is why it called this
  file runnable.
- The GGUF's `qwen4` pre-tokenizer is not implemented
  (`gguf_tokenizer.rs` refuses it), so sidecars are used.

Checked here (Apple M4 Max, on battery, so no performance claim):

- Token ids match the Python `tokenizers` library on unsloth's and Qwen's
  `tokenizer.json` for 10 cases (CJK, Hangul, combining marks, Devanagari,
  Arabic, emoji sequences, code, contractions).
- Template renders match a jinja2 render byte for byte at off, low, high
  and xhigh, on both templates. `accepted_reasoning_levels` reports
  exactly those four. The template itself refuses `medium`.
- Coherent greedy output with reasoning off and on, and both needles
  found in a 7,527-token prompt (past the 2,048 QSA budget).
- Context: the trained window is 1,048,576. `auto` picked 221,184 on this
  36 GB machine. An explicit 1,048,576 is refused before allocation
  (23.1 GiB of KV and QSA indexer cache, 19.5 GiB available). 262,144 opens
  and runs. The KV estimate now counts the QSA indexer cache, which it
  omitted before (3.4 GB at 1M tokens on this shape).

First gate readings (2026-12-03, Apple M4 Max, AC, protocol 2,048 context
and 16 expert slots; no row frozen, so these are measured, not asserted):

- Quality gate (`qwen4_35b_a3b_quality_gate`), two fresh processes,
  identical: perplexity 5.5412, greedy digest `209a18b8...`, sampled digest
  `2e485a49...`.
- Memory oracle (`qwen4_35b_a3b_memory_oracle`): session peak 1,696 MiB,
  no replay growth. Decode 20.6 tok/s (short-explanation) and 20.0 tok/s
  (medium-review), both stopping at end of turn.
- QSA probe (`qwen4exp_qsa_probe`, 2,951 tokens): positions 2039 and 2050
  bitwise identical between sparse and forced dense. Above budget, 22
  positions: KL mean 0.156, median 0.005, max 2.28 nats (position 2243),
  argmax agreement 21/22 (position 2435 differs). That is not the garbage
  signature, but it is far more drift than Flash-Next's reading below
  (mean 0.006, max 0.093, 21/21). Whether that is this checkpoint's own
  sparse-versus-dense gap or a QSA fault specific to its shape is open: it
  needs a cross-engine check against llama.cpp past position 2,048.

The MTP head is not wired (see "MTP does not pay on this engine" below).

### Quant coverage across unsloth's files (2026-12-05)

Read from the tensor headers of all 22 files in `unsloth/Qwen4-35B-A3B-GGUF`
at `main` (range reads, nothing installed). Every routed type they use
(IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K,
Q6_K, Q8_0) has a decode pair, and every resident type (Q4_K..Q8_0, BF16,
F16, F32) has a GEMV, embedding lookup or BF16 transcode.

Two gaps were found:

- The PLE table (`per_layer_token_embd`) was IQ4_NL-only at repack, which
  refused 8 files after their download: the UD-Q5_K quants ship it as Q5_1,
  UD-Q6_K, UD-Q6_K_XL, UD-Q8_K_XL and Q8_0 as Q8_0, BF16 as BF16. The catalog
  probe still called them runnable. Fixed: the writer copies any type
  `model_io::ngram_inline_row_type` lists, and `ple_embedding_f16` decodes
  each on the host. Checked on three real rows (ids 0, 1,234,567 and
  150,000,000) fetched from the IQ4_NL, Q5_1, Q8_0 and BF16 files: relative
  RMS error against BF16 is 0.5% (Q8_0), 3.5 to 4% (Q5_1) and 7 to 8%
  (IQ4_NL), and the same Q5_1 bytes read as Q5_0 are garbage. No install of
  those files was run (they are 41 GB and up), so no quality or memory gate
  covers them.
- The BF16 file's routed experts are BF16, and `RoutedBlobLayout` has no
  BF16 pair (`from_gguf_dtype` has no `bf16` arm), so that file cannot run.
  Not tried: it is about 112 GB. `--quantize` covers safetensors pulls, not
  GGUF, so there is no requantize-on-install path for it either.

Of the four big files, UD-Q6_K (47.4 GiB) and UD-Q6_K_XL (48.6) were
installed and gated (Results below), and so were Q8_0 (55.9) and
UD-Q8_K_XL (58.0). UD-Q8_K_XL is the only file that keeps attention, the
GDN and indexer projections, the shared experts and the hyper-connection up
projections BF16. It needed two fixes, both covered by unit tests:

- The GGUF manifest writer declared the `attention` and `sharedExpert`
  slots as GGUF `BF16`, which `validate_quant` refuses, so the install
  failed after the 58 GiB download (the probe, which calls those tensors
  "transcoded at repack", had passed it). For `qwen4exp` they are now
  declared raw BF16, the form the resident BF16 GEMV serves.
- The runtime decided the norm convention from `attention.scheme == "gguf"`
  alone, so that install read as MLX, every norm was offset twice and the
  gate measured perplexity 1,233,810. It now also accepts a `gguf`
  routed-expert slot, which every GGUF intake writes and no MLX intake does.

### MLX conversions (2026-12-05)

Three MLX layouts are published, and all three now install:

| Layout | Repos | Trunk names | Hyper-connection inject | PLE table | Centred norms |
| --- | --- | --- | --- | --- | --- |
| oQ | `mlx-community/Qwen4-35B-A3B-oQ{3,4,5}e-mtp` | `language_model.*` | separate `block_inject_weight` | 128 padded shards plus three int64 buffers | raw |
| plain | `mlx-community/Qwen4-35B-A3B-{3,4}bit[-text]` | `model.*`, `lm_head.*` | fused as the last 4 rows of `input_mix_weight_down` | one tensor per hash head (16), no buffers | `+1` baked in |
| unsloth | `unsloth/Qwen4-35B-A3B-MLX-4bit` | `model.*`, `lm_head.*` | fused, as plain | per head, as plain | `+1` baked in |

What intake needed:

- Widths. Routed experts ship at 3, 4, 5, 6 and 8 bits at group 64; the
  width-generic routed pair (`moe_phase{1,2}_*_int{5,6,8}`) runs 5, 6 and
  8, and 3 and 4 run on the INT4 pair. Resident tensors at 3/4 bits are
  re-expressed losslessly as INT4, and 5/6/8 as INT8 (group 64, a group-128
  tensor repeats its companions). The PLE table keeps its own width
  (2..8 bits) and is dequantized on the host.
- Names. `model.*` and `lm_head.*` are renamed onto `language_model.*`,
  including the quantization override keys. `mtp.*` is left out.
- Fused inject. `split_qwen4_fused_hc_down` splits rows `0..lowrank` (down)
  from the last `mult` rows (inject) by header rewrite, as two byte-range
  views. The order was checked on real bytes: plain 3-bit layer 0 rows
  against oQ4e's separate tensors correlate 0.96 to 0.97 in that order and
  about 0 in the other.
- Per-head PLE. The 16 head tables, concatenated in head order, are the
  oQ table without its tail padding, so the install format is unchanged.
  The three buffers are derived from the config (`derive_ngram_buffers`).
  Each head's row count must equal its derived prime size, and the
  derivation is pinned to the buffers oQ4e ships
  (`plain_layout_buffers_match_the_oq_checkpoint`). oQ's
  `ngram_embedding.weight_scale` is 1.0 and unused.
- Norm offset. mlx-lm's conversions (the plain and unsloth repos) store
  `w + 1` for the zero-centred norms: every `hc_norm`, `q_norm`/`k_norm`,
  the indexer's `q_layernorm`/`k_layernorm` and the three PLE norms are
  exactly 1.0 above oQ4e's, and `linear_attn.norm` (a plain `x * w` norm)
  is identical. The qwen4 runtime applies `1 + w` itself, as the GGUF and
  oQ weights expect, so the first plain 3-bit install read the offset twice
  and scored perplexity 1,013,413 on the gate. `Qwen4NormUnshift` now reads
  those tensors with 1.0 subtracted whenever the header was spelled
  `model.*`. The opposite of the qwen35 families, whose runtime reads the
  `+1` form and whose HF sources are shifted up at install.
- The oQ repos ship `tiktoken.model` and no `tokenizer.json`, so they take
  the tokenizer and template from unsloth's MLX repo.

### Results (Apple M4 Max, AC, 35B-A3B quality gate at 2,048 context and 16 expert slots)

Determinism is asserted; no ChipQuality row is frozen, so perplexity and
digests are measured readings. Decode figures are single short runs.

| Install | Source rev | Install size | Perplexity | Greedy digest | Decode tok/s |
| --- | --- | --- | --- | --- | --- |
| GGUF UD-IQ1_S | `85a51187` | 19.7 GiB | 5.1743 | `d6c5a27f...` | 16.0 |
| GGUF UD-IQ1_M | `85a51187` | 20.7 GiB | 4.9899 | `a158f36f...` | 15.2 |
| GGUF UD-IQ2_XXS | `85a51187` | 21.6 GiB | 4.6321 | `6da8f973...` | 23.2 |
| GGUF UD-IQ2_XS | `85a51187` | 22.6 GiB | 4.6377 | `3c3d7d87...` | 17.4 |
| GGUF UD-IQ2_S | `85a51187` | 23.6 GiB | 4.8197 | `f3e18ed3...` | 15.6 |
| GGUF UD-IQ2_M | `85a51187` | 24.6 GiB | 5.3278 | `2064357a...` | 15.8 |
| GGUF UD-Q2_K_XL | `85a51187` | 25.3 GiB | 5.2198 | `7cbd6d79...` | 14.8 |
| GGUF UD-IQ3_XXS | `85a51187` | 26.3 GiB | 5.0990 | `6bc823f2...` | 22.3 |
| GGUF UD-IQ3_S | `85a51187` | 27.6 GiB | 5.0979 | `db8d92a1...` | 19.4 |
| GGUF UD-Q3_K_XL | `85a51187` | 28.3 GiB | 4.8655 | `9774de66...` | 19.0 |
| GGUF UD-IQ4_XS | `85a51187` | 29.2 GiB | 5.4896 | `b9ee1801...` | 19.3 |
| GGUF UD-IQ4_NL | `85a51187` | 30.2 GiB | 5.3900 | `1a8e9ae2...` | 19.6 |
| GGUF UD-Q4_K_S | `85a51187` | 31.2 GiB | 5.4952 | `cb583bb9...` | 22.0 |
| GGUF UD-Q4_K_M | `85a51187` | 32.2 GiB | 5.6750 | `a20531c7...` | 21.9 |
| GGUF UD-Q5_K_S | `85a51187` | 37.8 GiB | 5.4675 | `85557759...` | 21.8 |
| GGUF UD-Q5_K_M | `85a51187` | 38.8 GiB | 5.4476 | `dca8209f...` | 20.2 |
| GGUF UD-Q5_K_XL | `85a51187` | 39.6 GiB | 5.4349 | `3a714d82...` | 14.4 |
| GGUF UD-Q6_K | `85a51187` | 46.6 GiB | 5.3826 | `fee5328f...` | 13.5 |
| GGUF UD-Q6_K_XL | `85a51187` | 47.8 GiB | 5.3939 | `f5e93a7a...` | 17.1 |
| GGUF Q8_0 | `85a51187` | 55.0 GiB | 5.4957 | `f611153b...` | 15.9 |
| GGUF UD-Q8_K_XL | `85a51187` | 56.4 GiB | 5.4589 | `1fd1124f...` | 14.8 |
| GGUF UD-Q4_K_XL | `0813a7b7` | 35.7 GB | 5.5412 | `209a18b8...` | 20.6 |
| MLX oQ3e | `ef6dc3d4` | 27.9 GiB | 5.6619 | `9a4b399f...` | 12.5 to 26.5 |
| MLX oQ4e | `1818a053` | 31.6 GiB | 5.4185 | `b7c77dca...` | none (host swapping) |
| MLX unsloth 4-bit | `a24adf00` | 31.7 GiB | 5.4212 | `8e2a6712...` | 17.5 |
| MLX plain 4-bit | `8f55c017` | 29.1 GiB | 5.6752 | `21f4d242...` | 25.2 |
| MLX plain 4-bit `-text` | `a273992c` | 29.1 GiB | 5.6752 | `21f4d242...` | 29.1 |
| MLX oQ5e | `ea10e5e9` | 37.8 GiB | 5.5035 | `768a55f7...` | 20.0 (host swapping) |
| MLX plain 3-bit | `1eb06ea4` | 23.0 GiB | 10.6812 | `197517c2...` | 17.4 |

Catalog rows `qwen4-35b-a3b-ud-iq1-s`, `qwen4-35b-a3b-ud-iq1-m`,
`qwen4-35b-a3b-oq3e`, `qwen4-35b-a3b-oq4e`, `qwen4-35b-a3b-oq5e`,
`qwen4-35b-a3b-unsloth-mlx-4bit`, `qwen4-35b-a3b-mlx-4bit` and
`qwen4-35b-a3b-mlx-4bit-text` are status `runs`. The `-text` repos drop
the vision tower only: the 3-bit and 4-bit `-text` installs give the same
perplexity and digests as their plain twins. Every unsloth UD GGUF from
UD-IQ1_S through UD-Q6_K_XL has a row too: `qwen4-35b-a3b-ud-<quant>`,
as do Q8_0 (`qwen4-35b-a3b-q8-0`) and UD-Q8_K_XL,
except UD-Q4_K_XL, which keeps its earlier `qwen4-35b-a3b-q4kxl`. The
plain 3-bit installs
and runs correctly but has no row: it is uniform 3-bit with no overrides
(head, hyper-connections and GDN projections all at 3 bits), and its
perplexity is about twice oQ3e's at a similar size. unsloth's 4-bit
matching oQ4e within 0.003 is what confirms the plain-layout intake
(fused inject, per-head PLE, norm unshift).

Perplexity here is over one reference answer, so it does not rank the GGUF
quants by size: UD-IQ2_XXS (4.63) reads lower than UD-Q5_K_XL (5.43). Use
it to catch a broken install (the double norm offset read about 1e6), not
to choose between working ones. A file with no row above has only the
unit and synthetic-install tests behind it.

### MTP does not pay on this engine (2026-12-05)

The oQ `-mtp` repos carry the `mtp.*` head, so the artifact exists. It is
not wired, on measured cost. On oQ3e, one process, warm: a 693-token prompt
prefills in 25.3 to 30.3 s (23 to 27 tok/s, 37 to 44 ms per token), and
decode runs at best 38 ms per token. Verify runs on the prefill path, so a
round that checks k draft tokens costs about k+1 decode steps and returns
at most k+1 tokens: even full acceptance does not beat plain decode, and
the head itself (a QSA layer, a routed MoE with its own experts and
hyper-connections) costs more on top, as does replay on rejection, since
GDN, PLE conv and n-gram state have no rollback. MTP needs verify to cost
well under a decode step per token first, which means a batched routed
prefill that wins on this install, not just one that runs.

### Verify cost after the batched prefill defaults (2026-12-07)

The premise above no longer holds. Qwen also updated the MTP weights on
2026-12-07 (unsloth's llama.cpp reading, B200, 3 drafts: acceptance 0.85 /
0.68 / 0.54, mean accepted length 2.51 to 3.07). Only `blk.40` changed in
unsloth's GGUFs: the header at `85a51187` and `main` is byte-identical, so
the pinned rows are unaffected and need no repin. Wiring MTP should source
the updated head (`main`, or `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`).

`TURBOSPARK_QWEN4_PREFILL_ROWS=N` (1 to 16, diagnostic, unquotable) narrows
the default prefill micro-batch so an N-row verify can be priced. Readings
(experiment `qwen4-verify-rows-20261207b`, UD-Q4_K_XL, medium-review 438
tokens, 64 slots streamed, AC power, 11 of 12 runs clean, no null floor):

| Rows per micro-batch | ms per prompt token | One N-row verify |
| --- | --- | --- |
| 16 (default) | 12.3 to 13.3 | |
| 4 | 15.8 to 16.4 | about 64 ms |
| 3 | 18.2 to 18.8 | about 55 ms |
| 2 | 22.4 to 23.0 | about 45 ms |
| decode | 33.0 to 36.8 per token | |

A 4-row verify is about 1.9 decode steps, not 4. A projection, not a
measurement: with the head free and no replay the ceiling is about 1.65x at
3 drafts and 1.4x at 1. With estimated head steps (a full MoE layer plus the
output head), per-row logits and replay on rejection (GDN, PLE conv and
n-gram state still have no rollback), it is about 1.1 to 1.2x, and 1 or 2
drafts do at least as well as 3. Porting the head is now worth pricing for
real; acceptance on this engine is unmeasured.

### MTP wired: verify, rollback and the head (2026-12-07)

Opt-in, no default changed. Graft the updated head onto an install, then open
with an explicit depth:

```sh
turbospark-model graft-mtp ~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
  ~/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out ~/.turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo
TURBOSPARK_MTP_DRAFT=3 ...   # or DraftPolicies::mtp(Fixed(n)), tslab arm ~mtp:n
```

The head source is unsloth `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` at
`252c8a4e`. The graft clones the source install copy-on-write (about
3.7 GiB new on disk) and leaves the source byte-identical. Unset or `Auto`
builds no head on this family.

How it runs (`crates/runtime/src/families/qwen4/{verify,mtp}.rs`):

- Verify is one prefill micro-batch of k+1 rows with the head on every row.
  It takes the exact chunked arms only (the matrix-unit routed pair is
  KL-bounded), so every row equals sequential `produce` bit for bit.
- Rollback restores GDN (snapshot), the PLE conv tail and the n-gram context,
  and rewinds the KV and QSA pooled-block cursors. A partial round restores
  the block start and re-verifies the kept rows; there is no retaining
  rollback yet.
- The head is trunk layer 40 with its own one-layer KV, its own QSA indexer
  state, its own wide residual, and its routed Q8_0 experts from
  `layout.json`'s `mtpLayers`. It needs streamed expert residency.

Correctness, all on UD-Q4_K_XL with the grafted head:

- `crates/bench/tests/qwen4exp_verify_gate.rs`: verify rows at widths 1 to 5,
  from the prompt's last token and from inside decode, and a rolled-back
  wrong tail followed by decode, are bit-identical to sequential decode at 16
  and 64 slots.
- Oracle parity (`scripts/qwen4_mtp_reference.py`, written from llama.cpp
  `321f8bba` and the GGUF alone): 36 head steps on the runtime's own `h` and
  embedding rows (33 primed over a 34-token prompt, 3 chained). Top-1 agrees
  at every step, top-10 overlap 8 to 10, relative L2 on the head mixer's
  output median 0.0027. Steps 0 and 21 read 0.093 and 0.080. A routing flip
  near a tie (INT8 router here, F32 in the oracle) would explain them; the
  oracle records only the top 8 experts, so this is not checked.
- `crates/bench/tests/qwen4exp_mtp_gate.rs`: speculative greedy emits plain
  greedy's 96 tokens exactly at blocks 1, 2 and 3.

Acceptance from that gate (one coding prompt, 41 tokens, 96 greedy tokens;
counts, not timings):

| Block | Per-position acceptance | Committed per round |
| --- | --- | --- |
| 1 | 0.98 | 1.98 |
| 2 | 0.91, 0.88 | 2.71 |
| 3 | 0.93, 0.92, 0.91 | 3.56 |

No throughput is quoted yet. The gate's tok/s lines came from a host running
another session's gate on battery, where plain decode itself moved from
11.9 to 7.1 tok/s between runs.

Known costs not yet removed: the drafter has no chunked prompt prefill on this
family, so a speculative run walks the prompt one token at a time with a head
step per token; and verify forgoes the matrix-unit routed pair.

Update (2026-12-07): the drafter now primes from the chunked prompt prefill.
The trunk runs its default chunked arms and the head primes each micro-batch
in one batched pass (`qwen4_mtp_prime_rows`), attention half only.
`qwen4exp_mtp_gate.rs`'s `chunked_priming_matches_the_token_walk` checks head
KV, QSA state and logits against the token walk with the exact arms, and
against a plain chunked prefill and the per-row prime with mma on.
`TURBOSPARK_MTP_CHUNKED_PREFILL=0` keeps the walk.

Refusals by name: an image prompt (the verify is vision-blind), mapped or
resident expert residency (`--expert-residency streamed`), and prefix reuse
across turns with the head open (the head ends a run one row behind the
trunk and nothing heals it, so the turn re-prefills; before this guard the
second turn failed). The verify gate now also covers widths 9 and 16, so every
block `--speculative` accepts (1 to 15) has a gated width.

Verify head work (2026-12-07). The MTP head does not run in verify: "the head
on every row" above is the output head (mixer plus lm_head). A partial round
now keeps its rows by restoring the block start and re-running them through
the trunk without the output head (a retaining rollback;
`TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0` restores the full re-verify), and the
verify runs the lm_head as one GEMM per 16 rows instead of one GEMV per row
(`TURBOSPARK_QWEN4_VERIFY_BATCHED_HEAD=0` restores the GEMV). Both are
bit-exact: the verify gate (widths 1 to 5, 9 and 16, rollback, retaining
rollback) and the lossless gate pass. Lossless gate, 16 slots, two
interleaved pairs, counts only (block 3 verify / rollback ms per round):
before 114.8 / 17.8 and 121.6 / 18.6, after 111.3 / 17.0 and 125.0 / 17.0.
Within noise: verify time is the trunk micro-batch, not the head.

`TURBOSPARK_QWEN4_VERIFY_MMA=1` (opt-in, default off; tslab knob
`qwen4_verify_mma`) lets the verify take the matrix-unit grouped pair when
the prefill does. It is KL-bounded, so the lossless gate does not apply.
`qwen4exp_verify_mma_kl_gate.rs` holds it to the prefill mma gate's floor and
bounds (barrier attention kernel, 2x pooled median and p90, top-1 slack 1):
four prompts, 512 tokens, four width-8 verifies each, 128 rows. Candidate
median 9.7e-6, p90 3.1e-3, top-1 126; floor median 1.0e-3, p90 1.6e-2,
top-1 124. In the lossless gate's prompt, speculative greedy with it emitted
plain greedy's 96 tokens at blocks 1 and 3, and verify ms per round did not
move (block 3: 114.5, counts only).

### MTP decode throughput: a loss as wired (2026-12-07)

tslab experiment `qwen4exp-mtp-sweep-20261207`, the grafted UD-Q4_K_XL
install, `protocol:medium-review`, 128 decode tokens, slots and residency
auto, Apple M4 Max on AC, swap about 9 GB throughout. Null floor 6.39%
(`1796683363269-66294-24`). Many runs were dirty from system daemons
(corespotlightd, ANECompilerService, foreign CPU); verdicts use clean pairs
only.

| Arm | Verdict (decode_tok_s vs plain) | Ledger id |
| --- | --- | --- |
| `~mtp:3` | loss, median -42.0%, 95% CI [-51.5%, -38.5%], 3 of 3 pairs worse | `1796684385047-16517-78` |
| `~mtp:2` | inconclusive, 1 clean pair (-33.5%) | `1796684385039-16517-77` |
| `~mtp:1` | inconclusive, 0 clean pairs | `1796684385034-16517-76` |

Not verdicts, for direction only: every clean MTP run decoded below every
clean plain run (mtp1 22.3 to 23.6, mtp2 20.7 to 21.3, mtp3 12.1 to 15.0,
plain 22.7 to 32.7 tok/s), and deeper drafts lose more despite 0.9+
acceptance. Plain itself drifted 22.7 to 32.7 over the sweep, so the
per-pair deltas, not the absolute numbers, carry the result.

The cost is verify, not the head. Per round in the lossless gate (busy host,
counts only): draft 19 to 32 ms, verify 200 to 520 ms, rollback 4 to 65 ms,
against about 33 ms per plain decode step. The `engaged` lists point at the
cause (not profiled): the speculative arms run without `qwen4_grouped_moe`,
`routed_batch` and `qwen4_prefill_mma`, so a k+1 row verify likely misses the
batched routed prefill priced in the section above. Bringing the grouped and
batched routed arms into verify (they must stay bit-exact, or the lossless
gate needs a KL bound instead) is the prerequisite for any MTP win here.
Prompt prefill on the speculative arms also drops from about 85 to about
25 tok/s (no chunked drafter prefill). Recommendation: keep MTP opt-in and
off; do not add it to the family profile's sweeps until verify is batched.

Root cause, confirmed: attaching the head appended its Q8_0 expert layout to
`routed_layouts`, and `qwen4_prefill_arms` qualified the batched arms over
every entry, so the head turned off routed, grouped and mma for the whole
trunk (arms with the head `(false, false, true, false)`, without
`(true, true, true, true)`). Fixed in `c1628f67` (trunk layers only), with
`head_leaves_trunk_prefill_arms_unchanged` in `qwen4exp_mtp_gate.rs`, which
failed on the old code. The lossless gate and the verify gate still pass on
the grafted install; acceptance is unchanged. Gate verify cost per round fell
to 71 / 103 / 123 ms at blocks 1 / 2 / 3 (gate timings, not measurements).

Rerun after the fix, experiment `qwen4exp-mtp-sweep-20261207b`, same
workload and host conditions (swap about 9 GB, daemons dirtying runs). Null
floor 4.26% (`1796685111680-92727-16`). Speculative runs now engage
`qwen4_grouped_moe`; verify runs the exact grouped arm (mma stays off):

| Arm | Verdict (decode_tok_s vs plain) | Ledger id |
| --- | --- | --- |
| `~mtp:1` | inconclusive, 2 clean pairs, both worse, median -17.2% | `1796686233720-22381-80` |
| `~mtp:2` | inconclusive, 2 clean pairs, both worse, median -37.0% | `1796686233724-22381-81` |
| `~mtp:3` | inconclusive, 2 clean pairs, both worse, median -47.4% | `1796686233728-22381-82` |

No verdict, but every clean pair is a loss and deeper drafts lose more.
Arithmetic from the gate counts (not a measurement): at block 1 a round costs
about 5 ms draft plus 71 ms verify for 1.98 tokens, about 38 ms per token,
against about 31 ms per plain decode step. A 2-row verify still costs more
than two decode steps, so even 0.98 acceptance cannot pay. Verify runs the
head on every row and lm_head on every row in addition to the trunk batch;
which of those dominates is not profiled. The recommendation above stands.
(Correction: verify does not run the MTP head, only the output head, mixer
plus lm_head, on every row.)

### MTP after chunked priming, cheaper verify and matrix-unit verify (2026-12-07)

What changed since the sections above, all opt-in, no default moved:

- `5b0c86bf`: a speculative prompt prefill runs the trunk's default chunked
  arms and primes the head once per micro-batch in one batched pass that
  stops after the attention block. Bit-exact against the per-row prime and,
  on the exact arms, against the token walk
  (`chunked_priming_matches_the_token_walk`).
- `6a836337`: a partial round keeps the verify's accepted rows by re-running
  them with no output head (`TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0` restores
  restore-and-re-verify), and the verify's lm_head runs as one GEMM per up to
  16 rows (`TURBOSPARK_QWEN4_VERIFY_BATCHED_HEAD=0`). Both bit-exact.
- `4aa5746e`: `TURBOSPARK_QWEN4_VERIFY_MMA=1` (tslab knob `qwen4_verify_mma`)
  lets verify take the matrix-unit grouped pair. KL gate
  `qwen4exp_verify_mma_kl_gate.rs`: candidate median KL 9.7e-6, p90 3.1e-3,
  top-1 126/128, against the shipped prefill floor (median 1.0e-3, p90
  1.6e-2, top-1 124/128). Speculative greedy matched plain greedy 96 of 96 at
  blocks 1 and 3 under it, which the KL bound does not promise.
- `c71434e9`: prefix reuse with the head open heals the head's one trailing
  row with one priming step (from `wide_x` row 0 and the prompt token at the
  reuse point) instead of re-prefilling the conversation. A rewind, a session
  swap, or a head further behind (a run that ended on plain steps) still
  refuses, and that turn re-prefills everything: a known cost. Head rows from
  a speculative decode come from chained draft steps (the head's own
  residual), so they never equal a fresh prefill's; the gate
  (`a_continued_turn_reuses_the_prefix_with_the_head_open`) checks the
  residual the catch-up reads against the token walk, the primed token and
  position, reuse, and losslessness.

Throughput, experiment `qwen4exp-mtp-sweep-20261207d`: the grafted
UD-Q4_K_XL install, `protocol:medium-review`, 128 decode tokens, 64 slots
streamed on every arm, Apple M4 Max on AC, preflight clean, swap about
9 to 10 GB, 3 clean pairs per verdict. Null floor 4.76%
(`1796690891568-66761-16`). Every arm's `engaged` list matches its claim
(the speculative arms add `qwen4_mtp_chunked_prefill`,
`qwen4_mtp_batched_prime`, `qwen4_retaining_rollback`,
`qwen4_verify_batched_lm_head`, and `qwen4_verify_mma` where set).

| Arm | Verdict (decode_tok_s vs plain) | 95% CI | Ledger id |
| --- | --- | --- | --- |
| `~mtp:1` + `qwen4_verify_mma=1` | win, +7.9% | [+4.5%, +7.9%] | `1796691541955-93739-79` |
| `~mtp:1` | loss, -17.1% | [-22.8%, -16.7%] | `1796691541942-93739-76` |
| `~mtp:2` | loss, -24.5% | [-32.4%, -13.2%] | `1796691541946-93739-77` |
| `~mtp:3` | loss, -43.1% | [-47.9%, -39.6%] | `1796691541951-93739-78` |
| `~mtp:3` + `qwen4_verify_mma=1` | loss, -20.8% | [-23.6%, -19.6%] | `1796691541959-93739-80` |

The one win is KL-bounded, not lossless, and its interval sits just above
the floor while plain itself drifted 20 to 30 tok/s across rounds. Prompt
prefill on the speculative arms is now about 80 tok/s against about 81
plain (was about 25 before chunked priming).

Where a round goes, experiment `qwen4exp-mtp-verify-profile-20261207`
(`tslab profile` and `spec-rounds`, same install and workload, 64 slots
streamed, 64 decode tokens, `round_cost` records; diagnostics, not
verdicts):

| Block | Committed per round | draft ms | verify ms | rollback ms | ms per round | ms per committed token |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.78 | 7 to 8 | 72 to 79 | 10 to 11 | 91 to 97 | about 53 |
| 3 | 2.29 | 17 | 101 to 106 | 50 to 52 | 169 to 177 | about 75 |

Plain decode in the same profile ran 22.8 tok/s (about 44 ms per token).
The 4-row reference arm (`TURBOSPARK_QWEN4_PREFILL_ROWS=4`, default arms,
mma on) prefilled at 56.5 tok/s, about 17.7 ms per token, so four rows cost
about 71 ms; the exact 4-row verify at block 3 costs about 105 ms, about
1.5x. Its prefill phase split (per token: layer cb1 wait 11.0 ms, expert
pread 5.1 ms, routed GPU busy 4.4 ms, host loop under 1 ms, expert hit rate
79%) is the closest available picture of a verify row; tslab does not yet
split a speculative arm's decode into phases, so the verify-specific split
is not measured. The matrix-unit verify closing part of that gap is
consistent with an earlier reading (not re-measured here) that the exact grouped pair runs about
25 to 35% slower than mma at 16 rows.

Two findings change the picture:

- Acceptance on this protocol prompt is much lower than on the gate's
  coding prompt: 1.78 committed per round at block 1 (gate 1.98) and 2.29 at
  block 3 (gate 3.56). Deeper drafts therefore mostly end in partial rounds.
- The retaining rollback re-runs the kept rows through the trunk, a second
  trunk pass: about 51 ms per round at block 3, half the verify again. That
  is the largest removable cost. Keeping the GDN and PLE state per verify row
  (so a partial round restores the state after its last kept row instead of
  re-running) would remove it; not built.

Recommendation: MTP stays opt-in and off. Only block 1 with the matrix-unit
verify wins, by a margin near the floor and KL-bounded. Next levers, in
order of measured cost: per-row recurrent state in verify to drop the
rollback re-run, then the exact verify's gap to the mma pair. tslab
`capabilities` does not tag a grafted qwen4exp install with the `mtp`
drafter (`families.rs` lists no drafter for qwen4exp), so no profile sweep
targets it yet. (Fixed in `0a0c38bd`: the head check already matched, since
both families name the head `mtp.fc.weight`; only the drafter list was
empty. A grafted install now gets `drafter` and `mtp`, and the profile's
`spec_block` sweep applies to it.)

### Per-row recurrent state in verify (2026-12-07)

A partial round no longer re-runs its kept rows. During the verify
micro-batch a raw 32-bit copy (`gpu::encode_copy_u32`, dispatched in the
same serial pass) saves each linear layer's delta-rule state and conv tail
right after the row's update, and the PLE conv tail and n-gram context after
the row's PLE step. A partial round copies the last kept row's state back in
one pass, rewinds the KV and QSA pooled-block cursors, and moves that row's
residual to `wide_x` row 0 for the head (`families/qwen4/verify.rs`,
`Qwen4RowStates`). The conv and delta kernels are unchanged.
`TURBOSPARK_QWEN4_ROW_STATE=0` keeps the replay;
`TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0` still restores and re-verifies, and
captures nothing.

Memory, 35B-A3B: 61.5 MiB per captured row (30 linear layers of 2 MiB state
and 48 KiB conv tail, a 144 KiB PLE tail). A verify of width `w` can need
`w - 1` rows: 923 MiB at width 16 (block 15). Capture is capped at 4 rows
(246 MiB, allocated on first use for the rows a verify needs); a round that
keeps more than 4 rows takes the replay.

Correctness, UD-Q4_K_XL with the grafted head:

- `qwen4exp_verify_gate.rs`'s `row_state_restore_is_bit_identical_on_the_real_install`:
  at (width, keep) (2,1), (3,2), (4,1), (4,2), (4,3), (5,4), (9,3), (16,4)
  the restored state, and at (9,5) and (16,8) the replayed state, equal the
  sequential walk's byte for byte (every GDN state and conv tail, PLE tail,
  n-gram context, QSA pooled blocks, `wide_x` row 0, position), and three
  decode steps after each match plain decode. The existing verify test and
  `qwen4exp_mtp_gate.rs` (6 of 6, lossless at blocks 1 to 3) pass.
- Synthetic: `real_forward_qwen4_verify.rs`'s
  `row_state_restore_equals_sequential_state` covers every keep at widths 2
  to 6, capture on and off, also with `TURBOSPARK_BATCHED_GEMV=0`.
- Mutations: restoring row `keep - 2` instead of `keep - 1`, skipping the PLE
  tail, the n-gram context or the saved row 0 residual, or rewinding the QSA
  cursor to the wrong position, each fail the synthetic test;
  restoring row `keep - 2` fails the real gate at (3,2) on the GDN state,
  and skipping the PLE tail fails it at (2,1).

Lossless gate rollback ms per round, two interleaved pairs (replay with
`TURBOSPARK_QWEN4_ROW_STATE=0`, then default). Gate timings, not
measurements: another session's Swift build and tests ran throughout, swap
was about 9.9 GB, and plain greedy in the same runs ranged 6.1 to 20.2 tok/s.

| Block | Rounds with a rollback | Replay | Row state |
| --- | --- | --- | --- |
| 1 | 1 of 48 | 1.05, 1.00 | 0.03, 0.03 |
| 2 | 9 of 36 | 16.26, 16.28 | 0.24, 0.35 |
| 3 | 7 of 27 | 48.44, 18.41 | 1.07, 0.59 |

Per rollback that is about 50 to 70 ms of replay (187 ms in the noisiest
run) against 1 to 4 ms of restore. Verify ms per round ranged 94 to 428 across these runs, so what the
captures add to the verify is not priced here; the copies move about twice
the captured bytes (about 123 MiB per captured row). The
`qwen4exp-mtp-verify-profile` round costs and the medium-review sweep were
not re-run.

### MTP sweep with per-row restore, two prompts (2026-12-07)

Tree at `68a89117` (chunked priming, batched verify lm_head, per-row
restore, opt-in matrix-unit verify). Two experiments, one per workload, each
with its own null floor first: the grafted UD-Q4_K_XL install, 128 decode
tokens, every arm 64 slots streamed, Apple M4 Max on AC, preflight clean,
swap about 9 to 10 GB, 3 clean pairs per verdict. Every speculative arm's
`engaged` list shows the per-row restore. The effect floor tslab applied is
its 2% minimum: both null floors came out below it (1.40% and 0.91%).

`qwen4exp-mtp-sweep-20261207e-review`, `protocol:medium-review`, null floor
`1796694634911-9195-16`:

| Arm | Verdict (decode_tok_s vs plain) | 95% CI | Ledger id |
| --- | --- | --- | --- |
| `~mtp:2` + `qwen4_verify_mma=1` | win, +11.7% | [+10.6%, +12.5%] | `1796695248178-37463-79` |
| `~mtp:1` + `qwen4_verify_mma=1` | noise, +9.5% | [-13.2%, +32.3%] | `1796695248174-37463-78` |
| `~mtp:3` + `qwen4_verify_mma=1` | noise, -1.6% | [-3.8%, +0.7%] | `1796695248182-37463-80` |
| `~mtp:1` | noise, -3.9% | [-6.3%, +26.6%] | `1796695248166-37463-76` |
| `~mtp:2` | noise, -8.6% | [-11.4%, +25.3%] | `1796695248170-37463-77` |

`qwen4exp-mtp-sweep-20261207e-code`, `messages:crates/lab/workloads/code.messages.json`
(merge two sorted lists in Python, then explain the complexity), null floor
`1796695340381-52358-16`:

| Arm | Verdict (decode_tok_s vs plain) | 95% CI | Ledger id |
| --- | --- | --- | --- |
| `~mtp:3` + `qwen4_verify_mma=1` | win, +52.4% | [+14.2%, +55.2%] | `1796695772137-74347-84` |
| `~mtp:2` + `qwen4_verify_mma=1` | win, +36.6% | [+29.3%, +63.8%] | `1796695772133-74347-83` |
| `~mtp:1` + `qwen4_verify_mma=1` | win, +26.0% | [+18.2%, +60.8%] | `1796695772129-74347-82` |
| `~mtp:2` (exact, lossless) | win, +15.8% | [+15.8%, +58.1%] | `1796695772125-74347-81` |
| `~mtp:1` (exact, lossless) | noise, -6.3% | [-7.6%, +6.4%] | `1796695772121-74347-80` |

Read with care. Plain decode drifted widely inside each sweep (review 22.2
to 29.8, code 14.4 to 25.5 tok/s), which is why several intervals are
wide and asymmetric; the wins hold in every clean pair, but the medians
carry that drift. Against the 64-slot sweep before the per-row restore
(`qwen4exp-mtp-sweep-20261207d`, same review workload), exact block 2 moved
from a 24.5% loss to noise and mma block 2 from untested to a win, consistent
with the restore removing the 16 to 50 ms replay per partial round.
Acceptance depends on the prompt: code is predictable enough that deeper
drafts pay, a review is not. The `qwen4_verify_mma` arms are KL-bounded, not
lossless; exact block 2 on code is the first lossless win.

Recommendation: MTP stays opt-in and off by default. For a code-heavy
workload, block 2 with the exact verify is a lossless win on this install,
and block 2 or 3 with the matrix-unit verify is faster still within the KL
bound. A default needs the user's decision, a wider prompt set, and a quiet
host for tighter intervals.

### MTP memory counted at open (2026-12-07)

Before this, no memory check counted the head. The open-time context check
(`runtime::resolve_open_context`, called by `turbospark-check`, the server
and `ts_session_open` before the runner opens) now resolves a qwen4_exp open
that names an MTP depth with `model_io::resolve_max_context_with_qwen4_mtp`.
The head's KV and QSA rows join the trunk's per-token cost, and its fixed
terms join the commitment (in the `slot_cache` term, so a custom
`--load-guard` ceiling counts them). The terms come from
`model_io::qwen4_mtp_draft_bytes`, derived from the arch and the install's
`mtpLayers` stride. At the 35B-A3B shape, 64 slots, the 4,096 default
context and depth 3:

| Term | Bytes | Derivation |
| --- | --- | --- |
| Head KV | 8,388,608 (8.0 MiB) | 1 full layer x 2 KV heads x 256 x 2 B x K and V x 4,096 (FP16 whatever `--kv-bits` says) |
| Head QSA | 1,323,032 (1.3 MiB) | one layer of the indexer at 4,096, no score buffer |
| Head scratch | 1,179,648 (1.1 MiB) | 16 rows x (4 x 4 x 2,048 + 2 x 2,048) halves |
| Head expert slots | 213,909,504 (204.0 MiB) | 64 slots x 3,342,336 (Q8_0 `mtpLayers` stride) |
| Verify scratch | 10,494,976 (10.0 MiB) | GPU all-rows logits and normed (16 rows), host round logits ((depth + 2) x vocab) |
| Per-row verify state | 193,609,728 (184.6 MiB) | 3 rows x 64,536,576 (30 x (2 MiB + 48 KiB) + 144 KiB PLE tail) |
| Total | 428,905,496 (409.0 MiB) | |

The per-row state is counted at `min(depth, 4)` rows, the most a verify of
`depth + 1` rows captures, so depth 4 and up count 246.2 MiB. On this 36 GB
M4 Max the default open resolves 128 wired slots, so the head's slots are
408.0 MiB and the real open printed
`mtp: the qwen4_exp draft head counts 613.0 MiB (...)` at `--max-context
4096 --speculative 3`.

Behavior, by the check's own rules: `--max-context auto` resolves a smaller
window that holds the head too (never larger than without it), and a named
window that no longer fits is refused as `ContextRefused::Qwen4Mtp`, naming
the drafter, its depth, the per-term bytes, and whether the request fits
without speculative drafting. An open that names no depth, any other family,
and an install with no `mtpLayers` entry take the trunk-only resolver
unchanged. The per-row cap is not lowered to fit: the refusal comes first.

The fit UI counts it too (2026-12-08). `catalog::fit` takes an optional
`MtpDraft` (depth, head stride) and adds `qwen4_mtp_draft_bytes` at the
slot count it resolved, and its largest window comes from
`model_io::largest_context_within_with_qwen4_mtp`; with no draft the fit is
byte for byte the trunk-only one. `ts_context_ladder_json` and
`ts_recommend_json` take the open's own `speculation` and
`speculativeDrafter` (parsed by the open's parsers; absent is `auto`, which
builds no qwen4_exp head) and report `mtpBytes` inside the counted figures,
plus `mtpDraftDepth` on the ladder. The ladder asks the install's resident
index the open's way (`resolve_drafter`, `draft_policies`) and reads the
`mtpLayers` stride; an adaptive open is counted at its cap. The ranking
counts the head only on its probed arm, for a row that pins a head file,
with the stride read off the head GGUF's header by
`repack::qwen4exp_mtp_head_stride` (the graft's own arithmetic); the
offline arm has no shape for any row. The app passes the speculation it
opens with to every fit, and the fit caches key on it.

Not counted: `ts_probe_json` (a repository that is not installed has no
`mtpLayers` entry, and its speculation fields are ignored); an
`open_with_slot_policy` open driven by `TURBOSPARK_MTP_DRAFT` alone has no
context check at all (as for the trunk); the auto slot count and the wire
limit do not include the head's unwired slots. Tests:
`qwen4_mtp_budget_tests.rs` (hand counts at the 35B and a tiny shape,
exact-budget and one-byte-short decisions, Auto shrink, the head-counted
largest window), `qwen4exp_mtp_preflight.rs` (`resolve_open_context` on a
synthetic install), `catalog`'s `fit_tests.rs` (the 409.0 MiB total above at
64 slots, 4,096 and depth 3, the depth cap, the ladder, no change without a
draft), `ffi`'s `models/fit_tests.rs` (the ladder on a synthetic headed and
headless install, block, adaptive cap, auto, off and a block drafter) and
`repack`'s `qwen4exp_mtp_head.rs` (the header stride equals the graft's).

### MTP sweep across five prompts (2026-12-07)

Tree at `79a28901` (per-row restore plus the memory accounting). One
experiment per workload, `qwen4exp-mtp-sweep-20261207f-<tag>`, each with its
own null floor first, then plain against exact block 2, matrix-unit block 2
and matrix-unit block 3. The grafted UD-Q4_K_XL install, 128 decode tokens,
every arm 64 slots streamed, Apple M4 Max on AC, preflight clean before each
workload, swap about 10 GB, 3 clean pairs per verdict. Every speculative
arm's `engaged` list shows `qwen4_row_state`, `qwen4_retaining_rollback`,
`qwen4_mtp_chunked_prefill`, `qwen4_mtp_batched_prime` and
`qwen4_verify_batched_lm_head` (plus `qwen4_verify_mma` on the m arms).
Acceptance comes from a separate `spec_stats=1` profile per workload
(`<experiment>-accept`, 4 runs per arm, identical across runs), so it does
not touch the verdict arms. The reasoning workload is
`crates/lab/workloads/reasoning.messages.json` (a two-train meeting problem,
step by step, checked by substitution); long-synthesis ran at
`--context 8192` (2,951 prompt tokens).

| Workload | Null (id, floor) | `~mtp:2` exact | `~mtp:2` mma | `~mtp:3` mma |
| --- | --- | --- | --- | --- |
| chat (`protocol:short-explanation`) | `1796698028456-13457-16`, 2% (see below) | loss, -10.5% [-10.6, -8.4] `1796698251344-60415-44` | win, +13.2% [+10.9, +14.0] `1796698251348-60415-45` | noise, -2.2% [-4.9, +4.2] `1796698251352-60415-46` |
| reasoning | `1796698428496-27945-16`, 2.76% | win, +12.2% [+11.3, +12.5] `1796698680512-49942-48` | win, +36.8% [+34.8, +38.0] `1796698680516-49942-49` | win, +38.2% [+36.9, +46.2] `1796698680520-49942-50` |
| long-synthesis | `1796699467166-23167-20`, 20.26% | noise, +2.0% [-9.2, +4.3] `1796701311616-28235-52` | noise, +4.1% [-2.6, +7.5] `1796701311620-28235-53` | noise, -1.5% [-4.0, +1.5] `1796701311625-28235-54` |
| code | `1796701971221-73434-16`, 2% | win, +16.0% [+14.1, +20.9] `1796702170902-95624-44` | win, +32.2% [+30.1, +32.6] `1796702170906-95624-45` | win, +41.2% [+39.7, +45.6] `1796702170910-95624-46` |
| medium-review | `1796702499425-58547-24`, 33.76% | noise, -11.2% [-17.4, -3.8] `1796702913561-7137-52` | noise, +10.0% [+7.2, +15.8] `1796702913565-7137-53` | noise, +0.2% [-28.6, +2.9] `1796702913569-7137-54` |

Acceptance (decode rounds of the `spec_stats` profile; committed tokens per
round, per-position acceptance, verify ms per round):

| Workload | block 2 exact | block 3 mma |
| --- | --- | --- |
| chat | 2.02, [0.65, 0.56], 70 ms | 2.10, [0.59, 0.60, 0.48], 62 ms |
| reasoning | 2.61, [0.84, 0.95], 78 ms | 3.28, [0.87, 0.88, 0.90], 74 ms |
| long-synthesis | 2.42, [0.83, 0.72], 106 ms | 2.56, [0.74, 0.68, 0.67], 106 ms |
| code | 2.70, [0.89, 0.90], 86 ms | 3.34, [0.87, 0.91, 0.87], 83 ms |
| medium-review | 2.13, [0.75, 0.51], 92 ms | 2.25, [0.75, 0.40, 0.65], 80 ms |

Read with care:

- Chat's null was itself a WIN (+6.6%, 3 of 3): the first plain and
  plain-again runs were cold (16.9 and 17.8 tok/s against 26 to 28 after).
  Its 2 x MAD floor came out 0.11%, so tslab applied its 2% minimum. The
  sweep's own plain runs were steady (26.3 to 28.0), so the chat verdicts
  stand, but against a null that did not behave like one.
- Long-synthesis and medium-review had wide nulls (20% and 34%): plain on
  review was bimodal inside the run (21 to 23 against 29 to 31 tok/s, the
  same drift the earlier review sweep saw), and long had cold first runs.
  Their verdicts are noise by the floor, not by the arms agreeing with
  plain. Raw medians: long plain about 20.6, every MTP arm 20 to 21.5
  tok/s; review mma block 2 beat plain in all 3 pairs (+7 to +16%), as in
  `qwen4exp-mtp-sweep-20261207e-review`, but it is not a verdict here.
- Long-synthesis has no visible gain at any arm: the verify round costs
  about 106 ms at 2.95 k tokens of context (70 to 90 ms on the short
  prompts) and acceptance falls.

Does exact block 2 hold outside code? Partly. It wins on reasoning
(+12.2%) as well as code (+16.0%), loses on chat (-10.5%), and is no gain on
long-synthesis and review. It tracks acceptance: plain decode is about 37
ms a token, an exact block 2 round costs about 80 to 105 ms, so it needs
roughly 2.4 or more committed tokens a round. Reasoning (2.61) and code
(2.70) clear that; chat (2.02) and review (2.13) do not. The matrix-unit
verify lowers the round cost enough that block 2 mma won on chat, reasoning
and code and block 3 mma on reasoning and code, within its KL bound.

Recommendation, unchanged in kind: MTP stays opt-in. Exact block 2 is a
lossless win only on predictable output (code, worked reasoning) and a loss
on short chat, so it is not a safe blanket default. The defaults decision
is the user's.

### Adaptive draft depth with a plain-round floor (2026-12-08)

Opt-in, and no default moves: `--speculative adaptive:N` (CLI, server and
C ABI, N at least 3) or a tslab `~mtp:Na` arm (any N) on an install with a
grafted head. `auto` still leaves the head closed. The sweep above says why
a fixed depth cannot be the answer: exact block 2 needs about 2.4 committed
tokens a round to pay, chat commits 2.02 and code 2.70. The adaptive run
picks 0, 1, 2 or 3 per round from a running acceptance estimate, and depth
0 is a plain decode round, so a prompt that stops paying falls back to
plain decode instead of losing 10%.

**The controller** (`EstimatedDepth`, `crates/runtime/src/speculative_adaptive.rs`).
It keeps a per-position acceptance estimate `p[i]` (EWMA, alpha 1/8, prior
0.8, updated on each observed round up to its first miss), takes the
expected committed tokens of a depth-d round as `E(d) = 1 + p0 + p0 p1 +
...`, and proposes the depth with the largest `E(d) / cost(d)` over `0..=cap`
(the shallower on a tie), where a plain round commits 1 at cost 1. While it
sits at 0 it learns nothing, so every 4th plain round is a probe at the best
positive depth; a probe that loses doubles the gap up to 32, one that pays
or accepts everything resets it to 4. Prior, alpha and the probe gaps are
UNMEASURED. The qwen35 MTP head keeps the hysteresis controller
(`AdaptiveDepth`, floor 2, `TURBOSPARK_ADAPTIVE_DEPTH`) unchanged: the
priced controller is taken only when the producer reports round costs
(`SpeculativeProducer::depth_costs`), which only an open qwen4_exp head does.
The caller's floor does not apply to it.

**Round costs**, in plain decode steps by depth, UNMEASURED per round and
derived from the five-prompt verdicts above by `committed / cost = 1 +
gain`: exact `[2.1, 2.3, 3.2]` (depth 2 solves to 2.26 on chat, 2.33 on
reasoning and code; depth 1 to 2.11 from the code block 1 noise verdict;
depth 3 from the 101 to 106 ms four-row verify plus three draft steps),
matrix-unit (`TURBOSPARK_QWEN4_VERIFY_MMA=1`, read at open) `[1.6, 1.8,
2.3]` (depth 2 solves to 1.78 to 2.04, depth 3 to 2.15 to 2.37). A plain
round costs 1.0 deferred, 1.08 eager (below). `TURBOSPARK_QWEN4_DEPTH_COSTS`
replaces the drafting entries; the cap is clamped to the table, so on
qwen4_exp an `adaptive:4` or deeper open (counted at its cap by
`resolve_open_context`) drafts at most 3 deep unless the override names a
fourth cost. Consequences of the exact table: depth 1 never pays (`E(1) <=
2 < 2.1`), and depth 3 never beats depth 2 (at full acceptance `4 / 3.2 <
3 / 2.3`), so an exact run moves between 0 and 2 and `~mtp:3a` chooses as
`~mtp:2a` does; depth 2 breaks even at a per-position rate of about 0.75.
On the matrix-unit table depth 3 overtakes depth 2 from about 0.91, and
depth 1 is chosen only when the second position's estimate is far below
the first.

**Depth 0.** At a round start the trunk covers `[0, base)`, the head
`[0, base - 1)`, and `wide_x` row 0 holds the trunk's residual at
`base - 1`. A drafting round's first draft step writes the head's row at
`base - 1` from that residual and the token at `base`. A plain round runs
`produce(next, base)`, the single-token decode path plain decode runs (not
a one-row prefill micro-batch, whose arms differ), and that `produce`
overwrites row 0. The head row it owes must therefore be taken first, or the
next drafting round finds the head behind its cursor and the row's input
gone. Two ways, both bit-exact against the token walk:

- Deferred (default): before the `produce`, copy row 0 to the host
  (`hc_count * hidden * 2` = 16 KiB on the 35B-A3B) beside the token. The
  pending rows are primed in one batched pass (`qwen4_mtp_catch_up`: the
  rows written back into `wide_x` rows `0..k`, `qwen4_mtp_prime_rows` over
  them, row 0 restored) before the next drafting round, when 16 are pending,
  and when the run ends. `wide_x` rows 1 to 15 are scratch between rounds;
  the next verify rewrites them.
- Eager (`TURBOSPARK_QWEN4_MTP_DEFER=0`): a priming step per plain round
  before the `produce`, its own command buffer and wait. Priced at 0.08 of
  a decode step from the round profile (block 1 and block 3 draft times put
  one priming step at about 2.75 ms), unmeasured.

A plain round has no checkpoint, verify, rollback or record:
`produce` records its own row and advances the n-gram context, so the
trunk is where plain decode leaves it. The per-row capture and
`last_verify` of the previous verify are left stale but unreachable: the
next drafting round's verify replaces both before any rollback reads them,
and a retaining rollback refuses when the trunk cursor is not the verify's.
A rewind drops the pending rows at or past its target (it refused while
rows were pending until 2026-12-09, below), `reset` drops them all, and
prefix reuse writes the pending rows and then heals at most one lagging
row, so a head left behind (an error mid-run) costs a re-prefill rather
than a wrong reuse; every normal run ends level. A block drafter has no
plain-round sync, and the loop refuses depth 0 for one by name.

`TURBOSPARK_SPEC_STATS=1` on an adaptive run: `rounds=` and
`committed/round` count drafting rounds only, `rounds per depth` lists
plain rounds as depth `0`, and a new line gives `plain rounds=N
ms/plain-round=X drafter-sync-ms=Y` (tslab: `rounds_per_depth`,
`plain_rounds`, `ms_per_plain_round`, `drafter_sync_ms` in `spec_stats`).

**Gates.**

All on the grafted UD-Q4_K_XL install at the gate's 16 streamed slots,
Apple M4 Max. Timings below are not measurements (no warmup, no protocol,
a build running beside some of them).

- `adaptive_greedy_equals_plain_greedy` (`qwen4exp_mtp_gate.rs`, default
  arms): `adaptive:2` and `adaptive:3` equal plain greedy token for token
  over 96 tokens on the code prompt (36 rounds, all at depth 2,
  acceptance 0.89 and 0.88) and on `short-explanation` (75 plain rounds and
  10 at depth 2, acceptance 0.60 and 0.67), and the head ends one row
  behind the trunk with nothing deferred. With
  `TURBOSPARK_QWEN4_VERIFY_MMA=1` the chat `adaptive:3` run takes the
  matrix-unit table and keeps drafting (43 rounds at depth 2, 1 at depth 1,
  acceptance 0.77 and 0.55); it agrees with plain greedy for 18 of 96
  tokens before its first difference, a KL-bounded arm as at fixed blocks.
- `a_forced_depth_schedule_keeps_the_head_on_the_walk` (exact prefill and
  verify; schedule 2, 2, eighteen 0s, 1, 2, 0, 0, 0, 3, 0, 2, 1, 1, 0, 3,
  0, cycled): 64 observed rounds, 47 plain and 6, 8 and 3 at depths 1, 2
  and 3. Deferred and eager both: tokens equal plain greedy; the trunk's
  GDN state, PLE tail, n-gram context, QSA pooled blocks and `wide_x` row 0
  equal the token walk's; the head ends one row behind; and 105 of its 135
  rows (every prompt row and every round's `base - 1` row; the other 30
  are accepted proposals, written by chained draft steps) equal the walk's
  KV and QSA raw-key rows byte for byte.
- Mutation checks, each confirmed in the diff, run, then restored by file
  copy and the gate rerun green: the plain round reading the residual
  after its `produce` instead of before keeps the tokens equal and fails
  at "head KV row 46 is not the walk's" (the first plain row); the
  catch-up leaving row 0 unrestored fails at the trunk's state (row 0 is
  part of it; the gate now names the field). The mock loop test
  (`a_forced_depth_schedule_is_lossless_and_keeps_the_drafter_level`,
  `crates/runtime/tests/speculative.rs`) fails when the loop skips the sync
  before a drafting round.
- Unit and mock: `EstimatedDepth` in `speculative_adaptive_tests.rs` (cap
  clamped to the table and never to 0, the prior drafts, Bernoulli 0.6
  acceptance falls to plain and 0.9 keeps drafting over 8 seeds, exact
  depth 1 never pays, probe back-off and recovery, empty rounds ignored);
  forced schedules on three drafter qualities, deferred and eager, with and
  without retaining rollback; depth 0 refused for a block drafter; a
  priced producer through the ordinary adaptive entry; and
  `an_adaptive_open_is_counted_at_its_cap` (`qwen4exp_mtp_preflight.rs`:
  `adaptive:3` and `adaptive:5` resolve the same open context as fixed
  depths 3 and 5; `draft_policies` already opened the head at the cap).

Depth 0's cost, observed in those runs and not measured: a plain round took
39 to 41 ms on the chat runs, a plain decode step at 16 slots, and the
deferred catch-up 9.8 to 13.6 ms in total for 75 rows, about 0.15 ms a row
or 0.4% of a step. The eager price above stays an estimate.

tslab sanity (`tslab profile`, 64 decode tokens,
`a2@64/streamed~mtp:2a:spec_stats=1`, 3 runs each; every run dirty, AC not
observed and a compile running, so no throughput is quoted): on
`messages:crates/lab/workloads/code.messages.json`, 23 rounds, all at depth 2, no
plain round, acceptance 0.91 and 0.90; on `protocol:short-explanation`, 44
plain rounds and 9 at depth 2, acceptance 0.67 and 0.67. Engaged:
`adaptive_depth_estimate`, `qwen4_mtp_deferred_prime`,
`qwen4_mtp_catch_up`. `rounds per depth` counts a budget-cut last round at
the depth it ran (the warm pass's `1:1`).

**What the sweep should measure.** The adaptive arms are in the
`spec_block` sweep of `crates/lab/families/qwen4exp.json`:
`mtp2a@64/streamed~mtp:2a` (exact; a cap of 3 chooses the same) and
`mtp3am@64/streamed~mtp:3a:qwen4_verify_mma=1` (matrix-unit), each against
plain on all five workloads. Knobs: `qwen4_mtp_defer=0` (the eager A/B) and
`qwen4_depth_costs` (the table). Expectation from simulating the controller
against independent acceptance at the sweep's per-position rates, with the
cost table taken as true (a model of the controller, not a measurement):
exact adaptive about -3% on chat and -2% on review where fixed block 2 is
-12% and -7%, and within 1 to 2% of fixed block 2 on long-synthesis,
reasoning and code; matrix-unit adaptive equal to fixed block 2 where
acceptance is high and 2 to 3% under it on chat and review, where noise in
the estimate drops it to plain rounds it then leaves slowly. The probe gaps
and alpha are the knobs that trade those two errors.

### Adaptive against fixed block 2, five prompts on a quiet host (2026-12-08)

Tree at `40bc1071`. One experiment per workload,
`qwen4exp-mtp-sweep-20261208g-<tag>`, each with its own null floor first;
the grafted UD-Q4_K_XL install, 128 decode tokens, every arm 64 slots
streamed, Apple M4 Max on AC, preflight clean before each workload, swap 0
(the 2026-12-07 sweeps ran at about 10 GB). Review and long-synthesis asked
for 6 pairs, the others 3; the pair counts below are the clean ones.
Arms: `mtp2` (`~mtp:2`, exact), `mtp2a` (`~mtp:2a`, exact adaptive), `mtp2m`
(`~mtp:2` + `qwen4_verify_mma=1`), `mtp3am` (`~mtp:3a` + `qwen4_verify_mma=1`).
Depth distributions come from a separate `spec_stats=1` profile
(`<experiment>-accept`).

| Workload (null id, floor) | `mtp2` exact | `mtp2a` exact adaptive | `mtp2m` mma | `mtp3am` mma adaptive |
| --- | --- | --- | --- | --- |
| chat (`1796786089554-7702-20`, 3.85%) | loss -10.5% [-12.5, -10.1] `1796786384356-95667-58` | loss -4.0% [-7.5, -2.4] `1796786384360-95667-59` | win +12.9% [+10.9, +17.3] `1796786384365-95667-60` | win +13.4% [+13.1, +16.5] `1796786384369-95667-61` |
| reasoning (`1796786563078-77510-16`, 2.05%) | win +9.8% [+9.4, +11.0] `1796786916370-99823-66` | win +3.6% [+3.1, +5.4] `1796786916375-99823-67` | win +33.3% [+31.3, +35.4] `1796786916379-99823-68` | win +34.3% [+31.6, +34.3] `1796786916383-99823-69` |
| long-synthesis (`1796788041669-91531-28`, 2%) | noise +1.4% [+0.5, +1.9], 3 pairs `1796791932914-44932-106` | inconclusive, 2 clean pairs `1796791932919-44932-107` | win +5.5% [+4.4, +9.0], 4 pairs `1796791932923-44932-108` | noise +2.3% [-25.3, +9.7], 3 pairs `1796791932926-44932-109` |
| code (`1796792602394-76555-16`, 2%) | win +15.1% [+15.1, +15.2] `1796792861347-98305-58` | win +13.2% [+11.8, +15.2] `1796792861352-98305-59` | win +32.3% [+32.1, +32.4] `1796792861357-98305-60` | win +30.8% [+30.8, +33.6] `1796792861360-98305-61` |
| medium-review (`1796793156272-73292-28`, 2%) | loss -8.2% [-9.1, -7.3], 6 pairs `1796793943325-21207-106` | loss -4.9% [-5.9, -2.6], 6 pairs `1796793943330-21207-107` | win +13.3% [+12.8, +15.0], 6 pairs `1796793943334-21207-108` | win +6.0% [+4.0, +11.7], 6 pairs `1796793943338-21207-109` |

Where the adaptive arms sat (decode rounds of the profile; plain rounds are
depth 0):

| Workload | `~mtp:2a` exact | `~mtp:3a` mma |
| --- | --- | --- |
| chat | 100 plain, 13 drafted, sync 12.1 ms | 12 plain, 56 drafted |
| reasoning | 32 plain, 38 drafted | 0 plain, 47 drafted |
| long-synthesis | 22 plain, 43 drafted | 19 plain, 52 drafted |
| code | 0 plain, 47 drafted | 0 plain, 48 drafted |
| medium-review | 84 plain, 20 drafted, sync 12.7 ms | 43 plain, 41 drafted |

Reading:

- **Matrix-unit fixed block 2 wins on all five prompts** on this quiet
  host, including chat (+12.9%) and review (+13.3%, 6 of 6 pairs), where the
  2026-12-07 sweeps were a win and noise under 10 GB of swap. It is the
  best or tied-best arm everywhere. It is KL-bounded, not lossless.
- **Exact adaptive halves the exact losses but does not remove them**, and
  gives up part of the wins: chat -4.0% (fixed -10.5%), review -4.9% (fixed
  -8.2%), reasoning +3.6% (fixed +9.8%), code +13.2% (fixed +15.1%). On chat
  it ran 100 plain rounds of 113 and still lost: its plain rounds cost 34.5
  ms against plain decode's 35 to 37, but each drafted round after plain
  ones pays a drafter sync of about 12 ms (the deferred head catch-up), and
  the probe rounds are drafted at an acceptance that does not pay. On
  reasoning it spent 32 rounds plain where fixed block 2 wins, so the
  estimate or the exact cost table is too pessimistic early in the run.
- **Matrix-unit adaptive adds nothing over matrix-unit fixed block 2**: tied
  on chat, reasoning and code, worse on review (+6.0% against +13.3%, 43
  plain rounds where drafting wins) and noise on long-synthesis where fixed
  won.
- Long-synthesis: the exact adaptive arm had two slow runs (18.1, 19.8 tok/s
  against about 24) and kept only 2 clean pairs, so tslab returned
  inconclusive; its other runs sat at plain speed. No claim either way.

Does exact block 2 hold outside code? On a quiet host: it wins on code and
reasoning, is noise on long-synthesis, and loses on chat and review. Adaptive
depth as built does not turn the exact losses into a safe default.

Recommendation: MTP stays opt-in. The strongest candidate for a future
default is matrix-unit fixed block 2 (it won every prompt here), but it is
KL-bounded, so a default needs its quality gate and the user's decision. For
the exact path, the controller's next levers are the deferred catch-up cost
(price the sync into depth 0 or prime eagerly when a probe is due) and a
less pessimistic exact cost table; both are tuning on unmeasured constants
and need their own A/B.

### Exact-verify tuning parked (2026-12-09)

By user decision, tuning of the exact (lossless) MTP path stops here. What
ships stays as built and opt-in: fixed `~mtp:N` exact and the exact adaptive
controller (`~mtp:Na`, depth 0 to the cap), both gated token for token
against plain greedy. Measured state when parked (the quiet-host sweep
above): exact block 2 wins on code (+15.1%) and reasoning (+9.8%), is noise
on long-synthesis, and loses on chat (-10.5%) and review (-8.2%); exact
adaptive narrows the losses to -4.0% and -4.9% and gives up part of the
wins.

Open levers, not started, each needing its own paired A/B on a quiet host:

- **The drafter catch-up after plain rounds.** A drafted round that follows
  plain rounds pays about 12 ms of drafter sync (the deferred head priming,
  `drafter_sync_ms` 12.1 on chat, 12.7 on review), about a third of a
  decode step. The controller does not price it: depth 0 is costed as a free
  plain round, so probes and re-entries look cheaper than they are. Options:
  add the pending catch-up to the cost of the next drafted round, or prime
  eagerly (`TURBOSPARK_QWEN4_MTP_DEFER=0`) when a probe is due.
- **The exact cost table** (`TURBOSPARK_QWEN4_DEPTH_COSTS`, 2.1/2.3/3.2
  decode steps for depths 1 to 3, unmeasured). It reads too pessimistic early
  in a run: on reasoning the controller spent 32 rounds plain where fixed
  block 2 wins. A table fitted to the measured verify and draft times per
  round (70 to 106 ms verify, about 10 ms a draft step, against 35 to 37 ms
  plain) is the first thing to try.
- The estimator's prior, alpha and probe gaps (4 to 32 plain rounds) trade
  slow recovery against wasted probes; untuned.

The matrix-unit verify path is not parked: its quality gate is the next
step before any default discussion.

### Matrix-unit verify quality at depth 2 (2026-12-09)

A real-install quality check of `TURBOSPARK_QWEN4_VERIFY_MMA=1` at fixed
depth 2 with the MTP head on, run before any default decision. No default
changed. The install is `qwen4-35b-a3b-q4kxl-mtp.gturbo` (UD-Q4_K_XL plus the
grafted head), on an Apple M4 Max on AC power, one model-holding process at a
time. The gate is `crates/bench/tests/qwen4exp_mtp_mma_quality_gate.rs`
(`d7867325`, ignored, one test per process).

**KL of the rows the loop commits.** The test
`spec_loop_mma_verify_rows_stay_within_the_kl_bound` runs
`run_raw_completion_speculative` at block 2 (64 slots, 8,192 context, greedy,
128 tokens) through a recording wrapper. For every committed position it
keeps the verify row that chose the token.

- Reference: the token walk (`produce` from position 0) over the same
  committed history.
- Floor and bound: those of `qwen4exp_verify_mma_kl_gate.rs` and the prefill
  mma gate. The floor is the same walk under
  `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`. The bound is a pooled median and
  p90 KL at most 2x the floor's, and a pooled top-1 at most 1 row below it.
- Prompts: the five sweep prompts through the chat template
  (`short-explanation`, `reasoning.messages.json`, `long-synthesis` at 2,951
  prompt tokens, `code.messages.json`, `medium-review`), plus the four
  512-token raw-text fixtures in `crates/runtime/tests/fixtures/inkling2_kl`.
  Each gives 127 decode rows, 1,143 pooled.
- Controls, all of which passed:
  - the wrapper changes no token;
  - an exact-verify run commits plain chunked greedy's tokens, and its rows
    equal the plain loop's bit for bit on every prompt;
  - every candidate row was fed the committed history;
  - the speculative priming prefill row equals the plain chunked prefill
    row.

| Rows against the walk, pooled (1,143) | Median KL | p90 KL | Max KL | Top-1 |
|---|---|---|---|---|
| Matrix-unit verify loop (candidate) | 4.97e-4 | 1.84e-2 | 0.564 | 1,111 |
| Floor (barrier walk) | 5.25e-4 | 1.30e-2 | 0.766 | 1,119 |
| Shipped plain (chunked matrix-unit prefill, then decode) | 5.68e-4 | 1.68e-2 | 0.795 | 1,112 |

**The gate fails on top-1.** The candidate's median (0.95x the floor's) and
p90 (1.41x) are within the bound. Its top-1 is 1,111 against the floor's
1,119, which is 8 rows below with a slack of 1.

The shipped plain path, a default today, misses the same top-1 bound on the
same rows: it scores 1,112, 7 below the floor, with median 1.08x and p90
1.29x. The walk feeds the prompt one token at a time, while both the loop and
the shipped plain path start from the chunked matrix-unit prefill. That
prefill's last prompt row is already 0.72 nats from the walk on chat and 0.44
on reasoning (the barrier floor is at 0.26 and 0.41).

The numbers point to most of the top-1 gap coming from the shipped prefill
rather than the verify. That is a reading, not a measurement of the split.
Against the shipped plain path on the same history, the verify's own drift
is:

- pooled median KL 6.7e-5 and p90 6.2e-3;
- top-1 1,115 of 1,143, so 28 rows choose a different top token;
- max KL 1.44, on one code-rust row.

The bound is not widened, and the result stands as a fail.

Per prompt:

- Top-1 for the candidate / floor / shipped plain path:

  | Prompt | Candidate | Floor | Shipped plain |
  |---|---|---|---|
  | chat | 121 | 123 | 121 |
  | reasoning | 125 | 125 | 125 |
  | long-synthesis | 125 | 125 | 122 |
  | code | 127 | 127 | 127 |
  | medium-review | 123 | 124 | 124 |
  | prose-notes | 121 | 121 | 122 |
  | prose-lamq | 121 | 124 | 124 |
  | code-rust | 125 | 126 | 124 |
  | code-metal | 123 | 124 | 123 |

- The candidate's p90 is over 2x the floor's on two prompts: chat (2.25x)
  and long-synthesis (2.31x). The shipped plain path is at 1.76x and 2.19x on
  those two. The bound itself is pooled.
- The matrix-unit loop first leaves plain chunked greedy at these tokens:
  chat 18, reasoning 27, long-synthesis 52, medium-review 90, prose-notes 16,
  prose-lamq 18, code-rust 94, code-metal 30. Code is identical through all
  128 tokens.
- Committed tokens per round, matrix-unit / exact verify (counts only; the
  histories differ after the first divergence): chat 2.02 / 2.02, reasoning
  2.70 / 2.59, long-synthesis 2.19 / 2.40, code 2.65 / 2.70, medium-review
  2.12 / 2.12, prose-notes 2.23 / 2.31, prose-lamq 2.15 / 2.35, code-rust
  2.76 / 2.76, code-metal 2.05 / 1.98.

**35B-A3B quality gate, MTP on and off.** The test
`quality_gate_with_mtp_depth_2_on_and_off` uses the `quality_common` corpus
at the gate's protocol (2,048 context, 16 slots).

- Perplexity is of the reference answer, teacher-forced. On the head side it
  runs through verify blocks of 3, with no drafting, so every row comes from
  the verify.
- Digests are over 256 tokens after a discarded warmup, greedy and sampled
  (T 0.2, top-k 64, top-p 0.95).

| Arm | Perplexity | Greedy | First diff | Sampled | First diff |
|---|---|---|---|---|---|
| Off, token walk | 5.6292 | `094c0121` | 0 | `50ca196e` | 21 |
| Off, chunked plain (reference) | 5.5995 | `79df1e19` | none | `505eae62` | none |
| On, chunked plain, head open | 5.5995, rows bit-equal | `79df1e19` | none | `505eae62` | none |
| On, depth 2, exact verify | 5.5995, rows bit-equal | `79df1e19` | none | `4803661d` | 30 |
| On, depth 2, matrix-unit verify | 5.5627 (-0.66%) | `22d5f642` | 18 | `55315e83` | 30 |

- **The exact control matches plain greedy exactly.** Its sampled digest
  differs from token 30, and that is by design. The speculative sampler
  accepts drafts by rejection sampling, which is exact in distribution but
  does not reproduce the plain sampler token for token. The matrix-unit
  sampled run diverges at the same token.
- **The matrix-unit verify passes the perplexity check.** Its perplexity is
  0.66% below chunked plain, inside the gate's 2% tolerance. Its
  teacher-forced rows against chunked plain have median KL 4.6e-3, p90
  3.9e-2, max 0.37, and top-1 492 of 512. Its greedy output diverges at token
  18, the same position as the chat prompt in the KL gate.
- The token walk differs from chunked plain at the first greedy token. That
  comes from the shipped matrix-unit prefill, not from anything in this
  section.

**Golden answers.** `tslab sanity --arm plain@64/streamed --candidate
'mtp2m@64/streamed~mtp:2:qwen4_verify_mma=1'` (experiment
`qwen4exp-mtp-mma-sanity-20261209`):

- Both arms pass 8 of 8, and the functional gate passes with nothing lost or
  gained. The worker log shows `qwen4_verify_mma` engaged.
- The answer tokens are identical on every case up to the end-of-turn token.
  The plain arm decodes on past end of turn to 512 tokens and the speculative
  arm stops there, so their decode digests are not comparable.
- Ledger ids: plain run `1796816170150-61314-1`, candidate run
  `1796816331254-61314-3`, sanity record `1796816339314-61314-5`.

**Mutation checks.** Each mutant went into `qwen4_verify_trunk` in
`crates/runtime/src/families/qwen4/verify.rs`. For each one: confirm it in
`git diff`, rebuild, run both tests, restore.

- **M1: the verify never takes the matrix-unit pair** (`arms.mma = false`).
  Both tests fail on their engagement checks. The KL gate on chat finds the
  exact verify's bits on every shared row. In the quality gate the matrix-unit
  rows equal the exact rows (perplexity 5.5995, KL 0) and the engagement
  assertion fires.
- **M2: under the matrix-unit verify, the last fed row gets the previous
  row's token.**
  - The KL gate fails all three bounds on chat and reasoning: median 62.9x
    and p90 201.9x the floor's, top-1 163 against 243.
  - It also fails them on reasoning and code: median 4.6e-1 against the
    floor's 4.1e-3, top-1 160 against 247.
  - The quality gate fails on perplexity: 113.8, +1,933%.
- **Restored.** The runtime diff is clean and rebuilt.
  - The KL gate passes on reasoning and code: median 1.20x, p90 0.68x, top-1
    252 against 252.
  - The quality gate passes again, with perplexities and digests identical
    to the first run.
  - At HEAD the full prompt set fails on top-1 (above), so the restored check
    uses `QWEN4_MTP_KL_PROMPTS=reasoning,code`, two prompts that pass at
    HEAD.

**Reading.** This is not a default decision; the user decides.

- Matrix-unit verify at depth 2 passes the perplexity check, the golden
  answers, and the KL gate's median and p90.
- It fails the family's top-1 bound by 7 rows beyond the slack. The shipped
  plain path fails the same bound by 6 beyond the slack on the same rows.
- Its greedy output is not plain greedy's on eight of nine prompts.

### MTP on by default for headed installs, matrix-unit verify (2026-12-09), by user decision

By user decision, with the evidence above in hand, a qwen4_exp install that
carries an MTP head now drafts by default. This is a default by user
decision, like qwen4_exp's GQA decode attention, not a measured verdict: the
matrix-unit verify fails the family's top-1 bound ("Matrix-unit verify
quality at depth 2" above), and its greedy output is not plain greedy's.

What changed:

- **`auto` opens the head at depth 2.** `Speculation::Auto` (no
  `--speculative`, `speculation` absent or `"auto"` on the C ABI, the app's
  default) on a qwen4_exp install with a grafted head builds it at
  `MtpDraftPolicy::AUTO_DEPTH` (2). Every other family, and a headless
  qwen4_exp install, opens exactly as before.
- **The verify takes the matrix-unit pair by default** whenever the head
  drafts, at `auto` or a named depth: `TURBOSPARK_QWEN4_VERIFY_MMA` is on
  unless `0`. It still needs the prefill's matrix-unit pair
  (`TURBOSPARK_QWEN4_PREFILL_MMA`).
- **`auto` never fails the open for the head.** A head the open cannot serve
  (a vision tower, expert residency other than streamed, no readable
  `mtpLayers` entry, a head that does not build) is left closed, the open is
  plain, and the speculation line names the reason. A named depth keeps its
  hard failure.
- **Memory.** `resolve_open_context` counts the head at depth 2. The window is
  resolved trunk-only first, as before, and the head is then counted at that
  window under the same refusal rules a named window gets. If it does not
  fit, `auto` drops the head and opens plain at the trunk-only window: the
  window is what the user sizes prompts against, so it never shrinks, and the
  open never refuses for an optional speed-up. The catalog fit,
  `ts_recommend_json` and `ts_context_ladder_json` count `auto`'s head the
  same way (`catalog::MtpDraft::optional`): counted where it fits, dropped
  where it would refuse, never shrinking `largestContext`. The app opens with
  `auto` by default, so its fit screen counts what its open builds.
- **Measurement paths are pinned.** tslab's plain arms open with speculation
  off (unchanged), and every tslab open (worker, `chain-capture`,
  `tree-replay`) pins the exact verify unless an arm sets the
  `qwen4_verify_mma` knob, so existing `~mtp` ledgers keep their meaning.
  `qwen4exp_mtp_gate.rs` and `qwen4exp_verify_gate.rs` pin the exact verify;
  `qwen4exp_mtp_mma_quality_gate.rs` pins the matrix-unit one. The bench
  crate's measuring openers already pin drafting off.

Evidence the decision rests on:

- Speed: "MTP sweep across five prompts (2026-12-07)" above. Matrix-unit
  block 2 against plain: win on chat (+13.2%), reasoning (+36.8%) and code
  (+32.2%); noise on long-synthesis and medium-review. Exact block 2 lost on
  chat (-10.5%) in the same sweep.
- Quality: "Matrix-unit verify quality at depth 2 (2026-12-09)" above.
  Perplexity within the 2% tolerance (-0.66%), golden answers 8 of 8, KL
  median and p90 within the bound, top-1 7 rows beyond the slack (the shipped
  plain path misses the same bound by 6).

How to get the previous behavior:

- Exact (lossless) verify, still drafting: `TURBOSPARK_QWEN4_VERIFY_MMA=0`.
- Plain decode: `--speculative off` on `turbospark run`, `turbospark-check`
  and `turbospark-server`; `speculation: "off"` on the C ABI; the
  Speculation setting Off in the app.

Real-install check (`qwen4-35b-a3b-q4kxl-mtp.gturbo`, Apple M4 Max, one
model process at a time; correctness only, not a timing measurement):

- `turbospark-check` with no speculative flag, `--max-context auto`, greedy:
  `context: 220160 tokens (auto)`, the same window `--speculative off`
  resolves; `mtp: the qwen4_exp draft head counts 1039.2 MiB ... against this
  window`; `speculative decoding: on, mtp head (step drafter), block 2,
  matrix-unit verify (KL-bounded; TURBOSPARK_QWEN4_VERIFY_MMA=0 for the exact
  verify)`, with `qwen4_verify_mma` engaged. With
  `TURBOSPARK_QWEN4_VERIFY_MMA=0` the line says `exact verify` and
  `qwen4_verify_mma` is not engaged. All three runs emitted the same 64 tokens
  on `code.messages.json`.
- `qwen4exp_mtp_gate` `speculative_greedy_equals_plain_greedy` and
  `adaptive_greedy_equals_plain_greedy`, and `qwen4exp_verify_gate`
  `verify_rows_and_rollback_are_bit_identical_on_the_real_install`, with the
  exact verify pinned: pass.
- `tslab profile --arm plain@64/streamed --arm mtp2@64/streamed~mtp:2`
  (experiment `qwen4exp-mtp-default-pin-20261209`, dirty host, engagement
  only): the plain arm engages no `qwen4_mtp_*` or `qwen4_verify_*` lane,
  and the knob-less `~mtp:2` arm does not engage `qwen4_verify_mma`.

Two follow-ups the same day keep the default reaching ordinary app chat:

- **Sampled app turns draft.** The C ABI speculated only on deterministic
  turns, so the app's default temperature (0.2) never drafted. A turn now
  speculates when its drafter serves its shaping, the server's rule: the MTP
  head (a step drafter; rejection sampling is exact in distribution) at any
  temperature, a block drafter (DFlash2, DSpark) only at temperature 0, and
  never a rate-controlled turn (`maxTokensPerSec`, or a pacing power
  profile such as Low Power Mode's Efficiency), which stays sequential
  (`turn_block` in `crates/ffi/src/generate/mod.rs`).
- **The head follows sequential turns.** A turn the speculative loop does
  not run (rate-controlled, or a plain decode with the head open) used to
  leave the head behind by the whole turn, so the next turn's prefix reuse
  refused and re-prefilled the conversation. With prefix reuse on (the C
  ABI's default), `produce` now takes the head row it owes the way a depth-0
  plain round does (deferred to the host, batch-primed at 16 rows or on
  sync; eager under `TURBOSPARK_QWEN4_MTP_DEFER=0`), a sequential chunked
  prefill primes the head per micro-batch as the speculative prefill does,
  `try_reuse_prefix` writes pending rows before it reads the head cursor,
  and a rewind drops deferred rows past its target instead of refusing
  (`mtp.rs`, "Sequential turns"). `TURBOSPARK_QWEN4_MTP_FOLLOW=0` restores
  the old behavior. Cost on plain decode, a quick ABBA check of
  `TURBOSPARK_QWEN4_MTP_FOLLOW` on and off (chunked sequential loop, depth-2
  head open, default arms, 16 slots, 33-token prompt, 192 tokens, 10 pairs,
  Apple M4 Max on a dirty host): paired median -0.6%, medians 38.74 against
  38.84 ms/token, within noise; not a measurement row.
  Gates (exact arms pinned):
  `a_sequential_turn_keeps_the_head_level_for_the_next_turn` (chunked loop
  and token walk; the next turn reuses the prefix, the healed head equals
  the token walk's priming byte for byte, the next speculative turn equals
  plain greedy; dropping the `produce` hook fails it) and
  `a_sampled_speculative_turn_reuses_the_prefix`.

### The default against plain at the default slot count (2026-12-09)

The sweeps above pinned 64 streamed slots on every arm. This one checks the
default open instead: auto slots (wired, `expert_slots_wired` engaged), plain
against `mtp2m~mtp:2:qwen4_verify_mma=1` (what the default resolves to),
tree at `86786135`, 128 decode tokens, one experiment per workload,
`qwen4exp-mtp-default-20261209h-<tag>`. Preflight was clean before each
workload, but other sessions' compiles (rustc, node, foreign CPU over 150%)
dirtied most runs after chat, so only chat got a null floor and several
verdicts kept fewer than 3 clean pairs.

| Workload | Verdict (decode_tok_s vs plain) | 95% CI | Ledger id |
| --- | --- | --- | --- |
| chat (null `1796855884498-21560-20`, floor 4.64%) | win, +14.5%, 3 pairs | [+11.3, +15.3] | `1796856009484-56075-20` |
| code (null inconclusive) | win, +34.0%, 3 pairs | [+23.4, +58.5] | `1796858367671-74573-16` |
| medium-review (null inconclusive) | win, +13.3%, 3 pairs | [+11.2, +19.2] | `1796858785933-57030-16` |
| reasoning (null inconclusive) | noise, +24.1%, 3 pairs (2 better, 1 worse) | [-6.0, +30.9] | `1796856392155-35847-20` |
| long-synthesis (null inconclusive) | inconclusive, 1 clean pair (+9.6%) | | `1796857977067-94520-28` |

Plain at the default slots ran about the same as plain at 64 streamed on
these prompts (chat 25 to 28 tok/s, review 27 to 33), so the 64-slot sweeps
did not flatter MTP. Reasoning and long-synthesis need a clean re-run before
they are quoted; chat, code and review agree with the quiet-host sweep.

**Re-run of reasoning and long-synthesis (2026-12-10).** Same arms, auto
slots (128 wired, streamed residency), 128 decode tokens, tree at `99b9be2a`
(uncommitted catalog-only edits in the checkout), release `tslab`, Apple M4
Max, AC, preflight clean with 3.9 GB of swap already in use. Experiments
`qwen4exp-mtp-default-20261210-<tag>`, each with its own null calibration.
Every arm's `engaged` list matched its claim (`qwen4_verify_mma` and the
`qwen4_mtp_*` paths on `mtp2m` only).

| Workload | Null floor | Verdict (decode_tok_s vs plain) | 95% CI | Plain / MTP tok/s | Ledger id |
| --- | --- | --- | --- | --- | --- |
| reasoning (122 prompt tokens) | 1.55% (`1796913895575-45697-16`) | win, +34.6%, 3 of 3 clean pairs | [+33.6, +41.1] | 27.3 to 28.6 / 34.7 to 38.5 | `1796913996310-65932-16` |
| long-synthesis (2,951 prompt tokens) | 0.68% (`1796913208998-75299-20`) | win, +7.1%, 3 clean pairs (1 dirty) | [+6.4, +7.9] | 25.2 to 27.2 / 28.8 to 29.0 | `1796913759048-61235-20` |

Both sweeps report the candidate's memory check as failed: the MTP arm's
peak is about 620 MiB above plain (about 11.4 GB against 10.8 GB at 128
slots), which is the grafted head and its row state, not growth over the
run. Prompt prefill reads 2 to 4% lower on the MTP arm, as in the earlier
sweeps. With this re-run all five workloads measure a decode win for the
default at auto slots.

## Evidence map

| Date | Landed | Commit(s) |
|---|---|---|
| 2026-08-27/28 | Phase 0 fact-finding: config, tensor layout, two independent references cross-checked | `841ead8`, `b34ef12` |
| 2026-08-29..31 | Family/config surface, Phase 0 config gate, n-gram table classification and streaming writer, manifest wiring | `42158b1`, `48669bb`, `2c02155`, `ff74f69`, `90bf452` |
| 2026-09-01/02 | N-gram ingest + Phase 2 GDN/PLE/hyper-connection kernels; decode flow wired end to end into `RealForwardRunner` (Phase 3) | `2e458e9`, `8aee247`, `12f71a1`, `3485f1c`, `552cf63` |
| 2026-09-02/03 | Decode-capable synthetic fixture + first real-hardware attempt; Phase 4 memory policy (`ALLOWED_CACHE_SLOTS` widened to `[8,...,128]`); wired into the safetensors install path | `3d70f79`, `ab7b8a5`, `bbeb839` |
| 2026-09-04 (morning) | Real REAP-288 install OPENS for the first time (`moe_phase2_down_reduce_k8` widened to a runtime width sized to the caller's own `top_k`); decode itself still refused on the router's dtype | `25854ef` |
| 2026-09-04 (this session) | Router-dtype bug root-caused and fixed; a SECOND identical bug on the shared-expert gate found only by running the real checkpoint, and fixed; first successful real-hardware decode this family has ever produced | `612be53` (accidental partial landing), `27b666f` |

Everything through "decode itself still refused" was already accurately
recorded in `ROADMAP.md` and the handoff this session started from. This
page exists because the handoff's two open questions (root cause of the
dtype bug, and the GGUF-vs-safetensors decision) are now both closed, plus a
second bug the handoff had no way to know about yet.

## The router / shared-expert-gate dtype bug

### Symptom

`~/.turbospark/models/qwen4-reap288.gturbo` (`sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`,
68.1 GiB, 48 layers, 2560 hidden, 248320 vocab, 288 experts at top-10)
opened but refused to decode:

```
unsupported: language_model.model.layers.0.mlp.gate.weight: expected INT8
(dtype 5) 4x128, got dtype 1 with 1024 packed bytes
```

### Root cause

`crates/repack/src/gemma4_checkpoint/orchestrate.rs::read_resident_entries`
had exactly two branches for every resident tensor: already `U32`-packed on
disk (pass through verbatim, preserving whatever quantization the publisher
applied) or anything else (narrow straight to BF16, no quantization step at
all). Every MoE family that already worked here does so because its
upstream MLX conversion happens to pre-pack the router as `U32`. This
checkpoint's `mlp.gate.weight` (the MoE router) ships raw BF16 instead, so
it silently took the BF16 fallback and the runtime's INT8-only router GEMV
(`gpu::encode_router_gemv_gemma4`, no BF16 sibling exists anywhere in
`crates/gpu`) refused it at the first dispatch.

**The manifest's declared quantization was ALSO wrong, and independently.**
The real install's `manifest.json` declared `quant.router.weightBits: 4`,
which should have been impossible: `model_io::manifest::quant::validate_quant`
only accepts `weightBits: 8` for the router slot. The reason it opened
anyway is `validate_quant`'s `or_attention` escape hatch -- a slot that is
byte-for-byte identical to the `attention` slot is treated as "this
component isn't really declared" and its shape check is skipped entirely.
This checkpoint's `config.json` has no per-tensor quantization override for
the router, so `Gemma4Quant::bits_for` fell back to the model's
`default_bits` (4), which happened to equal `attention`'s bits (also 4) --
so the validator waved a genuinely wrong declaration through by
coincidence. This is why the install *opened* but failed at the runtime
dtype check rather than at manifest load.

### The fix

Two changes in `crates/repack/src/gemma4_checkpoint/`:

1. `orchestrate.rs::read_resident_entries` gained a third branch,
   `int8_force_targets(family)`, mirroring the GGUF walk's own
   `int8_transcode_targets` (`gguf_checkpoint/transcode.rs`) -- which
   already force-quantizes exactly the same two tensor names for
   `QwenGdnMoe`, for the identical reason. A tensor matching one of those
   suffixes under `Qwen4Exp` is force-quantized to INT8-affine
   (`narrow.rs::quantize_gating_matrix_int8`) regardless of what dtype it
   arrived in, instead of falling through to the BF16 narrowing.
2. `manifest_quant.rs::manifest_quant_for` forces the router slot's declared
   `weightBits` to 8 for `Qwen4Exp` unconditionally, rather than trusting
   `quant.bits_for(&router)` -- mirroring the GGUF manifest writer, whose
   router slot is also a stated fact about the bytes rather than a probe.

### A second bug, found only by running the real checkpoint

The first fix alone got decode past the router GEMV and one dispatch
further, then failed again:

```
unsupported: tensor language_model.model.layers.0.mlp.shared_expert_gate.weight:
dtype 1 has no dispatched GEMV kernel
```

`mlp.shared_expert_gate.weight` is a second small gating matrix (`[1,
hidden]`, the shared expert's sigmoid gate) that the real checkpoint
*also* ships raw, exactly like the router. This is not a coincidence: the
GGUF walk's `int8_transcode_targets` list for `QwenGdnMoe` already names
BOTH tensors together (`["mlp.gate.weight", "mlp.shared_expert_gate.weight"]`),
which is the precedent this port's own code had already established and
which the first-pass fix simply hadn't generalized to yet. `int8_force_targets`
now lists both suffixes; `quantize_gating_matrix_int8` (renamed from
`quantize_router_int8`, since it now serves two roles) is unchanged, since
its row-by-row quantize loop never assumed a router-specific row count.

No manifest change was needed for the second tensor: `shared_expert_gate`'s
bit width has no dedicated slot in `manifest.json`'s five fixed slots
(`embedding`/`attention`/`router`/`sharedExpert`/`routedExpert`), so nothing
there declares or validates it independently.

## Real-hardware verification

Both bugs were fixed, then the real 68.1 GiB checkpoint was re-streamed
twice (once per fix iteration) to confirm on real bytes rather than only on
a synthetic fixture:

```sh
turbospark-check --model qwen4-reap288 --messages-file /tmp/p.json \
  --max-new 60 --seed 1 --temperature 0.0001 --top-k 1 --max-context 2048
```

Greedy output (first ever produced by this family on real hardware):

> Coastal wetlands (such as mangroves, marshes, and tidal pools) do not
> technically "reduce flood damage" in the sense of preventing water from
> entering a property or stopping a storm from occurring. Instead, they
> **mitigate the economic and operational impact** of flooding by providing
>
> `[stop=MaxTokens prefill=22tok/4.19s new=60tok decode=5.51s tok/s=10.897]`

Sampled output (CLI defaults, `--seed 20260721`), also coherent:

> Coastal wetlands (such as mangroves, marshes, and tidal zones) act as
> natural buffers that significantly reduce the impact of flood damage
> through several interconnected mechanisms...
>
> `[stop=MaxTokens prefill=22tok/3.02s new=60tok decode=5.45s tok/s=11.014]`

**`--max-context` must not exceed 2048 on this family today.** This install
has no QSA indexer implemented, so context above `compressed_attention.index_budget`
(2048 on this checkpoint) is refused by name rather than silently degrading
(`docs/QWEN4_PHASE0.md` section 5). This is unrelated to the dtype bug and
was already known before this session. **(Superseded 2026-09-05: the indexer
is wired and the refusal is gone; see "QSA wired end to end" at the end of
this document. The paragraph stays as the record of what this session saw.)**

**No memory oracle, quality gate, or throughput number exists for this
family yet.** The two runs above are a coherence smoke test on one real
install, not a frozen benchmark row. That is the natural next step, not
completed in this session.

## Lessons learned

**A fixture that pre-packs a tensor never exercises the code path that
transcodes it.** `synthetic_qwen/qwen4_decode.rs`'s original fixture built
both gating matrices via `int8_triple`, which fabricates them as
already-`U32`-packed -- so it always took the pre-existing
`pass_through_packed` branch and would have passed identically whether or
not either fix existed. A fixture has to match the checkpoint's exact
on-disk *shape* (which dtype it arrives as), not just its logical shape, to
be evidence about a write-time transcode. The fixture now builds a
`router_raw` variant that ships both gating matrices as raw BF16 matrices,
matching the real checkpoint, and that variant is what a mutation check
(reverting either half of the fix) actually reddens with the exact original
error strings.

**Real-hardware verification found a bug the fixture had not been extended
to catch.** The router-only fix passed every fixture test and the first
real re-stream got measurably further (past the router GEMV) before failing
on a different tensor. This is the concrete argument for running the real
install rather than stopping at a green fixture suite when a fix touches a
write-time transcode: the fixture is only as good as the shapes it was
built to cover, and this checkpoint had two instances of the same shape,
not one.

**A validator's "defaulted statement" escape hatch can mask a genuinely
wrong declaration, not just a legitimately absent component.**
`validate_quant`'s `or_attention` rule exists so a dense model's
router/shared-expert/routed-expert slots can validly mirror the attention
slot as "this component doesn't exist" (`crates/repack` Gotcha 8). This
checkpoint has a real router, and its slot happened to collide with
attention's width by coincidence (no override declared, same default bits)
rather than by design -- so the escape hatch fired for the wrong reason and
let a wrong `weightBits: 4` sail through. The same mechanism serves two
different truths depending on whether the model has the component at all,
and only reading the actual bytes (not the manifest) settled which one this
was.

**A concurrent session's broad `git add`/`git commit -a` can silently
absorb another session's uncommitted work into an unrelated commit.**
Commit `612be53` ("refactor(env): rename all MFERENCE_ environment
variables to TURBOSPARK_") landed the router-only half of this fix
alongside its own unrelated rename work, because this session's edits to
those files were sitting uncommitted in the same working tree when it ran.
This is AGENTS.md Gotcha 13's shape, encountered directly rather than only
read about. Both that commit and a later one (`b521830`) were already
pushed to `origin/main` by the time the entanglement was discovered, which
ruled out any rewrite: the fix was to leave published history alone and
land the remaining work (the shared-expert-gate generalization) as a new,
forward-only commit (`27b666f`) with a message that names the split
honestly, rather than attempt to un-mix a public commit.

## GGUF intake: Swift GSQ-RCO Q2_0-path artifacts, quality gate did not pass

The original Qwen4Exp bring-up left GGUF intake out of scope. The request for
`ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` scopes that source path.
This is the existing `Qwen4Exp` family, not a new decoder: the baseline and
decode flow are wired through the safetensors intake above. The GGUF registry
now admits `qwen4exp`; that means the generic decode path and type mapping are
present, not that this exact artifact has passed generation or resource gates.

The source revision is
`b22d729eae29b5796f76fb70f91aef549b9fc52c`. Its IQ2_XS recovery capsule is
14.9 MB and includes the original GGUF header, all tensor descriptors and
shard offsets, without duplicating model weights. The published tiers are two
shards each, 66.55 GB (Q2_0), 68.15 GB (IQ2_XS), and 75.97 GB (IQ3_XXS). The
Q2_0 tier was the first full-artifact target. The network install streamed the
complete payload and passed install validation. After the PLE index and Q5_K
resident-type fixes below, the task-local install was repaired to match the
corrected metadata and type tags, and all 50 manifest-listed files passed
SHA-256 verification. The full writer was not rerun after those final fixes.
The routed-header comparison below now finds that both Q2_0-path directories
have IQ2_S at layer 0 gate where the pinned Q2_0 header says Q2_0. The earlier
install and generation checks therefore do not prove a complete Q2_0 install.

The first shard header declares `general.architecture=qwen4exp` and 75 metadata
keys. The continuation shard carries split metadata and the remaining tensor
descriptors; together the headers describe 1,224 tensors. Their inspected
structural fields match the existing baseline: 48 layers, hidden width 2,560,
512 experts with top-10 routing, 24 query heads, 2 KV heads, and a
full-attention layer every four layers. The PLE table is one `IQ4_NL` tensor
shaped `[160, 320001536]`; this differs from the 128 shard layout handled by
the existing safetensors writer.

The pinned Q2_0 headers expose additional source-layout gates. All 144 routed
gate, up, and down tensors use Q2_0. Metal parity covers Q2_0 in both routed
phases and all ten selected experts. A targeted mutation changed its signed
level mapping from `(q - 1) * d` to `(q - 2) * d`; the all-Q2_0 ten-slot case
failed with a 1.019 output difference at row 0. After restoring the shader,
the all-Q2_0 case and three mixed IQ2*/Q2_0 ten-slot cases passed. Among
1,079 resident tensors, 58 Q2_0,
16 Q4_0, seven Q5_0, and one F16 tensor are converted to BF16 during repack;
the Q2_0 resident tag remains refused by the runtime. The 36 `ssm_out` tensors
have dimensions `[6144, 2560]` and use five formats: 17 IQ4_XS, three Q3_K,
11 Q4_K, three Q5_K, and two Q6_K. Their 48 value heads are 128 columns wide,
while each source block spans 256 elements. The repacker dequantizes these
projections, permutes their columns, and writes BF16. Focused tests cover the
Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_S, and IQ4_XS paths. Ordinary resident
Q5_K tensors retain their packed type; only Q5_K `ssm_out` tensors are
dequantized and permuted. IQ3_XXS, IQ4_NL, and IQ4_XS now reach their resident
Metal GEMV kernels. The PLE tensor uses IQ4_NL blocks directly. Its writer
streams whole rows in bounded 65,536-row ranges into an IQ4_NL row store, and
the Qwen4Exp PLE reader validates and dequantizes that representation. GGUF
`ple.layers` values are zero-based, so intake converts them to the internal
one-based PLE layer IDs before runtime mapping.

GGUF metadata derivation and explicit name mapping cover all 1,224 tensor
descriptors in the pinned two-shard header. The network header check confirms
their mappings, architecture fields, routed Q2_0 inventory, resident
conversion counts, and `ssm_out` type distribution. Config and transcode
behavior have focused synthetic tests. The full install gate streams the
source shards, downloads the pinned tokenizer sidecars, validates the
manifest, and checks installed-file SHA-256 values.

The install directory then treated as the corrected Q2_0 install opened on
Metal and generated tokens without runtime errors at a 2,048-token context
with 16 expert-cache slots. The required 400-token greedy prose run, using
the chat template with `--reasoning off`,
temperature zero, and top-k one, stopped on EOS after 79 tokens and was
incoherent. Repeating greedily with `--reasoning xhigh` stopped on EOS after
one token. A sampled arithmetic prompt at the CLI defaults (temperature 0.2,
top-k 64, top-p 0.95, seed 20260924) stopped on EOS after 33 tokens and was
also incoherent. The earlier short greeting and arithmetic greedy probes had
the same quality failure. These samples describe the install directory. The
later routed-header comparison shows it does not match the pinned Q2_0 gate
tensor type, so they are not quality results for either published tier.

The [pinned source model card](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/b22d729eae29b5796f76fb70f91aef549b9fc52c/README.md)
labels Q2_0 experimental and recommends IQ2_XS for a similar size. Its
reported KLD values are vendor measurements, not results from this port.
The current [upstream model card](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
also lists IQ3_XXS. This bring-up records IQ2_XS and Q2_0 only; it has no
IQ3_XXS install, source-fidelity, runtime, or resource result.
This intake is text-only. The model card lists a separate 0.91 GB BF16 vision
projector, which the install and runtime gates here do not include.
The exact IQ2_XS shards now have a separate full-install gate in
`qwen4exp_gguf_install_network.rs`; the pinned manifest loaded and all
installed-file SHA-256 checks passed. Its first runtime open exposed an
unimplemented IQ4_XS token-embedding lookup. A Metal selected-row kernel now
decodes the existing 136-byte blocks, with parity against the CPU decoder and
runtime row-size/bounds tests passing. The real IQ2_XS model then opened and
ran on the Apple M4 Max at 2,048 context and 16 expert-cache slots.

That run did not pass the generation gate. The greedy prose prompt at
temperature zero and top-k one stopped at end-of-turn after 55 tokens and
was incoherent. The sampled CLI-default run (temperature 0.2, top-k 64,
top-p 0.95, seed 20260924) stopped after 25 tokens and was incoherent. The
model-card sampling settings (temperature 1, top-k 20, top-p 0.95) with
`--reasoning xhigh` stopped on EOS after 56 tokens and was incoherent. A
short deterministic arithmetic prompt also returned incoherent text after 9
tokens. No run reached the required 400-token coherent response. Existing
Qwen4Exp baselines belong to REAP-288 and must not be applied to either Swift
tier.

The early-stop IQ2_XS results in this paragraph predate the SlotStream-guided
GDN normalization and PLE activation fixes below. They are historical failure
captures, not the current IQ2_XS CLI behavior. The current single-prompt
generation result is recorded in the 48-layer follow-up; it does not replace
the family quality gate or establish factual accuracy across the corpus.

Static sizing for the IQ2_XS candidate at 2,048 context and 16 expert slots
puts the routed slot capacity at 1,170,210,816 bytes (1,116 MiB): 16 slots x
48 layers x the 1,523,712-byte expert stride. The 12 full-attention layers
need 48 MiB of FP16 KV at that window. The 36 GDN layers need 110.1 MiB of
FP32 delta state and FP16 conv tails. The QSA indexer needs 7.5 MiB for raw
keys and pooled blocks, and PLE's conv tail needs 0.18 MiB. Those terms total
about 1,282 MiB before the resident weight mapping, process baseline, and
activation scratch. The 28,800,138,240-byte PLE row table is demand-paged;
its mapped file size is not the resident-memory estimate. These are shape
calculations, not a measured fit result.

One `/usr/bin/time -l` smoke at the same context and slot settings reported a
1,553.6 MiB peak physical footprint for 12 generated tokens, with no swap.
This was a single pre-fix diagnostic run, not a memory oracle or throughput
baseline. The 2026-09-26 follow-up below records a 462-token natural stop on
the chat prompt and an exploratory two-case resource reading. This supports
manual IQ2_XS use on those samples, but it does not establish factual quality
across the corpus, a frozen Swift-specific resource row, or catalog eligibility.
The header gate, install validation, and synthetic parity alone do not
establish output quality or resource fit.

On 2026-09-25, the release `real-generation-v1` benchmark was run on the
directory at the Q2_0 path on an Apple M4 Max at 2,048 context, 1,024
max-new, and 16 expert-cache slots. It used one fresh process per case,
protocol sampling, and the dirty working tree at HEAD
`ee600a8614b04c518dbcc9e3f0ff91c73cf39b3a`.
AC power was checked before and after the pair; the pre-run host reported
90.76% idle. The commands were:

```sh
cargo run --release -p turbospark-bench --bin turbospark-bench -- --model /tmp/turbospark-qwen4exp-swift-q2-0.gturbo --case short-explanation
cargo run --release -p turbospark-bench --bin turbospark-bench -- --model /tmp/turbospark-qwen4exp-swift-q2-0.gturbo --case medium-review
```

The `short-explanation` interval was 00:06:25-00:06:41 CDT: 62 prompt
tokens, 6.73 s prefill, 97 generated tokens, 9.41 s decode, 10.314 tok/s,
and 1,467.3 MiB peak footprint; it stopped at `endOfTurn`. The
`medium-review` interval was 00:07:36-00:08:22 CDT: 426 prompt tokens,
43.93 s prefill, 26 generated tokens, 2.74 s decode, 9.501 tok/s, and
1,631.7 MiB peak footprint; it stopped at `eos`. The short case is one
reading and the medium case is one reading, so these are diagnostic samples,
not a frozen row. The medium case also misses the memory oracle's required
`endOfTurn` validity condition. This protocol run is not a memory oracle or
quality gate, and the later routed-header check means these measurements
cannot be attributed to a complete pinned Q2_0 install.

Follow-up checks ruled out two vocabulary-path explanations for the bad text.
A header-only check against the pinned HF sidecars found that both GGUF tiers
embed the same 248,077 token strings by ID and the same chat template as the
base tokenizer revision `0bd4fe22431372cdad1979267d3ab45aa7e6150a`. It read
the pinned shard headers and tokenizer sidecars without downloading another
weight payload. The opt-in
`pinned_swift_ggufs_match_hf_tokenizer_sidecars` network test passed on
2026-09-25 and reported all 248,077 HF token IDs and the chat template match
for both Q2_0 and IQ2_XS. An ignored real-install probe of the sampled
`medium-review` case decoded 26 tokens before EOS; every generated ID resolved
in that tokenizer. Its test module example originally pointed the IQ2_XS
environment variable at the Q2_0 install path, so the run's tier is not
established from that command. The text was still incoherent. These checks
rule out a mismatched token-to-string sidecar and emitted IDs outside the
tokenizer, but do not establish full runtime parity with the upstream model.

### V-head ordering correction, quality still fails (2026-09-25)

The pinned [llama.cpp Qwen converter](https://github.com/ggml-org/llama.cpp/blob/035e22731a7fd70b9854b3a2d64ec68e9b1a45d3/conversion/qwen.py#L2489-L2751)
reorders V heads by reshaping `[key_head, value_within_key, width]` and
swapping the first two axes. Qwen3.8 has 16 key heads and 48 value heads, so
the ratio is 3:1. The existing two-half interleave only matches that
conversion when the ratio is 2:1. The GGUF walk now restores grouped runtime
order using the architecture's actual K/V ratio, for both row and column
axes and both raw and packed tensors. Focused tests cover the 2:1 and 3:1
layouts. The formatter check and full release repack suite passed.

The available Q2_0 install was not rewritten in place. An APFS clone at
`/tmp/turbospark-qwen4exp-swift-q2-0-vheadfix.gturbo` was changed across its
288 affected tensors (36 linear-attention layers x eight tensors), and its
`model_weights.bin` checksum was updated. The original install remains
unchanged. The clone opened on Metal, but the sampled `medium-review` probe
stopped after three tokens at `endOfTurn` with `1 `. A greedy
`short-explanation` run stopped after 11 tokens with incoherent text
(`O`, followed by `An coastal writers Wetland,,`). A sampled
`short-explanation` run at temperature 1, top-k 20, top-p 0.95, and xhigh
reasoning stopped after six tokens; its output began with U+6B65 U+9AA4
followed by `fair,/write,`. These runs used a 2,048-token context and 16
expert-cache slots on an Apple M4 Max. This targeted clone only isolates the
V-head layout change; it is not a fresh install from GGUF. The correction
fixes a concrete conversion defect but does not pass the quality gate. The
remaining generation failure is open, and neither Swift tier qualifies for
catalog inclusion or a runnable-support claim.

The clone path is the Q2_0 install path. The source header for its Q2_0-named
first shard reports `general.file_type=41`; the IQ2_XS-named source shard
reports `general.file_type=20`. Both tiers use the same routed-expert
`ggmlTypes` list (`IQ2_S`, `Q2_0`, `IQ2_XXS`, `IQ1_M`), so the installed
manifest's type inventory alone cannot distinguish these tiers. The
llama.cpp runs below read the separate IQ2_XS source shards, so they were not
using the same quantized weights as this TurboSpark clone.

The actual `turbospark-check` path was also sampled on this corrected clone
with the frozen `short-explanation` prompt, 2,048 context, 16 expert-cache
slots, temperature 0.2, top-k 64, top-p 0.95, and seed 20260721. With
`--reasoning low`, it stopped at `endOfTurn` after eight tokens and emitted
incoherent text (`P APLACEable. HTML`). With the CLI's default
`--reasoning off`, it stopped at `endOfTurn` after one token without readable
text. Both used the CLI's default 128-token prefill chunks. These are
diagnostic samples, not a quality gate, and changing reasoning effort did
not recover usable generation.

### Upstream llama.cpp diagnostic (2026-09-25)

The two pinned IQ2_XS GGUF shards were assembled at
`/tmp/turbospark-qwen4exp-swift-iq2-xs-upstream` from the complete local
range cache. Every cached range passed its stored SHA-256 check, overlaps
matched, and coverage reached both declared shard lengths. The range files
were removed only after their bytes had been durably written to the assembled
shards. This preserves the downloaded model bytes in the two GGUF files; the
IQ2_XS range cache itself is no longer available for a later install walk.

Homebrew `llama-cli` build `b11146-7fe450e19` loaded the source IQ2_XS
shards with `--jinja`, `--cpu-moe`, `--lazy-mode on`, and no GPU layers. The
diagnostic used the frozen `medium-review` prompt, the template's default
xhigh reasoning, 2,048 context, temperature 0.2, top-k 64, top-p 0.95, seed
20260722, and a 1,024-token output cap. It reached that cap without producing
a final answer. The `short-explanation` prompt at the same settings and seed
20260721 also reached the cap without a final answer. These source-level
runs show that this xhigh / 1,024-token protocol is insufficient for these
two prompts in llama.cpp; they do not explain TurboSpark's much earlier EOS
or establish how a larger budget would behave. The source GGUF did complete
a structured response to `short-explanation` under `--reasoning-effort low`
with a 1,024-token cap, and under `--reasoning off` with a 512-token cap.
Those CPU-only output samples do not pass a factual quality gate. Together
with the TurboSpark low/off results above, they show that xhigh truncation
alone does not explain TurboSpark's early EOS. The TurboSpark and llama.cpp
samplers and compute backends differ. The TurboSpark install path also fails
the pinned Q2_0 routed-type check, so these samples are not a controlled
Q2_0-versus-IQ2_XS comparison or logit-parity evidence.
The medium run used about 20 GiB RSS in sampled macOS `ps` output on a 36 GiB
host; RSS is not comparable to the TurboSpark physical-footprint oracle.
Neither engine's samples establish resource fit or throughput.

The exact frozen `short-explanation` message used for TurboSpark's bad
`--reasoning off` sample was rendered by both engines. TurboSpark's
`apply_chat_template_with_reasoning(Off)` output and llama.cpp's
`/apply-template` output were byte-identical. Tokenizing both rendered
strings produced the same 62 token IDs, matching the actual runs' 62-token
prefill. This uses llama.cpp's documented
[`/apply-template` and `/tokenize` endpoints](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
with build `b11146-7fe450e19`. Prompt rendering and tokenization therefore do
not explain the off-mode failure for this message. This does not compare
logits, and it does not separate the differing quantizations, repack
conversion, or runtime math.

The cross-engine dump harness now accepts
`TURBOSPARK_QWEN4EXP_INSTALL_DIR`, opens this family at its 2,048-token
window, and records that window in `meta.json`. A real run against the
corrected clone of the Q2_0-path artifact completed with 62 prompt tokens and
512 answer tokens:
574 IDs produced 573 rows x 248,320 logits in float16 (271.4 MiB). It used
16 expert-cache slots and one warmup walk, and finished in 104.02 seconds.
The output hash is
`2f69b9b8e0e9a07fbc31ec873d428dbfecdf094125010c05fc10adfc797350fa`.
This verifies the TurboSpark dump path only; it does not compare against
llama.cpp.

```sh
TURBOSPARK_QWEN4EXP_INSTALL_DIR=/tmp/turbospark-qwen4exp-swift-q2-0-vheadfix.gturbo \
TURBOSPARK_LOGIT_DUMP_DIR=/tmp/kld/qwen4exp-q2-vheadfix \
  cargo test -p turbospark-bench --test logit_dump --release -- --ignored --nocapture
```

An earlier IQ2_XS install attempt from the assembled local shards ran out of
disk space while writing layer 28, with 46 GiB available before the attempt.
The partial install was removed, so the same-tier replay remained unrun at
that point. A later local-shard install and first-token comparison are
recorded below.

A full-matrix, cross-tier check now isolates the V-head conversion error in
`blk.0.ssm_out.weight`. The pinned IQ2_XS source stores this as IQ4_XS, shape
`[6144, 2560]`; all 15,728,640 values were dequantized and compared with the
layer-0 BF16 `linear_attn.out_proj.weight` in both the original artifact at
the Q2_0 path and its corrected clone. The old two-half mapping correlates at
0.99999862 with the original install, while the architecture-derived
16-key / 48-value grouped mapping correlates at 0.99999862 with the
corrected clone. The
cross-mapping correlations are 0.03637 and 0.03637, respectively; leaving
the source tiled gives 0.03610 against the original and 0.03678 against the
clone. This confirms that the old install used the wrong 2:1 mapping for the
3:1 head ratio, and that the corrected mapping matches the source matrix.
This is one resident tensor comparison across two quantization tiers, not
same-tier IQ2_XS installation, logit parity, or a generation-quality pass;
the corrected clone still fails coherence and length.

Before the fresh Q2_0 install, its source-range cache was revalidated
read-only: all 8,170 ranges matched their stored SHA-256 values, together
covered both pinned shards (39,799,117,984 and 26,750,834,816 bytes) without
gaps, and all 12 overlap comparisons were byte-identical. At that point the
cache could support an upstream Q2_0 reference without another download, but
assembling the two GGUF shards while retaining the cache required about
66.55 GB of additional logical storage, above the then-available 34 GiB.
The cache and install were later removed after the fresh fidelity gate below.

The release model probe initially refused the pinned Q2_0 file because it
treated Q4_0 and Q5_0 as runtime kernel requirements. All 16 Q4_0 and seven
Q5_0 tensors in these shards are shared-expert down-projections: the GGUF
name map places them in the resident index, and the Qwen4Exp repacker
dequantizes them to BF16. The probe now reads that per-family, per-tensor
conversion policy from repack and continues to refuse these types in routed
experts, where they would reach unsupported dispatches. The live pinned
release probe now reports `RUNNABLE` and labels both types `transcoded at
repack`. This clears the header-level install eligibility check only; it
does not establish generation quality, resource fit, a fresh install from
the corrected writer, or catalog admission.

An earlier PLE-only revision of the ignored
`qwen4exp_gguf_ple_fidelity_network` test revalidated the existing Q2_0
install's manifest against the pinned architecture, verified all 50
manifest-listed files by SHA-256, and compared the installed PLE row store
with the complete local source range cache. It read all 320,001,536 IQ4_NL
rows (28,800,138,240 bytes) in 65,536-row chunks and matched every byte
against `ngram_table/rows.bin`. That check completed in 122.29 seconds on
2026-09-25 without assembling another shard or table. This is evidence for
the PLE store only.

The expanded gate now checks routed tensor types and sizes against the pinned
GGUF header before reading payloads. It fails immediately at layer 0, expert
0, gate for both the original Q2_0-path directory and its `vheadfix` clone:
the source tensor is Q2_0 while both installed layouts record IQ2_S. Both
manifests identify the model but have no `sourceSnapshotHash`, so the routed
data cannot be tied to this pinned revision. The gate
does not compare routed payloads or rerun the PLE check after this mismatch.
Neither directory establishes source-to-install routed fidelity, real-model
quality for a published tier, or catalog eligibility. A fresh pinned install
was still needed for those results at that point.

```sh
TURBOSPARK_QWEN4EXP_GGUF_INSTALL_DIR=/tmp/turbospark-qwen4exp-swift-q2-0.gturbo \
TURBOSPARK_QWEN4EXP_SOURCE_CACHE_DIR=/tmp/turbospark-qwen4exp-swift-q2-0.source-cache \
  cargo test -p turbospark-repack --test qwen4exp_gguf_ple_fidelity_network \
  --release -- --ignored --nocapture
```

### Fresh pinned Q2_0 install and fidelity (2026-09-25)

The Q2_0 install was streamed again from pinned revision
`b22d729eae29b5796f76fb70f91aef549b9fc52c` after the final intake fixes. The
release `installs_the_real_swift_qwen38_q2_0_gguf` gate passed and reported
`verified install`. The expanded fidelity gate then passed against the pinned
source range cache: routed tensor types and sizes matched, all routed expert
payload bytes matched (31 GiB checked), and all 320,001,536 PLE rows matched
(28,800,138,240 bytes). This closes the prior source-to-install fidelity gap
for Q2_0. The install and its range cache were removed after verification to
make room for the recommended IQ2_XS tier; these checks can be repeated by
streaming the pinned Q2_0 revision again.

The exact Q2_0 install still failed real generation. On an Apple M4 Max at
2,048 context, 16 expert-cache slots, and the frozen `short-explanation`
message rendered through the chat template, greedy generation
(`--max-new 400 --reasoning off --temperature 0.0001 --top-k 1 --seed 1`)
stopped at `EndOfTurn` after one token with no readable answer. CLI-default
sampling (`temperature 0.2`, `top-k 64`, `top-p 0.95`, seed `20260721`)
stopped after three tokens and emitted `The answer`. Neither run approaches
the required 400-token coherent response. Because this install now passes
source fidelity, the quality failure cannot be attributed to the earlier
IQ2_S-versus-Q2_0 artifact mismatch. Whether the cause is Q2_0 quality or a
remaining GGUF/runtime defect is unresolved.

The existing `qwen4exp_memory_oracle` was also run against this install as a
resource diagnostic. It passed its REAP-288-calibrated 3,000 MiB ceiling and
5 tok/s floor, with a 1,583 MiB session peak, 1,578.2/1,583.7 MiB case peaks,
and no replay growth. Its cases generated only 3 and 15 tokens before
`EndOfTurn`. These readings do not establish a Swift-specific frozen resource
row, and the early stops do not clear the quality gate.

### Fresh pinned IQ2_XS install and initial mismatch (2026-09-25)

The IQ2_XS source shards assembled from the pinned revision were installed
through a test-only local-shard source. The release install gate passed all
installed-file SHA-256 checks. The expanded fidelity gate matched 35,454,976,000
routed-expert bytes and all 320,001,536 PLE rows (28,800,138,240 bytes) to the
source shards. This establishes routed and PLE source fidelity for IQ2_XS; it
does not yet compare every resident tensor after repacking.

At this initial checkpoint, before the fixes below, the exact 62-token
`short-explanation` prompt was rendered and tokenized the same way in both
engines. A direct TurboSpark logit probe ranked `O` (token 46, logit 11.671875)
first. The CPU-only llama.cpp server, reading the same IQ2_XS source shards,
ranked `Co` first with log-probability -0.0022366; its next candidate, `The`,
had log-probability -8.0657. The logit magnitudes are from different engines
and are not compared, but their top-token decisions diverged before sampling.
TurboSpark's greedy generation then stopped after 11 tokens with incoherent
text (`O`, followed by `An coastal writers Wetland,,`). This ruled out a
sampler-only explanation but did not identify which tensor or operation was
responsible.

At this initial checkpoint, the IQ2_XS install and first-token probe established
installability and a reproducible divergence, not coherent generation,
resource fit, or catalog eligibility. The follow-up below fixes that first
token mismatch and records a coherent stop. Catalog eligibility and a
Swift-specific resource row remain open. The local-shard install and first-token
probes are recorded in `crates/repack/tests/qwen4exp_gguf_install_network.rs`
and `crates/bench/tests/qwen4exp_swift_first_token_probe.rs`.

### SlotStream-guided GDN Q/K normalization check (2026-09-25)

[SlotStream](https://github.com/carloslfu/slotstream) is the debugging guide
for this mismatch. Its
[`current_backend_reference.py`](https://github.com/carloslfu/slotstream/blob/main/Tools/current_backend_reference.py)
captures early Qwen4 layer outputs, and its
[`qwen4_exp.py`](https://github.com/carloslfu/slotstream/blob/main/Tools/reference/qwen4_exp.py#L2513-L2524)
defines GDN normalization as `x / sqrt(sum(x*x) + 1e-6)`, followed by the
query scale `1 / sqrt(Dk)`. In TurboSpark's RMS-mean kernel, the equivalent
epsilon is `1e-6 / Dk`. The Qwen4 path now uses that value; the shared default
still serves the older Qwen GDN families.

The GPU parity test uses low-magnitude Q/K inputs so it distinguishes the two
epsilon conventions, checks the direct L2 equation independently, and asserts
that V is unchanged. To compare the actual IQ2_XS activation at the first GDN
layer, set `TURBOSPARK_QWEN4_GDN_NORM_CAPTURE` while running
`qwen4exp_swift_first_token_probe`. Set
`TURBOSPARK_QWEN4_GDN_NORM_CAPTURE_POSITION=61` for the final token of its
frozen 62-token prompt. Then run
`scripts/check_qwen4_gdn_norm_capture.py` on the emitted JSON. The capture is
one FP16 `conv_out` before/after pair; it validates this operation only.
SlotStream's MLX/safetensors layer captures cannot serve as direct parity
evidence for this quantized GGUF install.

### SlotStream-guided layer-boundary capture (2026-09-25)

The runtime now has an opt-in trace for the first two layers, matching
SlotStream's early-layer debugging boundary. It captures the wide residual
after any PLE update at layer entry, after the attention join, and after the
MoE join. The last stage is the same output boundary that
current_backend_reference.py writes to layer_0.bin and layer_1.bin.

    TURBOSPARK_QWEN4_LAYER_CAPTURE=/tmp/qwen4-layers.json \
    TURBOSPARK_QWEN4_LAYER_CAPTURE_LAYERS=2 \
    TURBOSPARK_QWEN4_LAYER_CAPTURE_POSITION=61 \
    TURBOSPARK_QWEN4EXP_IQ2_XS_INSTALL_DIR=/tmp/turbospark-qwen4exp-swift-iq2-xs.gturbo \
      cargo test -p turbospark-bench --test qwen4exp_swift_first_token_probe \
      --release -- --ignored --nocapture
    python3 scripts/check_qwen4_layer_boundary_capture.py /tmp/qwen4-layers.json

The capture is FP16 and writes a compact binary sidecar. The checker can
compare after_moe_join vectors with SlotStream layer outputs through
--reference-dir and --reference-position. Such a comparison is parity evidence
only when the checkpoint weights and input token IDs match. In particular,
SlotStream's default MLX model and this Swift IQ2_XS GGUF are different
artifacts; their activation deltas cannot identify a TurboSpark defect by
themselves.

The focused Metal GDN suite passed 8/8 tests. The release-profile IQ2_XS probe
captured layer 0 at position 61; the checker reported zero max error against
the SlotStream equation and zero changed V elements out of 6,144. On the
same frozen prompt, the first TurboSpark logit moved from token `O` (ID 46,
11.671875) before the epsilon fix to `In` (ID 623, 12.25) after it. CPU
llama.cpp still ranked `Co` first at this checkpoint. This confirmed that the
epsilon defect affected the output but was not the only source of the
cross-engine mismatch. The follow-up below traces all 48 layers and removes a
PLE activation defect.

### SlotStream-guided 48-layer follow-up and PLE fix (2026-09-25)

The SlotStream boundary-by-boundary method exposed a second concrete runtime
bug. `gpu::encode_gdn_conv_decode` already returns the SiLU-activated causal
convolution output. Qwen4 PLE applied another SiLU in
`crates/runtime/src/families/qwen4/ple.rs`; removing that duplicate activation
makes the PLE branch match the CPU callback equation. This fix is covered by
the release-profile real-model probe below, not by a full quality gate.

On the frozen 62-token IQ2_XS prompt, TurboSpark selects `Co` first at logit
24.09375, matching llama.cpp's top-1 token (`Co`, logit about 24.0274). Its
12-token diagnostic continuation begins `Coastal wetlands ...`. At this
checkpoint no longer post-fix response had been evaluated.

The opt-in layer trace covers all 48 layers at prompt position 61. Against
callback tensors from the same IQ2_XS GGUF, layer 1's post-PLE entry has RMSE
3.51e-5. Error grows through layer 22 (after-MoE RMSE 2.33e-4), then jumps at
layer 23's MoE join (1.22e-3). It reaches 3.68e-3 after layer 36's attention
join and 1.87e-2 after layer 46's attention join. Cosine similarity at layer
46 remains 0.99934, while the final layer 47 callback outputs were not
captured. This is a cross-engine diagnostic trace, not full-forward parity.

Across the 48 layers, 38 route lists match in order, 9 have the same set in a
different order, and layer 28 differs by one expert at the top-k boundary.
Raw router-logit captures localize both differences to near ties: layer 23
logit RMSE is 0.00617 with cosine 0.9999995 and a CPU cutoff gap of 0.00144;
layer 28 RMSE is 0.01125 with cosine 0.9999993 and a CPU cutoff gap of
0.00572. These are cross-engine numeric differences around top-k cutoffs, not
evidence of a faulty expert sorter. They can change expert order and reduction
order, but the capture has not isolated another runtime defect. The repeatable
capture and comparison commands are in
`.claude/docs/diagnostics.md`, with the callback collector in
`scripts/capture_qwen4_llama_callback.cpp` and the checker in
`scripts/check_qwen4_layer_boundary_capture.py`.

The Q2_0 artifact is a separate tier. The trace used IQ2_XS and did not reopen
or pass the Q2_0 quality gate. At this checkpoint, IQ2_XS still needed a
longer post-fix generation and resource check.

### IQ2_XS CLI and resource follow-up (2026-09-26)

The release `turbospark-check` peer and public `turbospark run` wrapper were
rebuilt against the current source. Both rendered the frozen chat prompt to
the same 62 token IDs as the direct probe and selected `Co` first. A 400-token
cap cut the answer off mid-sentence. With the same greedy shaping and a
650-token cap, the CLI reached `EndOfTurn` after 462 generated tokens at
13.274 tok/s. The readable answer addresses vegetation drag, elevation and
infiltration, two storm-related limits, and risk reduction versus complete
protection. This is a real IQ2_XS integration smoke on an M4 Max, not a
machine-scored factual-quality gate.

The repeatable CLI command was:

```sh
TURBOSPARK_DEBUG_PROMPT_IDS=1 target/release/turbospark run \
  /tmp/turbospark-qwen4exp-swift-iq2-xs.gturbo \
  --messages-file /tmp/turbospark-qwen4-swift-short-messages.json \
  --max-new 650 --max-context 2048 --temperature 0 --top-k 1 --top-p 0.95 \
  --repetition-penalty 1 --expert-cache-slots 16 --prefill-chunk 128
```

The two-case `qwen4exp_memory_oracle` also passed on IQ2_XS with its existing
REAP-288 bounds: 3,000 MiB and 5 tok/s. On M4 Max at 2,048 context and 16
slots, `short-explanation` generated 484 tokens at 13.157 tok/s with a
1,467.6 MiB case peak; `medium-review` generated 601 at 12.883 tok/s with a
1,467.7 MiB case peak. Reported session peak was 1,467 MiB and the
short-case replay changed peak by +0.00 MiB. This is one exploratory reading,
not a frozen Swift-specific resource row.

### Swift FFI integration on IQ2_XS (2026-09-26)

From `swift/TurboSpark`,
`TURBOSPARK_TEST_MODEL=/tmp/turbospark-qwen4exp-swift-iq2-xs.gturbo swift test
--filter RealModel` passed on M4 Max: 9 passed, 6 skipped, in 58.7 seconds.
The passing cases opened the install, streamed a coherent answer, reused KV
across turns, cancelled an active decode, and served generated text through
the in-process HTTP server. The coherence case stopped at its 120-token test
cap. This is Swift-to-FFI-to-Metal integration evidence, not a full-answer,
determinism, or release-quality result. The skipped cases require a separate
drafter install or a vision-capable install and image.

The follow-up `RealModelTests/testFixedSeedSamplingIsRepeatable` also passed:
two same-session, non-greedy 48-token turns with seed `20260721` produced
identical content, token counts, and stop reasons. A negative control with a
different seed on the second turn produced different text and failed the
content equality assertion as expected. This checks same-process seeded
repeatability; it is not a frozen cross-session or cross-process baseline.

At this FFI checkpoint, still open were broader Swift-specific quality
coverage, repeated resource measurements, post-fix Q2_0 generation, and any
IQ3_XXS integration. The Swift IQ2_XS closeout below freezes its quality and
memory rows and adds the pinned artifact to the catalog. Q2_0 remains
excluded and IQ3_XXS remains untested. The router near-tie drift in layers 23
and 28 remains a cross-engine numerical difference; the direct logits do not
point to a faulty sort.

### Swift IQ2_XS support closeout (2026-09-26)

The catalog alias is `qwen4exp-swift-iq2-xs`, pinned to
`ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` revision
`b22d729eae29b5796f76fb70f91aef549b9fc52c`. Its GGUF sidecars are pinned to
`ukisai/Swift1.5-Qwen3.8-Flash-Next` revision
`0bd4fe22431372cdad1979267d3ab45aa7e6150a`. (On 2026-10-13 that repository
was renamed upstream to `ukisai/Swift1.5-Qwen3.8-Flash-Next`; the catalog
now names the new id at the same revision. The hub's
`repository_id_matches_request` check refused the old name because the API
answers with the new one.) The actual network install
test passed manifest loading and SHA-256 checks for all installed model
files. This run set `TURBOSPARK_QWEN4EXP_DISABLE_SOURCE_CACHE=1`, so it kept
one model copy on disk. It omitted Rust's `--exact` filter, which also
selected the local-shard sibling and made the aggregate command fail because
`TURBOSPARK_QWEN4EXP_IQ2_XS_SHARD_DIR` was unset. The documented command now
uses `--exact`, and the local-shard test has a distinct name to prevent the
same substring collision. Both install-test paths now fetch all six pinned
sidecars; the intended network-install test itself passed.

The earlier pinned local-shard fidelity comparison matched 35,454,976,000
routed-expert bytes and all 320,001,536 PLE rows to the source IQ2_XS shards.
The fresh network install contains all six tokenizer and chat sidecars from
the pinned base revision. Two small files, `vocab.json` and `merges.txt`, were
fetched after the already-running test binary finished because that binary
predated the test source's sidecar-list update. The local-shard path now uses
the same six-file sidecar list.

The Swift-specific quality gate runs at 2,048 context and 16 expert slots.
Two independent release processes on AC both measured reference-answer
perplexity 4.5957 and identical greedy and sampled digests. The frozen third
pass passed against those goldens. These digests are regression sentinels for
this artifact, not a comparison to the REAP-288 row or to Swift.

The Swift-specific memory oracle also runs the first two protocol cases at
2,048 context and 16 slots. Two AC calibration readings had session peaks of
1,633.8 and 1,633.7 MiB. Short-explanation decoded 484 tokens at 12.682 and
12.666 tok/s; medium-review decoded 601 at 12.367 and 12.243 tok/s. Both
stopped at `endOfTurn`; replay growth was +0.23 and +0.03 MiB. The frozen
assertion pass peaked at 1,472 MiB and passed a 2,000 MiB ceiling and 8.9
tok/s floor. `docs/BENCHMARKS.md` records the observed range and the
artifact-specific margin.

The real 4,096-context QSA probe teacher-forced the 2,940-token
`long-synthesis` prompt. Sampled positions through 2,050 were bitwise
identical between forced-dense and sparse attention. Above the selection
point at 2,051, all 21 sampled argmaxes agreed; KL(sparse || dense) averaged
0.00111 nats, with a 0.00939 maximum. This confirms the sparse path changes
selection above budget without changing the below-budget path. It is an
internal kernel comparison, not upstream parity evidence.

The previous public-CLI smoke completed a coherent 462-token response, and
the Swift FFI suite passed 9 tests with 6 environment-dependent skips. The
catalog status is now `verified` for IQ2_XS only. Q2_0 and IQ3_XXS remain
outside the supported catalog entry.

## The memory oracle: this family's first frozen row (2026-09-04)

`crates/bench/tests/qwen4exp_memory_oracle.rs`, against the real
`qwen4-reap288` install. Covers `short-explanation` and `medium-review`
only -- `long-synthesis` tokenizes to 2,940 under this family's vocab, over
the 2,048-token window before a single generated token is added, so there is
no context at which it can run on this family today (`real_model_params`'s
own comment on `Qwen4Exp`). `oracle_common::run_oracle_over_cases` is the new
entry point that makes an oracle over a partial case list possible; every
other family's oracle still runs all three by construction.

One reading: `short-explanation` 62 prompt / 380 new tokens at 7.150 tok/s,
`medium-review` 426 prompt / 605 new at 7.530 tok/s, both `endOfTurn`, steady
state +0.00 MiB, peak 2,503 MiB. The peak is consistent with the arithmetic
AGENTS.md Gotcha 36 sets up for this family (288 experts, 48 layers, ~2.7648
MiB per expert blob): 16 slots is ~2,025.6 MiB of slot capacity alone,
leaving ~477 MiB for KV at 2,048 context plus the resident core and process
baseline. The tok/s is far below every other MoE family measured in this
repo (15-40 tok/s elsewhere); that is this checkpoint's shape, not a
regression to chase -- 288 experts at top-10 against a 16-slot cache means
most tokens miss and stream from disk, and nothing here has tuned
`ALLOWED_CACHE_SLOTS` for this routing profile yet (see "What's next" below).
Frozen in `crates/catalog/src/models.json` under alias `qwen4-reap288`.

## The quality gate's determinism bug: root-caused and fixed (2026-09-04)

`crates/bench/tests/qwen4exp_quality_gate.rs` used to fail at arm 3 -- the
determinism check every other family's gate treats as a formality -- after
passing its first two arms (reference-answer perplexity: 8.7224; the two
digests). Two BACK-TO-BACK warm greedy generations of the identical prompt,
on the same open runner, with `reset()` called before each (this crate's
`open_model_runner*` never enables prefix reuse, so `reset()` always runs),
produced DIFFERENT SHA-256 digests.

**Root cause: `RealQwen4State::reset` never zeroed `ple_conv_tail`.**
`families/qwen4/state.rs` rewinds the GDN chain's delta rule and conv tail
plus the PLE n-gram context, but the PLE sublayer's OWN dilated conv keeps a
separate recurrent tail (`ple_conv_tail`, `PLE_CONV_HISTORY` = 9 rows) that
`reset()` left untouched. The module's own doc comment had flagged this as
"a gap rather than a decision" and reasoned it was inert because "today
nothing [resets mid-process]" -- that reasoning was already wrong the day it
was written: `crates/bench`'s quality gate flow calls `producer.reset()`
between the perplexity pass and each digest generation, on the SAME open
runner, which is exactly a mid-process reset. A fresh process always starts
`ple_conv_tail` at the zeros `RealQwen4State::build` writes once at open, so
cross-process generation reproduced exactly throughout the investigation
below; a second within-process generation after `reset()` instead started
PLE's dilated conv from the first generation's leftover history, diverging
the wide residual stream from the very first PLE-layer token onward and
cascading into a completely different greedy digest by the time 256 tokens
had been sampled.

**Fix**: `reset()` now zeroes `ple_conv_tail` (to the buffer's own byte
length, via `gpu::write_buffer_bytes`) alongside `self.gdn.reset()` and the
n-gram context rebuild. Verified on THREE independent fresh processes: all
three agree on perplexity (8.7224) and on both digests to the last hex
character, and the gate's own within-process two-generations check (arm 3)
now passes on every run. `crates/bench/tests/qwen4exp_quality_gate.rs` now
carries a frozen `ChipQuality` row for the M4 Max.

While in this code, the SEPARATE `try_reuse_prefix` gap noted below (its
rewind guard checking `self.real_qwen.is_some()` with no matching
`self.real_qwen4.is_some()` arm) was also closed, even though it was never
the cause of this bug -- prefix reuse is disabled throughout this
investigation and in every caller today.

**What is confirmed, and what is ruled out**, from this session's
investigation:

- **Cross-process greedy generation reproduces exactly.** Three independent
  `turbospark-check` processes, same prompt, same seed, same settings,
  produced byte-identical output every time (checked to 40 generated
  tokens). So the bug is specific to repeated generation WITHIN one open
  runner, not to the forward pass itself.
- **The MoE dispatch order is NOT the cause.** `families/qwen4/moe.rs`'s
  `encode_moe_layer` was checked line-by-line against `families/qwen/moe.rs`
  (the working, frozen-gated sibling it was adapted from) for AGENTS.md
  Gotcha 27's hazard (slots dispatched by cache state rather than by router
  rank). The two are structurally identical: `ordered` is built from
  `(0..selected.len())` in both, i.e. router-rank order, never reordered by
  physical slot number.
- **Prefix-KV reuse is NOT engaged.** `RealForwardRunner::prefix_reuse_enabled`
  defaults `false` at open and nothing in `crates/bench` calls
  `set_prefix_reuse`, so `try_reuse_prefix` returns 0 unconditionally and
  `producer.reset()` runs before every generation in the gate's flow. (This
  also means the `real_qwen4` recurrent-state gap in `try_reuse_prefix` --
  its rewind guard checks `self.real_qwen.is_some()` but has no matching
  `self.real_qwen4.is_some()` arm, unlike every other family with recurrent
  state -- is a SEPARATE, real gap worth closing before this family's
  `--chat` REPL or any session-pooling caller ever enables prefix reuse for
  it, but it is not what this gate's failure is measuring.)
- **`NgramContext` is not the cause.** Plain `Vec<i64>` shift register, no
  hashing, no randomized iteration order.
- **`wide_x` (the wide residual stream) is not stale state.** It is fully
  re-written from the embedding table on every `produce()` call, at every
  one of the `hc_count` copies, unconditionally -- confirmed by reading
  `produce_real_qwen4_inner`'s first loop, not assumed.

`hc.rs` was checked and cleared: `encode_hyper_connection` reads `wide` and
writes only its own scratch buffers (`hc_normed`, `hc_low`, `hc_up`,
`hc_inject`) plus the caller-supplied `mixed_out`, none of which persist
across a `reset()`. `ple.rs` was where the state lived, but not in the
dataflow the function itself encodes -- `RealQwen4State::ple_conv_tail`, a
field `reset()` never touched (see the fix above). No GPU-side race was
needed to explain the symptom once that field was found; the encode order
in `produce.rs` was never the problem.

**Consequence for this handoff's own next item, now resolved**: a
throughput row can be written once someone wants one -- see "What's next"
below.

## MTP speculative decoding: an ingestible head does exist (2026-09-04)

The prior handoff flagged an open question ahead of any wiring work: does an
MTP-ingestible head artifact exist, published, for the REAP-288 checkpoint
specifically, given that public MLX conversions of Qwen3.8-Flash-Next
generally drop the `mtp.*` tensors? **It does.** Verified directly against
the Hugging Face API (`/api/models/...`) and the repo's raw `README.md`, not
via a summarized fetch:

`sh0wie/Qwen3.8-Flash-Next-MTP-Drafter-MLX-bf16` (same publisher as our
`qwen4-reap288` install, created 2026-08-27, last modified 2026-09-03) is a
standalone drafter: "the 31 `mtp.*` tensors of `Qwen/Qwen3.8-Flash-Next`,
taken from the official bf16 release and repacked in the standalone drafter
layout with no other change." `model.safetensors`, BF16, 2,607,150,848
parameters (~4.9 GB on disk, ~3 GB if quantized to 8-bit at load, matching
the repo's own claim that 8-bit quantization "matches the published 8-bit
head to the last bit"). `config.json` names its architecture
`qwen4_exp_mtp`. License is Qwen Community License 1.0, inherited from the
base model -- not a standard open-source license, worth knowing before
anyone scripts an automated pull of it.

**Compatibility is stated as architectural, not weight-dependent**, and the
repo's own install instructions use our exact checkpoint alias as the
worked example:

```
pmlx serve --model sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit
```

("pmlx" is a third-party serving stack, `gethamster/pmlx` -- not this
project's own tooling, and not `slotstream`'s. It is the vehicle the
drafter's README happens to demonstrate against, not a dependency of the
artifact itself: the artifact is a plain safetensors file of named tensors,
attachable by anything that can read one.)

**This is a second, distinct MTP artifact from the one `slotstream` fetches**
(README.md's "Compared to slotstream" section: a 1.5 GB `mtp.safetensors`
bundled with the full 512-expert `pipenetwork` checkpoint). Both trace back
to the same 31 `mtp.*` tensors in Qwen's official bf16 release, but the
size difference (1.5 GB against this repo's 4.9 GB BF16 / ~3 GB at 8-bit) was
not reconciled here -- plausibly a different quantization width on
slotstream's side, but that is an inference, not a read fact, and should be
verified against slotstream's own artifact before being asserted anywhere.

**What the drafter's own README says about when it helps, unverified by
this port and worth re-checking before relying on it**: on the 288-expert
pack (this checkpoint's own expert count), it measured 61.9 -> 69.2 tok/s
warm-server and 51.5 -> 64.9 tok/s (+25.9%) via its own benchmark script,
both 2026-09-03, on an M4 Max 128 GB -- a different memory tier than this
machine's 36 GB, so the absolute tok/s numbers do not transfer even if the
multiplier does. That +25.9% land inside, but not matching, the user's own
"1.24-1.33x" framing for slotstream's number; the two are DIFFERENT measurements
(different artifact, different engine, different chip) and should not be
read as confirming each other. Three caveats from the same README, all
unverified here: the drafter is reported to *cost* speed rather than save it
on the full 512-expert pack (verifying against a split expert store costs
about twice what it costs against a pruned one); acceptance-per-round falls
as resident experts shrink (2.04 at 288 experts, 1.96 at 240, 1.53 at 200,
all from its own benchmark script); and it falls back to plain decoding past
~8,192 tokens of context on every pack it measured -- moot for this port
today since `qwen4_exp` is capped at 2,048 until the QSA indexer exists (see
below), but relevant the moment that cap is lifted.

**What this resolves and what it does not.** It resolves the standing
question of whether wiring MTP for this family would be blocked on someone
publishing a head -- it would not be. It does not change anything about
`families/qwen4/mod.rs`'s own scope statement, which is about this port's
code rather than about artifact availability: there is still no MTP prefix
constant and nothing under `mtp.` is read for this family (line ~154-156).

**CORRECTION to this section's own first draft: wiring is NOT a
`families/qwen/mtp.rs` reuse, and this doc already had the fact that says
so.** Item 8 of THIS document ("The MTP head") did the dataflow fact-finding
for these exact `mtp.*` tensors during Phase 0, from mlx-vlm's reference
(`mlx_vlm/speculative/drafters/qwen4_exp_mtp/`), and it says plainly: "the
head DOES carry hyper-connections... and is a QSA layer with a full
512-expert MoE, which makes it far from free -- this is not the
~1.5%-of-a-pass drafter `docs/MTP.md` records for `qwen3_5`." That sentence
was already sitting in this file when this section's first draft was
written and should have been read before writing "most likely following the
pattern in `families/qwen/mtp.rs`" -- it is not that pattern.
`families/qwen/mtp.rs` reuses the trunk's DENSE FFN and full-attention
encoders wholesale because `qwen3_5`'s dense flow has no MoE and no
hyper-connections to reuse; this family's trunk has both, and its MTP head
carries a COMPLETE decoder layer of its own: hyper-connections (both
sublayers, plus its own final `hyper_connection_mixer`), a QSA attention
layer (packed `q_proj`, per-head norms, an unused-below-budget indexer, same
shape as the trunk's mask-1 layers), and a full MoE with its OWN 512
experts, shared expert, and router -- separate from the trunk's pruned
288-expert table, not a subset or a reuse of it.

Independently confirmed against `sh0wie/Qwen3.8-Flash-Next-MTP-Drafter-MLX-bf16`'s
own safetensors header (fetched as a partial HTTP range read, ~8 MiB, not
the 4.9 GB body) rather than taken on the repo's word: all 31 tensors match
item 8's inventory name-for-name once the `mtp.` prefix is dropped
(`fc_embedding.weight [2560,2560]`, `fc_hidden.weight [2560,2560]`,
`hyper_connection_mixer.*`, `layers.0.attn_hyper_connection.*`,
`layers.0.mlp_hyper_connection.*`, `layers.0.self_attn.{q,k,v,o}_proj`
plus `q_norm`/`k_norm`, `layers.0.self_attn.indexer.*`,
`layers.0.mlp.{gate,switch_mlp.{gate,up,down}_proj,shared_expert*}`,
`pre_fc_norm_embedding`, `pre_fc_norm_hidden`), and its own `config.json`
independently states `num_experts: 512`, `indexer_budget: 2048` (same
budget as the trunk, so the same below-budget-QSA-is-dense-attention
argument the trunk's mod.rs makes applies to the head's attention too),
`mtp_num_hidden_layers: 1`, and `layer_types: ["full_attention"]` (no GDN,
no PLE in the head -- matching item 8's "does NOT carry PLE"). So the
standalone repo is a faithful, unmodified extraction of the official
checkpoint's own `mtp.*` tensors, not a re-derived or re-trained artifact --
this is worth having checked rather than assumed, since a repacked artifact
silently diverging from its stated source is exactly `docs/QWEN4_EXP.md`'s
own recurring failure class (Gotcha 62's rule, applied to a downloaded file
rather than a written claim).

**What this means for scoping the work, concretely.** Wiring this head is a
materially bigger lift than `qwen3_5`'s MTP support, in three ways none of
which `families/qwen/mtp.rs` needed to solve: (1) a repack path for a
SECOND artifact carrying its own MoE section -- `crates/repack` refuses
`Qwen4Exp` entirely today (GGUF ingestion section above), and even once the
trunk's own safetensors intake is the model, this artifact's shape (no
n-gram table, no PLE, a single QSA+MoE layer) needs its own manifest
handling, not a reuse of the trunk's; (2) a SECOND, independent expert
cache/streamer for the head's 512 experts, unrelated to the trunk's pruned
288-expert one -- this is not a shared resource the two dataflows can pool,
and doubling the resident/streaming machinery for one MoE layer is a real
memory and complexity cost the `qwen3_5` head never had to pay; (3) the
fusion is a BROADCAST ADDITION over the four hyper-connection streams
(`fused = proj_embed[.., None, :] + proj_hidden`, item 8's "The fusion, and
why `docs/MTP.md` is the wrong prior for it"), not the concatenation
`qwen3_5`'s single `fc` tensor performs -- a different failure mode from the
one Gotcha 16 warns about for that family, and `pre_fc_norm_hidden` is a
PLAIN full-width (10240) norm, a THIRD norm shape in this family's own
taxonomy (item 9) that appears nowhere else. Read `crates/runtime/AGENTS.md`
Gotcha 16 for the GENERAL traps that recur on any MTP head (priming before
first draft, rewind on rollback, centered-vs-plain norm dispatch getting
mixed up costing 0/7168 accepted once already) -- but do not read it as a
template to copy; the shape being reused this time is `families/qwen4/`'s
own `hc.rs`/`attn.rs`/`moe.rs` functions parameterized onto a second tensor
prefix, not `families/qwen/`'s.

**Economic viability is still the OPEN question item 13.1 of this document
already flagged, and it has not been re-derived since.** "The head is a
full QSA + 512-expert MoE layer... a recurrent trunk makes a rejected
batched round expensive" (item 13). `sh0wie`'s own drafter README (this
section, above) reports it as a net win only against a PRUNED target pack
and a net LOSS against the full 512-expert one, with acceptance-per-round
falling as target residency shrinks -- none of which has been checked
against THIS engine's own batched-verify cost model (Gotcha 19 in
`crates/runtime/AGENTS.md`: a rejected round on a recurrent trunk must
snapshot and replay, and the probability of paying that rises sharply with
block depth). Before wiring, re-derive whether a head this expensive clears
the bar on THIS engine's rollback cost, not just on `pmlx`'s.

The `qwen4-reap288` catalog row's notes previously said "no speculative
drafter exists for this checkpoint... no MTP-ingestible head in any
published MLX conversion" -- written before this repo was found, now
corrected in `crates/catalog/src/models.json`.

## QSA indexer: repack groundwork was already done, a CPU reference now exists (2026-09-04)

Before writing any code, checked what "repack groundwork" for the indexer
(item 1 of the prior handoff's "Outstanding work") would actually mean, since
`families/qwen4/mod.rs`'s own doc says "NO INDEXER CODE IN THIS PORT AT ALL".
**It turned out the repack half was already complete, from Phase 1 bring-up,
and verified against real bytes rather than assumed:**

- `crates/model-io/src/arch_baselines/qwen.rs`'s `qwen4_exp_125b_a6b()`
  already carries every `CompressedAttentionConfig` field this checkpoint's
  indexer needs (`index_n_heads: 4`, `index_kv_heads: 1`, `index_head_dim:
  128`, `index_top_k: 512`, `index_budget: 2048`, `csa_compress_rate: 4`),
  matching `config.json` field for field -- the module's own doc says so
  outright: "The indexer fields are RECORDED and not implemented."
- `crates/repack`'s `classify_for_family` already classifies
  `self_attn.indexer.{index_qk_proj,q_layernorm,k_layernorm}.weight` as
  resident for every one of the 12 QSA layers, with a comment stating the
  reason: "Carried rather than dropped: they are tiny, and an install
  missing them would need a re-stream the day QSA lands."
- **Verified this is not just a test fixture's claim**: `strings -a` against
  `~/.turbospark/models/qwen4-reap288.gturbo/model_weights.bin` finds all 36
  expected tensor names (12 layers x 3 tensors), confirming the indexer
  weights are ALREADY resident in the real install on this machine today,
  streamed there during Phase 1/3 bring-up with no further repack work
  needed. `docs/QWEN4_PHASE0.md` section 5's own inventory anticipated
  exactly this list.

So there is no repack groundwork left to do; the missing piece is entirely
on the decode/GPU side, where genuinely nothing exists: `Dsv4StateManager`
(`crates/gpu/src/dsv4_state.rs`) looked like a candidate to build on and is
not one -- it is DeepSeek-V4-Flash's own unwired memory-allocation
scaffolding (its CSA/HCA scheme, with LoRA ranks and a two-rate compress
split this checkpoint's QSA has none of), with no decode flow, no indexer
scoring, and no block-selection kernel of any kind. `docs/QWEN4_PHASE0.md`'s
own "`QsaCacheManager` decision stands" is a plan, not an implementation --
nothing under that name exists in this port.

**What this session added, following this port's own established
discipline of a CPU reference before any Metal kernel** (the precedent
`crates/compute/src/hyper_connection.rs` and `ple.rs` both set for this
same family): `crates/compute/src/qsa_indexer.rs`, covering the
BLOCK-POOLING, SCORING and SELECTION steps of section 5's pseudocode --
`pool_blocks_mean` (mean-pools consecutive raw key rows into one pooled row
per complete block, in FP32 as the spec requires, leaving the ragged tail
untouched), `score_blocks` (`sum over heads of relu(q . pooled) /
sqrt(head_dim)`, against the ONE shared pooled key every head reads since
`index_kv_heads == 1`), and `select_blocks` (top-`min(block_topk,
num_complete_blocks)` block selection plus the always-selected ragged
tail, returning a boolean mask). 9 tests, each mutation-checked individually
(reddens only its own case; `cargo test -p turbospark-compute --lib
qsa_indexer` is the target). The below-budget exactness argument
(`docs/QWEN4_PHASE0.md`'s own Q1 proof: `floor(visible/4) <= 512` selects
every block) is re-derived as a property test at the exact boundary (2,051
visible tokens) with DELIBERATELY ADVERSARIAL scores, so the test cannot
pass by the scores happening to favor the right cutoff.

**UPDATE, same day: the RoPE/norm question above is now RESOLVED, from
source rather than guessed.** Read `Blaizzy/mlx-vlm`'s actual reference
(`mlx_vlm/models/qwen4_exp/language.py` and `.../qwen3_5/language.py` at
`d68a25e71e84`, `mlx_vlm/models/rope_utils.py` at `3db7f1d3402f`) rather
than re-deriving from the pseudocode alone, the way `docs/QWEN4_PHASE0.md`'s
own PLE section had to for its hash multiplier pairing. Two facts settle it
completely:

- **The norm is [`rms_norm_centered`](../crates/compute/src/rms_norm.rs),
  applied per head.** `docs/QWEN4_PHASE0.md` item 9 already listed the
  indexer's `q_layernorm`/`k_layernorm` as CENTERED; this just connects
  that fact to the function.
- **The RoPE is `rope_neox_subdim` at `rotary_dim = 64`, `theta = 1e7` --
  the SAME two numbers the trunk's own QSA attention already dispatches --
  because the reference's `Qwen4ExpQSAIndexer` is constructed with the
  enclosing attention module's `rotary_emb` PASSED IN
  (`Qwen4ExpQSAIndexer(config, self.rotary_emb)`): it is the identical
  Python object, not merely the same convention by coincidence.** That
  object is built as `Qwen3_5RotaryEmbedding(int(head_dim *
  partial_rotary_factor), base=rope_theta, style="interleaved")`, and
  despite mlx-vlm's own confusing label for it (their "interleaved" is
  unrelated to this port's use of that word for mrope section handling),
  tracing `style="interleaved"` through `apply_multimodal_rotary_pos_emb`
  lands on `_apply_interleaved_rotary_pos_emb_axis1`, which is exactly
  `rope_neox_subdim`'s contract (pair `i` with `i + rotary_dim/2`, confined
  to the first `rotary_dim` elements) and NOT `rope_paired`'s (pair `2k`
  with `2k+1`). Independently confirmed on this port's own side: the
  trunk's already-verified quality gate (frozen perplexity 8.7224) is what
  it measured dispatching `rope_neox_subdim` for this exact checkpoint, so
  the shared object's convention is checked against real numbers here too,
  not only read off the reference.

`crates/compute/src/qsa_indexer.rs`'s module doc now states this as
resolved fact with full citations, and a new test
(`the_full_indexer_chain_composes`) proves the whole chain -- per-head
centered norm, RoPE (one call per block, since pooled keys do not share a
position), pool, score, select -- composes correctly using ONLY functions
this crate already ships, against a hand-checked (Python cross-computed)
example. **That test's first draft had a real, mutation-caught gap**: at
`rotary_dim = 2` there is only one rotation pair, so `rope_neox_subdim`'s
and `rope_paired`'s pairings coincide by construction and a
wrong-RoPE-function mutation survived silently -- AGENTS.md Gotcha 23's
self-relative-fixture shape, on a fixture rather than on a whole file.
Widening to `rotary_dim = 4` (two pairs) made the two conventions
genuinely diverge, and the same mutation now reddens exactly that one test.

No new kernel-shaped function was needed for norm or RoPE -- both already
exist and are simply called correctly now.

The `qwen4-reap288` catalog row's notes now also states this in miniature
so a reader does not have to re-derive it from the module doc.

## QSA indexer: the pooling and scoring Metal kernels (2026-09-04, later)

Two new port-local kernels, matched to `crates/compute/src/qsa_indexer.rs`'s
CPU reference: `qsa_pool_blocks_mean_fp16` (mean-pools consecutive raw key
rows into one pooled row per complete block, FP32 accumulation) and
`qsa_score_blocks_fp16` (`sum over heads of relu(q . pooled) / sqrt(D)`,
one threadgroup per block, the same two-stage SIMD-group reduction shape
`ple_gate_fp16` already uses). `crates/gpu/src/shaders/qsa_indexer.metal`
and `crates/gpu/src/qsa_indexer.rs`; parity tests in
`crates/gpu/tests/qsa_indexer_parity.rs`. Both kernels match the CPU
reference exactly (well under FP16 tolerance) and three targeted mutations
(dropping pooling's division, dropping scoring's relu clamp, and reading
the pooled key at a fixed block-0 offset regardless of which block is being
scored) each redden exactly the cases they should and nothing else.

**Block SELECTION stays host-side and gets no kernel**, matching this
port's own MoE router precedent (top-k is already a host round trip
there): `turbospark_compute::qsa_indexer::select_blocks` is the whole of
it, unchanged from the prior session.

**What this is not**: these two kernels do not touch attention itself.
Section 5's pseudocode ends with "the result is a boolean mask ANDed onto
the causal mask" -- applying that mask to real Q/K/V is a THIRD, and by far
the largest and riskiest, piece of this feature, structurally unlike
anything this port's existing `attention.metal`/`attention_decode.rs` do
today (dense causal or a contiguous sliding-window ring; a selected block
set is neither contiguous nor known until the indexer has run). Two shapes
were considered and neither is built: mirror mlx-vlm's own fused kernel
(`qsa_kernel.py`, read during this session's RoPE research -- one
threadgroup per query row, online softmax across SIMD-group-interleaved
selected blocks plus the ragged tail, sorted block indices, a GQA factor),
or gather the selected KV rows into a compact contiguous buffer first and
reuse this port's ALREADY-VERIFIED dense attention kernel over that shorter
sequence (lower-risk, reuses proven math, costs a new but much simpler
gather kernel and a host-side index-list construction from the boolean
mask). Deciding between them is real design work belonging to whoever picks
this up next, not a default to assume.

**The user split the remaining work here explicitly**: the sparse-attention
application (the gather-vs-fused-kernel design question above) went to a
separate worktree; this session continued on the indexer's OWN state and
computation, which the rest of this section covers. The two are decoupled
by design -- nothing below touches attention, `families/qwen4/attn.rs`, or
the `index_budget` refusal at `open()`.

## QSA indexer: persistent state and the composed incremental update (2026-09-05)

`crates/gpu/src/qsa_indexer_state.rs`'s `QsaIndexerCacheManager` -- the
indexer's own KV-cache-shaped state, filling in the `QsaCacheManager` plan
`docs/QWEN4_PHASE0.md` section 5 named and left unbuilt. Two buffers per
QSA layer (allocated only where `mask == 1` AND
`compressed_attention.index_budget > 0`, since `mask == 1` alone covers
every OTHER family's ordinary dense-attention layers too): the RAW
(un-normed, un-roped) key history, and the pooled-block cache built from it
incrementally.

**The raw key buffer shares its position with the main `KvCacheManager` by
DESIGN, not by convention**: it owns no cursor of its own, and every write
takes a caller-supplied `position` (`write_raw_key`, mirroring
`KvCacheManager::write_k`'s exact shape) -- section 5's own words, "must
share a position counter with the KV cache," read literally rather than as
a suggestion. Two independently-advancing cursors over one token stream is
the "upstream restore-misalignment bug" that sentence exists to warn
against, and the fix is structural: there is only ever one cursor,
`KvCacheManager`'s own, and this struct is driven by it rather than
tracking a second.

**The pooled-block cache is the opposite: it owns a real cursor**
(`pooled_block_count`, `advance_pooled_blocks`), mlx-vlm's own
"first_new_block" design -- a pooled, normed, roped block is never
recomputed, so the cursor is genuinely this struct's own state and nothing
else in the engine tracks it. The cursor refuses to move backward or past
the layer's block capacity, both guards mutation-checked individually.

`crates/gpu/src/qsa_indexer.rs` gained `encode_qsa_advance_blocks`,
composing the pooling and scoring kernels above with the ALREADY-EXISTING
`encode_rms_norm_bf16w_perhead_centered` and `encode_rope_neox_subdim` into
ONE call: pool the newly-completed blocks (batched, one dispatch), norm
them (also batched -- that kernel's own indexing already means "N
independent reductions sharing one weight," whatever it calls the axis),
then RoPE each one individually (NOT batchable: `encode_rope_neox_subdim`
takes one scalar position for the whole call, and each new block's own
first-token absolute position differs -- a real, permanent per-block
dispatch cost rather than an oversight). Verified against the SAME
composed chain `crates/compute`'s own `the_full_indexer_chain_composes`
test builds by hand from its CPU primitives, at the identical parameters.

**Two real, mutation-caught gaps came out of testing this, both worth
carrying past this feature.** First: the composed-chain test's first draft
used `key_start_position = 0` throughout, matching every other fixture in
the file, and a mutation dropping that argument from the RoPE call
survived completely silently -- the two formulas coincide at
`key_start_position == 0` by construction. AGENTS.md Gotcha 23's
self-relative-fixture shape landing on this exact argument, one session
after the CPU reference hit the identical trap over `rotary_dim`. Fixed
with a dedicated test starting at position 100. Second: the incremental
design's whole point -- that advancing block 1 alone must never touch
block 0's already-computed row -- has no way to be seen by a single
one-shot test covering every block at once; it needs two separate encoded
passes checked against each other, which
`advance_blocks_leaves_earlier_blocks_untouched_on_a_later_incremental_call`
does. Both gaps are closed now, in `crates/gpu/tests/qsa_indexer_parity.rs`
and `crates/gpu/tests/qsa_indexer_state.rs`, 15 tests total across both
files, `cargo test -p turbospark-gpu` green throughout including the
full pre-existing suite (51 test binaries, re-run twice this session to
confirm nothing else moved).

**What is still genuinely unbuilt, and deliberately not attempted here**:
whatever the attention worktree decides (gather vs. fused kernel) is the
piece that actually CONSUMES this state -- reading `raw_keys_view`,
calling `encode_qsa_advance_blocks` each time a block completes, then
using `select_blocks` and the pooled/scored result to drive real Q/K/V
attention. None of that exists yet, on purpose: it is a different session's
work by the user's own split. Also still open: lifting
`RealForwardRunner::open`'s refusal above `index_budget`, and the real
long-context hardware verification that only becomes possible once context
can actually exceed 2,048 tokens on this family -- neither is reachable
until the attention piece lands.

## What's next

1. ~~A memory oracle~~ -- **DONE** (2026-09-04, above).
2. ~~Root-cause the within-process nondeterminism~~ -- **DONE** (2026-09-04,
   above): `ple_conv_tail` was never cleared by `reset()`. Fixed, and the
   `try_reuse_prefix` `real_qwen4.is_some()` gap was closed in the same
   change.
3. ~~A throughput row~~ -- **DONE** (2026-09-04). `turbospark-bench --model`
   against the same install, two interleaved runs, both at 16 expert-cache
   slots: `short-explanation` read 7.182 and 9.035 tok/s, `medium-review`
   read 11.204 and 8.689 tok/s, peak footprint 2503.6-2509.7 MiB across both
   (agreeing with the memory oracle's own 2503-2509 MiB). `long-synthesis`
   refuses at warmup exactly as expected (2,940-token prompt over the
   2,048-token window). **The spread is wider than every other family in
   this repo's protocol table** -- roughly 25-60% case to case against the
   few-percent spreads Gotcha 15 in `crates/bench/AGENTS.md` records
   elsewhere -- which is this family's routing profile rather than
   measurement noise: 288 experts at top-10 against a 16-slot cache means
   which experts are already resident when a case starts (left over from
   whichever case ran before it, or from nothing on a cold cache) has an
   outsized effect on that case's own hit rate, unlike a family whose
   experts mostly fit the cache regardless of history. Report a RANGE for
   this family rather than a single number, and expect a future measurement
   to land somewhere in it rather than reproducing either run exactly.
4. Whether this checkpoint's 288-expert, top-10 routing profile needs its
   own `ALLOWED_CACHE_SLOTS` tuning pass beyond Phase 4's widening -- now
   there are both a memory oracle and a protocol throughput reading to
   measure against, and the tok/s spread item 3 records is itself an
   argument for asking: a wider cache should narrow that spread as well as
   raise the floor.
5. ~~Resolve whether an MTP head artifact exists for REAP-288~~ -- **DONE**
   (2026-09-04, above): it does, `sh0wie/Qwen3.8-Flash-Next-MTP-Drafter-MLX-bf16`,
   confirmed byte-for-byte matching this document's own item 8 inventory.
   Wiring it is still unstarted, and is NOT a `families/qwen/mtp.rs` reuse
   (that assumption was written into this section's first draft and
   corrected the same session, above): the head is a complete QSA + 512-expert
   MoE decoder layer with its own hyper-connections, needing (a) a repack path
   for a second artifact with its own MoE section, (b) a second, independent
   expert cache separate from the trunk's pruned 288-expert one, and (c) a
   broadcast-addition fusion, not `qwen3_5`'s concatenation. Read this
   section's "What this means for scoping the work" paragraph before
   estimating the size of this, and re-derive item 13's economic-viability
   question (a recurrent trunk's rollback cost against a head this
   expensive) before committing to build it.
6. **QSA indexer groundwork, further along than "partially" (2026-09-04,
   both entries above).** Repack was already complete from Phase 1
   (verified against real bytes this session). A CPU reference for block
   pooling, scoring and top-k selection exists
   (`crates/compute/src/qsa_indexer.rs`), and the norm/RoPE convention that
   was open earlier the same day is now RESOLVED from source (mlx-vlm's
   indexer shares the trunk attention's own `rotary_emb` object, so it is
   `rms_norm_centered` plus `rope_neox_subdim` at `rotary_dim=64`,
   `theta=1e7` -- both already-existing functions in this crate, no new
   kernel-shaped CPU reference needed) and composed end to end in a new
   test. **The pooling and scoring Metal kernels now exist too** (same day,
   later session) -- `qsa_pool_blocks_mean_fp16` and `qsa_score_blocks_fp16`
   (`crates/gpu/src/shaders/qsa_indexer.metal`), matching the CPU reference
   exactly and mutation-checked. **The indexer's own persistent state and a
   composed incremental-update dispatch now exist too** (2026-09-05):
   `QsaIndexerCacheManager` (`crates/gpu/src/qsa_indexer_state.rs` -- the raw
   key history sharing the main KV cache's position counter, plus an
   incremental pooled-block cursor) and `encode_qsa_advance_blocks`
   (`crates/gpu/src/qsa_indexer.rs` -- pool, norm and RoPE the newly-completed
   blocks in one composed call). 15 tests across both new files, two of them
   catching real mutation-only-visible gaps (a `key_start_position` argument
   whose drop was invisible at the position-0 fixtures every other test
   used, and the incremental design's own "an earlier block must survive a
   later call" property, provable only across two separate encoded passes).
   **This work was explicitly split from the remaining piece**: the user
   took the sparse-attention APPLICATION (gathering or fusing the
   selected-block mask into real Q/K/V attention -- structurally unlike
   this port's existing dense/windowed attention kernels, and an open
   design question between a gather-then-reuse-dense-attention approach and
   a from-scratch fused sparse kernel mirroring mlx-vlm's own) to a separate
   worktree. Still open, unblocked by anything above but not started here on
   purpose: lifting the `index_budget` refusal at `open()`, wiring
   `families/qwen4/attn.rs`'s QSA-as-dense-attention path to become real
   block-sparse attention above the 2,048-token budget, and the real
   long-context hardware verification that needs both the attention piece
   and the budget lift to exist first. See `docs/QWEN4_EXP.md`'s own QSA
   sections for the fuller account.

## QSA attention application: the indexed decode-attention kernel (2026-09-05)

The prior handoff deliberately stopped short of applying the indexer's
selected-block mask to real Q/K/V, calling it "a genuine design decision
with real correctness risk". This session made that decision and built the
kernel, and NOTHING ELSE: it is not wired into `families/qwen4/`, which
still refuses context above `index_budget` and runs dense attention below
it. It was built in a worktree at HEAD while a concurrent session was
building the indexer's cache manager and the pool/norm/RoPE composition in
the main checkout (the section above). The merge that landed both is the
first time the two halves share a tree, and nothing calls across them yet.

### The decision: gather the INDICES, not the rows

Two shapes were on the table and a third fell out of reading the existing
kernel:

- **A from-scratch fused sparse kernel** mirroring mlx-vlm's. Rejected: new
  online-softmax code, new GQA handling, new chunking, all unverified --
  and the mlx-vlm in this machine's uv cache (`mlx_vlm/models/qwen4_exp/
  language.py`) has no fused kernel at all. Its indexer returns a boolean
  mask and `Qwen4ExpAttention.__call__` ANDs it onto the causal mask and
  calls plain scaled-dot-product attention. The "fused kernel" the previous
  handoff remembered reading is not in the version installed here.
- **Gather the selected K/V rows into a compact buffer, then run the dense
  kernel.** Reuses proven math, but copies ~2 MiB of K/V per QSA layer per
  token on the real shape (2,051 rows x 2 kv heads x 256 x 2 bytes, K and
  V) and needs a gather kernel anyway.
- **Taken: an INDEXED variant of `attention_decode_partial`**
  (`crates/gpu/src/shaders/attention_indexed.metal`,
  `crates/gpu/src/attention_indexed.rs`). Same 256-thread threadgroup,
  same `block_reduce_sum`, same online-softmax recurrence and FP op order,
  same `(m, d, o)` partial layout, same `chunks_for` policy over the LIST
  length. The only change is that the loop walks `positions[i]` for `i` in
  the chunk's slice of a host-built sorted `u32` list instead of `p` in
  `[p_start, p_end)`. Pass 2 is attention.metal's own
  `attention_decode_combine`, unchanged. Cost above budget: one 8 KiB list
  upload per QSA layer per token, no row copy.

The consequence that makes this the low-risk choice is testable rather
than argued: with the identity list at equal chunk count the indexed
dispatch writes the dense kernel's exact FP32 partials and FP16 output,
and `tests/attention_indexed_parity.rs` asserts it bitwise. That equality
is what lets the dense kernel's real-model verification (every family's
frozen gate) stand in for this kernel's until the family that uses it can
be run above budget.

### What was verified, and what the verification itself taught

CPU reference `turbospark_compute::indexed_attention`: a gather followed by
`causal_attention` over the compact sequence, so the two cannot disagree on
the attention arithmetic, only on which rows enter it. Five GPU parity
cases: a non-contiguous subset, a 2-chunk subset, the real shape (`head_dim`
256, 24 q / 2 kv heads, 2,051 of 3,000 rows, 16 chunks, worst |diff| 2.4e-4
against 4e-3), the bitwise identity case, and a NaN case (every unselected
K and V row set to NaN, output required unchanged -- AGENTS.md Gotcha 59's
trap used as a stray-read detector). Three mutations, each asserted to
apply, each reddening exactly its own cases: wrong row (`i` for
`positions[i]`), dropped chunk offset, host forcing one chunk.

**The tests were wrong twice before the mutations reddened anything, and
both failures are worth carrying** (`crates/gpu/AGENTS.md`'s entry has the
numbers):

1. **Keys at magnitude 0.3 made the softmax near-uniform**, so the output
   was the mean of V over WHATEVER rows were read -- close to the same
   number for any row set -- and the wrong-row and dropped-offset mutations
   both passed within tolerance on the multi-chunk and real-shape cases. A
   parity tolerance is only meaningful if the fixture moves by much more
   than it under the mutation being guarded against.
2. **`sin(i * 1.3)` over the flat `[seq, heads, head_dim]` index is not a
   random fixture.** Each key row is a small rotation of the previous one,
   so the scores are near-periodic in position and two large row sets that
   share most of their rows sample that pattern identically (gap 0.0008 on
   the real shape, against a 0.004 tolerance). Hashed independent rows
   (splitmix64 on the index) at key magnitude 3 give O(0.1) gaps.

Both are now structural: `assert_fixture_discriminates` computes the CPU
answer over the WRONG row set (rows `0..n_sel`) and over the first chunk's
worth of the list, and requires both to differ from the right answer by
more than 10x the tolerance before any parity line is trusted. And the
NaN case compares the clean run against the CPU reference as well as
against the poisoned run, because a kernel that read only a prefix of the
list would never touch a poisoned row and would pass the clean-vs-poisoned
comparison on its own.

A third lesson is smaller: **FP16 output rounding absorbs
reassociation-level differences.** The host mutation "always dispatch one
chunk" produced the dense kernel's exact FP16 bytes against its four
chunks, so an output-only bitwise test could not see it. Comparing the
FP32 partial scratch (shared between the two dispatches, so a different
chunk count writes a different slot set and different per-slot `m`/`d`)
is what makes the bitwise claim mean "same chunking" as well as "same
math".

### What remains (Phase B, after the two halves meet)

Everything in `families/qwen4/`: reading `self_attn.indexer.*` at open in
place of the `index_budget` refusal, the `index_qk_proj` GEMV every token
with the raw key copied into the indexer cache, `encode_qsa_advance_blocks`
as blocks complete, and above budget the query norm+RoPE, the score kernel,
a mid-layer commit for the score readback, `select_blocks`, the mask turned
into a sorted position list, and `encode_attention_decode_indexed` in
place of `encode_attention_decode`. Below budget the trunk's dispatch
stream must stay byte-identical, which the frozen quality-gate digests
(perplexity 8.7224) and `the_synthetic_flows_arithmetic_is_frozen` will
say. The first real above-budget decode on this family is the greedy and
sampled smoke at `--max-context 4096` with a prompt past 2,051 tokens; a
force-dense diagnostic seam comparing logits with and without selection is
the only quantitative instrument available above budget, since no 4-bit
copy of this 125B checkpoint fits this machine for a cross-engine KL.

## QSA wired end to end (2026-09-05, Phase B)

The two halves met and were wired the same day: `families/qwen4/attn.rs`
now runs the indexer and, above the budget, sparse attention. `RealForwardRunner::open`
no longer refuses `--max-context` above `index_budget`; it requires the
three `self_attn.indexer.*` tensors per QSA layer instead (INT4 projection,
two BF16 norms, all already in the real install).

### What runs, per QSA layer, per token

1. `index_qk_proj` (640 rows: 4 query heads and one key head of 128) from
   the hyper-connection's `mixed`; the raw key head is copied into
   `QsaIndexerCacheManager`'s history at this position
   (`copy_strided_rows_fp16`, one row).
2. If `(position + 1) / 4` exceeds the layer's pooled-block cursor,
   `encode_qsa_advance_blocks` pools, centered-norms and ropes the newly
   completed blocks (one RoPE dispatch per block, at the block's first
   position) and the cursor advances.
3. The trunk's q/k/v projections, norms, RoPE and KV write, unchanged.
4. At or below 512 complete blocks (`visible <= 2051`): the dense kernel,
   unchanged. Above: the indexer query is normed and roped,
   `qsa_score_blocks_fp16` scores every complete block, the pass is
   COMMITTED AND WAITED ON (the encoder is swapped for a fresh one through
   `&mut PassEncoder`, the MoE router's own readback shape), the host runs
   `compute::select_blocks`, writes the sorted position list (at most
   2,051 entries) and dispatches `attention_decode_indexed_partial`.
5. Output gate and `o_proj`, unchanged.

`TURBOSPARK_QSA_FORCE_DENSE=1` (or `RealForwardRunner::set_qsa_force_dense`)
keeps the dense kernel above budget as a diagnostic arm.

### Verified on the synthetic fixture

The fixture now carries the three indexer tensors (3 query heads plus one
key head of 16, compress 4) and takes an `index_budget` parameter, so a
test crosses the budget at position 19 instead of 2,051
(`build_synthetic_qwen4_exp_decode_install_with_indexer_budget`).
`crates/runtime/tests/real_forward_qwen4.rs`, 17 tests green:

- `the_synthetic_flows_arithmetic_is_frozen` reproduced its frozen hash
  UNCHANGED with the indexer running every token below budget: the
  below-budget exactness claim, on the fixture.
- `sparse_and_forced_dense_agree_below_budget_and_diverge_above`: one
  fixed token sequence through both arms; bitwise equal at positions 0 to
  18, different at every position 19 to 27.
- `the_indexer_projection_moves_the_output_only_above_budget`: patching
  `index_qk_proj` moves the tiny-budget decode and leaves the default-budget
  decode bit-identical.
- `a_tiny_indexer_budget_decodes_sparsely_past_it`: greedy through every
  `visible % 4` tail phase, finite throughout.

Three mutations: "never sparse" reddens exactly the two tests built to see
it; "identity list instead of the mask" reddens those two plus the
position-buffer capacity assert; "`>=` instead of `>`" (select one block
early) SURVIVES, and legitimately so: at exactly `top_k` complete blocks
`select_blocks` keeps every block, the list is the identity, and the
indexed kernel is bit-identical to the dense one on it. The boundary is
unobservable in output and costs only the extra commit
(`crates/runtime/AGENTS.md` Gotcha 34).

### Verified on the real install

Greedy smoke, `long-synthesis` prompt (2,940 tokens, 889 of them past the
budget), `--max-context 4096 --max-new 256`: coherent and on topic
throughout, an accurate summary of the prompt's own document, stopped at
`MaxTokens` as a summary of that length should. Footer:

```
[stop=MaxTokens prefill=2940tok/506.58s new=256tok decode=39.88s tok/s=6.419]
```

Read the prefill number as the price of NO chunked prefill on this family,
not as a QSA cost: 2,940 sequential `produce` calls at 5.8 tok/s, each a
full decode step with expert streaming (48 slots, `auto`), and above the
budget each QSA layer adds one commit and wait. Chunked prefill for this
family is the item that would move it.

Sampled smoke, same prompt, CLI defaults (T 0.2, top-k 64, top-p 0.95, seed
20260721): coherent throughout, the same summary in different words, stopped
at `MaxTokens`. Footer:

```
[stop=MaxTokens prefill=2940tok/361.01s new=256tok decode=31.54s tok/s=8.117]
```

(The faster prefill is the expert cache being warm from the greedy run
that preceded it, Gotcha 20's shape; neither number is a benchmark.)

`qwen4exp_quality_gate`, at its frozen 2,048-token window: reference-answer
perplexity 8.7224, greedy digest `9f9ed49203dda1aad1b379eb503a3dd8b565d53ccc38ff417fb35e43ed9e0795`,
sampled digest `4cf6da5560936e306df09fa09bca7bd19950429e910cee2b66c93c8ed0335772`,
all three the frozen values to the last character -- with the indexer's
projection, key copy and block pooling now running on every one of those
tokens. That is the below-budget exactness claim on the real model.

`qwen4exp_memory_oracle`, same window and 16 slots: session peak 2521 MiB
against the 3000 MiB ceiling, decode 9.4 and 9.8 tok/s on the two cases
(floor 5), steady-state replay +0.02 MiB. The two readings frozen on
2026-09-04 were 2503 and 2509 MiB; the indexer's raw-key and pooled-block
caches at 2,048 context are about 7.5 MiB (12 layers x 2,048 x 256 B plus
12 x 512 x 256 B) plus their scratch, which accounts for the move.

### The force-dense probe: the one quantitative instrument above budget

No reference engine for this checkpoint fits this machine (a 4-bit MLX copy
is ~65 GB), so there is no cross-engine KL row for the sparse path. The
substitute is `crates/bench/tests/qwen4exp_qsa_probe.rs`: the same
`long-synthesis` prompt teacher-forced twice through one runner, once under
`set_qsa_force_dense(true)` and once sparse, `KL(sparse || dense)` in nats
and argmax agreement at 23 sampled positions (two below the budget, the
first eight above it, then every 64th). 943 s for both passes. Measured
2026-09-05:

```
position  2039: below budget, bitwise identical
position  2050: below budget, bitwise identical
position  2051: KL 0.00010 nats   ... 2058: 0.00002   (first eight sparse positions)
position  2499: KL 0.00882        2691: 0.09299 (max)   2755: 0.01440
21 positions above budget: KL mean 0.00577, median 0.00002, max 0.09299 nats;
argmax agreement 21/21
```

How to read it: the two below-budget positions being BITWISE identical is
the exactness claim on the real install, one layer deeper than the quality
gate (which only reaches 574 tokens). Above the budget the arms differ
(asserted), by a little: dropping the lowest-scoring blocks of a 2,500-token
prefix moves the next-token distribution by hundredths of a nat at most and
never changes the argmax in this sample, which is what a selector the
checkpoint was trained under should do. A broken kernel reads as nats, not
milli-nats. The probe asserts finiteness, below-budget identity and
above-budget difference, and REPORTS the KL rather than thresholding it
(Gotcha 38); a future reading far from these numbers is the thing to
investigate, not a test to loosen.

### Chunked prefill landed (2026-09-05)

`families/qwen4/prefill.rs`'s `prefill_chunk_real_qwen4` is the "Step 1"
shape every other family's chunk driver already has: loop the existing
per-token kernels inside a micro-batch of up to `MAX_PREFILL_BATCH` (16)
tokens, one command buffer per layer for the attention-and-router half, a
per-token routed-MoE loop pipelined the same way gemma4's is. No new kernel.
The pessimistic note this section used to carry ("would need... a position
list per QSA layer") turned out to be wrong once the driver preserved
gemma4's own per-layer commit-and-wait ordering: the QSA indexer's shared
`qsa_positions` buffer, and its mid-layer above-budget commit inside
`encode_full_attention_block`, needed zero changes.

Five buffers DID need widening to `MAX_PREFILL_BATCH` rows, four for the
by-now-familiar reasons every chunk driver's buffers widen for (`wide_x`
crosses layers; `router_logits_f32` is read back in one host round trip;
`hc_inject` and a new `moe_x` bridge the `cb1`/`"routed cb"` split for
`mlp_hc`). The fifth, PLE's `ngram_emb`, is the sharpest instance of this
whole pattern found so far, and it shipped broken on the first cut of this
driver: its upload (`gpu::write_buffer_bytes`) is a HOST write, executed the
instant the encoding function runs rather than a GPU dispatch queued for
later, so it does not respect command-buffer commit order at all. A
single-row buffer left every token but the last in a micro-batch computing
PLE from the WRONG token's n-gram embedding, silently -- caught by
`real_forward_qwen4_chunked.rs`'s `the_chunk_boundary_does_not_move_the_logits`
at chunk span 2, the first multi-token micro-batch the test tried. See
`crates/runtime/AGENTS.md` Gotcha 14's `qwen4_exp` paragraph for the full
account.

Verified byte-identical against sequential on the synthetic fixture
(`tests/real_forward_qwen4_chunked.rs`: whole-prompt and chunk-span sweep
`[1, 2, 3, 4, 7, 11]`, a span crossing the QSA sparsity boundary at position
19, and the minimal-safe-slot-count case at `2 * top_k`), and on the real
`qwen4-reap288.gturbo` install: greedy (`--temperature 0.0001 --top-k 1`) and
sampled (CLI defaults, seed `20260721`) stdout md5-identical between the
sequential and chunked paths on a 40-token prompt, 48 new tokens each. This
was a short-prompt wiring check, not a throughput measurement -- both arms'
prefill ran at ~40 tokens over 6-8s, too small a prompt to see the win a
2,940-token prefill should get from batching, and cold-cache effects
(Gotcha 20) dominate at this scale. `real_forward_qwen4.rs`'s existing 17
cases, including its frozen digest (perplexity 8.7224, both digests), all
reproduced unmoved -- the buffer widening changed sizes, not logic.

### The chunked driver's first real-install run found a crash, at the default slot count

The synthetic suite was green on seven cases and the driver still could not
prefill a 426-token prompt on `qwen4-reap288`. It panicked in
`crates/streaming/src/expert_cache.rs` with `expert cache cannot place
requested misses`, which is AGENTS.md Gotcha 64 arriving on a second family.

The arithmetic. `routed_pipeline_banks` pipelines only when
`expert_cache_slots >= 2 * top_k`. This checkpoint routes **top-10** and the
bench pins **16** slots, so `16 >= 20` fails and the loop degrades to
`banks == 1`. In that branch the loop still reserved the previous token's
slots through `RoutedSlot::protect`, leaving `16 - 10 = 6` places for a token
that can miss on all 10, and `ExpertCache::plan` asserts rather than
degrading.

The reservation was never needed there. `protect` names slots a command
buffer STILL IN FLIGHT is reading, and the `banks == 1` branch calls
`retire_routed` before planning, so nothing is in flight by the time
`protect` is consulted. The fix is an empty set at `banks == 1`, which is
what Gotcha 64 had already argued for and what `families/gptoss/prefill.rs`'s
own seam does.

**Two things about this are worth more than the fix.**

First, why gemma4 never showed it: that family routes top-8, so its default
16 slots leave exactly 8 for up to 8 misses -- it fits by one, and the
documented reproduction needed `--expert-cache-slots 8`. The bug is not
about the number 8 or the number 16, it is about `slots < 2 * top_k`, and a
family with a larger `top_k` reaches it at settings nobody would call
exotic. This one reaches it through a plain `turbospark-bench --model`.

Second, why seven green synthetic cases missed it. The suite carried a case
called `a_cache_too_small_to_pipeline_still_reproduces_the_sequential_logits`
that opens at `2 * TOP_K` -- which satisfies `>=` and therefore pipelines. It
was named for the fallback and tested the pipelined path. When the threshold
is `>=`, a fixture at exactly the threshold sits on the wrong side of it.
`the_one_bank_fallback_reproduces_the_sequential_logits` opens at `TOP_K`
instead, and reverting the fix reproduces the real install's exact panic
message on the synthetic fixture.

### The throughput measurement, attempted 2026-09-05: NOT CITABLE, and the reference arm says why

Three interleaved pairs on the real install, `medium-review` (426-token
prompt), warmup discarded, AC power, through the new `turbospark-bench
--prefill-chunk`:

| pair | sequential prefill | chunked prefill | ratio |
|---|---|---|---|
| 1 | 66.37 s | 50.07 s | 1.326x |
| 2 | 48.59 s | 47.75 s | 1.018x |
| 3 | 46.08 s | 50.79 s | 0.907x |

**Read the reference arm before reading the ratios.** The SEQUENTIAL arm,
doing byte-identical work three times, spans **1.440x** on its own
(46.08 to 66.37) and does so MONOTONICALLY, 66.37 then 48.59 then 46.08.
That is a warming trend rather than noise, and it is larger than any effect
this A/B could be looking for, so `crates/bench/AGENTS.md` Gotcha 23's gate
is not met and no magnitude here is quotable. The chunked arm is much
tighter (1.064x), which is itself a hint about the mechanism rather than
evidence for the feature.

**The ratios do not even agree on a SIGN.** Pair 1 reads 1.33x, pair 3 reads
0.91x. Dropping pair 1 as further warmup leaves sequential at a 47.3 s mean
against chunked's 49.3 s, i.e. chunked slightly SLOWER, which inverts the
first pair's conclusion. So this is not "a win we could not size", it is a
null result that cannot presently be distinguished from a small loss.

**A null result is the EXPECTED one here, and the arithmetic was available
before the run.** Chunked prefill batches COMMAND BUFFERS, not I/O. This
page's parent (`docs/BATCHED_PREFILL.md`, "The expert `pread` does not
batch") records that the expert read is the one prefill term step 1 cannot
touch, and that is exactly the term this checkpoint is dominated by: 288
experts routed top-10 against a 16-slot cache misses constantly, which is
the same reasoning that scoped the GGUF arm of step 5 out of existence at a
37.1% pread share. A family whose prefill is pread-bound has little for
command-buffer batching to win. **This remains a hypothesis rather than a
measurement**: no phase table was taken for this family, and
`TURBOSPARK_DISPATCH_PROFILE` is the wrong instrument for it (AGENTS.md
Gotcha 66). The cheap version is one `TURBOSPARK_PHASES=1` run read for its
`pread` bucket, on a short prompt so the divisor is not swamped (Gotcha 21).

**What a clean measurement would need**, and why this one could not have it:
the install is 68 GiB on a 36 GiB machine, so it can never be fully page
cached and every run re-reads expert bytes whose residency differs from the
last run's. That is the likeliest source of the monotone warming, and it is
a property of this checkpoint on this hardware rather than of the machine
being busy. More warmup runs would help and cannot fix it. The honest
options are a smaller checkpoint of the same family, or many more pairs than
three.

### P0 phase follow-up (2026-09-09): pread measured, speedup inconclusive

The pinned REAP-288 checkpoint was restored from
`sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit` at
`668f31bcc56bf9400e64c9463445eee47597c2d9` (68.1 GiB installed), on the
Apple M4 Max 36 GB machine, AC power. All inference ran serially. Raw
commands, output, phase rows, binary hashes, and the harness are saved in
[the verification evidence](verification/p0-2026-09-09.json).

Both arms used the same temporary CLI binary, built from `7a0773a` plus
the recorded working Rust diff. Its only diagnostic change makes
`TURBOSPARK_PREFILL_CHUNK=0` return the sequential path; the production CLI
ignores zero, so merely setting that variable on the production binary
would not be a valid control. The chunked arm sets 128. The exact patch is
saved in the evidence; no production flag, API, or runtime implementation
was changed.

Settings were identical: context 2048, 16 slots, 48 new tokens, temperature
0.0001, top-k 1, seed 1, speculation off, KV quantization off, and
`TURBOSPARK_PHASES=1`. User-message framing of the frozen
`short-explanation` and `medium-review` prompts gives 62 and 426 tokens.
The latter is the longer prompt here; both remain below the QSA threshold.
Every run stopped at MaxTokens with exactly 48 new tokens. Output bytes
were identical within each prompt, including across sequential/chunked
arms. This is a timing experiment, not a full-answer smoke.

The phase table divides by **109 / 473 forward calls**, not by 48 decoded
tokens. Multiplying its rounded ms/token by that divisor reproduces the
total pread bucket within rounding error in every row. Differences below
use the less-rounded total bucket printed by the same table.

| Run (execution order) | Prefill s | Forward total ms | Pread total ms |
| --- | ---: | ---: | ---: |
| long seq warmup, discarded | 31.76 | 35509 | 18895.6 |
| short seq reference 1 | 6.66 | 10943 | 6320.6 |
| short seq reference 2 | 6.09 | 10175 | 5857.9 |
| short seq reference 3 | 6.07 | 10124 | 5837.6 |
| pair 1 long seq | 31.49 | 35207 | 18660.2 |
| pair 1 long chunk | 30.60 | 34267 | 18484.5 |
| pair 2 long chunk | 30.62 | 34255 | 18319.9 |
| pair 2 long seq | 30.93 | 34578 | 18376.7 |
| pair 3 long seq | 30.88 | 34706 | 18256.6 |
| pair 3 long chunk | 30.54 | 34153 | 18392.8 |
| short seq closing reference | 6.47 | 10629 | 6199.5 |

**Pread is a substantial measured cost, about half the increment.** The
long-minus-short sequential means give 24.363 s additional forward time
and 12.377 s additional pread time (50.8%). Cross-combining the observed
reference extremes gives 23.635-25.083 s additional forward time and
11.936-12.823 s pread. These are observed range bounds, not confidence
intervals. They put pread at roughly 48-54% of the increment. Equal decode
budgets do not force equal routed experts across different prompts, so the
subtraction is an estimate of added prefill cost, not a pure isolated
prefill counter. This supports the large-I/O-cost explanation, but not an
exclusive pread bottleneck or a claim that all remaining time is removable.

**The chunked speedup remains inconclusive.** Sequential prefill spans
30.88-31.49 s (0.61 s, 1.020x), decreasing monotonically again. Chunked
spans 30.54-30.62 s. All pairs favor chunked, by 0.89 / 0.31 / 0.34 s
(1.029x / 1.010x / 1.011x), but the mean difference, 0.513 s, is smaller
than the reference's own spread. This does not support a reproducible
speedup magnitude. Pread means are nearly unchanged between long arms,
18.431 s sequential and 18.399 s chunked, well inside sequential pread's
0.404 s spread. The 2048-token frozen benchmark window and all baselines
remain unchanged. After all probes, smoke, gates and phase runs finished,
logs and checkpoint metadata were saved and the task-created install was
removed. Existing user models were retained.

### Third attempt, six pairs (2026-09-18): the negative stands, the item is closed

The pinned checkpoint was re-streamed from the same revision (see
[the evidence](verification/qwen4-2026-09-18.json) for every number below,
including the pull's transport deviation) and the interleaved A/B re-run
with SIX pairs, two discarded warmups, and repeated short references on
both ends. One environmental caveat: the sequence ran on BATTERY (both
arms interleaved under the same power state, so the A/B discipline holds;
the 2026-09-09 AC capture remains the absolute reference, and these
absolute numbers read ~20% slower).

Sequential prefill: 36.81 / 40.44 / 35.15 / 37.82 / 39.33 / 37.06 s (mean
37.77, spread 5.29 s). Chunked: 35.55 / 38.12 / 35.39 / 38.07 / 38.86 /
38.13 s (mean 37.35, spread 3.47 s). Mean saving 0.42 s, inside both
spreads, and the per-pair signs FLIP 3/3. The phase buckets reproduce the
2026-09-09 attribution at the new operating point: pread is 53.3% (seq) /
53.9% (chunk) of forward total and effectively UNCHANGED between arms
(means 22.39 s vs 22.42 s), and the long-minus-short increment is 51.8%
pread. Three attempts (2026-09-05, 2026-09-09, 2026-09-18) now agree: at
this checkpoint's routing profile the prefill is pread-bound and
command-buffer batching has nothing to win. **A reproducible throughput
gain is not merely unestablished; the structural reason is measured.**
This item is closed as a measured negative.

### What remains

- **A reproducible throughput gain**: CLOSED 2026-09-18 as a measured
  negative (third attempt, above). Do not re-open without a change that
  touches the expert `pread` term itself; changing the benchmark window to
  obtain a different result remains forbidden.

  Note WHICH INSTRUMENT that comparison needs. `turbospark-bench` grew a
  `--prefill-chunk` flag on 2026-09-05 and can now drive the chunked path
  for every family, but this family's protocol window is pinned at 2,048
  (the bullet below), so `long-synthesis` does not fit it and the bench can
  only reach `short-explanation` and `medium-review`. The 506.58s baseline
  was taken through `crates/cli`, so the apples-to-apples comparison has to
  stay there; the bench flag is the right instrument for the protocol rows
  and for the energy capture, not for this particular number.
- The bench window: `QWEN4_EXP_MAX_CONTEXT` stays 2,048 so the frozen
  memory-oracle and quality-gate rows keep meaning what they say. Moving it
  to `PROTOCOL_MAX_CONTEXT` lets `long-synthesis` into the protocol and
  re-freezes every row of this family, a decision of its own.
- A GPU top-k would remove the mid-layer commit (12 per token above budget).
  **Profiled 2026-09-18, and the commit is now a MEASURED bottleneck; see
  "The QSA host top-k profiled on real hardware" below.** The build is
  justified by ROADMAP P2.1's decision rule and queued; it was not built in
  that session, so it owes a re-pull of the install.
- The chunked driver's family refusal in `turbospark-bench` (`--prefill-chunk`
  against an install whose family has no chunked driver) has never been read
  off a real run on this machine, because every install on disk answers
  `supports_chunked_prefill()` true and the one family that does not
  (`qwenGdnMoe`) has no install left here.
- `crates/runtime/AGENTS.md` Gotcha 33's one-line gap (the prefix-reuse
  recurrent-state guard is missing a `real_qwen4.is_some()` arm) is still
  open and is unrelated to chunked prefill; inert today because nothing
  wires prefix reuse to this family yet.

## Re-verification on a fresh install, and the QSA host top-k profiled (2026-09-18)

The pinned checkpoint was re-streamed from
`sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit@668f31bcc56bf9400e64c9463445eee47597c2d9`
into the modality-separated store (`~/.turbospark/models/text/`) and every
frozen row plus the four blocked ROADMAP items were re-run against it. All
raw numbers, commands and the harness scripts live in
[the evidence](verification/qwen4-2026-09-18.json). No production source
changed; the two diagnostic builds used (the sequential-prefill patch and a
pull-transport experiment) were applied and reverted, and the release
binaries were rebuilt from clean sources.

**The artifact is byte-faithful, proven three independent ways.** The
quality gate reproduced perplexity 8.7224 and both frozen digests to the
last character; the memory oracle read 2517 MiB against the 2521 MiB frozen
row (both cases `endOfTurn`, 9.85/9.81 tok/s, replay +0.02 MiB); and
`kv_quant_probe`'s per-width perplexities (+0.0278 / -0.0609 / +0.0315 /
+0.7081 at 3/3.5/4/2-bit) reproduce the 2026-09-09 readings to the fourth
decimal, a deterministic quantization path over a re-streamed 68 GiB.

**The KV4 sampled finding re-confirms, at identical token counts.** The
2026-09-09 triple (KV4 sampled 542 / FP16 control 676 / KV4 greedy 499,
all `EndOfTurn` at the 4096-window CLI pair) reproduced EXACTLY, and the
KV4 sampled answer again opens by denying the prompt's premise ("Coastal
wetlands do not reduce flood damage") while the matched FP16 control keeps
it. Two installations, two source states, same shape: this remains a
sampled answer-quality concern carried per `docs/TRUBOQUANT.md`, not a
clean pass and not a proven general kernel regression.

**`kv_quant_probe`'s footprint question is still unresolved, but the
spread itself is now the phenomenon.** The repeated-off rows read 2516.7 /
2546.1 / 2597.3 / 2665.7 MiB, a 149.0 MiB spread, double the 71.6 MiB of
2026-09-09, and they trend upward across the probe's eight opens. The
quantized peaks (+81.7 to +86.9 MiB over the first baseline) sit in the
upper band but INSIDE the off range, so the probe's own rule holds: deltas
within the reference spread are unresolved. What this run adds is a
candidate cause the earlier entry said was missing: each open of the
streamed 68 GiB install touches more resident pages than the last
(phys_footprint counts the resident mapping on an MoE, AGENTS.md Gotcha
19), and the warming tracks the probe's wall clock, not the KV width. An
arm order that interleaves quantized widths BETWEEN the off rows would
separate "quantized costs footprint" from "the run warmed up"; nobody has
run it.

**The pull's transport deviation, recorded as an observation.** Three
HTTP/1.1-only production-binary pulls stalled at ~0.4 MB/s against the
current `us.aws.cdn.hf.co` backends (whose DNS answer set now includes
EC2 hosts showing millions of out-of-order packets), while single-stream
`curl` to the same IP class ran 8.5-15 MB/s and the one pull allowed to
negotiate HTTP/2 sustained 23-25 MB/s and completed in ~1h45. The
completing walk ran a diagnostic build whose ONLY delta was removing
`HttpRangeSource`'s `.http1_only()`, Gotcha 46's setting, measured when
the bridge was CloudFront-only and worth 3.4x. n=1 per arm at different
network moments, so this is NOT a refutation of Gotcha 46; it is a
re-open trigger: the next multi-GB walk that crawls should A/B the flag
before re-streaming anything else.

### The QSA host top-k profiled on real hardware (2026-09-18)

ROADMAP P2.1's decision rule, executed as written: interleaved
`TURBOSPARK_QSA_FORCE_DENSE=1` vs unset through the production binary, on
a 2,501-token prompt (450 past the 2,051 budget), `--max-context 4096`,
warmup discarded, three pairs, `TURBOSPARK_PHASES=1`. The warmup ran on
battery and was discarded; all six measured arms ran on AC.

Decode (48 tokens per arm): sparse 4.72 / 4.86 / 4.80 s (10.17 / 9.88 /
10.01 tok/s) against force-dense 4.43 / 4.46 / 4.39 s (10.83 / 10.76 /
10.93 tok/s). **Force-dense is faster in 3/3 pairs**, by 0.29 / 0.40 /
0.41 s per 48 tokens, 6.0 / 8.3 / 8.5 ms per decode token, ~7% of decode.
Prefill shows the same direction (means 211.2 s sparse vs 206.1 s dense).
Expert requests are byte-identical between arms (1,223,040 requests, 39.3%
hits), so the delta is attention-path only.

Attribution from the phase tables: the visible share lands in `cb1` wait, +4.90 / +1.29 / +2.52 ms per above-budget forward pass (498 of 2,548
passes are above budget), i.e. ~0.24-0.4 ms per QSA-layer commit-and-wait
across the 12 QSA layers, with the remainder of the arm delta in pread
wall-overlap (same bytes requested, longer wall, because the mid-layer
commits stall the encoder while the expert reads are in flight).

The reading against the rule's own bar: the MoE router's host top-k costs
0.13 ms/token and a GPU kernel there only relocated the sync (Do Not
Revisit 7). The QSA commit costs ~0.24-0.4 ms PER COMMIT, twelve times per
token, and the whole sparse apparatus is a net LOSS versus force-dense at
~2.5K context. **The rule's build branch fires unambiguously**: build the
kernel, and per the rule remove the WHOLE round trip, kernel-written
sorted position list (the selection semantics of
`compute::select_blocks`: top-`min(topk, complete)` by score with
lower-index tie-break, ragged tail always selected, positions ascending),
per-QSA-layer position buffers per the `attn.rs` safety note (the shared
buffer is only safe because of the per-layer commit the kernel deletes),
and a count-from-buffer dispatch for `attention_decode_indexed` (both
FP16 and TurboQuant variants) since the host no longer knows the list
length. The NaN guard on scores moves into the kernel or a debug readback;
`compute::select_blocks` stays as the CPU oracle for parity. Below budget
nothing changes, the frozen digests and `the_synthetic_flows_arithmetic_is_frozen` pin that, and both reproduced on this install the same day.

Not built in this session (the session ended by removing the install per
its own goal, and a numerics-critical kernel deserves better than a
session tail): the item stays open in the ROADMAP with this profile as
its completed first half, and the build owes a re-pull (~1h45 at the
h2-observed rate, or ~50 min if the transport observation above holds).

## QSA GPU block selection implemented (2026-09-26)

ROADMAP P2.1's GPU selection kernel is now wired into sequential decode and
chunked prefill. `qsa_topk.metal` ranks complete blocks on the GPU using the
CPU oracle's descending-score ordering and lower-block-index tie break, then
writes selected token positions in ascending order and appends the ragged
tail. `compute::select_blocks` remains the CPU oracle. FP16 and TurboQuant
indexed-attention kernels read the GPU-written count and list in the same
command buffer. Each QSA layer owns its rank, position, count, and sticky NaN
status buffers.

The score readback and QSA-specific commit-and-wait are removed. Explicit
Metal buffer barriers connect score generation, ranking, compaction, and
attention. The NaN status is checked after the existing command-buffer wait;
the MoE router's separate readback remains unchanged. Below-budget decoding
still uses the dense path unchanged.

Focused Metal checks passed on 2026-09-26: QSA selector parity (ties, ragged
tail, top-k above block count, infinities, and NaN refusal), indexed FP16
parity (6 tests), indexed TurboQuant parity (12 tests), all 18 synthetic
Qwen4 decode tests, and all 8 chunked-prefill tests. The NaN refusal test
detected a temporary mutation that removed the `isnan` guard; after restoring
it, the selector suite passed again. `cargo clippy -p turbospark-gpu -p turbospark-runtime --tests`,
`cargo fmt --all --check`, and `git diff --check` passed.

This verifies selection semantics and runtime wiring, not the performance
claim. The 2026-09-18 real-hardware result remains the baseline: sparse was
6.0-8.5 ms per decode token slower than force-dense near 2.5K context. No
post-change real-checkpoint throughput, quality, or memory gate was run; the
checkpoint was removed and current disk headroom is not enough to restore its
68 GiB install. Measure those gates before claiming sparse decoding is faster
or changing its release status.

## RMSNorm convention follows the install (2026-10-31)

`00247a7f` (2026-09-26) switched every Qwen4 RMSNorm (hyper-connection
`hc_norm`, PLE `norm_key`/`norm_query`/`norm_conv`, attention `q_norm`/`k_norm`,
indexer `q_layernorm`) from centered (`1 + w`) to direct (`w`). That is right
for GGUF installs, whose llama.cpp converter folds the `+1` into the stored
scale, and wrong for MLX installs, which keep Hugging Face's offsets from
unity (REAP-288's `hc_norm` has mean -0.06, `q_norm` mean 0.28). From that
commit on, `qwen4-reap288` decoded greedy garbage (`_coordinates` repeated)
at about 33 tok/s, fast only because the garbage kept routing to the same
experts.

How it was found: the install was compared against the pinned source by HTTP
byte ranges (resident tensors of layers 0, 1, 3 and 47, n-gram rows from five
shards, hash multipliers, nine routed expert blobs: all identical), then the
runtime was bisected on those same bytes. `32ed7a47` is coherent and
`00247a7f` is not.

The fix: `RealQwen4State::norms_centered` is true unless the manifest's
attention slot has `scheme: "gguf"`, and `families/qwen4`'s
`rms_norm_grouped`/`rms_norm_perhead` pick the kernel. The GDN gated norm is
direct in both conventions and is unchanged. `gpu::encode_qsa_advance_blocks`
still always centers the indexer `k_layernorm`, which matches MLX installs and
has not been checked on a GGUF one.

After the fix, greedy output is coherent and the real-install quality gate
reads reference-answer perplexity 8.4241 against the 8.7224 frozen on
2026-09-04 (3.4% lower, outside its 2% band, so the gate fails until the
baseline is re-frozen). The other `00247a7f` changes (GDN Q/K epsilon, the
single PLE SiLU, the shared expert joining after FP16 rounding) are kept.

## DFlash2 acceptance on REAP-288 (2026-10-31)

`incoai/Qwen3.8-Flash-Next-DFlash2` (revision `a22a1744`, Apache-2.0, 1.2 GB
BF16) is a block-diffusion drafter trained on the full model's completed
outputs of zero-based layers 5, 15, 25, 35 and 45, averaged over the four
hyper-connection streams (its own SGLang capture patch says so).
`TURBOSPARK_QWEN4_TAP_FILE=<path>` (layers via `TURBOSPARK_QWEN4_TAP_LAYERS`)
appends exactly that feature for every position `produce` runs, and walks a
chunked prefill through `produce` so prompt positions are recorded too.

Method: six greedy chat-template generations of 256 tokens (math, code,
hash-map explanation, travel chat, a rename-and-copy edit, coastal wetlands)
on `qwen4-reap288` after the norm fix, taps captured; the drafter run offline
in a numpy port with the install's own INT4 embedding and LM head; each
block anchored on the target's token and its leading matches accepted
against the target's greedy tokens, as a speculative loop would.

Tokens per round (anchor plus accepted):

| Prompt | b2 | b3 | b4 | b5 | b8 |
| --- | --- | --- | --- | --- | --- |
| math | 1.95 | 2.83 | 3.63 | 4.42 | 5.93 |
| code | 1.95 | 2.83 | 3.72 | 4.54 | 7.09 |
| explain | 1.82 | 2.43 | 2.84 | 3.06 | 3.28 |
| chat | 1.79 | 2.07 | 2.54 | 2.82 | 3.06 |
| wet | 1.69 | 2.13 | 2.41 | 2.43 | 2.68 |
| copy | 2.00 | 3.00 | 4.00 | 5.00 | 8.00 |

The drafter card reports 2.8-3.3 at block 4 under sampling on the FP8
target; the five non-copy prompts here average 3.03, on a pruned INT4
target the drafter never saw.

It does not pay on this install. The verify cost was measured on real text
as a prefill micro-batch (`tslab profile`, experiment `qwen4-fixed-verify`,
48 streamed slots): 84.2 ms for one decode token, 142.9 ms for 2 rows, 250
for 4, 476 for 8, 930 for 16. Every row streams its own experts (hit rate
57-69%, expert `pread` 55-67% of a prefill token), so a verified row costs
0.6-0.85 of a decode token. With a 5 ms drafter estimate, the non-copy mean
prices at 1.05x (b2), 1.03x (b3), 1.00x (b4), 0.93x (b5) and 0.77x (b8);
math and code reach 1.2x at b4, prose loses. Perfect drafts would cap at
1.32x at b4.

Not verified: the numpy port against the reference implementation (95%
first-row acceptance on math says the features and port line up, which a
wrong port would not produce), the drafter's real Metal cost, and the head
and GDN/PLE/QSA rollback a real verify pass needs. The lever this points at
is expert I/O, not drafting: re-sweep expert slots on real text first.

## Expert slots on real text (2026-10-31)

The 48-slot auto choice was first swept while the forward pass decoded
garbage. Re-swept on the fixed install (`tslab sweep`, experiment
`qwen4-slots-real`, protocol medium-review, 426 prompt tokens, 64 decode,
2,048 context, 3 clean pairs per candidate, effect floor 3.49% from the null
run), decode tok/s against auto:

| Slots | Verdict | Median | 95% CI | Peak | Decode hit rate | Expert I/O ms/tok | GPU wait ms/tok |
|---|---|---|---|---|---|---|---|
| auto (48) | baseline | | | 6.5 GiB | 0.658 | 26.9 | 29.1 |
| 64 | noise | +2.6% | [+0.3%, +14.3%] | 8.5 GiB | 0.731 | 24.8 | 29.2 |
| 96 | loss | -18.0% | [-19.0%, -13.8%] | 12.5 GiB | 0.838 | 22.7 | 46.9 |
| 128 | loss | -15.3% | [-19.8%, -12.4%] | 16.4 GiB | 0.911 | 17.8 | 48.5 |

Auto stays. A larger cache does what it should to the hit rate and expert
I/O, but above 64 slots the host's wait on the layer command buffer grows
18-19 ms per token while the GPU busy time for that buffer stays at 20-22
ms. The cause is unmeasured; residency or paging of the larger slot buffer
is a guess (swap rose from 2.2 to 3.7 GB during the 128-slot warmup). The
null run decoded at 11-12 tok/s against 16-17 tok/s in the sweep, so the
host warmed between the two commands and the floor came from a colder
state. Verdict records: 1793463977496-82579-44 (64),
1793463977500-82579-45 (96), 1793463977505-82579-46 (128).

## Why larger expert caches lose (2026-10-31)

All three readings below are diagnostic runs, not quotable timings
(experiment `qwen4-slots-trace`, protocol medium-review, auto against 96
streamed slots).

- Metal System Trace (`tslab trace`, 8 s window): GPU busy 33.8% at auto and
  30.1% at 96 slots, the same kernel mix (the two MoE phases about 85%), the
  same idle-gap medians. The GPU does no extra work at 96 slots.
- Per-layer `cb1` timing (`TURBOSPARK_CB1_TRACE`, 2 timed runs per arm):
  `commit()` stays under 1 ms per token in both arms, GPU busy stays at
  18.7-18.9 ms per token, and wait minus busy grows from 7.9-8.4 to
  13.5-14.3 ms per token. The excess shows on layers that read no expert
  from disk too (mean 322 us at 96 slots against 152 us at auto), so it is
  not the current layer's `pread`.
- `vm_stat` around single-round runs, alternated twice: each 96-slot run
  made 4.7-5.4 million compressions and 4.4-5.1 million decompressions, each
  auto run 0 compressions and about 5,000 decompressions. Page-ins were
  similar (2.8-3.1 million, model load included).

Each slot is its own no-copy Metal buffer over pageable host memory
(`real_forward_init.rs`), and a pass declares only the 10 slots it reads, so
the binding work does not grow with the slot count. What grows is memory:
at 96 slots (12.5 GiB peak) the kernel compresses anonymous pages and the
GPU waits for them to come back. Which pages (the slots themselves or other
processes' memory) was not measured; file-backed page cache is dropped, not
compressed, so it is not the compressed set. At 64 slots (8.5 GiB) the wait did
not grow, which fits a pressure threshold, not a per-slot cost. The
threshold depends on what else holds memory: swap on this host was 2.2 GB
before the sweep and 7.9 GB after these runs, with other sessions active.

Wiring the slot pages was tested next ("Wired expert slots" below). A Metal
residency set and sizing auto from free memory remain untested.

## Wired expert slots (2026-10-31)

`TURBOSPARK_EXPERT_SLOTS_WIRED=1` (`docs/ENV.md`) wires every slot's pages
with `mlock` at open, before the no-copy wrap, and refuses the open if the
lock fails. Swept against auto in one interleaved command (`tslab sweep`,
experiment `qwen4-slots-wired`, protocol medium-review, 64 decode, 3 clean
pairs per candidate, 2% default floor), decode tok/s:

| Arm | Verdict | Median | 95% CI | Peak | Compressions per run |
|---|---|---|---|---|---|
| auto (48), unwired | baseline | | | 6.5 GiB | 0 |
| 96 wired | win | +6.7% | [+5.3%, +8.5%] | 12.5 GiB | 0.32-0.56M |
| 128 wired | win | +16.9% | [+12.6%, +61.8%] | 16.5 GiB | 0.09-1.0M |
| 96 unwired | loss | -2.7% | [-5.2%, -0.7%] | 12.5 GiB | 0.47-0.89M |

Decode digests are identical across all 26 runs. The 128-slot upper bound
comes from one pair whose auto run read 13.7 tok/s. Swap held at 6.7-7.5 GB
from other sessions throughout, and the unwired 96-slot loss was 2.7% here
against 18% in the earlier sweep, so how much an unwired cache loses depends
on what else holds memory. Wired arms still compress other pages: wiring
moves the pressure off the slots, it does not remove it.

Wiring stays opt-in. It takes 6-10 GB beyond auto out of the system's reach
for the life of the process, and auto has not been taught to size a wired
cache from free memory. Verdict records: 1793466278644-9099-52 (96 wired),
1793466278647-9099-53 (128 wired), 1793466278651-9099-54 (96 unwired).

Wiring alone does not pay at auto. A second sweep in the same experiment
put wired auto (48) at +1.8% (95% CI [-2.0%, +1.8%], noise, record
1793466996772-92918-34) and wired 64 at +1.3% ([-0.8%, +6.2%], noise,
1793466996778-92918-35). Wired auto made 0 compressions per run against
4K-116K unwired, so the lock does its job, but at 48 slots the compressor
was not costing decode time. The gain needs a cache above auto's budget
(25% of what is left after the resident weights and a 4 GiB reserve,
`model_io::expert_cache_policy`), which is a memory decision rather than a
switch.

Wiring is now the qwen4_exp default (2026-10-31). The `auto` request
(`expertSlotsWiring` in the FFI and the app's Engine settings,
`model_io::ExpertSlotWiring`) wires the slot cache on this family at
`WIRED_HEADROOM_FRACTION` (half of what is left after the resident weights
and the 4 GiB reserve, against a quarter unwired), which is 96 slots on a 36
GB M4 Max. Before allocating it checks `RLIMIT_MEMLOCK` and
`vm.user_wire_limit`. If the wired cache would not fit, or `mlock` fails,
the open uses the unwired budget instead of refusing. `on` refuses on a
failed lock, `off` never wires, and `TURBOSPARK_EXPERT_SLOTS_WIRED` (`1`,
`0`) overrides the request. The pre-open sizing in the CLI, server, FFI and
catalog fit uses the same request, so the context budget counts the wired
cache. Checked on the install: the default opened 96 wired slots (12.4 GiB
peak), and under `ulimit -l 1048576` it opened 48 unwired slots (6.4 GiB).
Not checked: the `mlock`-failure fallback with the limit check passing, and
any machine other than this one. Other families stay unwired until a paired
sweep (`slots_wired` in the family profile) says otherwise.

## Default settings benchmark (2026-10-31)

Measured on merged `main` (`86bff0ad`) after wiring became the default, in
one interleaved `tslab sweep` (experiment `qwen4-wired-default-bench`,
protocol medium-review, 64 decode, 2,048 context, 3 clean pairs per
candidate, null floor 1.12%). Decode tok/s against the default:

| Arm | Median | Verdict | 95% CI | Peak |
|---|---|---|---|---|
| auto, 96 wired (default) | 16.59 | baseline | | 12.5 GiB |
| auto, 48 unwired (previous default) | 15.23 | loss, -7.4% | [-10.4%, -6.5%] | 6.5 GiB |
| 16 slots | 14.63 | loss, -12.6% | [-14.0%, -11.6%] | 2.5 GiB |
| 96 unwired | 11.80 | loss, -23.4% | [-27.6%, -22.5%] | 12.5 GiB |
| 128 wired | 18.06 | win, +9.8% | [+7.0%, +14.0%] | 16.5 GiB |

Swap held at 11.5-12.2 GB from other sessions, more than in the first wired
sweep (6.7-7.5 GB), and the unwired 96-slot loss grew from 2.7% to 23% with
it. The wired default held up under that pressure. 128 wired slots still win,
so a larger budget remains open as a memory decision. The full record, with
verdict ids and conditions, is in `docs/BENCHMARKS.md` ("Qwen4Exp at default
settings"). The Swift-1.5 IQ2_XS install was not measured.

### 128 wired under a competing workload (2026-10-31)

128 wired slots won quiet, so the next question was whether the budget
should grow to give them by default (a wired fraction of 0.55 would). A
3 GiB process (anonymous memory, every page re-touched every 2 s,
each pass timed) ran beside one interleaved sweep (experiment
`qwen4-wired-budget-load`, same workload as above, 3 clean pairs, swap at
12.6 GB from other sessions).

| Arm | Decode tok/s median | Verdict | Compressions per run | Other process's re-touch pass, median (p90) |
|---|---|---|---|---|
| auto, 96 wired (default) | 14.16 | baseline | 0.49-0.95M | 0.082 s (0.333 s) |
| 128 wired | 13.10 | noise, -7.5%, 95% CI [-23.6%, +2.0%] | 3.7-4.6M | 0.764 s (0.804 s) |

With something else holding memory, the 128-slot win is gone, and the
other process pays for it: its pages get compressed, so each pass over them
takes about 9x longer than beside the default (0.05-0.15 s before the model
started). The default stays at half the free budget (96 slots here).
Verdict record: 1793488871593-92750-20. One run in eight was dirty (foreign
CPU), and the hog's pass time is a proxy for an app's working set, not a
measured app.

## Running from an external drive (2026-10-31)

The same install, copied byte for byte to a Samsung T7 (USB, 10 Gb/s link,
HFS+), against the internal SSD. Fresh-process `tslab profile` runs
alternated between the two paths, 6 rounds each after a warmup (experiment
`qwen4-external-drive`), default settings (96 wired slots), protocol
medium-review, 64 decode, 2,048 context, `86bff0ad`. tslab cannot pair two
install paths in one verdict, so this is a paired reading, not a verdict.

| Location | Decode tok/s, median | Prefill tok/s, median | Expert pread ms/token | Wall per run |
|---|---|---|---|---|
| Internal SSD | 17.48 (17.01-17.99) | 23.3 | 21.1-23.9 | 29 s |
| T7 over USB | 4.32 (4.01-4.42) | 5.5 | 131.5-136.4 | 126 s |

Every T7 run was slower than every internal run: decode drops about 75%.
Hit rates (83.8% and 86.9%) and the 12.5 GiB peak are the same at both
locations, so the whole difference is the expert reads that miss the cache.
At about 166 MiB requested per token, the T7 moves that at about 1.2 GB/s,
near its rated speed, so a faster link would not help much. 5 of the 12
measured runs were dirty (Spotlight, an Xcode build, foreign CPU). The
clean subsets read 17.52 (n=5) and 4.26-4.29 (n=2). A streamed MoE install
on an external drive is bound by that drive's read speed. This install now
lives in a T7 library on this host, and these numbers are its cost.

## Opt-in decode lanes from the Strata and oMLX audit (2026-12-04)

Three decode changes taken from Strata and oMLX, each with a `tslab` sweep in
`crates/lab/families/qwen4exp.json`. None has a clean real-model verdict.
On Qwen4-35B-A3B the shared-expert command buffer read +4.0% (3 of 3 pairs)
and +8.6% (4 of 6), GQA attention +2.3%, and the PLE prefetch -0.6%, all
inside a 5.59% null floor on a host with 8.9 GB of swap (finding
`qwen4exp.decode-lanes-35b-2026-12-04`); golden answers were unchanged with
all three on. By user decision on 2026-12-04 the two positive lanes are the
family defaults anyway. The PLE prefetch stays opt-in. Re-run the
`shared_cb`, `attn_decode` and `decode_stack` sweeps on a quiet host to
confirm or revert.

| Lane | Knob (`tslab`) | Env | Exactness | Sweep |
|---|---|---|---|---|
| GQA-shared decode attention (group 12 split 2 x 6) | default; `attn_decode_kernel=barrier` reverts | `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` | KL-bounded | `attn_decode`, `attn_decode_long` |
| Shared expert on its own command buffer | default; `qwen4_shared_cb=0` reverts | `TURBOSPARK_QWEN4_SHARED_CB=0` | bit-exact | `shared_cb` |
| PLE n-gram row prefetch on a host thread | `qwen4_ple_prefetch=1` | `TURBOSPARK_QWEN4_PLE_PREFETCH=1` | bit-exact | `ple_prefetch` |

- **GQA split.** 24 Q heads over 2 KV heads at head_dim 256 is a group of
  12, above the shared kernel's 8-head limit, so the barrier kernel reread
  K/V once per Q head. Function constant 78 (`FC_ATTN_GQA_SPLIT`) runs each
  KV head as two threadgroup sets of 6 Q heads. Only the K/V row address
  changes. The constant enters the pipeline key only when it is not 1, so
  every existing pipeline is unchanged. This applies to dense attention
  only. QSA layers use the indexed sparse kernel above 2,048 visible
  tokens, so `attn_decode_long` forces dense in both arms.
- **Shared-expert command buffer.** The shared expert used to be encoded
  into the routed pass after the blocking expert read. With the lane on, it
  commits on its own buffer right after the router pass, so it runs under
  the read. Same-queue commit order makes `h1` ready before the routed pass
  reads it. This covers sequential decode only. This is not
  `TURBOSPARK_SHARED_CB`, which this family never read.
- **PLE prefetch.** The n-gram hash, row reads and host dequant at the PLE
  layer move to a thread started at the top of the token. The n-gram context
  still steps on the calling thread. If a decode step fails before the PLE
  layer, the context has already advanced, the same as an inline failure
  after that layer.

Tests: `crates/gpu/tests/attention_decode_gqa_parity.rs` (the 24/2 shape,
a ring, and routing through the encoder) and
`crates/runtime/tests/real_forward_qwen4.rs` (both runtime lanes, one at a
time and together, compared by `to_bits()`). Each was mutation-checked.

To get a verdict, run `preflight.sh` and a null A/B for the workload, then
`tslab sweep --model qwen4-reap288 --sweep shared_cb` (and `attn_decode`,
`ple_prefetch`, `decode_stack`). Check each candidate's `engaged` list. Do
not compare an external-drive run with internal-SSD rows.

## Batched routed experts for K-quant installs (2026-12-04)

`TURBOSPARK_ROUTED_BATCH` used to refuse the 35B-A3B GGUF install. The
batched routed pair was INT4-affine only, so prefill ran the routed experts
one token at a time. It now has K-quant arms: phase 1 for Q4_K and Q5_K, a
wide phase 2 for Q4_K, Q5_K and Q6_K (`moe_prefill_batch_gguf.metal`,
`gpu::encode_moe_prefill_phase{1,2_fused_wide}_kquant`). Each layer picks
its own pair, because this install mixes types by layer: gate/up is Q4_K
on 24 layers and Q5_K on 16, down is Q5_K on 16 and Q6_K on 24 (read from
`packed_experts/layout.json`). The prompt was baseRT's changelog, which
lists native GGUF K-quant MoE kernels. baseRT's engine is closed source,
so nothing was ported.

- **Exactness.** The pair is bit-identical to the decode pair at top-8,
  and at top-10 for Q5_K only. Any other `top_k` is refused.
  `crates/gpu/tests/moe_prefill_batch_kquant_parity.rs` runs 12 cases,
  including all three of this install's layer kinds at the real shape.
  Five kernel mutations were checked; the test header records which cases
  each one reddens.
- **Why build it.** Measured before building, as a diagnostic only
  (battery power and a busy host; experiment
  `qwen4-35b-kquant-routed-step0`, long-synthesis, 2,951 tokens):
  - The routed pair was 33% of prefill GPU time on defaults, and 47% with
    `TURBOSPARK_BATCHED_GEMV`.
  - The expert hit rate was 93%, against qwen3moe's 75.7%, where
    `docs/BATCHED_PREFILL.md` declined this arm.
- **Real-install reading.** Not a verdict: 0 clean pairs out of 7, with
  foreign CPU and 15 GB of swap (experiment `qwen4-35b-kquant-routed-ab`,
  medium-review, chunk 128).
  - `prefill_logits_digest` and `decode_digest` were identical across all
    14 runs.
  - Prefill wall time: median about 10.9 s against 12.9 s.
  - Routed GPU time: 5.2 against 6.3 ms per token.
  - Peak footprint did not grow.
- **Not a default.** It stays opt-in until a quiet-host `tslab ab` with
  `routed_batch=1` gives a verdict, preferably also with
  `batched_gemv=1`. Sub-batches are capped at 32 bound experts, which is
  about four tokens at top-8 here, so raising
  `MAX_PREFILL_EXPERT_BINDINGS` is the next lever to price. The same pair
  is also what batched MTP verify would need.

## Expert-grouped routed pair, exact and matrix-unit (2026-12-06)

The per-route pair above gives every (route, row) its own SIMD group and
caps a sub-batch at 32 bound experts, about four tokens at top-8. Two
opt-in arms replace it on K-quant layers, after Inkling 2's grouped pairs
(`docs/INKLING2_PHASE0.md`), llama.cpp's `kernel_mul_mm_id` and Strata's
`mm_gu` (Strata main `209be8e6`; the `99f3dbd0` pin in the other docs has no
Metal code).

- **`TURBOSPARK_QWEN4_GROUPED_MOE=1`** (needs `TURBOSPARK_ROUTED_BATCH=1`).
  Routes are grouped by slot (`gpu::group_routes`) and each expert's rows are
  decoded once per chunk of 8 pairs. The binding table is 512 wide, so the
  union cap is the slot count. Phase 2 writes F32 per-pair terms and a
  separate reduce adds them in rank order. Bit-identical: GPU parity in
  `crates/gpu/tests/moe_prefill_batch_kquant_parity.rs` and the real-install
  gate `crates/bench/tests/qwen4exp_grouped_prefill_gate.rs` (35B-A3B
  UD-Q4_K_XL, 16 and 64 slots, medium-review). It is not faster on its own:
  at 16 slots experts rarely repeat inside a sub-batch, and at 64 it read
  about 38 tok/s against the per-route pair's 41 (dirty host).
- **`TURBOSPARK_QWEN4_PREFILL_MMA=1`** (needs the grouped switch). The same
  chunk lists, up to 32 pairs per chunk, on FP32 `simdgroup_matrix`, each
  lane decoding its 16 K-quant weights per 64-wide block once for four pair
  tiles. KL-bounded, chunking-independent bit for bit. GPU tests: within two
  FP16 ULPs of each row's max (worst 8.6e-4), five kernel mutations caught.
  Real-install KL gate `crates/bench/tests/qwen4exp_prefill_mma_kl_gate.rs`:
  four 1,100-token prompts, 64 teacher-forced rows each, against the
  shipped GQA-decode-attention deviation as the floor. Pooled median KL
  2.1e-4 against the floor's 2.3e-4 (0.91x), p90 1.3e-2 against 1.0e-2
  (1.28x), top-1 256 against 254 of 260 (bound 2x and one row).
- **Where the time was.** A Metal trace of the exact grouped arm during
  long-synthesis prefill (experiment `qwen4-cb1-trace-20261206`, unquotable)
  put about 95% of shader time in the grouped routed kernels (Q5_K phase 1
  48%, Q5_K phase 2 24%, Q6_K phase 2 20%), and the GPU idle 38% of the
  window. The phase timer's "cb1" figure does not separate this.
- **Readings, not verdicts** (experiment `qwen4-prefill-mma-ab-20261206`,
  long-synthesis, 64 slots, AC power, other sessions compiling: 1 clean
  pair of 6 and 0 of 6). Matrix-unit 44.1 to 45.3 tok/s against the exact
  grouped pair's 37.8 to 38.4 and the per-route pair's 40.7 to 41.2; every
  round favoured the matrix units; peak footprint unchanged. A quiet-host
  `tslab ab` (`qwen4_prefill_mma`) decides whether it becomes a default,
  which is the user's call.

## Batched hyper-connections and shared expert, and a Q8_0 matrix-unit GEMM (2026-12-06)

A dispatch profile of the matrix-unit grouped arm under
`TURBOSPARK_BATCHED_GEMV=1` (`TURBOSPARK_DISPATCH_PROFILE=1`, a 12,000
character messages file, dirty host) left about 240 one-row Q8_0 GEMVs per
token in cb1 (the two hyper-connections' three projections per layer, 4.6
ms per token) and 120 in the routed cb (the shared expert, 3.0 ms), beside a
scalar `dequant_q8_0_gemm_wide` at 4.1 ms per token over only 12 dispatches.

- **Exact, under `TURBOSPARK_BATCHED_GEMV=1`.** `attn_hc` and `mlp_hc` run
  their down, up and inject projections once over the micro-batch
  (`hc::encode_hyper_connection_rows`); the grouped norm and `hc_mix` stay
  one dispatch per row, because the norm reads its weight at the global
  element index. Under `TURBOSPARK_ROUTED_BATCH=1` the shared expert's gate,
  up, down and gate-logit projections run once per sub-batch. Both use
  `encode_gemm_any`, bit-exact against the GEMVs. Gates:
  `real_forward_qwen4_chunked.rs` and `real_forward_qwen4_kv_quant.rs`
  (byte-identical to sequential at chunk spans 1 to 19, two mutants caught)
  and the real-install gate `qwen4exp_grouped_prefill_gate.rs`, which now
  includes a grouped plus batched-GEMV arm at 16 and 64 slots.
- **`TURBOSPARK_QWEN4_PREFILL_Q8_MMA=1`: a negative finding.** A Q8_0 GEMM
  on `simdgroup_matrix` (`dequant_q8_0_gemm_mma`, 8 weight rows by 8 tokens,
  scaled per 32-wide block) for every Q8_0 GEMM above. Its GPU test holds it
  within 2e-3 of each row's max and width-independent bit for bit, but on the
  real install it fails the KL gate on top-1 (250 against the floor's 254,
  slack 1; median 1.12x, p90 1.58x) and is 16% slower than the scalar GEMM
  it replaces. It stages each block through threadgroup memory behind two
  barriers. Kept opt-in, refused without the batched GEMV, for kernel work;
  not a speedup.
- **Readings** (finding `qwen4exp.35b-a3b-prefill-mma-2026-12-06`, sweep
  `prefill_mma`, medium-review, 64 slots, AC power, 3 clean pairs per
  candidate while other sessions compiled, no null floor). The shipped
  default route reads 35.8 to 37.0 tok/s. The exact arm (routed batch,
  grouped pair, batched GEMV) reads 63.5 to 73.5, about 2x, bit-identical to
  sequential prefill. The matrix-unit routed pair on top wins +34.4% (CI
  +33.1% to +39.7%, 81.6 to 101.3 tok/s). The Q8_0 GEMM loses 15.9%, and
  both together win only +7.8%. An earlier A/B of the grouped arm with and
  without the batched GEMV read +56% on one clean pair (every round
  favoured it). Peak footprint unchanged in every arm.
- **The exact arm is the default (2026-12-06, user decision).** With
  `TURBOSPARK_ROUTED_BATCH`, `TURBOSPARK_QWEN4_GROUPED_MOE` and
  `TURBOSPARK_BATCHED_GEMV` unset, a qwen4_exp prefill takes the batched
  routed half and the batched cb1 wherever they qualify, and the grouped
  pair where every routed layer is K-quant
  (`RealForwardRunner::qwen4_prefill_arms`). Where one does not qualify
  (mapped residency, the pilot probe, a bank or wide experiment, a tapped
  run, an image prompt for the batched cb1) the default falls back to the
  per-token arm instead of refusing; an explicit `=1` still refuses. `=0`
  opts out of each. The evidence is one install and one prompt on a busy
  host with no null floor, all three bit-identical to the sequential walk
  (`qwen4exp_grouped_prefill_gate.rs` now also runs the default, and
  `real_forward_qwen4_chunked.rs` pins the default and the forced per-token
  arm on the INT4-affine fixture). Not a lab verdict: re-run on a quiet
  host.
- **The matrix-unit grouped pair is the default too (2026-12-06, user
  decision: any speedup counts).** With `TURBOSPARK_QWEN4_PREFILL_MMA`
  unset it runs wherever the grouped pair runs, so the shipped qwen4_exp
  prefill on an all-K-quant install is KL-bounded, not bit-identical to the
  sequential walk. Evidence: +34.4% over the exact arm (sweep above) and
  the real-install KL gate, now with a test for the default combination
  (MMA pair over the exact batched cb1). `=0` restores the exact pair; the
  exact-arm gates pin it off. The default is not a lab verdict: no null
  floor and a busy host.
- **Read-ahead.** `TURBOSPARK_ROUTED_BATCH_OVERLAP` already ran on this
  path (bit-exact, `real_forward_qwen4_chunked.rs`); the `routed_batch_overlap`
  knob now lists qwen4exp. Not yet measured here: at 93% expert hit rate the
  35B install has little read to hide.

## Where the default prefill spends its time (2026-12-06)

Profile of the default arms on the 35B-A3B UD-Q4_K_XL install
(medium-review, 64 slots, 2 clean runs, 65.4 tok/s; experiment
`qwen4-prefill-default-profile-20261206`), per prompt token: routed GPU
6.06 ms, cb1 GPU 4.06 ms, expert `pread` 3.53 ms at a 69% prefill hit
rate; everything else under 1 ms.

- **More slots do not help.** An ad hoc sweep
  (`qwen4-prefill-slots-overlap-20261206`, finding
  `qwen4exp.35b-a3b-prefill-default-profile-2026-12-06`) read 128 slots
  and auto as noise against 64 (-0.01% and +0.34%). The routed half is
  compute-bound: about 0.7 ms of expert weight reads per token against
  6 ms of GPU.
- **A wider micro-batch is not expected to pay on the exact path.**
  Routed sub-batches are capped at the slot count
  (`moe_batch.rs`, `cap`), so at 64 slots 64 rows would split into about
  four 16-row sub-batches, and `encode_gemm_any` tiles at 16 rows. Not
  implemented, on this arithmetic.
- **`TURBOSPARK_ROUTED_BATCH_OVERLAP` did not engage.** Both overlap arms
  ran without the engagement line. The likely cause, not verified: at 64
  slots a 16-row micro-batch rarely splits (the grouped gate counts 1,235
  grouped sub-batches at 64 slots against 7,620 at 16), so there is seldom
  an in-flight sub-batch to read behind.
- What is left is the routed pair's arithmetic (`TURBOSPARK_QWEN4_PREFILL_MMA`,
  KL-bounded, +34%, opt-in) and cb1's per-token work (GDN, attention,
  hyper-connection norms and mixes, routers).

## Weight layout for the matrix-unit expert pair (2026-12-22)

Storing INT4 weights in strips sped up the dense 27B's verify tile
(`docs/SPLASH_KERNELS.md`). This prices the same idea for the K-quant expert
pair, kernel only, with `tslab kernel --bench moe_kquant`. Time over the
`TURBOSPARK_QWEN4_PREFILL_MMA` pair as it was then, reading weights a byte at
a time, lowest to highest median over
3, 16 and 64 tokens and three route sources:

| Arm | Q4_K, Q5_K down | Q5_K, Q6_K down | Q4_K, Q6_K down |
|---|---|---|---|
| Today's layout, 16-byte loads | 0.86 to 0.94 | 0.79 to 0.84 | 0.87 to 0.91 |
| Blocks regrouped by 8 rows | 0.99 to 1.05 | 0.99 to 1.04 | 0.99 to 1.03 |
| 8-row strips, scales unpacked | 0.81 to 0.85 | 0.76 to 0.82 | 0.82 to 0.87 |
| Byte loads, weights cached | 0.84 to 0.93 | 0.89 to 0.95 | 0.87 to 0.95 |

- **Block order is not the cost.** Regrouping whole blocks changes nothing,
  and keeping the weights in cache saves about 8%. The pair spends its time
  decoding, not waiting for memory.
- **Wide loads get most of the gain with no new format.** A lane
  needs 16 consecutive codes, and reading them together gives the same output
  bits as reading them one byte at a time.
- **Strips are not worth a format on this evidence.** They take a further 2 to
  12% off the wide-load arm (medians 4 to 8%), under the 10% bar set
  beforehand, and need a new install format or a rearrangement at every
  expert read.
- **Expect about 3% more prefill from wide loads, as an estimate.** The
  matrix-unit pair's +34% leaves roughly 2.2 ms of expert GPU time in an
  11.4 ms token, and the arm removes about 15% of that. No install was
  available, so nothing was timed end to end.
- **Conditions.** M4 Max, battery power, other processes running, so every
  record is dirty (experiment `qwen4-kquant-layout-20261222`). Ratios are
  paired within a round. The routes are two Qwen 3.6 captures and a uniform
  model; Qwen4's own routing was not captured.

**Wide loads are the engine's read since 2026-12-22**, in prefill and in the
matrix-unit MTP verify (`gmm_load16`, `moe_prefill_grouped_gguf.metal`), with no
switch because no output bit moves. They use 2-byte loads, since 2-byte alignment
is all the blob offsets promise. The old read stays in the bench as `mma_bytes`,
which fails if its bits differ from the engine's. A second run after the change
(experiment `qwen4-kquant-wide-load-20261222b`, 12 rounds) read the byte loads at
1.10 to 1.39 times the engine's kernel in all 12 cases. The host was compiling and
serving another model, so that confirms the direction, not the size. The KL and
quality gates were not rerun: they need an install, and the bits are the same.

## UD-Q4_K_XL repinned to `85a51187` (2026-12-06)

The catalog's `qwen4-35b-a3b-q4kxl` pinned `0813a7b7`, which the Hub no
longer serves (404), so `turbospark pull qwen4-35b-a3b-q4kxl` failed. The row
now pins `85a51187`, the revision every other unsloth GGUF row already uses.
Same files: both shards at `85a51187` total 36,239,364,384 bytes, the row's
`download_bytes`. Same model: the quality gate on the new install with
`TURBOSPARK_ATTN_DECODE_KERNEL=barrier` reproduces the 2026-12-03 readings
exactly (perplexity 5.5412, greedy `209a18b8...`, sampled `2e485a49...`).

With the default attention the same gate reads perplexity 5.6292, greedy
`094c0121...`, sampled `50ca196e...`. The difference is `709810f8`, which
gave this family's group of 12 the GQA-shared decode attention as two
sub-groups of 6 on 2026-12-04, after the readings above. That is a +1.6%
reference-answer perplexity on this install, recorded here as a reading;
whether it changes the family's attention default is a separate decision.

## UD-Q4_K_XL memory oracle readings (2026-12-10)

`qwen4_35b_a3b_memory_oracle` on the grafted install
(`qwen4-35b-a3b-q4kxl-mtp.gturbo`; the oracle opens the trunk plain, and the
trunk is the `qwen4-35b-a3b-q4kxl` bytes), tree at `99b9be2a`, release,
Apple M4 Max, AC, 3.9 GB of swap in use, 2,048 context, 16 expert slots,
`short-explanation` and `medium-review`. Two fresh processes, both passing,
every case stopping `endOfTurn`:

| Reading | Session peak | short-explanation | medium-review | Replay growth |
| --- | --- | --- | --- | --- |
| 1 | 1,712 MiB | 25.207 tok/s | 24.002 tok/s | +0.00 MiB |
| 2 | 1,712 MiB | 26.355 tok/s | 24.002 tok/s | +0.52 MiB |

These are readings, not a frozen chip row: `BASELINES` in the oracle is
still empty, so the 12,000 MiB ceiling is the loose unknown-chip bound and
tok/s is not asserted. The catalog row `qwen4-35b-a3b-q4kxl` carries them as
its `measured` row for `turbospark-model recommend`. The default open
differs: auto slots (128 wired here) peak at about 10.8 GB plain and 11.4 GB
with the MTP head (re-run above).
