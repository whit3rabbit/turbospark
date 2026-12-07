# Qwen4Exp vision: Phase 0

Facts about the `qwen4_exp` vision tower read off the real checkpoint and the
two references, before any code. Implementation notes live in
[VISION.md](VISION.md). This page only records what the checkpoint says and
what that decides.

Read on 2026-11-01. No weights were downloaded: the evidence is `config.json`,
`preprocessor_config.json`, `tokenizer_config.json`, `chat_template.jinja`,
`model.safetensors.index.json`, and the safetensors header of shard 1 (an
8-byte length read plus a 60,945-byte header range read).

| what | where | revision |
| --- | --- | --- |
| checkpoint | `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit` (catalog `qwen4-reap288`) | `668f31bcc56bf9400e64c9463445eee47597c2d9` |
| its source | `Qwen/Qwen3.8-Flash-Next` (from `config.json` `mererun_conversion`) | `f5d08274bafd880402bd16f5e3e6c514136ec06c` |
| trunk reference | `transformers` `models/qwen4_exp/modular_qwen4_exp.py` (local uv cache) | the copy `docs/QWEN4_PHASE0.md` read |
| flow reference | `mlx-vlm` `models/qwen4_exp/` (local uv cache) | same |

The Swift GGUF tiers ship their tower as a separate 0.91 GB BF16 mmproj
(`docs/QWEN4_EXP.md`). That is a GGUF intake question and is out of scope
here.

## 1. The tower is the Qwen3.8 dense tower, but QUANTIZED

`vision_config` is field for field the `qwen3_5` tower except the output
width: depth 27, hidden 1152, 16 heads (head_dim 72), intermediate 4304,
patch 16, temporal 2, merge 2, 2304 position rows (48x48),
`gelu_pytorch_tanh`, `deepstack_visual_indexes: []`, and
`out_hidden_size: 2560`, which equals the trunk's `hidden_size`. The merger
input is `1152 * 4 = 4608`.

The tensors live under `vision_tower.` (MLX spelling), all 501 of them in
shard 1, 448,092,512 bytes. That is the 333-name inventory of the Qwen3.8
tower plus 168 `.scales`/`.biases` companions, because **this conversion
quantized the tower**. The config's `quantization` block (4 bits, group 64)
has no vision override, and mlx-vlm's `quant_predicate` returns `True` for
every path outside the PLE shards and router gates, so every vision module
whose input width divides by 64 was quantized:

| tensor | dtype | stored shape | logical shape |
| --- | --- | --- | --- |
| `blocks.N.attn.qkv.weight` | U32 + BF16 scales/biases `[3456, 18]` | `[3456, 144]` | `[3456, 1152]` |
| `blocks.N.attn.proj.weight` | U32 + `[1152, 18]` | `[1152, 144]` | `[1152, 1152]` |
| `blocks.N.mlp.linear_fc1.weight` | U32 + `[4304, 18]` | `[4304, 144]` | `[4304, 1152]` |
| `blocks.N.mlp.linear_fc2.weight` | BF16 | `[1152, 4304]` | same (4304 is not a multiple of 64) |
| `merger.linear_fc1.weight` | U32 + `[4608, 72]` | `[4608, 576]` | `[4608, 4608]` |
| `merger.linear_fc2.weight` | U32 + `[2560, 72]` | `[2560, 576]` | `[2560, 4608]` |
| `pos_embed.weight` | U32 + `[2304, 18]` | `[2304, 144]` | `[2304, 1152]` |
| `patch_embed.proj.weight` | BF16 | `[1152, 2, 16, 16, 3]` | same, rank 5 as on Qwen3.8 |
| every bias and norm | BF16 | rank 1 | same |

Consequences:

- The current vision writer cannot ingest this. It refuses `U32` and would
  record the packed shape. The repack must dequantize the affine planes to
  FP16 (`w = q * scale + bias`, nibble `i` at bit `4 * (i % 8)` of word
  `i / 8`, the layout `compute::dequantize_int4_affine` already reads). The
  runtime tower is FP16 end to end and gains no kernel.
- Bits and group come from the checkpoint's `quantization` block, not from
  the shapes: `[N, 144]` words with 18 groups is both 4 bits at group 64
  (1152 wide) and 8 bits at group 32 (576 wide).
- The reference this install must match is a 4-bit tower. mlx-vlm runs the
  quantized planes, so a dequantized FP16 tower is the same function up to
  FP16 rounding. The Qwen3.8 parity numbers in `VISION.md` were measured on
  a BF16 tower and do not transfer.
- At FP16 the dequantized tower is about 0.86 GiB, 27 blocks of about
  30.5 MiB streamed two at a time, the same residency as Qwen3.8.

## 2. Image tokens and markers

| id | token |
| --- | --- |
| 248053 | `<\|vision_start\|>` |
| 248054 | `<\|vision_end\|>` |
| 248055 | `<\|vision_pad\|>` |
| 248056 | `<\|image_pad\|>` (`image_token_id`) |
| 248057 | `<\|video_pad\|>` (`video_token_id`) |

The template emits `<|vision_start|><|image_pad|><|vision_end|>` per image,
the `qwen3_5` form. The processor is `Qwen3VLProcessor` with
`Qwen2VLImageProcessorFast`, `image_mean = image_std = [0.5, 0.5, 0.5]`, and
`size {shortest_edge: 65536, longest_edge: 16777216}`, identical to
`docs/VISION_PHASE0.md` item 4. `crates/vision-io` needs no change.

## 3. mRoPE

`text_config.rope_parameters` is `mrope_interleaved: true`,
`mrope_section: [11, 11, 10]`, partial factor 0.25 at head_dim 256, so
rotary_dim 64, theta 1e7. That is the Qwen3.8 dense layout, so
`encode_rope_mrope_interleaved` applies unchanged. The positions come from
the inherited `compute_3d_position_ids` (the `get_rope_index` walk), so
`turbospark_vision_io::mrope_position_triples` and `rope_delta` apply as on
Qwen3.8.

GDN layers take no position. Only the 12 QSA layers rotate, and in two
places:

1. **Attention q and k**, at the triple. The same seam as
   `families/qwen/attn.rs`.
2. **The QSA indexer.** `Qwen4ExpTextModel.forward` keeps the FULL 3-D
   position history (`indexer_cache.indexer_position_ids`) and every
   indexer rotates its pooled block keys at `full_cos[group_starts]`, the
   block's FIRST token, and its query at the current token's triple. So
   above the budget a pooled block that starts on an image token must be
   rotated by that token's triple, not by its index.

The port's indexer rotates pooled keys inside
`gpu::encode_qsa_advance_blocks` at a scalar position. Those pooled keys are
read only when selection runs (`complete_blocks > index_top_k`, i.e.
`visible > 2051` on this checkpoint). Below that the dense kernel runs and
the indexer's ropes are never consumed.

Decision: an image prompt is refused
on a Qwen4Exp runner whose context can cross the budget, unless
`TURBOSPARK_QSA_FORCE_DENSE=1` keeps selection off. The catalog row already
caps the window at 2048. A triple-aware pooled rope is the follow-up that
would lift this.

## 4. PLE at image positions

Both references hash the RAW `input_ids`, not the spliced embeddings:

- transformers: `Qwen4ExpModel.forward` sets `ple_input_ids = input_ids`
  BEFORE `masked_scatter` splices the image rows into `inputs_embeds`, then
  calls the language model with `input_ids=None` and that `ple_input_ids`.
- mlx-vlm: the language model passes its `inputs` ids to
  `layer.ple.ple_embedding` alongside `inputs_embeds`.

So at an image position the n-gram hash sees `image_token_id` (248056)
repeated, the PLE table rows are looked up for those placeholder n-grams,
and the PLE query reads the residual, which now carries the tower row. The
port's PLE path already hashes the token id the producer was handed, so the
blit must replace the embedding lookup ONLY and leave the id flowing to PLE.
Feeding the tower row's argmax or skipping PLE at image positions would both
be fluent and wrong.

## 5. The embedding blit

`hidden = embed_tokens(ids).repeat(1, 1, hc_count)`, and the image splice
happens on `inputs_embeds` before that repeat. So the tower row (2560 wide)
is tiled `hc_count` (4) times into the 10240-wide residual, replacing the
tiled lookup. The trunk's `hidden_size` is the row width, which is what
`set_prompt_vision` already validates against.

## 6. What is refused

- Speculation with an image. Qwen4Exp has no rollback (`checkpoint()`
  asserts), the MTP head is not ingested for this family, and the DFlash2
  drafter is gated to `QwenGdnDense`. No speculative path can attach today.
- Context past the QSA budget with an image (item 3).
- Video. Same boundary as every other tower here.

## 7. Real-model gates, 2026-11-01

Run on the text-only `qwen4-reap288` install (on an external drive) with a
sidecar from `turbospark-model pull-vision --repo
sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit@668f31bc...`, 856.7 MiB. The pull
range-read only the tower tensors of shard 1. M4 Max, AC power.

**CLI.** A 448x448 test image (red circle left, blue square right),
`--messages-file` plus `--image`, greedy, `--max-context 2048`:

| arm | output |
| --- | --- |
| image | "The image shows a red circle and a blue square side by side." |
| same prompt, no image | "Since no image was provided, I cannot describe it ..." |

The prompt carried 196 merged image tokens (224 total). Speculation reported
the vision refusal by name, as designed.

**Stage 2, tower parity** (`vision_tower_parity.rs`, sidecar arm), against
mlx-vlm's `qwen3_vl` tower (the class `qwen4_exp` subclasses) on the same
784 patch rows. The probe dequantizes the packed planes with `mx.dequantize`
and narrows to FP16, as the repack does:

| stage | cosine |
| --- | --- |
| patch_embed | 0.99999995 |
| block_0 | 0.99999969 |
| block_26 | 0.99994975 |
| merger | 0.99993336 |

The reference's own FP16-vs-FP32 merger cosine on this tower and page is
0.999947 (`--mode activation`). So the port sits at the same order as the
reference's storage floor, slightly below it. That is far from the 0.6 to 0.8
the known structural mutations read (`VISION.md`). This tower's floor is
looser than Qwen3.8's 0.999993, and the 4-bit weights are the likely reason.
That cause is not measured.

**The matrix-unit tower kernels (PR 242) apply unchanged.** After merging
main, the same parity arm with `TURBOSPARK_VISION_MMA=0
TURBOSPARK_VISION_ATTN_MMA=0` against the defaults, interleaved, three reps
each (AC power, load average about 8 from other sessions, so a dirty host):
the whole test process took 1.69-1.70 s on the scalar kernels and
0.61-0.63 s on the MMA kernels at 784 patches. The 1.08 s gap is tower
time. The trunk open and comparison are identical in both arms. The MMA
merger cosine is 0.99993024 against 0.99993336 scalar, both above the bar.

End to end, the tower is about 1 s of a 78 s prefill. The rest is the
trunk streaming experts off the external drive (2.5 s of user CPU in a 105 s
run). `TURBOSPARK_ROUTED_BATCH=1` keeps image prompts byte-identical (the
synthetic gate passes under it, and the real answer is unchanged) but moved
prefill only from 77.9 s to 75.6 s, within noise on this host.

**tslab `vision_encode` on the same sidecar** (tslab built from `e9ade6ac`,
median of 3 warm reps, interleaved, ledgers `qwen4exp-vision-mma` and
`qwen4exp-vision-scalar`, three of four runs DIRTY): the tower takes 0.26 to
0.30 s at 1,280 patches, 1.5 to 1.9 s at 5,120 and 4.0 to 5.2 s at 9,216 on
the MMA kernels, against 2.6, 24 to 26 and 81 to 84 s on the scalar ones.
Block reads stay at 42 to 68 ms per page. Peak footprint with the trunk
open at a 512-token context is about 3.0 GiB. Details in
`docs/SPEEDUP_PLAYBOOK.md`, "Vision tower".

## 8. Open after this page

- Stage 4 logit parity against mlx-vlm. It needs the full checkpoint loaded
  in mlx-vlm.
- A combined install and a server run.
- Triple-aware pooled block rope in the QSA indexer, to lift item 3's
  refusal.

## 9. Qwen4-35B-A3B (`qwen4_moe`), 2026-12-06

Read off `mlx-community/Qwen4-35B-A3B-4bit` @
`8f55c0174eea7d6ee46ccaefdc1b59b219800209` (config, index, and the
safetensors headers of shards 6 and 7) and `Qwen/Qwen4-35B-A3B` @
`849378c8db0d4537b7c6731738147378729d8920` (index and the header of shard
31). Reference: mlx-vlm `e46fb77e`, where `qwen4_moe` reuses the
`qwen4_exp` model and tower classes and `qwen4_exp.VisionModel` is still a
bare subclass of the Qwen3-VL tower.

- **Same tower, narrower output.** `vision_config` matches item 1 except
  `out_hidden_size: 2048`, the trunk's `hidden_size`. Token ids and the
  processor are item 2's. `mrope_section [11, 11, 10]`, interleaved, partial
  0.25, theta 1e7, as item 3.
- **Not quantized.** All 333 tensors are BF16 (shards 6 and 7), so no
  dequantization runs. The 4-bit group-64 quant block has no vision entries.
- **Nested prefix.** The tower is `model.vision_tower.*`. The combined walk's
  qwen4 rename already moved it to `vision_tower.`. `pull-vision` did not
  fetch it until it took the same rename.
- **Flattened patch embedding.** `patch_embed.proj.weight` is
  `[1152, 1536]`, not rank 5. Its bytes equal the HF original
  (`[1152, 3, 2, 16, 16]`, PyTorch Conv3d) reshaped, so the columns are in
  `(C, T, P_h, P_w)` order. Checked by fetching both tensors and comparing
  every permutation: only `(C, T, H, W)` matches, exactly. Copied verbatim
  it would load and produce fluent, wrong embeddings, because the runtime
  reads `(T, P_h, P_w, C)` columns. The reader now permutes the flattened and
  the PyTorch rank-5 forms into that order and refuses any other shape
  (`channels_last_patch_embed`).

Routes after this change: `turbospark-model pull-vision --repo
mlx-community/Qwen4-35B-A3B-4bit@8f55c017...` pairs a sidecar with any
`qwen4exp` install of hidden 2048 (the GGUF rows and the `-text` MLX row),
and a `--repo` pull of that repository keeps the tower as a combined
install. No catalog row requests the tower yet. The QSA-budget refusal of
item 3 applies unchanged.

**Real-model check, 2026-12-06.** M4 Max, AC power, a quiet host (load
about 2.3). The sidecar pull wrote 852 MiB (`pairsWith qwen4exp, 2048`).
Trunk: the `qwen4-35b-a3b-q4kxl` GGUF install. `turbospark-check
--messages-file`, greedy (temperature 0.0001, top-k 1), `--max-context
2048`, `--speculative off`, on a 448x448 page with a red circle on the left
and a blue square on the right:

| arm | output |
| --- | --- |
| sidecar, "Describe this image in one sentence." | "a red circle and a blue square are on a white background ." |
| no image, same prompt | an invented cafe scene ("A young woman with long dark hair ...") |
| sidecar, "What shape is on the left ... What is on the right?" | left: red circle; right: blue square |
| mutant sidecar (patch embedding copied verbatim), both prompts | shapes and sides right, color lost: "dark gray" circle with "pixelated" rainbow edges, "dark gray" square |

The mutant row is the failure `channels_last_patch_embed` exists to prevent,
seen on the real weights: fluent, plausible, and wrong. The image prompt
prefilled 228 tokens in 8.5 s, with an 11.6 GB peak footprint against 11.3 GB
text-only.

Not run: tower parity against a reference, stage 4 logit parity, a combined
install, the MLX `-text` trunk, or the server.
