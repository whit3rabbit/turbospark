# turbospark-repack

Checkpoint intake and `.gturbo` writing.

## Read first

- [Detailed module guide](../../.claude/docs/modules/repack.md)
- [GTurbo format](../../docs/GTURBO.md)
- [Catalog contract](../../docs/MODELS.md)
- [Flint intake](../../docs/FLINT.md)
- [LoRA merge at install](../../docs/LORA_MERGE.md)
- [Inkling 2 facts](../../docs/INKLING2_PHASE0.md)
- [Diagnostics](../../.claude/docs/diagnostics.md)

## Rules

- Keep `#![forbid(unsafe_code)]`.
- Probe config, architecture, tensor names, block types, tokenizer sidecars,
  and published file lists before streaming weights.
- Stream checkpoints layer or tensor at a time. Do not require the full source
  artifact on disk.
- Keep GGUF and safetensors mappings explicit. A header parse or synthetic
  fixture proves intake structure, not runnable model parity.
- Preserve tensor layout and quantization metadata. Independent decoder or
  real-install checks are required before publishing a new path.
- Update both writers when a multimodal or vision component is present. A
  headless install can compile and still be invalid for the advertised model.
- A streamed install is built in `.<name>.staging.<pid>.<n>/install` and holds
  a file lock beside it (`gemma4_checkpoint/staging.rs`). The next install of
  the same name removes a directory only if it is marked and the lock is free.
  Never decide from the pid, never sweep from a listing path, and never drop
  the lock before the directory is gone or published. Directories without the
  marker (0.18.0 and earlier) are left alone: nothing in them shows whether
  their writer is alive. A family that adds files of its own writes them in the
  `finish` step of `write_gemma4_install_streamed_then`, never after publish.
- MLX mxfp4 and GGUF MXFP4 hold the same values in a different nibble order.
  MLX packs adjacent elements per byte; GGUF pairs element `j` with `j + 16`
  and folds the exponent into a 17-byte block. `gemma4_checkpoint/mlx_mxfp4.rs` re-blocks.
  Reading one as the other gives a correctly scaled permutation that
  correlates well and is wrong. Exponent byte 255 is NaN in MLX and finite
  in ggml, so it is refused rather than copied.
- Flint intake canonicalizes at the door. `canonicalize_flint_header` renames
  the MLX namespace and relabels U8-packed affine weights as U32, refusing a
  U8 tensor that is not an affine weight. The raw BF16 router is force
  quantized to INT8, the INT8 embedding is declared under the INT4 default,
  and the `softmax_offset` sinks are resident. `parse_flint_config` refuses
  what the decode flow does not implement instead of installing it.
- Every flint install carries a fixed 2^6 SwiGLU up/down rebalance
  (`flint_rebalance.rs`): every `up_proj`'s scales and biases are divided by
  2^6 and the matching down side multiplied, on the dense lead, the shared
  expert, and every routed expert. It is part of install correctness, not an
  optimization. `up` and `down` are linear so the composed result is
  unchanged, the gate is untouched because silu is not linear, and without
  the shift `silu(gate) * up` overflows FP16 and NaNs the stream on ordinary
  prompts.
- The rebalance shifts BF16 exponent fields, so it is exact and invertible
  bit for bit; a value whose shifted exponent would leave range is left
  unchanged and counted, never wrapped. `flint_rebalance.json` records the
  install's net shift (absent means zero). The writer records it at install
  time; `rebalance_install_in_place`, driven by the `flint_rebalance`
  example, migrates an older install in place, and the example refuses a
  second application or an undo of an unshifted install.
- Quantize-on-install (`quantize_on_install.rs`) rewrites the SOURCE, not a
  writer: a BF16 checkpoint is served to the walk as the checkpoint
  `mlx_lm.convert` would publish, so both writers, MTP and vision need no
  change. Quantize with `compute::quant_mlx`, never `quantize_int4_affine`:
  MLX snaps the scale to the larger-magnitude edge and the two differ in
  bytes. Byte parity against the published mlx-community `-bf16`/`-4bit`
  pair is the gate (`tests/mlx_quantize_parity_network.rs`), not
  correlation, which the wrong quantizer also passes.
- Quantize-on-install admits `qwen2` and `qwen3_vl` on inference only: their
  norms are assumed plain `x * w` in both HF and MLX (no shift, from the
  runtime's `encode_rms_norm_bf16w`), and nobody has diffed HF bytes against a
  published conversion. Treat it as unproven until a `*_parity_network` test
  exists for each. A Qwen2 text-only checkpoint spells the trunk `model.*` in
  both layouts, so `canonicalize_for_family` must not run the qwen35 prefix
  map on it (it would rename a bare `lm_head.` and the later
  `canonicalize_qwen2_header` refuses the file as mixed).
- LoRA merge (`lora_merge.rs`) is a source layer like quantize-on-install and
  must be stacked BEFORE `quantize_on_install_shards`, so the quantizer sees
  merged weights. Anything it cannot merge exactly (DoRA, rank or alpha
  patterns, trained bias, extra saved modules, an init that changed the base
  such as PiSSA) is refused by name, never partially merged.
- Gemma 3 GGUF (`gemma3`, 1B only) is installed by VALUE conventions, read off
  real bytes (`tests/gemma3_gguf_network.rs`): llama.cpp adds 1 to EVERY
  `*norm.weight` (per-layer, q/k and the final norm), so the walk subtracts it
  (exact against a bf16 copy) and the flow uses the centered kernels; q/k rows
  are NOT permuted. The 5:1 mask, the local rope base 10000 and the attention
  scale are not in the file and are fixed in `gemma3_1b()` and guarded in
  `gguf_config` (rope scaling, `key_length != 256`, epsilon and MoE keys are
  refused). Q5_0 matrices dequantize to BF16 (`gemma3_tensor_is_transcoded`,
  manifest slot written raw BF16). MLX `gemma3_text` is refused, not mapped.
- The V-head column reorder on a GDN `ssm_out` refuses a block wider than a
  head. Any new walk-side refusal that can be decided from the header gets a
  `pub fn` the catalog probe also calls (`gguf_v_head_block_split`,
  `qwen4exp_tensor_is_transcoded`), or the probe says RUNNABLE for a file the
  install refuses.
- Plain dense `qwen3` has a safetensors door (`parse_qwen3_config`,
  `write_qwen3_dense_install_streamed`, the `qwen3` row of `SUPPORTED_HF`) for
  pre-quantized MLX repos (`mlx-community/Qwen3-4B-4bit`) and, through
  quantize-on-install, the unquantized `Qwen/Qwen3-4B`. `head_dim` is
  required (4B: 128, not 2560/32). Quantize-on-install IS admitted
  (`family_admits_quantize_on_install`), gated by
  `tests/qwen3_quantize_parity_local.rs` (ignored, reads local dirs from
  `TS_QWEN3_BF16_DIR` / `TS_QWEN3_Q4_DIR` and never downloads, and the
  original local copies were deleted, so running it needs both public repos
  downloaded again at the revisions below) on
  `Qwen/Qwen3-4B` @ 1cfa9a7208912126459214e8b04321603b3df60c against
  `mlx-community/Qwen3-4B-4bit` @ 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
  (LFS sha256 checked). Read off the bytes: `embed_tokens` IS quantized (tied
  head, no `lm_head`); all 253 linear matrices are quantized; the 145 other
  tensors (the layer and final RMSNorms, `q_norm`, `k_norm`) are BF16 and
  byte-identical to HF, so NO norm shift (`shifts_norms` false); every bias
  plane and every raw tensor matches through the real view. The published
  file was made by the CPU `mx.quantize` kernel: its weight and scale planes
  equal `Rounding::HalfEven` with 0 differing rows over all 253 matrices. The
  install (Metal tie rule, `HalfAway`) therefore differs from that file in
  exactly 7,522,753 bytes of `model_weights.bin` (0.35 percent of the weight
  and scale bytes, exact ties only) and nowhere else (same size and layout,
  manifest differs in the weights sha256 and `modelID`). A pre-quantized pull
  of the same published repo and a quantize-on-install pull of the bf16 repo
  agreed token for token on 5 of 6 greedy chat prompts, diverging late in
  the sixth (a near-tie). The family has no measured default beyond its GGUF
  one: Steel, GQA decode and the other measured defaults are NOT granted, and
  no memory oracle, quality gate or paired performance run exists for a
  qwen3 safetensors install. The parser fixture is reconstructed from
  published values, not downloaded.
- Muse Glimmer GGUF (`muse-glimmer`) is installed by VALUE conventions, not a
  plain name map, and each was read off real bytes (`tests/muse_gguf_network.rs`):
  the converter adds 1 to every `*layernorm.weight` (the four per-layer norms,
  not the final one), so the walk subtracts it again; q/k rows are permuted for
  ggml's interleaved RoPE, undone by the `llama` un-permute; and `attn_q_norm`
  (the constant `qk_scale_factor`, 3.87) and `attn_k_norm` (ones) are
  synthesized, so they are verified by value and dropped, never carried. The
  file's `rope.freq_base` is the SLIDING base: the full layers have NO RoPE
  (`full_rope_theta` 0), and `sliding_window_pattern` is a bool array (true =
  slides) or, in `unsloth`'s file, the period with the full layer last.
  A missed `-1` or a missed un-permute gives fluent wrong output.
- Quantize-on-install for the Qwen MoE (`qwen3_5_moe`) reads the FUSED HF
  experts (`experts.gate_up_proj [E, 2I, H]`, gate = first half, and
  `experts.down_proj`, no `.weight` suffix) and serves them as rank-3
  `switch_mlp.*` planes cut from one quantized fused matrix per layer
  (`Item::Expert`). `mlp.gate` and `shared_expert_gate` are written at 8-bit
  (declared through `QuantizedShard::bits_overrides`, which `stream.rs` merges
  into `Gemma4Quant`); the shared-expert projections stay at the default 4-bit
  (read off the published config, unlike the older INT8-shared-expert
  fixture). MoE is 4-bit only (`family_supports_bits`: routed kernels read 3-
  or 4-bit). The per-expert HF spelling is refused, not guessed. The real gate
  is `tests/mlx_quantize_parity_moe_network.rs` (ignored, ranged reads);
  holding one layer's fused gate_up in memory costs about 1.5 GiB.
- Quantize-on-install for Gemma 4 covers the DENSE text trunk of
  `gemma-4-31B-it` only (`quantize_refusal`). HF to MLX is the prefix rename
  `model.language_model.` to `language_model.model.` (towers lose their
  `model.`; the walk excludes them, so the install is text-only); layer
  names, norms and `layer_scalar` are byte-identical, so there is NO norm
  shift, and there are no per-tensor width overrides. Read off
  `tests/mlx_quantize_parity_gemma4_network.rs` (0 mismatches). The config
  parser ignores `hidden_size_per_layer_input` and `num_kv_shared_layers`, so
  E2B/E4B would install and decode wrongly: refuse them by config, never by
  hope. 26B-A4B (MoE) and the `gemma4_unified` 12B are refused too (12B's HF
  layout was not read).
- Quantize-on-install for Muse Glimmer reads `meta-models/Muse-Glimmer-30B`:
  the qwen35 prefix map (`model.language_model.` and a bare, untied `lm_head.`),
  and NO norm shift -- the four per-layer norms and the final norm are
  byte-identical to the MLX conversion (centered values stored as they are;
  `tests/mlx_quantize_parity_muse_network.rs`, 0 mismatches). The view DROPS
  the vision tensors in either spelling, so the install is text-only: the MLX
  conversion quantizes the three vision-adapter matrices and the combined
  reader expects that, and the HF tower layout was not read. Only
  `model_type muse_glimmer` is admitted (`quantize_refusal`).
- `mx.quantize` rounds exact ties differently per backend: Metal half away
  from zero, the CPU kernel half to even. `DeepSeek-V4-Pro-Qwen3.5-9B-4bit`
  is exact under `Rounding::HalfAway` and `Qwen3.6-35B-A3B-4bit` under
  `Rounding::HalfEven`; scales, biases and every non-tie code agree either
  way. Installs use `HalfAway`. Do not "fix" a one-code, ours-higher diff by
  changing the default: check which backend made the reference first.
- 2-bit quantize-on-install writes group 128 with F16 scales and biases (the
  walk requires F16 for 1- and 2-bit). `mx.quantize` stores companions in the
  input dtype, so byte parity with `mlx_lm.convert` holds only against a
  float16 conversion. A trunk matrix whose columns are not whole groups is
  refused, not served raw.
- An HF transformers export of `qwen3_5` stores trunk RMSNorms zero-centred.
  mlx-vlm adds 1 to `input_layernorm`, `post_attention_layernorm`, `q_norm`,
  `k_norm` and `model.norm`, and the runtime expects that. `linear_attn.norm`
  and `mtp.*` are NOT shifted. Missing the shift, or applying it twice, gives
  fluent wrong output, so the layout is decided by name prefix and refused
  when the layernorm mean disagrees with it.
- Flint expert blob files are numbered by position (layer minus the dense
  lead), not by checkpoint layer, because the lead's dense layers write no
  expert file. `manifest.json` and `packed_experts/layout.json` index them
  by position.

## Checks

```sh
cargo test -p turbospark-repack
cargo test -p turbospark-repack --test gguf_checkpoint_network --release -- --ignored --nocapture
cargo test -p turbospark-repack --test mlx_quantize_parity_network --release -- --ignored --nocapture
```

Run only the network target relevant to the changed intake path. Build the
flint synthetic install test with `--release`; the debug profile is far
slower on it.
