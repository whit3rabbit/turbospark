# GGUF Checkpoint Repack

## Overview
The GGUF repack walk: takes a parsed `GgufHeader` plus a `RangeSource` and produces a `.gturbo` install (resident weights, packed routed-expert layer files, manifest quant block). It classifies tensors into resident, routed, ignored, n-gram and rope-freqs sets, transcodes the resident set to the runtime's dtypes, and streams one expert layer at a time so a multi-GB checkpoint is never fully materialized. Source-convention fixes (V-head order, Llama rotary row order) and resume-by-provenance live here too.

## Interface
- `orchestrate_gguf_checkpoint` [mod.rs:orchestrate_gguf_checkpoint]: in-memory plan of a whole repack, returns `GgufRepackOutput`; fixture use only
- `write_gguf_install_streamed` [mod.rs:write_gguf_install_streamed]: streamed install write with no resume (no provenance)
- `write_gguf_install_streamed_resumable` [mod.rs:write_gguf_install_streamed_resumable]: streamed write that adopts leftover expert layers when provenance matches
- `ResumeProvenance` [resume.rs:ResumeProvenance]: repo + 40-hex commit + file identity; `new` returns `None` for non-hex commits
- `GgufRepackError` [types.rs:GgufRepackError]: Config/Header/Name/Download/Writer wrappers plus UnsupportedFamily, UnsupportedType, ShapeMismatch, MissingTensor, Manifest, Io
- `GgufRepackOutput` [types.rs:GgufRepackOutput]: arch, resident specs, layers, expert stride, ignored notes, lossy BF16 narrowing counts
- `dtype_tag_for_ggml_type` [types.rs:dtype_tag_for_ggml_type]: ggml type id to `.gturbo` resident dtype tag, `None` if unsupported
- `FUSED_GATE_FIRST` [types.rs:FUSED_GATE_FIRST]: fused `ffn_gate_up_exps` halves are gate then up
- `gguf_manifest_quant` [manifest.rs:gguf_manifest_quant]: builds the `manifest.json` `quant` object (five slots)
- `minimax_gguf_sizing` / `MiniMaxSizing` [sizing.rs:minimax_gguf_sizing]: header-only storage and KV sizing for MiniMax M2
- `verify_plan` / `zero_tail_pattern` [rope_freqs.rs:zero_tail_pattern]: pure check of the LFM3 and Gemma 4 `rope_freqs.weight` zero-tail encoding
- `qwen4exp_tensor_is_transcoded` [transcode.rs:qwen4exp_tensor_is_transcoded]: whether Qwen4Exp converts a resident tensor to BF16 (shared with catalog probe)
- `gguf_speculation` / `GgufSpeculation` [speculation.rs:gguf_speculation]: whether a dense `qwen35` file's install would speculate, from the header and `classify`, with the runtime gate's rules (`model_io::mtp_verify`); `None` for other families. Its per-tensor dtype prediction is held against the walk by `predicted_dtypes_match_the_walk`
- Internal: `plan::classify`, `expert_stride`, `plan_one_layer`, `plan_one_layer_shape`, `layer_file_bytes` [plan.rs]; `resident_entries`, `transcode_f32` [transcode.rs]; `apply_source_convention(_bytes)` [conventions.rs]; `write_gguf_ngram_table` [ngram.rs]
- Nemotron-H: resident Q4_0, Q5_0 and IQ4_NL matrices except the embedding are stored as Q8_0, same values (scale copied, integers widened); a type with no kernel is refused from the header [transcode.rs:nemotron_h_widens_to_q8_0] [transcode.rs:nemotron_h_type_refusal]

## Invariants
- `DeepseekV4Flash` is refused for GGUF repack [mod.rs:write_gguf_install_streamed_resumable]
- Blobs are numbered by position: the routed layers found must be exactly `ArchConfig::routed_layers()`, in order, else refused [mod.rs:write_gguf_install_streamed_resumable]
- Leftover `layer_NN.bin` is adopted only if provenance matches the stored record AND the file size equals the header-derived expected size [mod.rs:write_gguf_install_streamed_resumable] [plan.rs:layer_file_bytes]. On a provenance mismatch leftovers are deleted [resume.rs:prepare]; on a size mismatch with matching provenance the layer is rewritten, not deleted
- Only a full 40-hex commit counts as a source identity; a branch name yields `None` and no resume [resume.rs:ResumeProvenance::new]
- Blocks at or above `num_layers` (multi-token-prediction head) are never mapped into the trunk [plan.rs:head_block_index]. For dense `qwen35` only, block `num_layers` is ingested under `mtp.*` when it holds exactly the 15 mapped tensors, else it is ignored whole; deeper blocks and other families are ignored [plan.rs:classify] [gguf_names/qwen.rs:map_qwen_gdn_dense_mtp_head]
- The dense `qwen35` head's seven norms lose llama.cpp's `+1`; the trunk's keep it [conventions.rs:is_qwen_gdn_mtp_head_norm]
- Routed weight shapes must exactly match arch hidden/expert dims; rank-2 only for F32 bias roles [plan.rs:routed_body_dims]
- Header-derived byte sums use checked arithmetic; overflow is a refusal, not a wrapped stride [plan.rs:expert_stride] [plan.rs:per_expert_blob_bytes]
- Expert stride is the page-aligned max per-expert blob over all routed layers, known from the header alone [plan.rs:expert_stride]
- `logical_shape` panics when a dim exceeds `u32::MAX` rather than truncate [types.rs:logical_shape]
- LFM3 `rope_freqs.weight` is required, F32, and must be exactly 1.0 over the rotated pairs and >= 1e29 over the rest, checked before any byte is written [rope_freqs.rs:verify_plan]
- Gemma 4 `rope_freqs.weight` gets the same by-value check when present but is not required: its partial factor comes from the family baseline [rope_freqs.rs:verify_plan]
- MiniMax router and correction bias must be F32 and are kept FP32 raw; other families' F32 and F16 router tensors become INT8 affine, other F32 and F16 becomes BF16 (Qwen4Exp's F16 is always BF16) [plan.rs:classify] [transcode.rs:widen_f16] [transcode.rs:transcode_f32]
- V-head de-tiling (Qwen GDN families) and Llama q/k rotary row unpermute are applied to resident tensors; V/K head counts must divide evenly [conventions.rs:apply_source_convention] [conventions.rs:needs_rotary_unpermute]
- Qwen4Exp QSA indexer parts must be BF16 with exact shapes and are concatenated into one `index_qk_proj` entry [transcode.rs:resident_entries]
- The manifest quant block is checked by the loader's own rule from the header, before any weight is read, by the walk and the catalog probe [mod.rs:gguf_plan_refusal]
- Manifest slots for absent components fall back to the attention type; MiniMax router is raw FP32 [manifest.rs:gguf_manifest_quant]
- Qwen4Exp PLE table must be an inline row type `model_io::ngram_inline_row_type` lists (IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, BF16, F32), copied unchanged, with row/shard/hash-array lengths consistent, and the written header is re-read through the model-io loader [ngram.rs:write_gguf_ngram_table]

## Side Effects
- Writes the install dir via `StreamingGturboWriter`: `packed_experts/layer_NN.bin`, `layout.json`, resident `model_weights.bin`, manifest [mod.rs:write_gguf_install_streamed_resumable]
- Network/ranged reads of tensor bytes through `RangeSource` [types.rs:read_tensor]
- Writes and removes `.resume-provenance.json`; deletes stale `packed_experts/layer_*.bin` on mismatch [resume.rs:prepare] [resume.rs:finish]
- Writes n-gram table dir (rows blob, then atomic temp+rename header with `sync_all`), removing a previous header first [ngram.rs:write_gguf_ngram_table]
- Emits progress strings including BF16 precision-loss WARNINGs via the caller's callback [mod.rs:write_gguf_install_streamed_resumable]
- No global state, no env vars, no unsafe, no Metal

## Verification
- Run: `cargo test -p turbospark-repack`
