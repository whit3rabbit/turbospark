//! `.gturbo` repack support: safetensors header parsing, ranged-download
//! planning, per-row int4/int8 quantization repack, and full-SHA256 install
//! verification. Ported from `Infrastructure/ModelIO/VerifiedInstallReceipt.swift`
//! (the verifier) and the intent of the (unported, closed-source) HF
//! streaming installer described in the ROADMAP.
#![forbid(unsafe_code)]
// `gturbo_writer::manifest`'s one `serde_json::json!` literal writes every
// arch field, and each field is one level of macro recursion. ROADMAP M5's
// five additions (`swigluLimit` plus the four YaRN scalars) took it past the
// default 128. Raising the limit is serde_json's own documented answer; the
// alternative is splitting the literal, which would hide the "written
// UNCONDITIONALLY" rule that block comment exists to enforce.
//
// `qwen4_exp` took it past 256: it added the nine `ple*` fields and closed the
// hole where every `ca*` and `hc*` field was validated and written by nothing,
// which is thirty more keys in the same literal. Same trade as before, and the
// second time this has been paid, so expect a third.
#![recursion_limit = "512"]

mod ace_flash_lm;
mod arch_registry;
mod config_checks;
pub mod control_vector;
mod deepseek_vl2_config;
mod fish_drama3;
mod flint_config;
mod flint_rebalance;
mod gemma4_checkpoint;
mod gguf_checkpoint;
mod gguf_config;
mod gguf_header;
mod gguf_names;
pub mod gguf_quantize;
mod gguf_tokenizer;
mod gturbo_writer;
mod hf_checkpoint;
mod inkling2_checkpoint;
mod inkling2_gguf;
mod inkling2_gguf_names;
mod inkling2_lamq;
mod inkling2_mlx;
mod install_verifier;
mod lfm3_config;
mod llama_config;
pub mod lora_merge;
mod manifest_peek;
mod mistral5_config;
mod museglimmer_config;
mod nemotron_h_config;
pub mod npz;
#[cfg(test)]
mod npz_fixture;
pub mod quantize_on_install;
mod qwen2_config;
mod qwen36_config;
mod qwen3_config;
mod qwen3vl_config;
mod qwen4_norm_unshift;
mod ranged_download;
mod repack;
mod resident_reader;
mod resident_writer;
mod safetensors_header;
mod synthetic_deepseek2;
mod synthetic_flint;
mod synthetic_gemma4_unified;
mod synthetic_gguf;
mod synthetic_lfm3;
mod synthetic_llama;
mod synthetic_llava_next;
mod synthetic_mage;
mod synthetic_mistral5;
mod synthetic_model;
mod synthetic_muse;
#[cfg(test)]
mod synthetic_muse_qoi_tests;
mod synthetic_nemotron_h;
mod synthetic_qwen;
mod synthetic_real;
mod synthetic_spark;
mod synthetic_tensors;
mod synthetic_unlimited_ocr2;
mod trained_context;
mod unlimited_ocr2_config;
mod unlimited_ocr2_tower;

pub use ace_flash_lm::{
    parse_ace_flash_lm_config, parse_ace_flash_loop_config, write_ace_flash_lm_install,
};
pub use arch_registry::{
    config_json_family, describe_gguf_architecture, describe_headless_tts_trunk, gguf_arch_support,
    has_foreign_vision_tower, headless_tts_trunk_owner, hf_family_for_model_type,
    planned_gguf_architectures, refuse_foreign_config, ArchSupport, PlannedArch,
};
pub use deepseek_vl2_config::parse_deepseek_vl2_config;
pub use fish_drama3::{
    canonicalize_drama3_header, check_drama3_norm_shift, drama3_trunk_config,
    write_drama3_side_safetensors, write_fish_drama3_install_streamed, DRAMA3_MODEL_TYPE,
    DRAMA3_SIDE_FILE, DRAMA3_SIDE_PREFIX, DRAMA3_TRUNK_DIR,
};
pub use flint_config::{flint_admits_affine_shape, parse_flint_config, parse_flint_quantization};
pub use flint_rebalance::{
    rebalance_install_in_place, recorded_shift, RebalanceStats, SwigluRole, FLINT_SWIGLU_SHIFT,
};
pub use gemma4_checkpoint::{
    affine_fits_q4_1, canonicalize_deepseek_vl2_header, canonicalize_deepseek_vl2_quant,
    canonicalize_flint_header, canonicalize_idefics3_header, canonicalize_internvl_header,
    canonicalize_muse_headers, canonicalize_qwen2_header, canonicalize_qwen4_header,
    canonicalize_vision_header, classify_for_family, classify_gemma4, convert_raw_to_fp16,
    drop_gemma4_unified_audio, gemma4_manifest_quant, gguf_mxfp4_row_bytes,
    graft_qwen_gdn_dense_mtp_head, is_supported_affine_shape, manifest_quant, manifest_quant_for,
    mlx_mxfp4_dequant_to_bf16, mlx_mxfp4_reblock_to_gguf, muse_canonical_name,
    muse_glimmer_admits_affine_shape, muse_glimmer_quant_block,
    muse_glimmer_quantized_tower_module, narrow_raw_to_bf16, orchestrate_gemma4_checkpoint,
    orchestrate_gemma4_checkpoint_sharded, parse_deepseek_ocr_vision_config,
    parse_deepseek_vl2_vision_config, parse_gemma4_config, parse_gemma4_quantization,
    parse_gemma4_unified_vision_config, parse_gemma4_vision_config, parse_idefics3_vision_config,
    parse_inkling2_vision_config, parse_internvl_vision_config, parse_lfm3_vl_vision_config,
    parse_llava_next_vision_config, parse_llava_onevision_vision_config, parse_llava_vision_config,
    parse_mage_vl_vision_config, parse_muse_glimmer_quantization, parse_pixtral_vision_config,
    parse_prism_hadamard, parse_qwen4_quantization, parse_qwen_gdn_dense_quantization,
    pass_through_packed, pass_through_packed_qwen2, pixtral_special_token_ids,
    qwen4_admits_affine_shape, qwen_gdn_dense_admits_affine_shape, read_clip_vision_entries,
    read_deepseek_ocr_vision_entries, read_idefics3_vision_entries, read_inkling2_vision_entries,
    read_internvl_vision_entries, read_onevision_vision_entries, read_pixtral_vision_entries,
    read_siglip_vision_entries, read_vision_entries, read_vision_entries_quantized,
    reexpressed_affine_bits, split_qwen4_fused_hc_down, vision_arch_for_manifest,
    vision_should_ingest, write_deepseek_vl2_install_streamed, write_flint_install_streamed,
    write_gemma4_install, write_gemma4_install_streamed, write_lfm3_install_streamed,
    write_llama_dense_install_streamed, write_muse_glimmer_install,
    write_muse_glimmer_install_streamed, write_ngram_table, write_qwen2_dense_install_streamed,
    write_qwen3_dense_install_streamed, write_qwen3_vl_install_streamed,
    write_qwen4_exp_install_streamed, write_qwen_gdn_dense_install,
    write_qwen_gdn_dense_install_streamed, write_qwen_gdn_dense_install_streamed_with_hadamard,
    write_qwen_gdn_moe_install, write_qwen_gdn_moe_install_streamed,
    write_unlimited_ocr2_install_streamed, write_vision_sidecar, ConvertedFp16, Gemma4Bucket,
    Gemma4Error, Gemma4Quant, Gemma4RepackOutput, Gemma4Shards, NarrowedRaw, NgramPlan,
    NgramTableSpec, NgramTableWriter, PrismHadamard, QuantMode, VisionRead, AFFINE_1BIT_GROUP_SIZE,
    AFFINE_2BIT_GROUP_SIZE, AFFINE_GROUP_SIZE, CLIP_MODEL_PREFIX, CLIP_NEXT_NEWLINE,
    CLIP_NEXT_NEWLINE_RESIDENT, CLIP_NEXT_SOURCE_PREFIXES, CLIP_PROJECTOR_PREFIX,
    CLIP_RESIDENT_TENSORS, CLIP_SOURCE_PREFIXES, DEEPSEEK_OCR_IMAGE_TOKEN_ID,
    DEEPSEEK_OCR_MODEL_TYPE, DEEPSEEK_VL2_IMAGE_TOKEN_ID, DEEPSEEK_VL2_MODEL_TYPE, DFLASH_PREFIX,
    EMBED_VISION_PREFIX, GEMMA4_BLOCK_ROLES, GEMMA4_PROJECTOR_INSTALL_NAME,
    GEMMA4_RESIDENT_TENSORS, GEMMA4_UNIFIED_EMBEDDER_PREFIX, GEMMA4_UNIFIED_MODEL_TYPE,
    GEMMA4_UNIFIED_ROLES, GTURBO_PAGE_BYTES, IDEFICS3_BLOCK_ROLES, IDEFICS3_CONNECTOR_PREFIX,
    IDEFICS3_MODEL_TYPE, IDEFICS3_PROJECTOR_PREFIX, IDEFICS3_TOWER_PREFIX,
    INKLING2_CONTENT_IMAGE_ID, INKLING2_IMAGE_TOKEN_ID, INKLING2_MODEL_TYPE,
    INKLING2_RESIDENT_TENSORS, INTERNVL_BLOCK_ROLES, INTERNVL_CHAT_MODEL_TYPE,
    INTERNVL_CHAT_PROJECTOR_PREFIX, INTERNVL_CHAT_TOWER_PREFIX, INTERNVL_MODEL_TYPE,
    INTERNVL_PROJECTOR_PREFIX, INTERNVL_TOWER_PREFIX, LLAVA_MODEL_TYPE, LLAVA_NEXT_MODEL_TYPE,
    MAGE_VL_MODEL_TYPE, MINICPM_BLOCK_ROLES, MINICPM_MERGER, MINICPM_MERGER_PREFIX,
    MINICPM_SOURCE_PREFIXES, MINICPM_TOWER_RESIDENT, MINICPM_VIT_MERGER, MINICPM_VIT_MERGER_PREFIX,
    MTP_PREFIX, MUSE_BLOCK_SOURCES, MUSE_RESIDENT_TENSORS, MUSE_SOURCE_PREFIXES, OCR_SAM_PREFIX,
    OCR_SOURCE_PREFIXES, ONEVISION_MODEL_TYPE, ONEVISION_NEWLINE, ONEVISION_RESIDENT_TENSORS,
    ONEVISION_SOURCE_PREFIXES, PIXTRAL_BLOCK_ROLES, PIXTRAL_MODEL_TYPE, PIXTRAL_PROJECTOR_PREFIX,
    PIXTRAL_RESIDENT_TENSORS, PIXTRAL_SOURCE_PREFIXES, PIXTRAL_TOWER_PREFIX, SIGLIP_MODEL_PREFIX,
    SIGLIP_PROJECTOR_PREFIX, SIGLIP_RESIDENT_TENSORS, SIGLIP_SOURCE_PREFIXES, SMOLVLM_MODEL_TYPE,
    UNLIMITED_OCR_MODEL_TYPE, VISION_BLOCK_ROLES, VISION_DEEPSTACK_MERGER_PREFIX,
    VISION_DEEPSTACK_MERGER_SUFFIXES, VISION_INSTALL_PREFIX, VISION_PREFIX,
    VISION_QWEN25_BLOCK_ROLES, VISION_QWEN25_RESIDENT_TENSORS, VISION_QWEN2_VL_BLOCK_ROLES,
    VISION_QWEN2_VL_RESIDENT_TENSORS, VISION_RESIDENT_TENSORS, VISION_SOURCE_PREFIXES,
};
pub use gguf_checkpoint::{
    dtype_tag_for_ggml_type, gdn_out_proj_needs_q8_0_requant, gemma3_tensor_is_transcoded,
    gguf_manifest_quant, gguf_plan_refusal, gguf_speculation, gguf_v_head_block_split,
    graft_qwen4exp_mtp_head, graft_qwen4exp_mtp_head_from, lfm3_rope_freqs_are_zero_tail,
    muse_qk_norm_is_constant, orchestrate_gguf_checkpoint, qwen4exp_mtp_head_stride,
    qwen4exp_tensor_is_transcoded, write_gguf_install_streamed,
    write_gguf_install_streamed_resumable, FileRangeSource, GgufRepackError, GgufRepackOutput,
    GgufSpeculation, GraftedTensor, MtpGraftReport, ResumeProvenance, FUSED_GATE_FIRST,
};
pub use gguf_config::{arch_from_gguf, GgufConfigError};
pub use gguf_header::{
    ggml_type_block, ggml_type_name, parse_header as parse_gguf_header, GgufHeader,
    GgufHeaderError, GgufTensorInfo, GgufValue, DEFAULT_ALIGNMENT,
    DEFAULT_MAX_HEADER_BYTES as GGUF_DEFAULT_MAX_HEADER_BYTES,
    MAX_ARRAY_DEPTH as GGUF_MAX_ARRAY_DEPTH, SUPPORTED_VERSION as GGUF_VERSION,
};
pub use gguf_names::{
    family_for_architecture, gguf_architecture, map_gguf_name, GgufMapping, GgufNameError,
};
pub use gguf_tokenizer::{tokenizer_files_from_gguf, GgufTokenizerError, GgufTokenizerFiles};
pub use gturbo_writer::{
    write_gturbo_install, write_gturbo_install_with_resident_index,
    write_gturbo_install_with_resident_index_and_experts, write_packed_vision, ExpertBlob,
    LayerBlobs, StreamingGturboWriter, SubTensor, WriterError,
};
pub use hf_checkpoint::{orchestrate_llama_checkpoint, LlamaCheckpointDims, OrchestrateError};
pub use inkling2_checkpoint::{
    copy_inkling2_tokenizer_files, inkling2_manifest_quant, parse_inkling2_config,
    write_inkling2_install, write_inkling2_install_from, AffineTensor, Inkling2InstallReport,
    Inkling2RepackError, Inkling2Source, SourceTensor, INKLING2_MXFP8_DTYPE, INKLING2_NVFP4_DTYPE,
    INKLING2_OUTER_RECORD_BYTES, INKLING2_TOKENIZER_FILES,
};
pub use inkling2_gguf::{
    inkling2_dspark_gguf_to_hf, inkling2_gguf_architecture, inkling2_gguf_manifest_quant,
    write_inkling2_dspark_from_gguf, write_inkling2_gguf_install, Inkling2DsparkGgufReport,
    Inkling2GgufReport,
};
pub use inkling2_gguf_names::{
    gguf_to_hf as inkling2_gguf_to_hf, GgufTransform as Inkling2GgufTransform,
};
pub use inkling2_lamq::{
    inkling2_lamq_manifest_quant, lamq_steering_to_hf, write_inkling2_lamq_install,
    Inkling2LamqReport, INKLING2_LAMQ_DTYPE, INKLING2_LAMQ_FMT_BYTES, INKLING2_LAMQ_FMT_DTYPE,
    LAMQ_INKLING2_FORMAT,
};
pub use inkling2_mlx::{
    inkling2_mlx_manifest_quant, mlx_to_hf, Inkling2MlxSource, MLX_NVFP4_GLOBAL_FACTOR,
};
pub use install_verifier::verify_install_full_sha256;
pub use lfm3_config::parse_lfm3_config;
pub use llama_config::parse_llama_config;
pub use manifest_peek::peek_manifest_arch;
pub use mistral5_config::{parse_mistral_large5_config, parse_mistral_large5_quantization};
pub use museglimmer_config::{
    muse_glimmer_mask, parse_muse_glimmer_config, parse_muse_glimmer_scalars, MuseGlimmerScalars,
};
pub use nemotron_h_config::{
    canonicalize_nemotron_h_header, parse_nemotron_h_config, parse_nemotron_h_quantization,
};
pub use qwen2_config::parse_qwen2_config;
pub use qwen36_config::{
    parse_qwen4_exp_config, parse_qwen_gdn_dense_config, parse_qwen_gdn_moe_config,
    parse_vision_config,
};
pub use qwen3_config::parse_qwen3_config;
pub use qwen3vl_config::parse_qwen3_vl_config;
pub use qwen4_norm_unshift::Qwen4NormUnshift;
pub use ranged_download::{
    fetch_gguf_header, fetch_safetensors_header, hf_token_allowed_for_url, ByteProgressCallback,
    CancelFlag, DownloadError, HttpRangeSource, MemoryRangeSource, RangeSource,
    GGUF_INITIAL_FETCH_BYTES,
};
pub use repack::{quantize_matrix_int4, quantize_matrix_int8, RepackError};
pub use resident_reader::read_resident_entries;
pub use resident_writer::{
    build_resident_weights_bin, build_resident_weights_bin_mixed, RawTensorSpec, ResidentEntrySpec,
    ResidentTensorSpec, DTYPE_BF16, DTYPE_FP16, DTYPE_FP32, DTYPE_GGUF_Q2_0, DTYPE_GGUF_Q4_0,
    DTYPE_GGUF_Q4_1, DTYPE_GGUF_Q4_K, DTYPE_GGUF_Q5_0, DTYPE_GGUF_Q5_1, DTYPE_GGUF_Q6_K,
    DTYPE_GGUF_Q8_0, DTYPE_INT5_AFFINE, DTYPE_INT6_AFFINE, DTYPE_INT8_AFFINE, DTYPE_LAMQ,
    GGUF_BLOCK_DTYPES,
};
pub use safetensors_header::{
    parse_header, required_prefix_len, SafetensorsHeader, SafetensorsHeaderError, TensorInfo,
    DEFAULT_MAX_HEADER_BYTES,
};
pub use synthetic_deepseek2::{build_synthetic_deepseek2_install, tiny_deepseek2_arch};
pub use synthetic_flint::{
    build_synthetic_flint_install, build_synthetic_flint_install_with, tiny_flint_arch,
    SyntheticFlintRouted,
};
pub use synthetic_gemma4_unified::{
    build_synthetic_gemma4_unified_install, synthetic_gemma4_unified_checkpoint,
};
pub use synthetic_gguf::{
    build_synthetic_gemma4_gguf, build_synthetic_gpt_oss_gguf, build_synthetic_qwen2_gguf,
    build_synthetic_qwen35_dense_gguf, build_synthetic_qwen4exp_gguf, GgufBuilder,
    GgufFileAndRanges, QuantMix, SyntheticGgufShape, SyntheticGptOssShape, QWEN35_GGUF_HIDDEN,
    QWEN35_GGUF_LAYERS, QWEN35_GGUF_VOCAB, QWEN4EXP_GGUF_EXPERTS, QWEN4EXP_GGUF_EXPERT_WIDTH,
    QWEN4EXP_GGUF_HC, QWEN4EXP_GGUF_HC_RANK, QWEN4EXP_GGUF_HIDDEN,
};
pub use synthetic_lfm3::{
    build_synthetic_lfm3_install, build_synthetic_lfm3_install_with_rope_freqs,
    build_synthetic_lfm3_mlx_install, tiny_lfm3_arch, tiny_lfm3_layer_mask, tiny_lfm3_rope_freqs,
};
pub use synthetic_llama::{
    build_synthetic_dense_llama_install, build_synthetic_gqa_moe_install,
    build_synthetic_idefics3_install, build_synthetic_internvl_install,
    build_synthetic_llama_real_install, build_synthetic_qwen2_install,
    build_synthetic_qwen2_install_with_bias, build_synthetic_qwen2_install_with_key_bias,
    build_synthetic_qwen3_vl_install, tiny_dense_llama_arch, tiny_gqa_moe_arch, tiny_llama_arch,
    tiny_qwen3_vl_arch, SyntheticTowerTensor,
};
pub use synthetic_llava_next::{
    build_synthetic_llava_15_sidecar, build_synthetic_llava_next_sidecar,
    synthetic_llava_next_checkpoint, SyntheticLlavaNext, SYNTHETIC_NEXT_HEADS,
    SYNTHETIC_NEXT_HIDDEN, SYNTHETIC_NEXT_IMAGE_ID,
};
pub use synthetic_mage::{
    build_synthetic_mage_vl_install, synthetic_mage_vl_checkpoint, SyntheticMageVl,
    SYNTHETIC_MAGE_DEPTH, SYNTHETIC_MAGE_HEADS, SYNTHETIC_MAGE_HIDDEN, SYNTHETIC_MAGE_TEXT_HIDDEN,
};
pub use synthetic_mistral5::{
    build_synthetic_mistral5_install, build_synthetic_mistral5_install_with, tiny_mistral5_arch,
    SyntheticMistral5, TINY_MISTRAL5_PATTERN,
};
pub use synthetic_model::{
    build_synthetic_gemma4_install, build_synthetic_gemma4_moe_install,
    build_synthetic_gemma4_moe_streamed_install, build_synthetic_gemma4_swa_install,
    down_proj_name, embed_lm_head_name, expert_down_proj_name, expert_gate_proj_name,
    expert_up_proj_name, gate_proj_name, k_proj_name, o_proj_name, q_proj_name, router_name,
    tiny_gemma4_arch, up_proj_name,
};
pub use synthetic_muse::{
    build_synthetic_muse_glimmer_install, build_synthetic_muse_glimmer_install_with_dflash,
    build_synthetic_muse_optiq_install, tiny_muse_glimmer_arch,
};
pub use synthetic_nemotron_h::{build_synthetic_nemotron_h_install, tiny_nemotron_h_arch};
pub use synthetic_qwen::{
    build_synthetic_fish_drama3_install, build_synthetic_qwen4_exp_decode_install,
    build_synthetic_qwen4_exp_decode_install_raw_router,
    build_synthetic_qwen4_exp_decode_install_with_indexer_budget,
    build_synthetic_qwen4_exp_decode_install_with_vision, build_synthetic_qwen4_exp_install,
    build_synthetic_qwen4_exp_install_streamed, build_synthetic_qwen_gdn_dense_install,
    build_synthetic_qwen_gdn_dense_install_at_bits,
    build_synthetic_qwen_gdn_dense_install_with_both_drafters,
    build_synthetic_qwen_gdn_dense_install_with_dflash,
    build_synthetic_qwen_gdn_dense_install_with_dflash_streamed,
    build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads,
    build_synthetic_qwen_gdn_dense_install_with_mtp,
    build_synthetic_qwen_gdn_dense_install_with_mtp_streamed,
    build_synthetic_qwen_gdn_dense_install_with_vision,
    build_synthetic_qwen_gdn_dense_install_with_vision_streamed,
    build_synthetic_qwen_gdn_moe_install, build_synthetic_qwen_gdn_moe_install_with_dflash,
    build_synthetic_qwen_gdn_moe_install_with_mtp, build_synthetic_qwen_gdn_moe_mxfp4_install,
    build_synthetic_vision_sidecar, synthetic_fish_drama3_checkpoint,
    synthetic_qwen_gdn_dense_checkpoint, tiny_qwen4_exp_arch, tiny_qwen4_exp_decode_arch,
    tiny_qwen_gdn_dense_arch, tiny_qwen_gdn_moe_arch, tiny_vision_config,
    write_synthetic_fish_drama3, Drama3NormStorage, SyntheticDrama3, DRAMA3_FIXTURE_LAYERS,
    HC_COUNT, HEAD_DIM, NUM_EXPERTS, QWEN4_DECODE_HIDDEN, QWEN4_DECODE_NGRAM_EOS_TOKEN_ID,
    QWEN4_DECODE_NUM_HEADS, QWEN4_DECODE_NUM_KV_HEADS, QWEN4_DECODE_NUM_LAYERS,
    QWEN4_DECODE_PLE_LAYER, TOP_K,
};
pub use synthetic_real::{
    build_synthetic_gemma4_dense_real_install, build_synthetic_gemma4_real_install,
    build_synthetic_gemma4_real_install_at_shared_bits,
};
pub use synthetic_spark::{build_synthetic_spark_install, tiny_spark_arch};
pub use synthetic_unlimited_ocr2::{
    build_synthetic_unlimited_ocr2_install, tiny_unlimited_ocr2_arch, SYNTHETIC_UOCR2_IMAGE_TOKEN,
    SYNTHETIC_UOCR2_PAGE_TOKEN,
};
pub use unlimited_ocr2_config::{
    canonicalize_unlimited_ocr2_header, parse_unlimited_ocr2_config, UOCR2_TOWER_PREFIX,
};
pub use unlimited_ocr2_tower::{UOCR2_TOWER_BIN, UOCR2_TOWER_INDEX};
/// The checkpoint's own trained context length: read it out of either
/// intake format, record it in an install, read it back. See the module
/// docs for why this is install metadata rather than an `ArchConfig` field.
pub mod trained_context_meta {
    pub use crate::trained_context::{from_config_json, from_gguf, peek, record};
}

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type this crate uses throughout.
pub use foundation::TokenId;

mod gguf_set;
pub use gguf_set::{gguf_shard_names, GgufSet};
pub use synthetic_gguf::{build_synthetic_minimax_gguf, build_synthetic_nemotron_h_gguf};

pub use gguf_checkpoint::{minimax_gguf_sizing, MiniMaxSizing};
