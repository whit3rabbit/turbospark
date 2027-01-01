//! Destination-selected compute strategy plus CPU reference kernels.
//!
//! The kernel modules (`rms_norm`, `wht`, `rope`, `attention`, `encoder`,
//! `vision`, `gdn`, `ple`, `qsa_indexer`, `hyper_connection`, `gating`,
//! `quant`, `quant_1bit`, `quant_2bit`, `quant_gguf` (Q4_K, Q5_K, Q6_K,
//! Q8_0), `quant_gguf_iq`, `quant_gguf_mxfp4`, `kv_quant`,
//! `kv_quant_attention`, `moe`, `sampling`, `steering`, `tolerance`) are the
//! numerical ground truth later GPU kernels are validated against. Numerics
//! parity with any upstream implementation is out of scope for
//! `ComputeStrategy` itself; only the structural contracts of the decode and
//! prefill areas are exercised there.
//!
//! The `turbospark-core` dependency is brought in under the alias `foundation` to avoid
//! colliding with the standard library `core` crate in the extern prelude.
#![forbid(unsafe_code)]

/// Causal multi-head and multi-query attention compute kernels.
pub mod attention;
/// Unlimited-OCR-2's DASH block routing and page2d RoPE (PORT-LOCAL host
/// arithmetic, pinned to mlx-vlm by `tests/dash_oracle.rs`).
pub mod dash;
pub mod dsa_indexer;
/// BERT and XLM-RoBERTa encoder compute kernels.
pub mod encoder;
/// Gating and activation function compute kernels.
pub mod gating;
/// Gated-DeltaNet (GDN) linear-attention compute kernels.
pub mod gdn;
/// `mistral_large5`'s gated DeltaProduct (GDP) linear attention and its
/// Mamba2-order gated output norm (PORT-LOCAL).
pub mod gdp;
/// `qwen4_exp`'s hyper-connection mix (PORT-LOCAL; not `HyperConnectionConfig`'s
/// Sinkhorn-normalised mHC).
pub mod hyper_connection;
/// Inkling 2 Mini building blocks (NVFP4/MXFP8 dequant, depth attention, loop controllers).
pub mod inkling2;
/// TurboQuant KV-cache codec: per-row norm, randomized Hadamard rotation,
/// Lloyd-Max codebook quantization (ported from mlx-vlm's
/// `_TurboQuantMSECodec`, see `docs/TRUBOQUANT.md`).
pub mod kv_quant;
/// CPU reference for causal attention over TurboQuant-quantized K/V rows.
pub mod kv_quant_attention;
/// LookAtMyQuant trellis and level weight codes under a Kronecker Hadamard
/// rotation (CPU reference, `docs/LAMQ.md`).
pub mod lamq;
pub mod mamba2;
pub mod mla;
/// Mixture-of-Experts (MoE) routing and FFN compute kernels.
pub mod moe;
/// FP64 references and the pass rule for kernel oracles (KERN-13).
pub mod oracle;
/// `qwen4_exp`'s PLE (per-layer n-gram embedding) gate (PORT-LOCAL).
pub mod ple;
/// `qwen4_exp`'s QSA block indexer: pooling, scoring and top-k block
/// selection (PORT-LOCAL, groundwork -- no decode flow reads this yet).
pub mod qsa_indexer;
/// Quantization and dequantization primitives for affine INT4 and INT8 formats.
pub mod quant;
/// Quantization and dequantization primitives for the affine 1-bit format.
pub mod quant_1bit;
/// Quantization and dequantization primitives for the affine 2-bit format.
pub mod quant_2bit;
/// Quantization and dequantization primitives for GGUF Q4_K, Q6_K, and Q8_0 formats.
pub mod quant_gguf;
/// Quantization and dequantization primitives for GGUF IQ3_XXS, IQ4_XS, and IQ4_NL formats.
pub mod quant_gguf_iq;
/// Unsloth fork IQ1_XS, IQ1_XXS and IQ1_XXXS (ggml ids 64 to 66).
pub mod quant_gguf_iq1_narrow;
/// Generated grid tables for [`quant_gguf_iq1_narrow`].
pub mod quant_gguf_iq1_narrow_tables;
/// Generated codebooks for the sub-3-bit GGUF IQ formats.
pub mod quant_gguf_iq_lowbit_tables;
/// Look up tables for IQ3_XXS and IQ4_NL quantization formats.
pub mod quant_gguf_iq_tables;
/// Dequantization primitives for the GGUF MXFP4 format (ROADMAP M5).
pub mod quant_gguf_mxfp4;
/// Bit-exact port of MLX's `mx.quantize` affine mode, for quantize-on-install.
pub mod quant_mlx;
/// Root-Mean-Square Normalization (RMSNorm) compute kernels.
pub mod rms_norm;
/// Rotary Position Embedding (RoPE) compute kernels.
pub mod rope;
/// Softmax sampling and logit soft-capping compute kernels.
pub mod sampling;
/// LFM3's gated short convolution (PORT-LOCAL).
pub mod short_conv;
/// Directional steering of a residual stream row (ablate, add, clamp,
/// renorm).
pub mod steering;
/// Difference-of-means direction extraction and per-layer diagnostics
/// (trait steering, `turbospark-steer`).
pub mod steering_extract;
/// Numerical error measurement and tolerance checking utilities.
pub mod tolerance;
/// Unlimited-OCR-2's SAM and CLIP tower references and table builders.
pub mod uocr2_tower;

/// FP32 reference kernels for the qwen3_5 vision tower (ROADMAP M-V2).
pub mod vision;
/// FP32 reference for the Gemma 4 vision tower and projector.
pub mod vision_gemma4;
/// FP32 reference kernels for the whisper speech family: conv front end,
/// Pre-LN encoder blocks, and the incremental decoder with KV cache.
pub mod whisper;
/// Walsh-Hadamard Transform (WHT) compute kernels.
pub mod wht;
/// `mistral_large5`'s wide residual streams and clamped squared ReLU
/// (PORT-LOCAL).
pub mod wide_residual;

pub use attention::{causal_attention, causal_attention_with_sinks, indexed_attention};
pub use dsa_indexer::{dsa_score_keys, dsa_select};
pub use encoder::{
    cls_pool_and_normalize, cosine_similarity, encoder_block_forward, encoder_embeddings_lookup,
    EncoderLayerWeights, EncoderReferenceConfig,
};
pub use gating::{
    gelu_erf_mul, sigmoid_gate_mul, sigmoid_head_gate_mul, sigmoid_scalar_mul, split_q_gate,
    split_qkv,
};
pub use gdn::{gated_norm_sigmoid, sigmoid, silu, softplus, GdnDims, GdnReference, GDN_RMS_EPS};
pub use gdp::{
    gdp_delta_step, gdp_gates, gdp_qk_l2_norm, rms_norm_gated_group, GdpDims, GDP_L2_EPS,
};
pub use hyper_connection::{hc_inject_add, hc_mix};
pub use kv_quant::{
    codebook, dequantize_row, midpoints, pack_lsb_first, packed_words, quantize_index,
    quantize_row, rht_forward, rht_inverse, sign_vector, unpack_lsb_first, QuantizedRow, KEY_SEED,
    NORM_EPS, VALUE_SEED,
};
pub use kv_quant_attention::{causal_attention_tq, TqTables};
pub use mamba2::{mamba2_conv_step, mamba2_state_step, Mamba2Dims};
pub use mla::{mla_absorb_q, mla_attention_decode, mla_kv_norm, mla_rope_window, mla_v_combine};
pub use moe::{apply_streamed_routed, gelu_tanh, run_ffn};
pub use ple::{dequant_ngram_row, dequant_ngram_row_bits, dilated_conv_step, ple_gate};
pub use qsa_indexer::{pool_blocks_mean, score_blocks, select_blocks};
pub use quant::{
    bf16_to_f32, dequant_int4_gemv, dequant_int8_gemv, dequantize_int4_affine,
    dequantize_int8_affine, embed_lookup_int4, embed_lookup_int8, f32_to_bf16,
    quantize_int4_affine, quantize_int8_affine, Int4AffineRow, Int8AffineRow,
};
pub use quant_1bit::{
    asymmetric_group_count, dequant_int1_gemv, dequant_int1_gemv_symmetric, dequantize_int1_affine,
    embed_lookup_int1, f16_to_f32, f32_to_f16, is_symmetric, quantize_int1_affine_symmetric,
    Int1AffineRow, BONSAI_GROUP_SIZE,
};
// `f16_to_f32` / `f32_to_f16` are NOT re-exported here: `quant_2bit` shares
// `quant_1bit`'s pair rather than carrying a second copy, so re-exporting
// them twice at the crate root would be a name collision stating one fact.
pub use quant_2bit::{
    asymmetric_group_count_int2, dequant_int2_gemv, dequantize_int2_affine, embed_lookup_int2,
    is_ternary_symmetric, quantize_int2_affine_ternary, uses_fourth_level, Int2AffineRow,
    INT2_ELEMENTS_PER_BYTE, TERNARY_GROUP_SIZE,
};
pub use quant_gguf::{
    dequant_nvfp4_gemv, dequant_q1_0_gemv, dequant_q2_0_gemv, dequant_q2_k_gemv, dequant_q3_k_gemv,
    dequant_q4_k_gemv, dequant_q5_k_gemv, dequant_q6_k_gemv, dequant_q8_0_gemv, dequant_tq1_0_gemv,
    dequant_tq2_0_gemv, dequantize_nvfp4, dequantize_q1_0, dequantize_q2_0, dequantize_q2_k,
    dequantize_q3_k, dequantize_q4_0, dequantize_q4_1, dequantize_q4_k, dequantize_q5_0,
    dequantize_q5_1, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0, dequantize_tq1_0,
    dequantize_tq2_0, nvfp4_scale, pearson, q3_k_decode_scales, quantize_q2_k, quantize_q3_k,
    quantize_q4_k, quantize_q6_k, quantize_q8_0, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS,
    Q1_0_BLOCK_BYTES, Q1_0_BLOCK_ELEMS, Q2_0_BLOCK_BYTES, Q2_0_BLOCK_ELEMS, Q2_K_BLOCK_BYTES,
    Q2_K_BLOCK_ELEMS, Q2_K_SUB_ELEMS, Q3_K_BLOCK_BYTES, Q3_K_BLOCK_ELEMS, Q3_K_SUB_ELEMS,
    Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS, Q4_1_BLOCK_BYTES, Q4_1_BLOCK_ELEMS, Q4_K_BLOCK_BYTES,
    Q4_K_BLOCK_ELEMS, Q4_K_SUB_ELEMS, Q5_0_BLOCK_BYTES, Q5_0_BLOCK_ELEMS, Q5_1_BLOCK_BYTES,
    Q5_1_BLOCK_ELEMS, Q5_K_BLOCK_BYTES, Q5_K_BLOCK_ELEMS, Q5_K_SUB_ELEMS, Q6_K_BLOCK_BYTES,
    Q6_K_BLOCK_ELEMS, Q6_K_SUB_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, TQ1_0_BLOCK_BYTES,
    TQ1_0_BLOCK_ELEMS, TQ2_0_BLOCK_BYTES, TQ2_0_BLOCK_ELEMS,
};
pub use quant_gguf_iq::{
    dequant_iq1_m_gemv, dequant_iq1_s_gemv, dequant_iq2_s_gemv, dequant_iq2_xs_gemv,
    dequant_iq2_xxs_gemv, dequant_iq3_s_gemv, dequant_iq3_xxs_gemv, dequant_iq4_nl_gemv,
    dequant_iq4_xs_gemv, dequantize_iq1_m, dequantize_iq1_s, dequantize_iq2_s, dequantize_iq2_xs,
    dequantize_iq2_xxs, dequantize_iq3_s, dequantize_iq3_xxs, dequantize_iq4_nl, dequantize_iq4_xs,
    iq3xxs_signs, IQ1_M_BLOCK_BYTES, IQ1_S_BLOCK_BYTES, IQ2_S_BLOCK_BYTES, IQ2_XS_BLOCK_BYTES,
    IQ2_XXS_BLOCK_BYTES, IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES, IQ3_XXS_BLOCK_ELEMS,
    IQ3_XXS_SUB_ELEMS, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS, IQ4_XS_BLOCK_BYTES,
    IQ4_XS_BLOCK_ELEMS, IQ4_XS_SUB_ELEMS, IQ_LOWBIT_BLOCK_ELEMS,
};
pub use quant_gguf_iq1_narrow::{
    dequant_iq1_xs_gemv, dequant_iq1_xxs_gemv, dequant_iq1_xxxs_gemv, dequantize_iq1_xs,
    dequantize_iq1_xxs, dequantize_iq1_xxxs, IQ1_NARROW_BLOCK_ELEMS, IQ1_XS_BLOCK_BYTES,
    IQ1_XXS_BLOCK_BYTES, IQ1_XXXS_BLOCK_BYTES,
};
pub use quant_gguf_iq_lowbit_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID};
pub use quant_gguf_iq_tables::{IQ3XXS_GRID, IQ4NL_VALUES};
pub use quant_gguf_mxfp4::{
    dequant_mxfp4_gemv, dequantize_mxfp4, mxfp4_scale, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS,
    MXFP4_VALUES,
};
pub use rms_norm::{rms_norm, rms_norm_centered, rms_norm_grouped, rms_norm_grouped_centered};
pub use rope::{
    llama3_rope_factors, mrope_component_selector, rope_frequencies_with_factors,
    rope_mrope_interleaved, rope_neox, rope_neox_subdim, rope_paired, yarn_frequencies, YarnSpec,
};
pub use sampling::logit_softcap_softmax;
pub use short_conv::short_conv_reference;
pub use steering::{
    direction_coefficient, inv_norm, renorm_gamma, steer_in_place, unit_coefficient,
};
pub use tolerance::{bounded_rel_error, max_abs_diff, rel_error, Tolerance};
pub use vision::{
    attention_scale, bidirectional_attention, gelu_erf, gelu_tanh_vision, layer_norm, matmul_bias,
    rope_vision_2d,
};
pub use wht::wht;
pub use wide_residual::{crelu2, wide_read2_rms, wide_read_rms, wide_write, StreamDtype};

/// Marker for the destination-selected compute strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ComputeStrategy {
    _private: (),
}

impl ComputeStrategy {
    /// Construct the default compute strategy.
    pub fn new() -> Self {
        Self::default()
    }
}

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type used in later slices.
pub use foundation::TokenId;
