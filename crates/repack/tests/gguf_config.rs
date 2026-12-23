//! GGUF metadata to `ArchConfig`.
//!
//! The authoritative check is in `gguf_checkpoint_network.rs`, which derives
//! an `ArchConfig` from the real published GGUF and asserts it equals the one
//! this port's own MLX-derived install declares. These tests cover what that
//! one cannot: the failure paths, and the two inversions that would produce a
//! plausible-looking but wrong config.

use model_io::ModelFamily;
use turbospark_repack::{
    arch_from_gguf, build_synthetic_gemma4_gguf, build_synthetic_gpt_oss_gguf, parse_gguf_header,
    GgufBuilder, GgufConfigError, GgufValue, SyntheticGgufShape, SyntheticGptOssShape,
    GGUF_DEFAULT_MAX_HEADER_BYTES,
};

fn arch_of(shape: SyntheticGgufShape) -> model_io::ArchConfig {
    let (bytes, _) = build_synthetic_gemma4_gguf(shape);
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    arch_from_gguf(&h).expect("arch")
}

#[test]
fn reads_the_shape_fields_off_the_file() {
    let s = SyntheticGgufShape::default();
    let a = arch_of(s);

    assert_eq!(a.family, ModelFamily::Gemma4);
    assert_eq!(a.num_layers, s.num_layers as i64);
    assert_eq!(a.hidden_size, s.hidden as i64);
    assert_eq!(a.num_heads, s.num_heads as i64);
    assert_eq!(a.num_experts, s.num_experts as i64);
    assert_eq!(a.top_k_experts, s.top_k as i64);
    assert_eq!(a.moe_intermediate_size, s.moe_intermediate as i64);
    assert_eq!(a.intermediate_size, s.intermediate as i64);
    assert_eq!(a.sliding_window, s.sliding_window as i64);
    assert_eq!(a.head_dim, s.head_dim as i64);
    assert_eq!(a.full_head_dim, s.full_head_dim as i64);
    // From the embedding tensor, not from the tokenizer's token list.
    assert_eq!(a.vocab_size, s.vocab as i64);
    // Gemma ships no output.weight.
    assert!(a.tie_word_embeddings);
}

/// GGUF says "true means this layer slides"; the mask says "1 means full
/// attention". Getting the polarity backwards swaps every layer's attention
/// kind AND its rope base, and still produces a structurally valid config.
#[test]
fn inverts_the_sliding_window_pattern_into_the_layer_mask() {
    let a = arch_of(SyntheticGgufShape::default());
    // The fixture slides on every layer but the last.
    assert_eq!(a.full_attention_layer_mask, vec![0, 1]);
}

/// `freq_base` is the GLOBAL layers' base and `freq_base_swa` the sliding
/// ones'; this port's field names read the other way round, so a
/// same-looking-name assignment swaps them.
#[test]
fn assigns_the_two_rope_bases_to_the_right_fields() {
    let a = arch_of(SyntheticGgufShape::default());
    assert_eq!(a.rope_theta, 10_000.0, "sliding layers");
    assert_eq!(a.full_rope_theta, 1_000_000.0, "global layers");
}

/// Gemma publishes `head_count_kv` as a per-layer array because its two
/// layer kinds differ. The right entry has to be picked per kind.
#[test]
fn resolves_per_layer_kv_head_counts_by_layer_kind() {
    let s = SyntheticGgufShape::default();
    let a = arch_of(s);
    assert_eq!(a.num_kv_heads, s.num_kv_heads as i64);
    assert_eq!(a.num_full_kv_heads, s.num_full_kv_heads as i64);
    assert_ne!(a.num_kv_heads, a.num_full_kv_heads, "fixture must differ");
}

/// Behavioral fields are absent from GGUF metadata because llama.cpp
/// hardcodes them in its graph builder. They must come from the family
/// baseline untouched, NOT be invented.
#[test]
fn takes_behavioural_fields_from_the_family_baseline() {
    let a = arch_of(SyntheticGgufShape::default());
    let baseline = model_io::gemma4_26b_a4b();

    assert_eq!(a.hidden_activation, baseline.hidden_activation);
    assert_eq!(a.attention_scale, baseline.attention_scale);
    assert_eq!(a.attn_output_gate, baseline.attn_output_gate);
    assert_eq!(a.ffn_sandwich_norms, baseline.ffn_sandwich_norms);
    assert_eq!(a.router_scaled, baseline.router_scaled);
    assert_eq!(
        a.embedding_scaled_by_sqrt_hidden,
        baseline.embedding_scaled_by_sqrt_hidden
    );
    assert_eq!(a.router_scoring_func, baseline.router_scoring_func);
    // The worked example from the module doc: GGUF's rope.dimension_count
    // equals the head dim, so reading a rotary fraction off it would give
    // 1.0 where the truth is 0.25.
    assert_eq!(a.partial_rotary_factor, baseline.partial_rotary_factor);
    assert_ne!(a.partial_rotary_factor, 1.0);
}

/// A `qwen3moe` header, with the exact keys the published
/// `Qwen3-30B-A3B-Q4_K_M.gguf` carries (read off it by
/// `gguf_checkpoint_network.rs::scopes_qwen3moe_...`), at a fixture's scale.
///
/// Deliberately does NOT publish `attention.sliding_window`,
/// `attention.key_length_swa` or `rope.freq_base_swa`, because the real file
/// does not: this is the single-attention-kind, single-rope-base case, and
/// asserting the derivation against a fixture that invented those keys would
/// test the wrong file.
fn qwen3moe_header() -> Vec<u8> {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "qwen3moe")
        .metadata_u32("qwen3moe.block_count", 2)
        .metadata_u32("qwen3moe.embedding_length", 64)
        .metadata_u32("qwen3moe.attention.head_count", 8)
        .metadata_u32("qwen3moe.attention.head_count_kv", 2)
        .metadata_u32("qwen3moe.attention.key_length", 16)
        .metadata_u32("qwen3moe.attention.value_length", 16)
        .metadata_u32("qwen3moe.expert_count", 16)
        .metadata_u32("qwen3moe.expert_used_count", 4)
        .metadata_u32("qwen3moe.expert_feed_forward_length", 32)
        .metadata_u32("qwen3moe.feed_forward_length", 96)
        .metadata_f32("qwen3moe.rope.freq_base", 1_000_000.0)
        // Q8_0 rather than the real file's Q4_K/Q6_K: `arch_from_gguf` reads
        // DIMS and never block types, and a K-quant row cannot be a partial
        // 256-element superblock, so matching the real types here would force
        // a 256-wide hidden and buy nothing.
        .q8_0_tensor("token_embd.weight", &[64, 256], 1)
        .q8_0_tensor("output.weight", &[64, 256], 2)
        .build();
    bytes
}

/// The whole family, off one header: shapes from the file, behaviour from
/// the baseline, and the two head-dim fields agreeing.
#[test]
fn derives_qwen3moe_from_its_own_metadata() {
    let bytes = qwen3moe_header();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    let a = arch_from_gguf(&h).expect("arch");

    assert_eq!(a.family, ModelFamily::Qwen3Moe);
    assert_eq!(a.num_layers, 2);
    assert_eq!(a.hidden_size, 64);
    assert_eq!(a.num_heads, 8);
    assert_eq!(a.num_kv_heads, 2);
    assert_eq!(a.num_full_kv_heads, 2);
    assert_eq!(a.num_experts, 16);
    assert_eq!(a.top_k_experts, 4);
    // The expert width comes from its OWN key, not from
    // `feed_forward_length`; the `llama` architecture is the one that has to
    // fall back, and taking 96 here would size every routed dispatch wrong.
    assert_eq!(a.moe_intermediate_size, 32);
    assert_eq!(a.intermediate_size, 96);
    assert_eq!(a.vocab_size, 256);
    // `output.weight` present, so the head is untied.
    assert!(!a.tie_word_embeddings);
    // One attention kind, so every layer is mask 1 and both rope bases and
    // both head-dim fields take the single published value. `head_dim`
    // keeping a stale baseline value here is invisible in this family (no
    // sliding layer reads it) and would surface on the next one.
    assert_eq!(a.full_attention_layer_mask, vec![1, 1]);
    assert_eq!(a.rope_theta, 1_000_000.0);
    assert_eq!(a.full_rope_theta, 1_000_000.0);
    assert_eq!(a.head_dim, 16);
    assert_eq!(a.full_head_dim, 16);

    // Behavioural fields, none of which GGUF publishes.
    let baseline = model_io::qwen3_30b_a3b();
    assert_eq!(a.attention_scale, baseline.attention_scale);
    assert_eq!(a.partial_rotary_factor, 1.0);
    assert_eq!(a.hidden_activation, "silu");
    assert_eq!(a.final_logit_softcap, 0.0);
    assert!(!a.ffn_sandwich_norms);
    assert!(!a.attn_output_gate);
    assert!(!a.shared_expert_gated);
    assert!(!a.embedding_scaled_by_sqrt_hidden);
    assert!(!a.rope_neox_subdim);
    assert!(!a.router_scaled);
    assert!(!a.attention_k_eq_v);
}

/// `qwen3moe` and `qwen35moe` are different models that this port runs
/// through different flows, and the strings are one character apart.
#[test]
fn qwen3moe_is_not_the_qwen36_family() {
    let bytes = qwen3moe_header();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    let a = arch_from_gguf(&h).expect("arch");
    assert_ne!(a.family, ModelFamily::QwenGdnMoe);
    // Qwen 3.6's derivation would demand the `ssm.*` keys this file has
    // none of, so a misrouted family fails loudly rather than silently.
    assert_eq!(a.linear_attention, model_io::LinearAttentionConfig::NONE);
}

#[test]
fn rejects_a_file_with_no_architecture() {
    let (bytes, _) = GgufBuilder::new()
        .q8_0_tensor("token_embd.weight", &[64, 128], 1)
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    assert!(matches!(
        arch_from_gguf(&h),
        Err(GgufConfigError::MissingArchitecture)
    ));
}

#[test]
fn rejects_an_architecture_with_no_family() {
    // The exemplar has to be a string with NO family, and it has to be
    // re-picked whenever one gains a flow: this used to be "llama", which
    // ROADMAP Phase M2 made supported. Same maintenance as
    // `names_an_unsupported_but_real_ggml_type`. `llama4` is a registry row
    // with no decode flow (it replaced `phi3`, which gained one on 2026-11-20);
    // if that ever changes, pick another.
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "llama4")
        .q8_0_tensor("token_embd.weight", &[64, 128], 1)
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    match arch_from_gguf(&h) {
        Err(GgufConfigError::UnsupportedArchitecture { architecture }) => {
            assert_eq!(architecture, "llama4");
        }
        other => panic!("expected UnsupportedArchitecture, got {other:?}"),
    }
}

#[test]
fn rejects_a_missing_shape_key() {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "gemma4")
        .q8_0_tensor("token_embd.weight", &[64, 128], 1)
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    match arch_from_gguf(&h) {
        Err(GgufConfigError::MissingKey { key }) => assert_eq!(key, "gemma4.block_count"),
        other => panic!("expected MissingKey, got {other:?}"),
    }
}

/// A required `i64` field above `i64::MAX` must be refused rather than
/// wrapped into a plausible-looking negative shape.
#[test]
fn rejects_a_required_field_that_exceeds_i64() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    h.metadata.insert(
        "gemma4.block_count".to_string(),
        turbospark_repack::GgufValue::U64(u64::MAX),
    );
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, detail }) => {
            assert_eq!(key, "gemma4.block_count");
            assert!(detail.contains("i64"), "{detail}");
        }
        other => panic!("expected BadValue, got {other:?}"),
    }
}

/// A representable but implausibly large depth must be refused before the
/// gpt-oss mask builder allocates one byte per claimed layer.
#[test]
fn rejects_a_gpt_oss_layer_count_above_the_allocation_bound() {
    let (bytes, _) = build_synthetic_gpt_oss_gguf(SyntheticGptOssShape::default());
    let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    h.metadata.insert(
        "gpt-oss.block_count".to_string(),
        turbospark_repack::GgufValue::U64(4097),
    );
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, detail }) => {
            assert_eq!(key, "gpt-oss.block_count");
            assert!(detail.contains("between 1 and 4096"), "{detail}");
        }
        other => panic!("expected bounded block_count error, got {other:?}"),
    }
}

#[test]
fn rejects_a_zero_layer_model_before_building_its_mask() {
    let (bytes, _) = build_synthetic_gpt_oss_gguf(SyntheticGptOssShape::default());
    let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    h.metadata.insert(
        "gpt-oss.block_count".to_string(),
        turbospark_repack::GgufValue::U32(0),
    );
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, detail }) => {
            assert_eq!(key, "gpt-oss.block_count");
            assert!(detail.contains("between 1 and 4096"), "{detail}");
        }
        other => panic!("expected positive block_count error, got {other:?}"),
    }
}

/// Layer counts size per-layer allocations during import, so malformed GGUF
/// metadata must be rejected before any mask allocation is attempted.
#[test]
fn rejects_llama_block_counts_outside_the_model_limit() {
    for block_count in [0, 4097] {
        let (bytes, _) = GgufBuilder::new()
            .metadata_str("general.architecture", "llama")
            .metadata_u32("llama.block_count", block_count)
            .build();
        let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
        match arch_from_gguf(&h) {
            Err(GgufConfigError::BadValue { key, detail }) => {
                assert_eq!(key, "llama.block_count");
                assert!(detail.contains("between 1 and 4096"), "{detail}");
            }
            other => panic!("expected bounded block_count error, got {other:?}"),
        }
    }
}

/// A PRESENT optional `i64` field that cannot be read (here: above
/// `i64::MAX`) must be refused, not silently treated as an ABSENT key with
/// its default applied. Collapsing the two would read a corrupt or hostile
/// value as though the checkpoint had simply not published it.
///
/// Targets `attention.sliding_window` rather than `nextn_predict_layers`:
/// the latter is ALSO checked downstream (`mtp_blocks < 0`), so a silently
/// wrapped negative value would still redden that assertion for an
/// unrelated reason and the test could not tell the two checks apart. A
/// wrapped `sliding_window` has no such downstream check -- it would be
/// accepted and stored as -1 with no error at all.
#[test]
fn rejects_an_optional_field_that_is_present_but_exceeds_i64_rather_than_defaulting() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    h.metadata.insert(
        "gemma4.attention.sliding_window".to_string(),
        turbospark_repack::GgufValue::U64(u64::MAX),
    );
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, detail }) => {
            assert_eq!(key, "gemma4.attention.sliding_window");
            assert!(detail.contains("i64"), "{detail}");
        }
        other => panic!("expected BadValue naming attention.sliding_window, got {other:?}"),
    }
}

/// A pattern whose length disagrees with `block_count` must be an error,
/// not a silently truncated or zero-extended mask.
#[test]
fn rejects_a_layer_pattern_of_the_wrong_length() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    // Claim four layers while the pattern still describes two.
    h.metadata.insert(
        "gemma4.block_count".to_string(),
        turbospark_repack::GgufValue::U32(4),
    );
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, .. }) => {
            assert_eq!(key, "gemma4.attention.sliding_window_pattern");
        }
        other => panic!("expected BadValue, got {other:?}"),
    }
}

/// A minimal `qwen35moe` (QwenGdnMoe) header, the family whose
/// `linear_attention` derivation reads the `ssm.*` keys.
fn qwen_gdn_moe_header(inner_size: u32, time_step_rank: u32) -> Vec<u8> {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "qwen35moe")
        .metadata_u32("qwen35moe.block_count", 1)
        .metadata_u32("qwen35moe.embedding_length", 64)
        .metadata_u32("qwen35moe.attention.head_count", 4)
        .metadata_u32("qwen35moe.attention.head_count_kv", 2)
        .metadata_u32("qwen35moe.expert_count", 4)
        .metadata_u32("qwen35moe.expert_used_count", 2)
        .metadata_u32("qwen35moe.expert_feed_forward_length", 16)
        .metadata_u32("qwen35moe.full_attention_interval", 4)
        .metadata_u32("qwen35moe.ssm.group_count", 1)
        .metadata_u32("qwen35moe.ssm.time_step_rank", time_step_rank)
        .metadata_u32("qwen35moe.ssm.state_size", 32)
        .metadata_u32("qwen35moe.ssm.inner_size", inner_size)
        .metadata_u32("qwen35moe.ssm.conv_kernel", 2)
        .q8_0_tensor("token_embd.weight", &[64, 256], 1)
        .build();
    bytes
}

/// `value_head_dim` is DERIVED (`ssm.inner_size / ssm.time_step_rank`), not
/// published, so a file whose `inner_size` is not a whole multiple of
/// `time_step_rank` must be refused rather than silently floor-divided into
/// a smaller, plausible-looking head width.
#[test]
fn rejects_an_inner_size_that_is_not_a_whole_multiple_of_the_head_count() {
    let bytes = qwen_gdn_moe_header(130, 4); // 130 / 4 floors to 32, remainder 2
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, .. }) => {
            assert_eq!(key, "qwen35moe.ssm.inner_size");
        }
        other => panic!("expected BadValue, got {other:?}"),
    }
}

/// The ordinary, evenly-divisible case must still derive correctly.
#[test]
fn derives_value_head_dim_when_inner_size_divides_evenly() {
    let bytes = qwen_gdn_moe_header(128, 4);
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    let a = arch_from_gguf(&h).expect("arch");
    assert_eq!(a.linear_attention.value_head_dim, 32);
}

#[test]
fn rejects_zero_linear_attention_inner_size() {
    let bytes = qwen_gdn_moe_header(0, 4);
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    match arch_from_gguf(&h) {
        Err(GgufConfigError::BadValue { key, detail }) => {
            assert_eq!(key, "qwen35moe.ssm.inner_size");
            assert_eq!(detail, "must be positive");
        }
        other => panic!("expected BadValue, got {other:?}"),
    }
}

#[test]
fn rejects_a_file_with_no_embedding_tensor() {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "gemma4")
        .metadata_u32("gemma4.block_count", 1)
        .metadata_u32("gemma4.embedding_length", 64)
        .metadata_u32("gemma4.attention.head_count", 4)
        .metadata_u32("gemma4.expert_count", 4)
        .metadata_u32("gemma4.expert_used_count", 2)
        .metadata_u32("gemma4.expert_feed_forward_length", 16)
        .q8_0_tensor("output_norm.weight", &[64], 1)
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    match arch_from_gguf(&h) {
        Err(GgufConfigError::MissingTensor { name }) => assert_eq!(name, "token_embd.weight"),
        other => panic!("expected MissingTensor, got {other:?}"),
    }
}

#[test]
fn rejects_an_embedding_whose_width_disagrees_with_metadata() {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "llama")
        .metadata_u32("llama.block_count", 1)
        .metadata_u32("llama.embedding_length", 96)
        .metadata_u32("llama.attention.head_count", 8)
        .metadata_u32("llama.feed_forward_length", 128)
        .metadata_f32("llama.rope.freq_base", 10_000.0)
        .q8_0_tensor("token_embd.weight", &[64, 2], 1)
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    let error = arch_from_gguf(&h).unwrap_err().to_string();
    assert!(
        error.contains("expected [96, vocab], got [64, 2]"),
        "{error}"
    );
}

#[test]
fn rejects_quantized_embedding_blocks_that_straddle_rows() {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "llama")
        .metadata_u32("llama.block_count", 1)
        .metadata_u32("llama.embedding_length", 384)
        .metadata_u32("llama.attention.head_count", 8)
        .metadata_u32("llama.feed_forward_length", 512)
        .metadata_f32("llama.rope.freq_base", 10_000.0)
        // Three complete Q4_K blocks in total, but one and a half per row.
        .tensor("token_embd.weight", 12, &[384, 2], vec![0; 3 * 144])
        .build();
    let h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
    let error = arch_from_gguf(&h).unwrap_err().to_string();
    assert!(
        error.contains("row width 384 is not divisible by the type-12 block size 256"),
        "{error}"
    );
}

/// A dense header on the shared llama flow with extra metadata, `(suffix,
/// value)` pairs under the architecture's own prefix.
fn llama_flow_arch(
    architecture: &str,
    extra: &[(&str, GgufValue)],
) -> Result<model_io::ArchConfig, GgufConfigError> {
    let mut b = GgufBuilder::new().metadata_str("general.architecture", architecture);
    for (key, value) in [
        ("block_count", 1),
        ("context_length", 4096),
        ("embedding_length", 128),
        ("feed_forward_length", 256),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
    ] {
        b = b.metadata_u32(&format!("{architecture}.{key}"), value);
    }
    for (key, value) in extra {
        b = b.metadata(&format!("{architecture}.{key}"), value.clone());
    }
    b = b.q8_0_tensor("token_embd.weight", &[128, 256], 1);
    if architecture == "phi3" {
        b = b
            .f32_tensor("rope_factors_short.weight", &[32], 2)
            .f32_tensor("rope_factors_long.weight", &[32], 3)
            .metadata_f32("phi3.rope.scaling.attn_factor", 1.25)
            .metadata_u32("phi3.rope.scaling.original_context_length", 4096);
    }
    let (bytes, _) = b.build();
    arch_from_gguf(&parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse"))
}

fn refused_key(result: Result<model_io::ArchConfig, GgufConfigError>) -> String {
    match result {
        Err(GgufConfigError::BadValue { key, .. }) => key,
        other => panic!("expected a refused value, got {other:?}"),
    }
}

const RMS_KEY: &str = "attention.layer_norm_rms_epsilon";

/// The llama flow runs these architectures at RMS epsilon 1e-5. MiniCPM5,
/// Yi 1.5 and DeepSeek-Coder publish 1e-6 under the same architecture name,
/// and `llama_config.rs` refuses them on the safetensors path.
#[test]
fn llama_and_phi3_refuse_an_rms_epsilon_the_flow_does_not_run() {
    for architecture in ["llama", "phi3"] {
        let with = |eps: f32| llama_flow_arch(architecture, &[(RMS_KEY, GgufValue::F32(eps))]);
        assert_eq!(refused_key(with(1e-6)), format!("{architecture}.{RMS_KEY}"));
        assert!(with(1e-5).is_ok());
        assert!(llama_flow_arch(architecture, &[]).is_ok());
    }
}

/// The llama flow applies LongRoPE (phi3) and nothing else, so any other
/// scaling that is not the identity must be refused, not dropped.
#[test]
fn the_llama_flow_refuses_rope_scaling_it_does_not_apply() {
    let scaled = |architecture: &str, kind: Option<&str>, factor: Option<f32>| {
        let mut extra = Vec::new();
        if architecture.starts_with("qwen") {
            extra.push((RMS_KEY, GgufValue::F32(1e-6)));
        }
        if let Some(kind) = kind {
            extra.push(("rope.scaling.type", GgufValue::String(kind.into())));
        }
        if let Some(factor) = factor {
            extra.push(("rope.scaling.factor", GgufValue::F32(factor)));
        }
        if architecture != "phi3" {
            extra.push(("rope.scaling.original_context_length", GgufValue::U32(4096)));
        }
        llama_flow_arch(architecture, &extra)
    };
    for architecture in ["llama", "qwen2", "qwen3", "phi3"] {
        let key = |suffix: &str| format!("{architecture}.rope.scaling.{suffix}");
        for kind in ["linear", "yarn"] {
            assert_eq!(
                refused_key(scaled(architecture, Some(kind), Some(4.0))),
                key("factor"),
                "{architecture} {kind}"
            );
            assert!(scaled(architecture, Some(kind), Some(1.0)).is_ok());
        }
        // llama.cpp reads a factor with no type as linear scaling, and
        // ignores the factor when the type is `none`.
        assert_eq!(
            refused_key(scaled(architecture, None, Some(4.0))),
            key("factor")
        );
        assert!(scaled(architecture, None, None).is_ok());
        assert!(scaled(architecture, Some("none"), Some(4.0)).is_ok());
        assert_eq!(
            refused_key(scaled(architecture, Some("dynamic"), None)),
            key("type")
        );
        // Only phi3 carries the factor vectors LongRoPE needs.
        let longrope = scaled(architecture, Some("longrope"), None);
        if architecture == "phi3" {
            assert!(longrope.expect("phi3 LongRoPE").rope_scaling.is_longrope());
        } else {
            assert_eq!(refused_key(longrope), key("type"));
        }
    }
    // The key llama.cpp used before `rope.scaling.factor`.
    assert_eq!(
        refused_key(llama_flow_arch(
            "llama",
            &[("rope.scale_linear", GgufValue::F32(4.0))]
        )),
        "llama.rope.scale_linear"
    );
}

/// The two MoE families on the same flow.
#[test]
fn llama_flow_moe_families_refuse_rope_scaling_too() {
    for (architecture, bytes) in [
        ("qwen3moe", qwen3moe_header()),
        (
            "minimax-m2",
            turbospark_repack::build_synthetic_minimax_gguf().0,
        ),
    ] {
        let mut h = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
        arch_from_gguf(&h).expect("the unscaled header derives");
        for (key, value) in [
            ("type", GgufValue::String("linear".into())),
            ("factor", GgufValue::F32(4.0)),
        ] {
            h.metadata
                .insert(format!("{architecture}.rope.scaling.{key}"), value);
        }
        assert_eq!(
            refused_key(arch_from_gguf(&h)),
            format!("{architecture}.rope.scaling.factor")
        );
    }
}

/// One header per remaining family whose flow hands its kernels a bare theta.
fn unscaled_flow_headers() -> Vec<(&'static str, Vec<u8>)> {
    let pattern = |n: usize| {
        GgufValue::Array(
            (0..n)
                .map(|l| GgufValue::Bool(l % 4 != 3))
                .collect::<Vec<_>>(),
        )
    };
    let windowed = |a: &'static str, kv_heads: GgufValue| {
        GgufBuilder::new()
            .metadata_str("general.architecture", a)
            .metadata_u32(&format!("{a}.block_count"), 4)
            .metadata_u32(&format!("{a}.embedding_length"), 128)
            .metadata_u32(&format!("{a}.feed_forward_length"), 256)
            .metadata_u32(&format!("{a}.attention.head_count"), 4)
            .metadata(&format!("{a}.attention.head_count_kv"), kv_heads)
            .metadata_u32(&format!("{a}.attention.key_length"), 32)
            .metadata_u32(&format!("{a}.attention.value_length"), 32)
            .metadata_u32(&format!("{a}.attention.sliding_window"), 64)
            .metadata(&format!("{a}.attention.sliding_window_pattern"), pattern(4))
            .metadata_f32(&format!("{a}.rope.freq_base"), 500_000.0)
            .q8_0_tensor("token_embd.weight", &[128, 256], 1)
    };
    vec![
        (
            "gemma4",
            build_synthetic_gemma4_gguf(SyntheticGgufShape::default()).0,
        ),
        ("qwen35moe", qwen_gdn_moe_header(128, 4)),
        (
            "qwen35",
            turbospark_repack::build_synthetic_qwen35_dense_gguf(false).0,
        ),
        (
            "qwen4exp",
            turbospark_repack::build_synthetic_qwen4exp_gguf(true, false, 0),
        ),
        (
            "spark2_5",
            windowed("spark2_5", GgufValue::U32(2))
                .metadata_f32("spark2_5.rope.freq_base_swa", 10_000.0)
                .metadata_u32("spark2_5.rope.dimension_count", 8)
                .metadata_u32("spark2_5.rope.dimension_count_swa", 32)
                .build()
                .0,
        ),
        (
            "lfm3",
            windowed(
                "lfm3",
                // Zero marks a short-conv layer.
                GgufValue::Array([2, 2, 2, 0].map(GgufValue::U32).to_vec()),
            )
            .metadata_f32("lfm3.attention.layer_norm_rms_epsilon", 1e-5)
            .metadata_f32("lfm3.rope.freq_base_swa", 10_000.0)
            .metadata_u32("lfm3.rope.dimension_count", 32)
            .metadata_u32("lfm3.shortconv.l_cache", 3)
            .build()
            .0,
        ),
        (
            "muse-glimmer",
            windowed("muse-glimmer", GgufValue::U32(2))
                .metadata_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
                .metadata_f32("muse-glimmer.final_logit_softcapping", 20.0)
                .metadata_f32("muse-glimmer.logit_scale", 0.196_116_13)
                .q8_0_tensor("output.weight", &[128, 256], 2)
                .build()
                .0,
        ),
    ]
}

/// Dropping the scaling installs a model that decodes fluently at the wrong
/// frequencies, so the import refuses it.
#[test]
fn flows_that_apply_no_rope_scaling_refuse_it() {
    for (architecture, bytes) in unscaled_flow_headers() {
        let base = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).unwrap();
        let with = |keys: &[(&str, GgufValue)]| {
            let mut h = base.clone();
            for (key, value) in keys {
                h.metadata
                    .insert(format!("{architecture}.rope.{key}"), value.clone());
            }
            arch_from_gguf(&h)
        };
        let kind = |s: &str| ("scaling.type", GgufValue::String(s.into()));
        let factor = |f: f32| ("scaling.factor", GgufValue::F32(f));

        let plain = with(&[]).unwrap_or_else(|e| panic!("{architecture} derives: {e}"));
        let context = ("scaling.original_context_length", GgufValue::U32(4096));
        for keys in [
            vec![kind("linear"), factor(4.0)],
            vec![factor(4.0)],
            vec![kind("yarn"), factor(4.0), context],
        ] {
            assert_eq!(
                refused_key(with(&keys)),
                format!("{architecture}.rope.scaling.factor"),
                "{keys:?}"
            );
        }
        // Declared but without effect.
        for keys in [
            vec![kind("none")],
            vec![kind("none"), factor(4.0)],
            vec![kind("linear"), factor(1.0)],
        ] {
            assert_eq!(with(&keys).unwrap(), plain, "{architecture} {keys:?}");
        }
    }
}
