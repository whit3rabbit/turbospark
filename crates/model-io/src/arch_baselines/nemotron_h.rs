use crate::arch_config::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig,
    Mamba2Config, Mistral5Config, MlaConfig, ModelFamily, PleConfig, RopeScalingConfig,
    VisionConfig,
};

/// Nemotron 3 Nano 30B-A3B's `hybrid_override_pattern`, verbatim from its
/// `config.json`: one symbol per layer, `M` Mamba-2, `*` attention, `E` MoE.
pub const NEMOTRON_H_30B_PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

/// Canonical `nemotron_h` baseline: Nemotron Labs Cascade 3 30B-A3B, pinned
/// to the witness `mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @
/// `4c140920741482913ea9cc9071387fba1395e226` (affine 4-bit, group 64).
///
/// Layer flow, 52 layers, each `x = x + mixer(rms_norm(x, 1e-5))`, then
/// `norm_f` and an untied head (no embedding scale, no logit softcap):
///
/// ```text
/// mask 8: g, u, dt = split(in_proj(x), [4096, 6144, 64])
///         X, B, C  = split(silu(conv4(u) + bias), [4096, 1024, 1024])
///         dt = softplus(dt + dt_bias); S = exp(-exp(A_log) dt) S + dt B X
///         y  = C . S + D X
///         out_proj(rms_group8(y * silu(g)) * w)
/// mask 1: GQA 32/2, d 128, scale 1/sqrt(128), NO rope, no bias
/// mask 9: p = sigmoid(gate x); top 6 of p + bias; w = p / sum(p) * 2.5
///         sum_i w_i fc2_i(relu(fc1_i x)^2) + down(relu(up x)^2)
/// ```
///
/// `rope_theta` is 0 here although the config carries 10000: neither
/// `modeling_nemotron_h.py`, mlx-lm nor llama.cpp rotates anything.
pub fn nemotron_h_30b_a3b() -> ArchConfig {
    ArchConfig {
        hidden_size: 2688,
        // `moe_shared_expert_intermediate_size`.
        intermediate_size: 3712,
        moe_intermediate_size: 1856,
        num_heads: 32,
        num_kv_heads: 2,
        num_full_kv_heads: 2,
        head_dim: 128,
        full_head_dim: 128,
        vocab_size: 131_072,
        sliding_window: 0,
        final_logit_softcap: 0.0,
        rope_theta: 0.0,
        full_rope_theta: 0.0,
        partial_rotary_factor: 1.0,
        num_layers: 52,
        num_dense_leading_layers: 0,
        dense_lead_intermediate_size: 0,
        num_experts: 128,
        top_k_experts: 6,
        tie_word_embeddings: false,
        attention_k_eq_v: false,
        full_attention_layer_mask: nemotron_h_layer_mask(NEMOTRON_H_30B_PATTERN)
            .expect("the published pattern parses"),
        hidden_activation: "relu2".to_string(),
        family: ModelFamily::NemotronH,
        attn_output_gate: false,
        attention_scale: 0.088_388_347_648_318_45,
        embedding_scaled_by_sqrt_hidden: false,
        router_scaled: false,
        ffn_sandwich_norms: false,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: LinearAttentionConfig::NONE,
        mla: MlaConfig::NONE,
        compressed_attention: CompressedAttentionConfig::NONE,
        hyper_connections: HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "sigmoid".to_string(),
        routed_scaling_factor: 2.5,
        swiglu_limit: 0.0,
        rope_scaling: RopeScalingConfig::NONE,
        vision: VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: Mistral5Config::NONE,
        mamba2: Mamba2Config {
            num_heads: 64,
            head_dim: 64,
            state_size: 128,
            num_groups: 8,
            conv_kernel_size: 4,
        },
        ple: PleConfig::NONE,
    }
}

/// Layer mask of a `hybrid_override_pattern`: 8 for `M`, 1 for `*`, 9 for
/// `E`. `-` (a dense FFN layer, Nemotron-H 1) has no flow here.
pub fn nemotron_h_layer_mask(pattern: &str) -> Result<Vec<u8>, String> {
    pattern
        .chars()
        .enumerate()
        .map(|(i, symbol)| match symbol {
            'M' => Ok(8),
            '*' => Ok(1),
            'E' => Ok(9),
            '-' => Err(format!(
                "layer {i} is a dense FFN layer (-), which this port does not run"
            )),
            _ => Err(format!("layer {i} has unknown kind {symbol:?}")),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Indices read off the GGUF's per-layer `attention.head_count_kv` and
    // `feed_forward_length` arrays, the checkpoint's other spelling of the
    // same facts.
    #[test]
    fn pattern_matches_the_per_layer_arrays() {
        let a = nemotron_h_30b_a3b();
        let mask = &a.full_attention_layer_mask;
        assert_eq!(mask.len(), 52);
        let at = |k: u8| -> Vec<usize> { (0..52).filter(|&l| mask[l] == k).collect() };
        assert_eq!(at(1), vec![5, 12, 19, 26, 33, 42]);
        assert_eq!((at(8).len(), at(9).len()), (23, 23));
        assert_eq!(a.routed_layers(), at(9));
        assert_eq!(a.routed_position(1), Some(0));
        assert_eq!(a.routed_position(0), None);
        assert!(!a.has_linear_attention_layers() && !a.has_gdp_layers());
    }

    #[test]
    fn projection_widths_match_the_checkpoint_tensors() {
        let m = nemotron_h_30b_a3b().mamba2;
        assert_eq!(
            (m.inner_size(), m.conv_channels(), m.in_proj_rows()),
            (4096, 6144, 10_304)
        );
    }

    #[test]
    fn a_dense_or_unknown_layer_is_refused() {
        assert!(nemotron_h_layer_mask("ME-").unwrap_err().contains("dense"));
        assert!(nemotron_h_layer_mask("MEX")
            .unwrap_err()
            .contains("unknown"));
    }
}
