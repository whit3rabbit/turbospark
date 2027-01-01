use crate::arch_config::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig,
    Mistral5Config, MlaConfig, ModelFamily, PleConfig, RopeScalingConfig, VisionConfig,
    ML5_FFN_DENSE, ML5_FFN_MOE, ML5_FFN_NONE,
};

/// NemoChonk-Nano-95B-A7B's `hybrid_layer_pattern`, verbatim from its
/// `config.json`. One block is a mixer symbol (`M` gated DeltaProduct, `*`
/// full attention) followed by at most one FFN symbol (`-` dense, `E` MoE);
/// a mixer with no FFN symbol after it has no FFN block.
pub const MISTRAL5_NANO_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Canonical `mistral_large5` baseline: NemoChonk-Nano-95B-A7B-Preview,
/// pinned to the witness `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`
/// (MLX: affine 8-bit g64 trunk, MXFP4 g32 routed experts). Read off its
/// `config.json` and safetensors index; the layer flow is jundot/omlx#6567's
/// `omlx/patches/mistral_large5/` (main at `89611ae6` or later).
///
/// Layer flow, per layer `i` of 40, on three residual streams `s[3][3072]`
/// (all three start as `embed(tok)`, no sqrt(hidden) scale):
///
/// ```text
/// read(L)  = rms(sum_j sigmoid(L.read_logit[j]) * s[j]) * norm   # mix rounded to io dtype first
/// write(L, y): s[j] = s[j] * (1 - 0.1*sigmoid(-L.retention_logit[j]))
///                     + y * 2*sigmoid(L.write_logit[j])
/// xa = read(attention_wide_residual, input_layernorm)
/// xs = read(mlp.shortcut_wide_residual, mlp.shortcut_norm)      # MoE layers only, BEFORE the mixer
/// y  = gdp(xa)       if mask[i] == 7    # 24 heads, k 128, v 64, 3 Householder steps
///      nope_mqa(xa)  if mask[i] == 1    # 16 q heads, 1 kv head, d 256, scale 1/16, no rope
/// write(attention_wide_residual, y)
/// ffn[i] == none : done
/// f  = read(ffn_wide_residual, post_attention_layernorm)
/// ffn[i] == dense: o = w2(crelu2(w1 f))                       # 12288, crelu2 = relu(16 tanh(x/16))^2
/// ffn[i] == moe  : top10 of sigmoid(gate xs) + router_biases  # bias selects only
///                  w = sigmoid at top10, renormalised, * 3.16
///                  r = routed_expert_down_proj(xs)            # 3072 -> 768
///                  r = sum_k w_k * W2_k crelu2(W1_k r)        # MXFP4 experts in the 768 latent
///                  o = routed_expert_up_proj(rms(r) * routed_expert_norm) + shared(f)
/// write(ffn_wide_residual, o)
/// ```
///
/// then `rms(read(wide_residual_readout)) * norm -> lm_head` (untied, in
/// fp32) returns logits; no softcap.
///
/// **`intermediate_size` is the SHARED expert's width** (4096 =
/// `moe_intermediate_size * n_shared_experts`), as on every family here. The
/// dense FFN's 12288 is [`Mistral5Config::dense_intermediate_size`]: the dense
/// layers are not a leading run (0, 1, 38 and 39), so
/// `dense_lead_intermediate_size` would misdescribe them.
///
/// **`linear_attention` carries the GDP shapes but `has_linear_attention_layers`
/// is false**, because that tests for mask 2. Nothing GDN-shaped runs here.
///
/// **NoPE everywhere**: `rope_theta` and `full_rope_theta` are zero. The
/// attention scale `256^-0.5 = 0.0625` is a binary fraction.
pub fn mistral5_nano_95b_a7b() -> ArchConfig {
    let (mask, ffn) = mistral5_layer_pattern(MISTRAL5_NANO_PATTERN)
        .expect("the published hybrid_layer_pattern parses");
    ArchConfig {
        hidden_size: 3072,
        // The shared expert's width. See the header.
        intermediate_size: 4096,
        moe_intermediate_size: 4096,
        num_heads: 16,
        num_kv_heads: 1,
        num_full_kv_heads: 1,
        head_dim: 256,
        full_head_dim: 256,
        vocab_size: 262_144,
        sliding_window: 0,
        final_logit_softcap: 0.0,
        rope_theta: 0.0,
        full_rope_theta: 0.0,
        partial_rotary_factor: 1.0,
        num_layers: 40,
        num_dense_leading_layers: 0,
        dense_lead_intermediate_size: 0,
        num_experts: 512,
        top_k_experts: 10,
        tie_word_embeddings: false,
        // `qkv_proj` packs a real, separate V row block.
        attention_k_eq_v: false,
        full_attention_layer_mask: mask,
        hidden_activation: "clamped_relu2".to_string(),
        family: ModelFamily::MistralLarge5,
        attn_output_gate: false,
        attention_scale: 0.0625,
        embedding_scaled_by_sqrt_hidden: false,
        router_scaled: false,
        ffn_sandwich_norms: false,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: LinearAttentionConfig {
            num_k_heads: 24,
            num_v_heads: 24,
            key_head_dim: 128,
            value_head_dim: 64,
            conv_kernel_size: 4,
            output_gate_sigmoid: false,
            source_v_heads_grouped: false,
        },
        mla: MlaConfig::NONE,
        compressed_attention: CompressedAttentionConfig::NONE,
        hyper_connections: HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "sigmoid".to_string(),
        routed_scaling_factor: 3.16,
        swiglu_limit: 0.0,
        rope_scaling: RopeScalingConfig::NONE,
        vision: VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: Mistral5Config {
            ffn_layer_kinds: ffn,
            dense_intermediate_size: 12_288,
            num_residual_streams: 3,
            wide_residual_max_forget: 0.1,
            num_householder: 3,
            moe_latent_size: 768,
            activation_clamp: 16.0,
            index_n_heads: 4,
            index_head_dim: 128,
            index_top_k: 2048,
        },
        mamba2: crate::Mamba2Config::NONE,
        ple: PleConfig::NONE,
    }
}

/// Splits a `hybrid_layer_pattern` into the attention mask (7 for `M`, 1 for
/// `*`) and the FFN kinds, following oMLX's `parse_hybrid_layer_pattern`.
///
/// A second derivation, on purpose: the repack parser reads the
/// `layer_types` / `ffn_layer_types` LISTS, and its headline test compares
/// against this baseline, which is built from the PATTERN STRING. A
/// checkpoint whose two spellings disagree fails that test.
pub fn mistral5_layer_pattern(pattern: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut mask = Vec::new();
    let mut ffn: Vec<u8> = Vec::new();
    for (index, symbol) in pattern.chars().enumerate() {
        match symbol {
            'M' | '*' => {
                mask.push(if symbol == 'M' { 7 } else { 1 });
                ffn.push(ML5_FFN_NONE);
            }
            '-' | 'E' if ffn.last() == Some(&ML5_FFN_NONE) => {
                *ffn.last_mut().expect("checked above") = if symbol == '-' {
                    ML5_FFN_DENSE
                } else {
                    ML5_FFN_MOE
                };
            }
            _ => {
                return Err(format!(
                    "unexpected {symbol:?} at position {index} of hybrid_layer_pattern: a block \
                     is a mixer (M or *) and at most one FFN (- or E)"
                ))
            }
        }
    }
    Ok((mask, ffn))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indices(v: &[u8], want: u8) -> Vec<usize> {
        v.iter()
            .enumerate()
            .filter(|(_, &m)| m == want)
            .map(|(i, _)| i)
            .collect()
    }

    // The published `layer_types` and `ffn_layer_types`, read off
    // config.json by hand, so the pattern parser is checked against the
    // other spelling the checkpoint carries.
    #[test]
    fn pattern_matches_published_layer_lists() {
        let a = mistral5_nano_95b_a7b();
        assert_eq!(a.full_attention_layer_mask.len(), 40);
        assert_eq!(
            indices(&a.full_attention_layer_mask, 1),
            vec![3, 7, 12, 17, 22, 27, 32, 36]
        );
        assert_eq!(indices(&a.full_attention_layer_mask, 7).len(), 32);
        let ffn = &a.mistral5.ffn_layer_kinds;
        assert_eq!(indices(ffn, ML5_FFN_DENSE), vec![0, 1, 38, 39]);
        assert_eq!(
            indices(ffn, ML5_FFN_NONE),
            vec![2, 6, 11, 16, 21, 26, 31, 35]
        );
        assert_eq!(indices(ffn, ML5_FFN_MOE).len(), 28);
    }

    #[test]
    fn routed_layers_are_the_moe_layers_in_order() {
        let a = mistral5_nano_95b_a7b();
        let routed = a.routed_layers();
        assert_eq!(routed.len(), 28);
        assert_eq!(&routed[..4], &[3, 4, 5, 7]);
        assert_eq!(a.routed_position(7), Some(3));
        assert_eq!(a.routed_position(6), None);
        assert_eq!(a.routed_position(0), None);
        assert!(a.has_gdp_layers());
        // Mask 7 is not mask 2: no GDN helper may see these layers.
        assert!(!a.has_linear_attention_layers());
    }

    #[test]
    fn pattern_refuses_an_ffn_without_a_mixer_or_two_ffns() {
        assert!(mistral5_layer_pattern("-M").is_err());
        assert!(mistral5_layer_pattern("M-E").is_err());
        assert!(mistral5_layer_pattern("MX").is_err());
    }
}
