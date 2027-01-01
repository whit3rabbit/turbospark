//! `nemotron_h_moe` metadata. The refusals are the ones
//! `nemotron_h_config.rs` makes for a `config.json`, under the GGUF's keys.

use model_io::{ArchConfig, Mamba2Config};

use super::meta::Meta;
use super::GgufConfigError;
use crate::gguf_header::GgufValue;

/// A per-layer integer array of exactly `num_layers` entries.
fn per_layer(m: &Meta<'_>, suffix: &str, num_layers: usize) -> Result<Vec<u64>, GgufConfigError> {
    let bad = |detail: String| GgufConfigError::BadValue {
        key: m.key(suffix),
        detail,
    };
    let values: Option<Vec<u64>> = m
        .opt(suffix)
        .and_then(GgufValue::as_array)
        .and_then(|a| a.iter().map(GgufValue::as_u64).collect());
    let values = values.ok_or_else(|| bad("Nemotron-H needs a per-layer integer array".into()))?;
    if values.len() != num_layers {
        return Err(bad(format!(
            "{} entries for {num_layers} layers",
            values.len()
        )));
    }
    Ok(values)
}

/// The layer kinds: an FFN width marks a MoE layer (9), a KV head count an
/// attention layer (1), neither a Mamba-2 layer (8). llama.cpp's own test.
pub fn nemotron_h_moe_layer_mask(
    m: &Meta<'_>,
    num_layers: usize,
) -> Result<Vec<u8>, GgufConfigError> {
    let ffn = per_layer(m, "feed_forward_length", num_layers)?;
    let kv = per_layer(m, "attention.head_count_kv", num_layers)?;
    let bad = |suffix: &str, detail: String| {
        Err(GgufConfigError::BadValue {
            key: m.key(suffix),
            detail,
        })
    };
    let width = m.u64("expert_feed_forward_length")?;
    if let Some(l) = ffn.iter().position(|&w| w != 0 && w != width) {
        return bad(
            "feed_forward_length",
            format!("layer {l} is {} wide, the experts {width}", ffn[l]),
        );
    }
    // The flow runs one KV head count for the whole model.
    let heads = kv.iter().copied().find(|&h| h != 0);
    if let Some(l) = kv.iter().position(|&h| h != 0 && Some(h) != heads) {
        return bad(
            "attention.head_count_kv",
            format!("layer {l} has {} KV heads, an earlier one differs", kv[l]),
        );
    }
    ffn.iter()
        .zip(&kv)
        .enumerate()
        .map(|(l, kinds)| match kinds {
            (0, 0) => Ok(8),
            (0, _) => Ok(1),
            (_, 0) => Ok(9),
            _ => Err(GgufConfigError::BadValue {
                key: m.key("feed_forward_length"),
                detail: format!("layer {l} has both an FFN and attention"),
            }),
        })
        .collect()
}

/// Everything the generic derivation cannot know, and the checks that keep an
/// unimplemented variant from decoding fluently.
pub fn derive_nemotron_h_extensions(
    m: &Meta<'_>,
    arch: &mut ArchConfig,
) -> Result<(), GgufConfigError> {
    let bad = |suffix: &str, detail: String| {
        Err(GgufConfigError::BadValue {
            key: m.key(suffix),
            detail,
        })
    };
    let eps = m.opt_f64("attention.layer_norm_rms_epsilon");
    if eps.map(|v| v as f32) != Some(1e-5f32) {
        return bad(
            "attention.layer_norm_rms_epsilon",
            format!("Nemotron-H requires 1e-5, got {eps:?}"),
        );
    }
    // Absent keys mean the wanted value; llama.cpp's graph fixes the sigmoid.
    for (suffix, want) in [
        ("expert_group_count", 1),
        ("expert_group_used_count", 1),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("nextn_predict_layers", 0),
        ("attention.value_length", arch.full_head_dim),
    ] {
        if let Some(got) = m.opt_i64(suffix)?.filter(|&got| got != want) {
            return bad(suffix, format!("Nemotron-H requires {want}, got {got}"));
        }
    }
    if !matches!(m.opt("expert_weights_norm"), Some(GgufValue::Bool(true))) {
        return bad("expert_weights_norm", "Nemotron-H requires true".into());
    }
    if arch.tie_word_embeddings {
        return Err(GgufConfigError::MissingTensor {
            name: "output.weight".into(),
        });
    }

    let scale = m.opt_f64("expert_weights_scale");
    arch.routed_scaling_factor = match scale.filter(|v| v.is_finite() && *v > 0.0) {
        Some(v) => v,
        None => {
            return bad(
                "expert_weights_scale",
                format!("must be positive and finite, got {scale:?}"),
            )
        }
    };
    // Published, and applied by no reference: attention rotates nothing.
    arch.rope_theta = 0.0;
    arch.full_rope_theta = 0.0;
    arch.attention_scale = (arch.full_head_dim as f64).powf(-0.5);

    let positive = |suffix: &str| -> Result<i64, GgufConfigError> {
        let v = m.i64(suffix)?;
        if v <= 0 {
            bad(suffix, "must be positive".into())?;
        }
        Ok(v)
    };
    let inner = positive("ssm.inner_size")?;
    // The converter writes the Mamba-2 head count under this key.
    let num_heads = positive("ssm.time_step_rank")?;
    if inner % num_heads != 0 {
        return bad(
            "ssm.inner_size",
            format!("{inner} is not a multiple of {num_heads} heads"),
        );
    }
    arch.mamba2 = Mamba2Config {
        num_heads,
        head_dim: inner / num_heads,
        state_size: positive("ssm.state_size")?,
        num_groups: positive("ssm.group_count")?,
        conv_kernel_size: positive("ssm.conv_kernel")?,
    };
    for (suffix, value) in [
        ("attention.head_count", arch.num_heads),
        ("attention.head_count_kv", arch.num_kv_heads),
        ("attention.key_length", arch.full_head_dim),
        ("expert_count", arch.num_experts),
        ("expert_used_count", arch.top_k_experts),
        ("expert_feed_forward_length", arch.moe_intermediate_size),
        ("expert_shared_feed_forward_length", arch.intermediate_size),
    ] {
        if value <= 0 {
            return bad(suffix, format!("must be positive, got {value}"));
        }
    }
    crate::nemotron_h_config::check_nemotron_h_shapes(arch).or_else(|e| bad("block_count", e))
}
