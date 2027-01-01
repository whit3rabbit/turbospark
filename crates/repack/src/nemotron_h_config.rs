//! Nemotron-H MoE intake (`model_type: "nemotron_h"`): `config.json`, its
//! quantization block, and the checkpoint's `backbone.*` names.
//!
//! The layer flow is the header of `model_io::nemotron_h_30b_a3b`, and the
//! references it was read from are in `docs/NEMOTRON_H_PHASE0.md`. Every
//! refusal below is a value those references read and the decode flow does not
//! implement.

use model_io::{ArchConfig, Mamba2Config, ModelFamily};

use crate::gemma4_checkpoint::{Gemma4Error, Gemma4Quant};
use crate::safetensors_header::SafetensorsHeader;

/// Parse a Nemotron-H configuration into the canonical architecture shape.
pub fn parse_nemotron_h_config(json: &str) -> Result<ArchConfig, Gemma4Error> {
    let cfg = |m: String| Gemma4Error::Config(m);
    let root: serde_json::Value = serde_json::from_str(json).map_err(|e| cfg(e.to_string()))?;
    crate::arch_registry::refuse_foreign_config(&root, ModelFamily::NemotronH).map_err(cfg)?;

    let int = |key: &str| -> Result<i64, Gemma4Error> {
        let v = root
            .get(key)
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| cfg(format!("missing {key}")))?;
        if v <= 0 {
            return Err(cfg(format!("{key} must be positive, got {v}")));
        }
        Ok(v)
    };

    // A key that is absent takes the reference's own default, which is the
    // wanted value for every row here. A present key must equal it.
    for (key, want) in [
        ("attention_bias", serde_json::json!(false)),
        ("mlp_bias", serde_json::json!(false)),
        ("use_bias", serde_json::json!(false)),
        ("mamba_proj_bias", serde_json::json!(false)),
        ("use_conv_bias", serde_json::json!(true)),
        ("tie_word_embeddings", serde_json::json!(false)),
        ("norm_topk_prob", serde_json::json!(true)),
        ("n_group", serde_json::json!(1)),
        ("topk_group", serde_json::json!(1)),
        ("n_shared_experts", serde_json::json!(1)),
        ("mamba_hidden_act", serde_json::json!("silu")),
        ("mlp_hidden_act", serde_json::json!("relu2")),
        ("layer_norm_epsilon", serde_json::json!(1e-5)),
        ("norm_eps", serde_json::json!(1e-5)),
    ] {
        let got = root.get(key).unwrap_or(&want);
        if *got != want {
            return Err(cfg(format!("Nemotron-H requires {key} {want}, got {got}")));
        }
    }
    // Nemotron 3 Super and Ultra run the experts in a narrower latent space,
    // through two more projections. Neither is wired.
    for key in ["moe_latent_size", "time_step_limit", "sliding_window"] {
        if let Some(v) = root.get(key).filter(|v| !v.is_null()) {
            return Err(cfg(format!("Nemotron-H with {key} {v} is not wired")));
        }
    }

    let hidden_size = int("hidden_size")?;
    let num_heads = int("num_attention_heads")?;
    let num_kv_heads = int("num_key_value_heads")?;
    let head_dim = int("head_dim")?;
    let num_layers = int("num_hidden_layers")?;
    let num_experts = int("n_routed_experts")?;
    let top_k_experts = int("num_experts_per_tok")?;
    let routed_scaling_factor = root
        .get("routed_scaling_factor")
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| cfg("routed_scaling_factor must be positive and finite".into()))?;

    let pattern = root
        .get("hybrid_override_pattern")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| cfg("missing hybrid_override_pattern".into()))?;
    let mask = model_io::nemotron_h_layer_mask(pattern).map_err(cfg)?;
    if mask.len() as i64 != num_layers {
        return Err(cfg(format!(
            "hybrid_override_pattern has {} layers, num_hidden_layers {num_layers}",
            mask.len()
        )));
    }

    let arch = ArchConfig {
        hidden_size,
        intermediate_size: int("moe_shared_expert_intermediate_size")?,
        moe_intermediate_size: int("moe_intermediate_size")?,
        num_heads,
        num_kv_heads,
        num_full_kv_heads: num_kv_heads,
        head_dim,
        full_head_dim: head_dim,
        vocab_size: int("vocab_size")?,
        num_layers,
        num_experts,
        top_k_experts,
        full_attention_layer_mask: mask,
        attention_scale: (head_dim as f64).powf(-0.5),
        routed_scaling_factor,
        mamba2: Mamba2Config {
            num_heads: int("mamba_num_heads")?,
            head_dim: int("mamba_head_dim")?,
            state_size: int("ssm_state_size")?,
            num_groups: int("n_groups")?,
            conv_kernel_size: int("conv_kernel")?,
        },
        // Everything else is fixed for the family, and the checks above
        // refused a config that says otherwise.
        ..model_io::nemotron_h_30b_a3b()
    };
    check_nemotron_h_shapes(&arch).map_err(cfg)?;
    Ok(arch)
}

/// The divisibility rules every Nemotron-H install must meet, from either
/// source format.
pub(crate) fn check_nemotron_h_shapes(a: &ArchConfig) -> Result<(), String> {
    if a.num_heads % a.num_kv_heads != 0 {
        return Err(format!(
            "{} attention heads are not divisible by {} key/value heads",
            a.num_heads, a.num_kv_heads
        ));
    }
    if a.top_k_experts > a.num_experts {
        return Err(format!(
            "top {} of {} experts",
            a.top_k_experts, a.num_experts
        ));
    }
    let m = &a.mamba2;
    if m.num_heads % m.num_groups != 0 {
        return Err(format!(
            "{} Mamba-2 heads are not divisible by {} groups",
            m.num_heads, m.num_groups
        ));
    }
    Ok(())
}

/// `config.json -> quantization` for Nemotron-H: affine 4-bit at group 64 on
/// every quantized tensor, which is the published conversion and the only
/// width the gateless expert kernels read. Per-tensor overrides are refused
/// rather than followed, because no witness has one.
pub fn parse_nemotron_h_quantization(json: &str) -> Result<Gemma4Quant, Gemma4Error> {
    let quant = crate::gemma4_checkpoint::parse_gemma4_quantization(json)?;
    let plain = quant.mode == crate::gemma4_checkpoint::QuantMode::Affine
        && quant.bits_overrides.is_empty()
        && quant.group_overrides.is_empty();
    if !plain || (quant.default_bits, quant.group_size) != (4, 64) {
        return Err(Gemma4Error::Config(format!(
            "Nemotron-H installs from MLX affine 4-bit group 64 with no per-tensor overrides; \
             this block is {}-bit group {} with {} overrides",
            quant.default_bits,
            quant.group_size,
            quant.bits_overrides.len().max(quant.group_overrides.len())
        )));
    }
    Ok(quant)
}

/// The install name of one checkpoint tensor. Companion suffixes (`.scales`,
/// `.biases`) follow the matrix.
///
/// EXHAUSTIVE, and an unknown name is an error: a latent projection or a
/// draft head filed as a resident tensor would install and never be read.
pub(crate) fn nemotron_h_canonical_name(name: &str) -> Result<String, String> {
    let unknown = || format!("{name} is not a Nemotron-H tensor this port knows");
    if name.starts_with("lm_head.") {
        return Ok(format!("language_model.{name}"));
    }
    let tail = name.strip_prefix("backbone.").ok_or_else(unknown)?;
    if let Some(rest) = tail.strip_prefix("embeddings.") {
        return Ok(format!("language_model.model.embed_tokens.{rest}"));
    }
    if tail == "norm_f.weight" {
        return Ok("language_model.model.norm.weight".to_string());
    }
    let (layer, rest) = tail
        .strip_prefix("layers.")
        .and_then(|t| t.split_once('.'))
        .filter(|(l, _)| l.parse::<usize>().is_ok())
        .ok_or_else(unknown)?;
    let mapped = if rest == "norm.weight" {
        "input_layernorm.weight".to_string()
    } else {
        let mixer = rest.strip_prefix("mixer.").ok_or_else(unknown)?;
        // Scalars per head, a bias and a norm have exact names. Everything
        // else is `<module>.<plane>`.
        let exact = [
            ("A_log", "mamba.A_log"),
            ("D", "mamba.D"),
            ("dt_bias", "mamba.dt_bias"),
            ("conv1d.weight", "mamba.conv1d.weight"),
            ("conv1d.bias", "mamba.conv1d.bias"),
            ("norm.weight", "mamba.norm.weight"),
            ("gate.weight", "mlp.gate.weight"),
            (
                "gate.e_score_correction_bias",
                "mlp.e_score_correction_bias",
            ),
        ];
        let modules = [
            ("in_proj", "mamba.in_proj"),
            ("out_proj", "mamba.out_proj"),
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("switch_mlp.fc1", "mlp.switch_mlp.up_proj"),
            ("switch_mlp.fc2", "mlp.switch_mlp.down_proj"),
            ("shared_experts.up_proj", "mlp.shared_expert.up_proj"),
            ("shared_experts.down_proj", "mlp.shared_expert.down_proj"),
        ];
        if let Some((_, to)) = exact.iter().find(|(from, _)| *from == mixer) {
            (*to).to_string()
        } else {
            let (module, plane) = mixer.rsplit_once('.').ok_or_else(unknown)?;
            let (_, to) = modules
                .iter()
                .find(|(from, _)| *from == module)
                .filter(|_| matches!(plane, "weight" | "scales" | "biases"))
                .ok_or_else(unknown)?;
            format!("{to}.{plane}")
        }
    };
    Ok(format!("language_model.model.layers.{layer}.{mapped}"))
}

/// Renames a shard header's `backbone.*` tensors onto the install namespace.
pub fn canonicalize_nemotron_h_header(header: &mut SafetensorsHeader) -> Result<(), Gemma4Error> {
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        let canonical = nemotron_h_canonical_name(&name).map_err(Gemma4Error::Config)?;
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(Gemma4Error::Config(format!(
                "two tensors rename to {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// Tensors written as FP32 rather than BF16: the router and its bias, whose
/// order decides which experts run, and the Mamba-2 per-head scalars, which
/// the kernels read as FP32. Widening BF16 is exact.
pub(crate) fn is_nemotron_h_fp32_tensor(name: &str) -> bool {
    [
        ".mlp.gate.weight",
        ".mlp.e_score_correction_bias",
        ".mamba.A_log",
        ".mamba.D",
        ".mamba.dt_bias",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
}
