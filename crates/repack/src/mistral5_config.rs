//! Mistral 5 `config.json` parsing (`model_type: "mistral_large5"`,
//! NemoChonk-Nano-95B-A7B).
//!
//! The reference implementation is jundot/omlx#6567
//! (`omlx/patches/mistral_large5/`, main at `89611ae6` or later). Every
//! refusal below is a value that reference reads and the decode flow will not
//! implement, stated at the door rather than discovered as fluent wrong
//! output. The layer flow is the header of
//! `model_io::mistral5_nano_95b_a7b`.

use model_io::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig, MlaConfig,
    ModelFamily, PleConfig, RopeScalingConfig, VisionConfig, ML5_FFN_DENSE, ML5_FFN_MOE,
    ML5_FFN_NONE,
};

use crate::gemma4_checkpoint::Gemma4Error;

/// Parse a Mistral 5 configuration into the canonical architecture shape.
///
/// The Pixtral tower (`vision_config`) is ignored here. The MTP head
/// (`mtp_config`) adds nothing to the result, because the head takes every
/// shape from the trunk: `check_mtp_config` refuses one that does not.
pub fn parse_mistral_large5_config(json: &str) -> Result<ArchConfig, Gemma4Error> {
    let cfg = |m: String| Gemma4Error::Config(m);
    let root: serde_json::Value = serde_json::from_str(json).map_err(|e| cfg(e.to_string()))?;
    crate::arch_registry::refuse_foreign_config(&root, ModelFamily::MistralLarge5).map_err(cfg)?;
    let tc = root.get("text_config").unwrap_or(&root);

    let get = |key: &str| tc.get(key);
    let i = |key: &str| -> Result<i64, Gemma4Error> {
        get(key)
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| cfg(format!("missing {key}")))
    };
    let f = |key: &str| -> Result<f64, Gemma4Error> {
        get(key)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| cfg(format!("missing {key}")))
    };
    let s = |key: &str| -> Result<&str, Gemma4Error> {
        get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| cfg(format!("missing {key}")))
    };
    let b = |key: &str| -> Option<bool> { get(key).and_then(serde_json::Value::as_bool) };
    let str_list = |key: &str| -> Result<Vec<&str>, Gemma4Error> {
        get(key)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| cfg(format!("missing {key}")))?
            .iter()
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| cfg(format!("{key} holds a non-string")))
            })
            .collect()
    };

    let hidden_size = i("hidden_size")?;
    let num_heads = i("num_attention_heads")?;
    let num_kv_heads = i("num_key_value_heads")?;
    let head_dim = i("head_dim")?;
    let num_layers = i("num_hidden_layers")?;
    let dense_width = i("intermediate_size")?;
    let moe_width = i("moe_intermediate_size")?;
    let num_experts = i("n_routed_experts")?;
    let top_k = i("num_experts_per_tok")?;
    let vocab_size = i("vocab_size")?;
    let latent = i("moe_latent_size")?;
    let streams = i("num_residual_streams")?;
    let householder = i("linear_num_householder")?;
    let lin_k_heads = i("linear_num_key_heads")?;
    let lin_v_heads = i("linear_num_value_heads")?;
    let lin_k_dim = i("linear_key_head_dim")?;
    let lin_v_dim = i("linear_value_head_dim")?;
    let lin_conv = i("linear_conv_kernel_dim")?;
    let index_heads = i("index_n_heads")?;
    let index_dim = i("index_head_dim")?;
    for (name, v) in [
        ("hidden_size", hidden_size),
        ("num_attention_heads", num_heads),
        ("num_key_value_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("num_hidden_layers", num_layers),
        ("intermediate_size", dense_width),
        ("moe_intermediate_size", moe_width),
        ("n_routed_experts", num_experts),
        ("num_experts_per_tok", top_k),
        ("vocab_size", vocab_size),
        ("moe_latent_size", latent),
        ("num_residual_streams", streams),
        ("linear_num_householder", householder),
        ("linear_num_key_heads", lin_k_heads),
        ("linear_num_value_heads", lin_v_heads),
        ("linear_key_head_dim", lin_k_dim),
        ("linear_value_head_dim", lin_v_dim),
        ("linear_conv_kernel_dim", lin_conv),
        ("index_n_heads", index_heads),
        ("index_head_dim", index_dim),
    ] {
        if v <= 0 {
            return Err(cfg(format!("{name} must be positive, got {v}")));
        }
    }
    if num_heads % num_kv_heads != 0 {
        return Err(cfg(format!(
            "num_attention_heads {num_heads} is not divisible by num_key_value_heads {num_kv_heads}"
        )));
    }
    if top_k > num_experts {
        return Err(cfg(format!(
            "num_experts_per_tok {top_k} exceeds n_routed_experts {num_experts}"
        )));
    }
    // GDP runs one value head per key head (`gdp.py` has no GQA expand).
    if lin_k_heads != lin_v_heads {
        return Err(cfg(format!(
            "linear_num_key_heads {lin_k_heads} != linear_num_value_heads {lin_v_heads}; \
             gated DeltaProduct here has no grouped-value expand"
        )));
    }
    if let Some(v) = get("v_head_dim").and_then(serde_json::Value::as_i64) {
        if v != head_dim {
            return Err(cfg(format!(
                "v_head_dim {v} != head_dim {head_dim}; a distinct value width is not wired"
            )));
        }
    }

    // Behaviours the flow does not implement. Each is a refusal rather than a
    // default, because each would still produce fluent text.
    for (key, want) in [("rms_norm_eps", 1e-5), ("indexer_norm_eps", 1e-6)] {
        let got = f(key)?;
        if got != want {
            return Err(cfg(format!("Mistral 5 requires {key} {want}, got {got}")));
        }
    }
    if s("scoring_func")? != "sigmoid" || b("norm_topk_prob") != Some(true) {
        return Err(cfg(
            "Mistral 5's router is sigmoid scoring renormalised over the selected top-k \
             (scoring_func sigmoid, norm_topk_prob true); other routers are not wired"
                .into(),
        ));
    }
    // The load-balancing bias picks experts and never weights them
    // (`router_bias_space: score`). The `logit` space adds it before the
    // sigmoid, which is a different routing; absent bias is a third.
    if b("use_load_balancing_bias") != Some(true) || s("router_bias_space")? != "score" {
        return Err(cfg(
            "Mistral 5 requires use_load_balancing_bias true with router_bias_space score; \
             other bias forms are not wired"
                .into(),
        ));
    }
    if i("n_shared_experts")? != 1 {
        return Err(cfg(format!(
            "n_shared_experts {} is not 1; one shared expert is wired",
            i("n_shared_experts")?
        )));
    }
    // A lower bound changes the decay formula (`gdp.py`'s `decay_lower_bound`).
    if get("linear_decay_lower_bound").is_some_and(|v| !v.is_null()) {
        return Err(cfg(
            "linear_decay_lower_bound is set; only the unbounded decay is wired".into(),
        ));
    }
    if b("unemb_logits_in_fp32") != Some(true) {
        return Err(cfg(
            "unemb_logits_in_fp32 must be true; the head is wired for fp32 logits".into(),
        ));
    }
    if b("tie_word_embeddings") != Some(false) {
        return Err(cfg(
            "Mistral 5 ships an untied lm_head; tie_word_embeddings must be false".into(),
        ));
    }
    let routed_scale = f("routed_scaling_factor")?;
    let max_forget = f("wide_residual_max_forget")?;
    let clamp = f("activation_tanh_clamp_scale")?;
    for (name, v) in [
        ("routed_scaling_factor", routed_scale),
        ("wide_residual_max_forget", max_forget),
        ("activation_tanh_clamp_scale", clamp),
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(cfg(format!("{name} must be positive and finite, got {v}")));
        }
    }
    // DSA. A null `index_topk` turns the indexer off and attention dense
    // everywhere, which is a different model from the witness; refuse it
    // rather than encode "no indexer" as a zero this flow would misread.
    let index_top_k = get("index_topk")
        .and_then(serde_json::Value::as_i64)
        .filter(|&k| k > 0)
        .ok_or_else(|| {
            cfg(
                "index_topk must be a positive integer; a dense-only checkpoint is not wired"
                    .into(),
            )
        })?;

    // Layer kinds, from BOTH spellings, which must agree: the pattern string
    // and the two lists. `model_io::mistral5_layer_pattern` reads the string.
    let pattern = s("hybrid_layer_pattern")?;
    let (mask, ffn) = model_io::mistral5_layer_pattern(pattern).map_err(cfg)?;
    let layer_types = str_list("layer_types")?;
    let ffn_types = str_list("ffn_layer_types")?;
    let index_pattern = str_list("index_topk_pattern")?;
    let n = usize::try_from(num_layers).map_err(|_| cfg("num_hidden_layers overflows".into()))?;
    for (name, len) in [
        ("hybrid_layer_pattern", mask.len()),
        ("layer_types", layer_types.len()),
        ("ffn_layer_types", ffn_types.len()),
        ("index_topk_pattern", index_pattern.len()),
    ] {
        if len != n {
            return Err(cfg(format!(
                "{name} has {len} layers, num_hidden_layers {n}"
            )));
        }
    }
    for layer in 0..n {
        let mixer = match layer_types[layer] {
            "linear_attention" => 7u8,
            "full_attention" => 1u8,
            other => return Err(cfg(format!("layer {layer}: unknown layer type {other:?}"))),
        };
        let kind = match ffn_types[layer] {
            "none" => ML5_FFN_NONE,
            "dense" => ML5_FFN_DENSE,
            "moe" => ML5_FFN_MOE,
            other => return Err(cfg(format!("layer {layer}: unknown ffn type {other:?}"))),
        };
        if mixer != mask[layer] || kind != ffn[layer] {
            return Err(cfg(format!(
                "layer {layer}: hybrid_layer_pattern and layer_types/ffn_layer_types disagree"
            )));
        }
        // `F` indexes, `D` is dense. `S` (sparse, sharing a neighbour's
        // indexer) has no tensors of its own and is not wired.
        let want = if mixer == 1 { "F" } else { "D" };
        if index_pattern[layer] != want {
            return Err(cfg(format!(
                "layer {layer}: index_topk_pattern {:?}, expected {want:?}; only a per-layer \
                 indexer on every full-attention layer is wired",
                index_pattern[layer]
            )));
        }
    }

    if let Some(m) = get("mtp_config").filter(|v| !v.is_null()) {
        check_mtp_config(m, index_top_k, index_heads, index_dim).map_err(cfg)?;
    }

    Ok(ArchConfig {
        hidden_size,
        // The SHARED expert's width, as every family's `intermediate_size`.
        // The dense FFN's is `mistral5.dense_intermediate_size`.
        intermediate_size: moe_width,
        moe_intermediate_size: moe_width,
        num_heads,
        num_kv_heads,
        num_full_kv_heads: num_kv_heads,
        head_dim,
        full_head_dim: head_dim,
        vocab_size,
        sliding_window: 0,
        final_logit_softcap: 0.0,
        // NoPE: no layer rotates.
        rope_theta: 0.0,
        full_rope_theta: 0.0,
        partial_rotary_factor: 1.0,
        num_layers,
        num_dense_leading_layers: 0,
        dense_lead_intermediate_size: 0,
        num_experts,
        top_k_experts: top_k,
        tie_word_embeddings: false,
        attention_k_eq_v: false,
        full_attention_layer_mask: mask,
        hidden_activation: "clamped_relu2".to_string(),
        family: ModelFamily::MistralLarge5,
        attn_output_gate: false,
        attention_scale: (head_dim as f64).powf(-0.5),
        embedding_scaled_by_sqrt_hidden: false,
        router_scaled: false,
        ffn_sandwich_norms: false,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: LinearAttentionConfig {
            num_k_heads: lin_k_heads,
            num_v_heads: lin_v_heads,
            key_head_dim: lin_k_dim,
            value_head_dim: lin_v_dim,
            conv_kernel_size: lin_conv,
            output_gate_sigmoid: false,
            source_v_heads_grouped: false,
        },
        mla: MlaConfig::NONE,
        compressed_attention: CompressedAttentionConfig::NONE,
        hyper_connections: HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "sigmoid".to_string(),
        routed_scaling_factor: routed_scale,
        swiglu_limit: 0.0,
        rope_scaling: RopeScalingConfig::NONE,
        vision: VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: model_io::Mistral5Config {
            ffn_layer_kinds: ffn,
            dense_intermediate_size: dense_width,
            num_residual_streams: streams,
            wide_residual_max_forget: max_forget,
            num_householder: householder,
            moe_latent_size: latent,
            activation_clamp: clamp,
            index_n_heads: index_heads,
            index_head_dim: index_dim,
            index_top_k,
        },
        mamba2: model_io::Mamba2Config::NONE,
        ple: PleConfig::NONE,
    })
}

/// Refuses an MTP head the draft flow does not implement. Each value here
/// changes the head's graph or its input, and a head run on the wrong graph
/// still proposes tokens: it would only show as poor acceptance.
fn check_mtp_config(
    m: &serde_json::Value,
    top_k: i64,
    index_heads: i64,
    index_dim: i64,
) -> Result<(), String> {
    let dsa = &m["dsa"];
    let is_null = |v: &serde_json::Value| v.is_null();
    let wired = [
        ("n_layers 1", m["n_layers"] == 1),
        // The trunk's state after its final norm, and no other layer's.
        (
            "target_activation_layers \"-1\"",
            m["target_activation_layers"] == "-1",
        ),
        ("norm_strategy megatron", m["norm_strategy"] == "megatron"),
        ("is_moe true", m["is_moe"] == true),
        ("shortcut_moe true", m["shortcut_moe"] == true),
        ("nope \"nope\"", m["nope"] == "nope"),
        ("no dspark", is_null(&m["dspark"])),
        ("no ragged_attention", is_null(&m["ragged_attention"])),
        ("the trunk's dsa.topk", dsa["topk"] == top_k),
        ("the trunk's dsa.n_heads", dsa["n_heads"] == index_heads),
        ("the trunk's dsa.head_dim", dsa["head_dim"] == index_dim),
        ("dsa.norm_eps 1e-6", dsa["norm_eps"] == 1e-6),
        ("no dsa.sharing", is_null(&dsa["sharing"])),
        ("dsa.rope_head_dim 0", dsa["rope_head_dim"] == 0),
        ("dsa.ssmax_scaling false", dsa["ssmax_scaling"] == false),
    ];
    match wired.iter().find(|(_, ok)| !ok) {
        Some((want, _)) => Err(format!(
            "mtp_config describes a multi-token-prediction head that is not wired: expected {want}"
        )),
        None => Ok(()),
    }
}

/// Where the routed experts live, the one place MXFP4 is admitted.
const ROUTED_MARKER: &str = ".mlp.switch_mlp.";

/// `config.json -> quantization` for Mistral 5.
///
/// **The witness inverts the mixed shape the walk models.** Its top level
/// says affine 4-bit group 64, every routed `switch_mlp` plane says `mxfp4`
/// per tensor, and every other quantized tensor says affine 8-bit group 64
/// per tensor. [`Gemma4Quant`](crate::gemma4_checkpoint::Gemma4Quant) holds
/// one checkpoint-wide mode with affine overrides (the
/// `MiniCPM-V-4.7-mxfp4` shape), so the block is re-expressed into it: the
/// mode becomes mxfp4, the routed entries drop to that default, and the
/// affine entries stay as overrides. `is_mxfp4` is then true for exactly the
/// routed planes.
///
/// That is only sound because no quantized tensor of the witness sits at the
/// affine default (every one carries its own entry). A tensor that did would
/// read as mxfp4, so the walk refuses an mxfp4 resolution off the routed
/// planes rather than trusting this.
///
/// Refused: an mxfp4 entry off `switch_mlp`, an affine routed plane (no
/// gateless affine expert kernel), and an mxfp4 top level (no witness).
pub fn parse_mistral_large5_quantization(
    json: &str,
) -> Result<crate::gemma4_checkpoint::Gemma4Quant, Gemma4Error> {
    let cfg = |m: String| Gemma4Error::Config(m);
    let mut root: serde_json::Value = serde_json::from_str(json).map_err(|e| cfg(e.to_string()))?;
    let Some(q) = root
        .get_mut("quantization")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return Err(cfg(
            "Mistral 5 needs a quantization block; an unquantized checkpoint is not wired".into(),
        ));
    };
    if q.get("mode")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("affine")
        != "affine"
    {
        return Err(cfg(
            "Mistral 5's top-level quantization mode must be affine (per-tensor mxfp4 experts)"
                .into(),
        ));
    }
    let mut routed = 0usize;
    let mut rewritten = serde_json::Map::new();
    for (key, value) in std::mem::take(q) {
        let Some(obj) = value.as_object() else {
            rewritten.insert(key, value);
            continue;
        };
        let mode = obj
            .get("mode")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("affine");
        let is_routed = key.contains(ROUTED_MARKER);
        match (mode, is_routed) {
            ("mxfp4", true) => {
                let bits = obj.get("bits").and_then(serde_json::Value::as_u64);
                let group = obj.get("group_size").and_then(serde_json::Value::as_u64);
                if (bits, group)
                    != (
                        Some(u64::from(crate::gemma4_checkpoint::MXFP4_BITS)),
                        Some(u64::from(crate::gemma4_checkpoint::MXFP4_GROUP_SIZE)),
                    )
                {
                    return Err(cfg(format!(
                        "{key}: mxfp4 at {bits:?}-bit group {group:?}; MLX's mxfp4 is 4-bit group 32"
                    )));
                }
                // Dropped: it resolves to the mxfp4 default below.
                routed += 1;
            }
            ("mxfp4", false) => {
                return Err(cfg(format!(
                    "{key} is mxfp4 but not a routed expert plane; mxfp4 is wired for \
                     switch_mlp only"
                )))
            }
            ("affine", true) => {
                return Err(cfg(format!(
                    "{key} is an affine routed expert; the gateless expert path is mxfp4 only"
                )))
            }
            ("affine", false) => {
                rewritten.insert(key, value);
            }
            (other, _) => {
                return Err(cfg(format!(
                    "{key}: quantization mode {other:?} has no kernels in this port"
                )))
            }
        }
    }
    if routed == 0 {
        return Err(cfg(
            "quantization declares no mxfp4 routed expert; the witness has one per switch_mlp plane"
                .into(),
        ));
    }
    rewritten.insert("mode".into(), "mxfp4".into());
    rewritten.insert("bits".into(), crate::gemma4_checkpoint::MXFP4_BITS.into());
    rewritten.insert(
        "group_size".into(),
        crate::gemma4_checkpoint::MXFP4_GROUP_SIZE.into(),
    );
    *q = rewritten;
    crate::gemma4_checkpoint::parse_quantization_admitting(&root.to_string(), |_, _, _| false)
}
