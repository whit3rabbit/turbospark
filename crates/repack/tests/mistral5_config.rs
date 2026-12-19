//! `parse_mistral_large5_config` against the PRODUCTION config.
//!
//! The fixture is the published
//! `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` `config.json`
//! verbatim (vision tower, MTP block and quantization map included), so the
//! headline test is one assertion: the parse equals
//! `model_io::mistral5_nano_95b_a7b()` field for field. That baseline builds
//! its layer kinds from the pattern STRING, and the parser cross-checks the
//! string against the two LISTS, so the two spellings are compared too.
//!
//! The refusals each change one key of the same fixture, so a refusal that
//! fires for the wrong reason (a missing key) cannot pass as the right one.

use turbospark_repack::parse_mistral_large5_config;

const FIXTURE: &str = include_str!("fixtures/nemochonk_nano_mtp_config.json");

fn fixture() -> serde_json::Value {
    serde_json::from_str(FIXTURE).expect("fixture parses")
}

fn parse(v: &serde_json::Value) -> Result<model_io::ArchConfig, String> {
    parse_mistral_large5_config(&v.to_string()).map_err(|e| e.to_string())
}

fn refused(edit: impl FnOnce(&mut serde_json::Value), needle: &str) {
    let mut v = fixture();
    edit(&mut v["text_config"]);
    let err = parse(&v).expect_err(needle);
    assert!(err.contains(needle), "wanted {needle:?} in: {err}");
}

#[test]
fn the_published_config_parses_to_the_baseline() {
    let parsed = parse(&fixture()).expect("published config parses");
    assert_eq!(parsed, model_io::mistral5_nano_95b_a7b());
}

#[test]
fn routing_forms_other_than_the_witness_are_refused() {
    refused(
        |t| t["router_bias_space"] = "logit".into(),
        "router_bias_space",
    );
    refused(
        |t| t["use_load_balancing_bias"] = false.into(),
        "use_load_balancing_bias",
    );
    refused(|t| t["scoring_func"] = "softmax".into(), "sigmoid scoring");
    refused(|t| t["norm_topk_prob"] = false.into(), "norm_topk_prob");
    refused(|t| t["n_shared_experts"] = 2.into(), "n_shared_experts");
}

#[test]
fn unwired_mixer_and_head_variants_are_refused() {
    refused(
        |t| t["linear_decay_lower_bound"] = 0.5.into(),
        "linear_decay_lower_bound",
    );
    refused(|t| t["rms_norm_eps"] = 1e-6.into(), "rms_norm_eps");
    refused(|t| t["indexer_norm_eps"] = 1e-5.into(), "indexer_norm_eps");
    refused(
        |t| t["tie_word_embeddings"] = true.into(),
        "tie_word_embeddings",
    );
    refused(
        |t| t["unemb_logits_in_fp32"] = false.into(),
        "unemb_logits_in_fp32",
    );
    refused(
        |t| t["linear_num_value_heads"] = 48.into(),
        "no grouped-value",
    );
    refused(|t| t["v_head_dim"] = 128.into(), "v_head_dim");
    refused(|t| t["index_topk"] = serde_json::Value::Null, "index_topk");
}

/// The head adds nothing to the architecture, so one it cannot run is refused
/// here, and a config without one parses to the same trunk.
#[test]
fn an_unwired_mtp_head_is_refused_and_a_missing_one_is_fine() {
    for (key, value, needle) in [
        ("n_layers", 2.into(), "n_layers 1"),
        ("target_activation_layers", "20".into(), "target_activation"),
        ("norm_strategy", "none".into(), "norm_strategy megatron"),
        ("is_moe", false.into(), "is_moe true"),
        ("shortcut_moe", false.into(), "shortcut_moe true"),
        ("nope", "rope".into(), "nope"),
        ("dspark", serde_json::json!({}), "no dspark"),
        ("ragged_attention", true.into(), "no ragged_attention"),
    ] {
        refused(|t| t["mtp_config"][key] = value, needle);
    }
    for (key, value) in [
        ("topk", serde_json::json!(1024)),
        ("n_heads", 8.into()),
        ("head_dim", 64.into()),
        ("norm_eps", 1e-5.into()),
        ("sharing", "every".into()),
        ("rope_head_dim", 32.into()),
        ("ssmax_scaling", true.into()),
    ] {
        refused(|t| t["mtp_config"]["dsa"][key] = value, key);
    }
    let mut v = fixture();
    v["text_config"]["mtp_config"] = serde_json::Value::Null;
    assert_eq!(
        parse(&v).expect("a headless config parses"),
        model_io::mistral5_nano_95b_a7b()
    );
}

/// The pattern string and the lists must describe the same layers, and the
/// index pattern must put an indexer on every full-attention layer only.
#[test]
fn layer_spellings_must_agree() {
    refused(
        |t| t["ffn_layer_types"][3] = "dense".into(),
        "layer 3: hybrid_layer_pattern and layer_types/ffn_layer_types disagree",
    );
    refused(
        |t| t["layer_types"][0] = "full_attention".into(),
        "layer 0: hybrid_layer_pattern and layer_types/ffn_layer_types disagree",
    );
    refused(
        |t| t["index_topk_pattern"][3] = "S".into(),
        "layer 3: index_topk_pattern",
    );
    refused(
        |t| t["layer_types"][5] = "sliding_attention".into(),
        "unknown layer type",
    );
    refused(
        |t| {
            t["hybrid_layer_pattern"] = "M-M-M*EE".into();
        },
        "unexpected 'E'",
    );
    refused(
        |t| t["num_hidden_layers"] = 41.into(),
        "num_hidden_layers 41",
    );
}

#[test]
fn a_foreign_model_type_is_refused() {
    let mut v = fixture();
    v["model_type"] = "mistral".into();
    v["text_config"]["model_type"] = "mistral".into();
    let err = parse(&v).expect_err("a dense Mistral config");
    assert!(err.contains("resolves to the llama family"), "{err}");
}

/// The published block re-expressed: mxfp4 resolves to exactly the routed
/// planes, every other quantized tensor stays affine 8-bit group 64.
#[test]
fn the_published_quantization_resolves_experts_to_mxfp4_only() {
    let q = turbospark_repack::parse_mistral_large5_quantization(FIXTURE).expect("parses");
    let l3 = "language_model.model.layers.3";
    for routed in [
        format!("{l3}.mlp.switch_mlp.w1"),
        format!("{l3}.mlp.switch_mlp.w2"),
    ] {
        assert!(q.is_mxfp4(&routed), "{routed}");
    }
    for affine in [
        "language_model.model.embed_tokens".to_string(),
        "language_model.lm_head".to_string(),
        "language_model.model.layers.0.self_attn.wqkv_gate".to_string(),
        "language_model.model.layers.0.mlp.w1".to_string(),
        format!("{l3}.self_attn.qkv_proj"),
        format!("{l3}.self_attn.indexer.wq_b"),
        format!("{l3}.mlp.shared_experts.w2"),
        format!("{l3}.mlp.routed_expert_down_proj"),
        format!("{l3}.mlp.routed_expert_up_proj"),
    ] {
        assert!(!q.is_mxfp4(&affine), "{affine}");
        assert_eq!(q.bits_for(&affine), 8, "{affine}");
        assert_eq!(q.group_for(&affine), 64, "{affine}");
    }
}

fn quant_refused(edit: impl FnOnce(&mut serde_json::Value), needle: &str) {
    let mut v = fixture();
    edit(&mut v["quantization"]);
    let err = turbospark_repack::parse_mistral_large5_quantization(&v.to_string())
        .expect_err(needle)
        .to_string();
    assert!(err.contains(needle), "wanted {needle:?} in: {err}");
}

#[test]
fn quantization_shapes_off_the_witness_are_refused() {
    let w1 = "language_model.model.layers.3.mlp.switch_mlp.w1";
    let o = "language_model.model.layers.3.self_attn.o_proj";
    quant_refused(
        |q| q[w1] = serde_json::json!({"bits": 4, "group_size": 64, "mode": "affine"}),
        "affine routed expert",
    );
    quant_refused(
        |q| q[o] = serde_json::json!({"bits": 4, "group_size": 32, "mode": "mxfp4"}),
        "not a routed expert plane",
    );
    quant_refused(
        |q| q[w1] = serde_json::json!({"bits": 8, "group_size": 32, "mode": "mxfp4"}),
        "MLX's mxfp4 is 4-bit group 32",
    );
    quant_refused(
        |q| q["mode"] = "mxfp4".into(),
        "top-level quantization mode",
    );
    quant_refused(
        |q| q[o] = serde_json::json!({"bits": 4, "group_size": 64, "mode": "nvfp4"}),
        "nvfp4",
    );
    quant_refused(
        |q| {
            let keys: Vec<String> = q
                .as_object()
                .unwrap()
                .keys()
                .filter(|k| k.contains(".switch_mlp."))
                .cloned()
                .collect();
            for k in keys {
                q.as_object_mut().unwrap().remove(&k);
            }
        },
        "declares no mxfp4 routed expert",
    );
}
