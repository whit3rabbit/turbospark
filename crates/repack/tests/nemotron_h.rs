//! Nemotron-H intake: the published `config.json`, the checkpoint's tensor
//! names, and a tiny install through the real streamed walk.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use turbospark_repack::{
    build_synthetic_nemotron_h_install, canonicalize_nemotron_h_header, parse_nemotron_h_config,
    parse_nemotron_h_quantization, peek_manifest_arch, SafetensorsHeader, TensorInfo,
};

/// `mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @
/// 4c140920741482913ea9cc9071387fba1395e226, verbatim.
const CONFIG: &str = include_str!("fixtures/nemotron_cascade3_config.json");

const DTYPE_RAW_BF16: u8 = 1;
const DTYPE_RAW_FP32: u8 = 3;
const DTYPE_INT4: u8 = 4;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("turbospark-nh-{name}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn the_published_config_is_the_baseline() {
    let arch = parse_nemotron_h_config(CONFIG).expect("parses");
    assert_eq!(arch, model_io::nemotron_h_30b_a3b());
    let quant = parse_nemotron_h_quantization(CONFIG).expect("affine 4-bit group 64");
    assert_eq!((quant.default_bits, quant.group_size), (4, 64));
}

/// Each edit is a variant a reference implements and this flow does not.
#[test]
fn an_unwired_variant_is_refused_by_name() {
    for (key, value) in [
        ("moe_latent_size", serde_json::json!(1024)),
        ("time_step_limit", serde_json::json!([0.001, 0.1])),
        ("sliding_window", serde_json::json!(4096)),
        ("n_group", serde_json::json!(2)),
        ("n_shared_experts", serde_json::json!(2)),
        ("norm_topk_prob", serde_json::json!(false)),
        ("attention_bias", serde_json::json!(true)),
        ("use_conv_bias", serde_json::json!(false)),
        ("mlp_hidden_act", serde_json::json!("silu")),
        ("layer_norm_epsilon", serde_json::json!(1e-6)),
        ("n_groups", serde_json::json!(7)),
        ("num_hidden_layers", serde_json::json!(51)),
        ("hidden_size", serde_json::json!(0)),
        ("model_type", serde_json::json!("qwen2")),
    ] {
        let mut root: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        root[key] = value;
        assert!(
            parse_nemotron_h_config(&root.to_string()).is_err(),
            "{key} was accepted"
        );
    }
    let dense = CONFIG.replace("MEMEM*EM", "M-MEM*EM");
    assert_ne!(dense, CONFIG);
    let err = parse_nemotron_h_config(&dense).unwrap_err().to_string();
    assert!(err.contains("dense FFN"), "{err}");
}

#[test]
fn another_quantization_is_refused() {
    for block in [
        r#"{"group_size": 64, "bits": 8}"#,
        r#"{"group_size": 64, "bits": 4, "lm_head": {"group_size": 64, "bits": 8}}"#,
    ] {
        let json = format!(r#"{{"quantization": {block}}}"#);
        assert!(parse_nemotron_h_quantization(&json).is_err(), "{block}");
    }
}

fn header(names: &[&str]) -> SafetensorsHeader {
    let info = TensorInfo {
        dtype: "BF16".to_string(),
        shape: vec![1],
        data_offsets: (0, 2),
    };
    SafetensorsHeader {
        tensors: names
            .iter()
            .map(|n| (n.to_string(), info.clone()))
            .collect(),
        metadata: None,
        header_len: 0,
    }
}

#[test]
fn checkpoint_names_map_and_unknown_ones_are_refused() {
    let mut h = header(&[
        "backbone.embeddings.weight",
        "backbone.layers.0.mixer.in_proj.scales",
        "backbone.layers.1.mixer.switch_mlp.fc2.biases",
        "backbone.layers.1.mixer.gate.e_score_correction_bias",
        "lm_head.biases",
    ]);
    canonicalize_nemotron_h_header(&mut h).expect("maps");
    let got: Vec<&str> = h.tensors.keys().map(String::as_str).collect();
    assert_eq!(
        got,
        [
            "language_model.lm_head.biases",
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.mamba.in_proj.scales",
            "language_model.model.layers.1.mlp.e_score_correction_bias",
            "language_model.model.layers.1.mlp.switch_mlp.down_proj.biases",
        ]
    );
    for name in [
        "backbone.layers.1.mixer.fc1_latent_proj.weight",
        "backbone.layers.1.mixer.in_proj.bias",
        "backbone.layers.x.norm.weight",
        "mtp.layers.0.mixer.q_proj.weight",
    ] {
        let err = canonicalize_nemotron_h_header(&mut header(&[name])).unwrap_err();
        assert!(err.to_string().contains(name), "{err}");
    }
}

#[test]
fn the_tiny_install_validates_and_keeps_its_formats() {
    let dir = temp_dir("install");
    let arch = build_synthetic_nemotron_h_install(&dir, 64, "nh-toy").expect("writes");
    assert_eq!(arch.routed_layers(), vec![1, 4]);
    let manifest =
        model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES).expect("validates");
    assert_eq!(peek_manifest_arch(&dir).expect("peek"), arch);
    let quant = manifest.quant.expect("quant object");
    assert_eq!(
        (quant.router.scheme.as_str(), quant.router.weight_bits),
        ("raw", 32)
    );
    for s in [&quant.embedding, &quant.attention, &quant.routed_expert] {
        assert_eq!((s.scheme.as_str(), s.weight_bits), ("affine", 4));
    }

    let index = model_io::load_resident_index(&dir.join("model_weights.bin")).expect("index");
    let p = "language_model.model.layers";
    for (name, dtype) in [
        ("0.mamba.in_proj.weight", DTYPE_INT4),
        ("0.mamba.conv1d.weight", DTYPE_RAW_BF16),
        ("0.mamba.conv1d.bias", DTYPE_RAW_BF16),
        ("0.mamba.A_log", DTYPE_RAW_FP32),
        ("0.mamba.D", DTYPE_RAW_FP32),
        ("0.mamba.dt_bias", DTYPE_RAW_FP32),
        ("1.mlp.gate.weight", DTYPE_RAW_FP32),
        ("1.mlp.e_score_correction_bias", DTYPE_RAW_FP32),
        ("1.mlp.shared_expert.up_proj.weight", DTYPE_INT4),
        ("3.self_attn.q_proj.weight", DTYPE_INT4),
    ] {
        let entry = index
            .entries
            .get(&format!("{p}.{name}"))
            .unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!(entry.dtype, dtype, "{name}");
    }
    assert!(!index.entries.keys().any(|k| k.contains("switch_mlp")));

    // Two blob files, each expert `up` then `down` with its companions.
    let layout: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("packed_experts/layout.json")).expect("layout"),
    )
    .unwrap();
    let text = layout.to_string();
    assert!(text.contains("up_scales") && text.contains("down_biases"));
    assert!(!text.contains("gate"));
    assert!(dir.join("packed_experts/layer_01.bin").exists());
    assert!(!dir.join("packed_experts/layer_02.bin").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
