//! The tiny `mistral_large5` install, end to end through the real checkpoint
//! walk: the re-expressed quantization block, gateless MXFP4 expert blobs
//! numbered by routed position, the F32 tensors with no `.weight` suffix, the
//! MTP head filed past the trunk, and the Pixtral tower and projector left out
//! by name.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use model_io::ModelFamily;
use turbospark_repack::{
    build_synthetic_mistral5_install, build_synthetic_mistral5_install_with, gguf_mxfp4_row_bytes,
    peek_manifest_arch, SyntheticMistral5,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resident dtype tags (`crates/runtime/src/real_forward_layout.rs`).
const DTYPE_RAW_BF16: u8 = 1;
const DTYPE_INT8: u8 = 5;
const DTYPE_RAW_FP32: u8 = 3;

fn temp_dir(name: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "turbospark-ml5-synthetic-{name}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn build(name: &str) -> (PathBuf, model_io::ArchConfig) {
    let dir = temp_dir(name);
    let arch = build_synthetic_mistral5_install(&dir, 64, "ml5-toy").expect("writes");
    (dir, arch)
}

#[test]
fn the_manifest_loads_validates_and_peeks_back() {
    let (dir, arch) = build("manifest");
    assert_eq!(arch.family, ModelFamily::MistralLarge5);
    assert_eq!(arch.full_attention_layer_mask, vec![7, 1, 7, 7]);
    assert_eq!(arch.mistral5.ffn_layer_kinds, vec![1, 2, 0, 2]);
    assert_eq!(arch.routed_layers(), vec![1, 3]);
    let manifest =
        model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES).expect("validates");
    // Every `ml5*` field round-trips (AGENTS.md Gotcha 24).
    assert_eq!(peek_manifest_arch(&dir).expect("peek"), arch);
    let quant = manifest.quant.expect("quant object");
    assert_eq!(quant.routed_expert.scheme, "gguf");
    assert_eq!(quant.routed_expert.ggml_type.as_deref(), Some("mxfp4"));
    for (slot, s) in [
        ("embedding", &quant.embedding),
        ("attention", &quant.attention),
        ("sharedExpert", &quant.shared_expert),
    ] {
        assert_eq!(
            (s.scheme.as_str(), s.weight_bits, s.group_size),
            ("affine", 8, 64),
            "{slot}"
        );
    }
    // The router ships raw BF16 and is forced to the INT8 the GEMV reads.
    assert_eq!(
        (
            quant.router.scheme.as_str(),
            quant.router.weight_bits,
            quant.router.group_size
        ),
        ("affine", 8, 64)
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two planes per expert, `up` then `down`, as GGUF MXFP4 blocks; blob
/// positions 0 and 1 hold checkpoint layers 1 and 3.
#[test]
fn experts_are_gateless_mxfp4_blobs_at_routed_positions() {
    let (dir, arch) = build("experts");
    let layout =
        model_io::load_packed_experts_layout(&dir, model_io::DEFAULT_MAX_BYTES).expect("layout");
    let positions: Vec<usize> = layout.layers.iter().map(|l| l.layer).collect();
    assert_eq!(positions, vec![0, 1]);
    let inter = arch.moe_intermediate_size as usize;
    let latent = arch.mistral5.moe_latent_size as usize;
    let up_bytes = (inter * gguf_mxfp4_row_bytes(latent)) as u64;
    let down_bytes = (latent * gguf_mxfp4_row_bytes(inter)) as u64;
    for layer in &layout.layers {
        assert_eq!(layer.experts.len(), arch.num_experts as usize);
        for expert in &layer.experts {
            let roles: Vec<&str> = expert.sub_tensors.keys().map(String::as_str).collect();
            assert_eq!(roles, ["down", "up"], "layer {}", layer.layer);
            for (role, size) in [("up", up_bytes), ("down", down_bytes)] {
                let sub = &expert.sub_tensors[role];
                assert_eq!(sub.dtype, "mxfp4", "{role}");
                assert_eq!(sub.size, size, "{role}");
            }
            assert_eq!(expert.sub_tensors["up"].offset, 0, "up is the first plane");
            assert_eq!(expert.sub_tensors["down"].offset, up_bytes);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn residents_carry_the_trunk_and_nothing_left_out() {
    let (dir, _arch) = build("resident");
    let index = model_io::load_resident_index(&dir.join("model_weights.bin")).expect("index");
    let lm = "language_model.model";
    for (name, dtype) in [
        (format!("{lm}.embed_tokens.weight"), DTYPE_INT8),
        ("language_model.lm_head.weight".to_string(), DTYPE_INT8),
        (
            format!("{lm}.layers.0.self_attn.wqkv_gate.weight"),
            DTYPE_INT8,
        ),
        (format!("{lm}.layers.0.mlp.w1.weight"), DTYPE_INT8),
        (
            format!("{lm}.layers.1.self_attn.qkv_proj.weight"),
            DTYPE_INT8,
        ),
        (
            format!("{lm}.layers.1.self_attn.indexer.wq_b.weight"),
            DTYPE_INT8,
        ),
        (
            format!("{lm}.layers.1.mlp.shared_experts.w1.weight"),
            DTYPE_INT8,
        ),
        (
            format!("{lm}.layers.3.mlp.routed_expert_down_proj.weight"),
            DTYPE_INT8,
        ),
        (format!("{lm}.layers.1.mlp.gate.weight"), DTYPE_INT8),
        (
            format!("{lm}.layers.0.self_attn.conv1d.weight"),
            DTYPE_RAW_BF16,
        ),
        (
            format!("{lm}.layers.0.self_attn.w_decay_beta.weight"),
            DTYPE_RAW_BF16,
        ),
        // F32 in the checkpoint, no `.weight` suffix (Gotcha 26), kept FP32.
        (format!("{lm}.layers.0.self_attn.A_log"), DTYPE_RAW_FP32),
        (format!("{lm}.layers.0.self_attn.dt_bias"), DTYPE_RAW_FP32),
        (format!("{lm}.layers.1.mlp.router_biases"), DTYPE_RAW_FP32),
        (
            format!("{lm}.layers.1.mlp.shortcut_wide_residual.read_logit"),
            DTYPE_RAW_FP32,
        ),
        (
            format!("{lm}.layers.2.attention_wide_residual.retention_logit"),
            DTYPE_RAW_FP32,
        ),
        (
            format!("{lm}.wide_residual_readout.read_logit"),
            DTYPE_RAW_FP32,
        ),
    ] {
        let entry = index
            .entries
            .get(&name)
            .unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!(entry.dtype, dtype, "{name}");
    }
    // Layer 2 has no FFN, so no FFN tensors.
    assert!(!index
        .entries
        .keys()
        .any(|k| k.starts_with(&format!("{lm}.layers.2.mlp."))));
    for left_out in ["vision_tower.", "multi_modal_projector.", ".switch_mlp."] {
        assert!(
            !index.entries.keys().any(|k| k.contains(left_out)),
            "{left_out} reached the resident file"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The F32 tensors reach the install bit for bit. The published
/// `router_biases` all lose bits in BF16, and they decide near ties in expert
/// selection, so this checks values BF16 cannot hold.
#[test]
fn fp32_parameters_are_not_rounded() {
    let (dir, arch) = build("fp32");
    let path = dir.join("model_weights.bin");
    let index = model_io::load_resident_index(&path).expect("index");
    let e = &index.entries["language_model.model.layers.1.mlp.router_biases"];
    assert_eq!(e.size_bytes, arch.num_experts as u64 * 4);
    let file = std::fs::read(&path).unwrap();
    let start = e.file_offset as usize;
    let values: Vec<f32> = file[start..start + e.size_bytes as usize]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // The only values the fixture writes (`f32_vector` at center 0).
    let written: Vec<f32> = (0..2000).map(|n| (n as f32 / 1000.0 - 1.0) * 0.5).collect();
    assert!(values.iter().all(|v| written.contains(v)), "{values:?}");
    assert!(
        values.iter().any(|v| v.to_bits() & 0xffff != 0),
        "the fixture has no value BF16 would round: {values:?}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every file of an install, by path under it.
fn files(dir: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    for sub in ["", "packed_experts"] {
        for e in std::fs::read_dir(dir.join(sub)).unwrap() {
            let path = e.unwrap().path();
            if path.is_file() {
                let name = path.strip_prefix(dir).unwrap().display().to_string();
                out.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

/// The head is in an install by default: 23 residents, and its experts as the
/// layout's one `mtpLayers` entry after the trunk's last position. The two
/// writers are separate code and a real pull takes the streamed one, so they
/// must agree byte for byte.
#[test]
fn both_writers_carry_the_mtp_head() {
    let installs: Vec<_> = [false, true]
        .into_iter()
        .map(|streamed| {
            let dir = temp_dir("head");
            let options = SyntheticMistral5 {
                streamed,
                ..Default::default()
            };
            let arch = build_synthetic_mistral5_install_with(&dir, 64, "ml5-toy", options)
                .expect("writes");
            (dir, arch)
        })
        .collect();
    let (dir, arch) = &installs[0];
    assert!(files(dir) == files(&installs[1].0), "the writers disagree");

    let index = model_io::load_resident_index(&dir.join("model_weights.bin")).expect("index");
    let head = "language_model.mtp";
    let count = index.entries.keys().filter(|k| k.starts_with(head)).count();
    assert_eq!(count, 23);
    for (tail, dtype) in [
        ("eagle_linear.weight", DTYPE_RAW_BF16),
        ("norm_h.weight", DTYPE_RAW_BF16),
        ("layers.0.self_attn.qkv_proj.weight", DTYPE_INT8),
        ("layers.0.mlp.gate.weight", DTYPE_INT8),
        ("layers.0.mlp.router_biases", DTYPE_RAW_FP32),
    ] {
        assert_eq!(index.entries[&format!("{head}.{tail}")].dtype, dtype);
    }

    let layers = model_io::load_packed_experts_mtp_layers(dir, model_io::DEFAULT_MAX_BYTES)
        .expect("head layout");
    assert_eq!(layers.len(), 1);
    assert_eq!(layers[0].layer, arch.routed_layers().len());
    assert_eq!(layers[0].file, "layer_02.bin");
    assert_eq!(layers[0].experts.len(), arch.num_experts as usize);
    model_io::load_manifest(dir, arch, model_io::DEFAULT_MAX_BYTES).expect("validates");
    for (dir, _) in &installs {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The head is only added: the trunk's expert files, layout entries and
/// resident bytes are what a headless checkpoint writes, and a headless
/// install says nothing about a head.
#[test]
fn the_head_leaves_the_trunk_as_it_was() {
    let (with, _) = build("with-head");
    let without = temp_dir("headless");
    let options = SyntheticMistral5 {
        headless: true,
        ..Default::default()
    };
    build_synthetic_mistral5_install_with(&without, 64, "ml5-toy", options).expect("writes");
    let (a, b) = (files(&with), files(&without));
    for layer in ["packed_experts/layer_00.bin", "packed_experts/layer_01.bin"] {
        assert!(a[layer] == b[layer], "{layer}");
    }
    assert!(!b.contains_key("packed_experts/layer_02.bin"));
    let layout = |f: &std::collections::BTreeMap<String, Vec<u8>>| -> serde_json::Value {
        serde_json::from_slice(&f["packed_experts/layout.json"]).unwrap()
    };
    let (mut la, lb) = (layout(&a), layout(&b));
    assert!(lb.get("mtpLayers").is_none());
    la.as_object_mut().unwrap().remove("mtpLayers").unwrap();
    assert_eq!(la, lb);

    let index = |dir: &PathBuf| model_io::load_resident_index(&dir.join("model_weights.bin"));
    let (ia, ib) = (index(&with).unwrap(), index(&without).unwrap());
    assert_eq!(ia.entries.len(), ib.entries.len() + 23);
    for (name, e) in &ib.entries {
        let bytes = |f: &std::collections::BTreeMap<String, Vec<u8>>, at: u64| {
            f["model_weights.bin"][at as usize..(at + e.size_bytes) as usize].to_vec()
        };
        assert!(
            bytes(&a, ia.entries[name].file_offset) == bytes(&b, e.file_offset),
            "{name}"
        );
    }
    std::fs::remove_dir_all(&with).unwrap();
    std::fs::remove_dir_all(&without).unwrap();
}

/// Part of a head would open and draft badly, so each writer refuses one.
#[test]
fn a_partial_head_is_refused_by_name() {
    for (omit, needle) in [
        ("language_model.mtp.norm_h.weight", "norm_h.weight"),
        (
            "language_model.mtp.layers.0.mlp.router_biases",
            "router_biases",
        ),
        (
            "language_model.mtp.layers.0.mlp.switch_mlp.w2.weight",
            "down_proj",
        ),
    ] {
        for streamed in [false, true] {
            let dir = temp_dir("partial");
            let options = SyntheticMistral5 {
                omit: Some(omit),
                streamed,
                ..Default::default()
            };
            let err = build_synthetic_mistral5_install_with(&dir, 64, "ml5-toy", options)
                .expect_err(omit)
                .to_string();
            assert!(err.contains(needle), "{omit}: {err}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
