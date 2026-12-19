//! The three consumers of `mistral_large5`'s manifest fields: the writer, the
//! validator and the peeker (`crates/repack` Gotcha 18). Only the first two
//! fail loudly when one is missed, so the peeker gets its own test here, on
//! the pattern of `qwen4_manifest_roundtrip.rs`.
//!
//! `ml5FfnLayerKinds` decides which layers route experts, and
//! `ml5NumHouseholder` sizes the GDP conv. A peeker resolving either to its
//! zero would hand the runtime an `ArchConfig` describing a different model.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const ML5_KEYS: [&str; 10] = [
    "ml5FfnLayerKinds",
    "ml5DenseIntermediateSize",
    "ml5NumResidualStreams",
    "ml5WideResidualMaxForget",
    "ml5NumHouseholder",
    "ml5MoeLatentSize",
    "ml5ActivationClamp",
    "ml5IndexNHeads",
    "ml5IndexHeadDim",
    "ml5IndexTopK",
];

fn temp_dir() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "turbospark-ml5-manifest-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn read_manifest(dir: &Path) -> serde_json::Value {
    let raw = std::fs::read_to_string(dir.join("manifest.json")).expect("manifest.json");
    serde_json::from_str(&raw).expect("valid manifest json")
}

fn write_manifest(dir: &Path, manifest: &serde_json::Value) {
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(manifest).expect("serialize"),
    )
    .expect("write manifest");
}

/// An install of an existing family, whose manifest the walk just wrote.
fn build_install() -> PathBuf {
    let dir = temp_dir();
    turbospark_repack::build_synthetic_qwen_gdn_dense_install(&dir, 64, 4, "ml5-mroundtrip")
        .expect("synthetic install");
    dir
}

/// THE WRITER: every key is present even on a family with no such block.
/// Presence, not value, because zero is also what an absent key resolves to.
#[test]
fn the_writer_emits_every_ml5_field_unconditionally() {
    let dir = build_install();
    let manifest = read_manifest(&dir);
    let arch = manifest.get("arch").expect("arch block");
    for key in ML5_KEYS {
        assert!(arch.get(key).is_some(), "manifest.arch is missing {key}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE PEEKER, absent half: another family reads back as `NONE`.
#[test]
fn an_install_without_the_block_peeks_back_as_none() {
    let dir = build_install();
    let peeked = turbospark_repack::peek_manifest_arch(&dir).expect("peek");
    assert_eq!(peeked.mistral5, model_io::Mistral5Config::NONE);
    assert!(!peeked.mistral5.is_active());
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE PEEKER, present half: the published values come back exactly,
/// including the two decimal floats (0.1 and 16.0) and the 40-entry kind
/// list.
#[test]
fn the_peeker_reads_every_ml5_field_back() {
    let dir = build_install();
    let mut manifest = read_manifest(&dir);
    let want = model_io::mistral5_nano_95b_a7b().mistral5;
    {
        let arch = manifest
            .get_mut("arch")
            .and_then(serde_json::Value::as_object_mut)
            .expect("arch object");
        for (key, value) in [
            ("ml5FfnLayerKinds", serde_json::json!(want.ffn_layer_kinds)),
            (
                "ml5DenseIntermediateSize",
                serde_json::json!(want.dense_intermediate_size),
            ),
            (
                "ml5NumResidualStreams",
                serde_json::json!(want.num_residual_streams),
            ),
            (
                "ml5WideResidualMaxForget",
                serde_json::json!(want.wide_residual_max_forget),
            ),
            ("ml5NumHouseholder", serde_json::json!(want.num_householder)),
            ("ml5MoeLatentSize", serde_json::json!(want.moe_latent_size)),
            (
                "ml5ActivationClamp",
                serde_json::json!(want.activation_clamp),
            ),
            ("ml5IndexNHeads", serde_json::json!(want.index_n_heads)),
            ("ml5IndexHeadDim", serde_json::json!(want.index_head_dim)),
            ("ml5IndexTopK", serde_json::json!(want.index_top_k)),
        ] {
            arch.insert(key.to_string(), value);
        }
    }
    write_manifest(&dir, &manifest);

    let peeked = turbospark_repack::peek_manifest_arch(&dir).expect("peek");
    assert_eq!(peeked.mistral5, want);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A kind past 255 is refused, not narrowed by `as u8` into a plausible one
/// (258 would read as 2, a MoE layer).
#[test]
fn the_peeker_refuses_a_kind_that_does_not_fit_a_byte() {
    let dir = build_install();
    let mut manifest = read_manifest(&dir);
    manifest["arch"]["ml5FfnLayerKinds"] = serde_json::json!([1, 258, 0, 2]);
    write_manifest(&dir, &manifest);
    let err = turbospark_repack::peek_manifest_arch(&dir).expect_err("258 is not a kind");
    assert!(err.contains("ml5FfnLayerKinds"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
