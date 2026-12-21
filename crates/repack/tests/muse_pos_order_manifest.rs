//! `visionUseIjPosEncoding` through the writer and the peeker
//! (`docs/MUSEGLIMMER_VISION_PHASE0.md`, "Position order").
//!
//! The writer must emit the key on every install, because an absent key
//! resolves to false (the 1.0 `xy` order): a 1.5 install whose `true` were
//! dropped would load and sample its position table in the wrong order with
//! no error. The validator half is in `crates/model-io/tests/manifest.rs`.

use std::path::{Path, PathBuf};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-muse-pos-order-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn read_manifest(dir: &Path) -> serde_json::Value {
    let raw = std::fs::read_to_string(dir.join("manifest.json")).expect("manifest.json");
    serde_json::from_str(&raw).expect("valid manifest json")
}

#[test]
fn the_writer_emits_the_flag_and_the_peeker_reads_it_back() {
    let dir = temp_dir("rt");
    turbospark_repack::build_synthetic_qwen_gdn_dense_install(&dir, 64, 4, "muse-pos-order")
        .expect("synthetic install");
    let mut manifest = read_manifest(&dir);
    // Present and false on a family with no Muse tower: presence, because a
    // value check alone would pass against a writer that emits nothing.
    assert_eq!(
        manifest["arch"].get("visionUseIjPosEncoding"),
        Some(&serde_json::json!(false)),
        "manifest.arch must carry visionUseIjPosEncoding explicitly"
    );
    assert!(
        !turbospark_repack::peek_manifest_arch(&dir)
            .expect("peek")
            .vision
            .use_ij_pos_encoding
    );

    manifest["arch"]["visionUseIjPosEncoding"] = serde_json::json!(true);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).expect("serialize"),
    )
    .expect("write manifest");
    assert!(
        turbospark_repack::peek_manifest_arch(&dir)
            .expect("peek")
            .vision
            .use_ij_pos_encoding
    );
    let _ = std::fs::remove_dir_all(&dir);
}
