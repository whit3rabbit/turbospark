#![cfg(target_os = "macos")]
//! The install-only speculation check a host labels models with
//! (`install_speculation_blocker`, the FFI's `speculation` capability), on
//! qwen4_exp. Its MTP head is opt-in, so a default session never speculates
//! and the reason must say so, not blame the MoE trunk the way the qwen35
//! rules would. Index reads only: no GPU, no open.

use std::path::{Path, PathBuf};

use turbospark_repack::{
    build_resident_weights_bin_mixed, build_synthetic_qwen4exp_gguf, orchestrate_gguf_checkpoint,
    parse_gguf_header, MemoryRangeSource, StreamingGturboWriter,
};

fn install(tag: &str, with_head: bool) -> (PathBuf, model_io::ArchConfig) {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-qwen4exp-mtp-preflight-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let bytes = build_synthetic_qwen4exp_gguf(true, with_head, 0);
    let header = parse_gguf_header(&bytes, bytes.len() as u64).expect("header");
    let out = orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(&bytes)).expect("walk");
    let mut writer =
        StreamingGturboWriter::new(&dir, out.expert_stride, out.arch.num_experts as usize).unwrap();
    for layer in &out.layers {
        writer.write_layer(layer).unwrap();
    }
    if let Some((blobs, stride)) = &out.mtp_layer {
        writer.write_mtp_layer(blobs, *stride).unwrap();
    }
    writer
        .finish_streaming(&out.arch, "synthetic/qwen4exp", |w| {
            w.write_all(&build_resident_weights_bin_mixed(&out.resident))
        })
        .unwrap();
    (dir, out.arch)
}

fn blocker(dir: &Path, arch: &model_io::ArchConfig) -> String {
    turbospark_runtime::install_speculation_blocker(dir, arch)
        .expect("a default session never speculates on qwen4_exp")
}

#[test]
fn a_grafted_head_is_reported_as_opt_in_not_as_a_moe_refusal() {
    let (dir, arch) = install("headed", true);
    assert_eq!(arch.family, model_io::ModelFamily::Qwen4Exp);
    let why = blocker(&dir, &arch);
    assert!(why.contains("only when a depth is named"), "{why}");
    assert!(why.contains("--speculative N"), "{why}");
    assert!(!why.contains("experts"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_headless_install_names_the_missing_head_and_how_to_graft_it() {
    let (dir, arch) = install("headless", false);
    let why = blocker(&dir, &arch);
    assert!(why.contains("no multi-token-prediction head"), "{why}");
    assert!(why.contains("graft-mtp"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_vision_arch_is_refused_for_vision_first() {
    let (dir, mut arch) = install("vision", true);
    arch.vision.depth = 1;
    assert!(arch.vision.is_active());
    let why = blocker(&dir, &arch);
    assert!(why.contains("vision"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}
