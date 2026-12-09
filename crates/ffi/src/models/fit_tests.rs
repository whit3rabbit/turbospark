//! `ts_context_ladder_json`'s speculation input on a synthetic qwen4_exp
//! install: the rungs count the MTP head exactly as `model_io` prices it,
//! only when a depth is named and the install carries a head. Manifest and
//! index reads only: no GPU, no open.

use super::*;
use repack::{
    build_resident_weights_bin_mixed, build_synthetic_qwen4exp_gguf, orchestrate_gguf_checkpoint,
    parse_gguf_header, MemoryRangeSource, StreamingGturboWriter,
};
use serde_json::Value;
use std::path::PathBuf;

fn install(tag: &str, with_head: bool) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-ffi-fit-ladder-{tag}-{}",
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
    dir
}

const SLOTS: model_io::ExpertCacheSlots = model_io::ExpertCacheSlots::Fixed(16);

fn ladder(dir: &std::path::Path, speculation: serde_json::Value, drafter: Option<&str>) -> Value {
    let spec = (!speculation.is_null()).then_some(speculation);
    let draft = DraftRequest::parse(&spec, drafter).unwrap();
    let json = context_ladder_json(
        dir.to_str().unwrap(),
        SLOTS,
        model_io::LoadGuard::Relaxed,
        &draft,
    )
    .unwrap();
    serde_json::from_str(&json).unwrap()
}

fn rung(ladder: &Value, context: u64) -> &Value {
    ladder["rungs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["context"] == context)
        .unwrap()
}

#[test]
fn the_ladder_counts_the_head_only_for_a_named_depth_on_a_headed_install() {
    let dir = install("headed", true);
    let arch = repack::peek_manifest_arch(&dir).unwrap();
    let head_stride = model_io::qwen4_mtp_head_expert_stride(&dir).expect("a grafted head");

    // No speculation input: the trunk-only ladder, byte for byte.
    let plain = ladder(&dir, Value::Null, None);
    assert_eq!(plain["mtpDraftDepth"], 0);
    assert_eq!(rung(&plain, 4096)["mtpBytes"], 0);

    // A block of 3 counts the head at the resolved slots and each window.
    let with = ladder(&dir, serde_json::json!(3), None);
    assert_eq!(with["mtpDraftDepth"], 3);
    let slots = SLOTS.resolve(0, 0, 0);
    for context in [4096u64, 8192] {
        let expected =
            model_io::qwen4_mtp_draft_bytes(&arch, 3, slots, head_stride, context as u32).total();
        assert!(expected > 0);
        let (p, w) = (rung(&plain, context), rung(&with, context));
        assert_eq!(w["mtpBytes"], expected);
        assert_eq!(
            w["counted"].as_u64().unwrap(),
            p["counted"].as_u64().unwrap() + expected
        );
        assert_eq!(w["kvBytes"], p["kvBytes"]);
    }

    // An adaptive open is counted at its cap.
    let adaptive = ladder(&dir, serde_json::json!("adaptive:4"), Some("mtp"));
    assert_eq!(adaptive["mtpDraftDepth"], 4);

    // `auto` builds no qwen4_exp head, `off` none, and a block drafter none.
    for (speculation, drafter) in [
        (serde_json::json!("auto"), None),
        (serde_json::json!("off"), None),
        (serde_json::json!(3), Some("dflash")),
    ] {
        let l = ladder(&dir, speculation, drafter);
        assert_eq!(l["mtpDraftDepth"], 0);
        assert_eq!(rung(&l, 4096)["counted"], rung(&plain, 4096)["counted"]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_headless_install_counts_no_head_whatever_the_depth() {
    let dir = install("headless", false);
    let plain = ladder(&dir, Value::Null, None);
    let named = ladder(&dir, serde_json::json!(3), Some("mtp"));
    assert_eq!(named["mtpDraftDepth"], 0);
    assert_eq!(named["rungs"], plain["rungs"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bad_speculation_spelling_is_refused_by_the_open_parser() {
    assert!(DraftRequest::parse(&Some(serde_json::json!("sometimes")), None).is_err());
    assert!(DraftRequest::parse(&None, Some("eagle")).is_err());
    let none = DraftRequest::parse(&None, None).unwrap();
    assert_eq!(none.catalog_depth(), 0);
}
