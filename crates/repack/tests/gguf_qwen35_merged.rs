//! A dense `qwen35` GGUF in the form current converters write (`qkv` + `gate`
//! and `beta` + `alpha` merged, every entry padded to four dimensions, a
//! multi-token-prediction head declared but not shipped) must repack to the
//! same bytes as the older form of the same model. `SimeronAI/Marlin-4B` is
//! the published file with all three.

use turbospark_repack as repack;

use repack::{
    build_synthetic_qwen35_dense_gguf, orchestrate_gguf_checkpoint, parse_gguf_header, GgufBuilder,
    GgufRepackOutput, GgufSpeculation, GgufValue, MemoryRangeSource, GGUF_DEFAULT_MAX_HEADER_BYTES,
};

fn install(bytes: Vec<u8>) -> GgufRepackOutput {
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    repack::gguf_plan_refusal(&header).expect("the probe's check accepts it");
    orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(&bytes)).expect("repack")
}

/// The headless fixture, rewritten into the merged form.
fn merged_form() -> Vec<u8> {
    let (bytes, ranges) = build_synthetic_qwen35_dense_gguf(false);
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    let data = |name: &str| {
        let (_, (start, end)) = ranges.iter().find(|(n, _)| n == name).expect("range");
        bytes[*start as usize..*end as usize].to_vec()
    };

    let mut b = GgufBuilder::new();
    for (key, value) in &header.metadata {
        let value = match (key.as_str(), value) {
            ("qwen35.block_count", GgufValue::U32(n)) => GgufValue::U32(n + 1),
            _ => value.clone(),
        };
        b = b.metadata(key, value);
    }
    b = b.metadata("qwen35.nextn_predict_layers", GgufValue::U32(1));

    let mut merges = 0;
    for (name, info) in &header.tensors {
        let mut dims = info.dims.clone();
        let mut payload = data(name);
        let mut out_name = name.clone();
        for (first, second, merged) in [
            ("attn_qkv", "attn_gate", "attn_qkv_gate"),
            ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
        ] {
            if name.ends_with(&format!(".{second}.weight")) {
                out_name.clear();
            } else if name.ends_with(&format!(".{first}.weight")) {
                let other = name.replace(first, second);
                dims[1] += header.tensors[&other].dims[1];
                payload.extend(data(&other));
                out_name = name.replace(first, merged);
                merges += 1;
            }
        }
        if out_name.is_empty() {
            continue;
        }
        dims.resize(4, 1);
        b = b.tensor(&out_name, info.ggml_type, &dims, payload);
    }
    assert!(merges >= 2, "the fixture has linear layers to merge");
    b.build().0
}

#[test]
fn the_merged_form_repacks_to_the_same_install() {
    let split = install(build_synthetic_qwen35_dense_gguf(false).0);
    let merged = install(merged_form());

    assert_eq!(merged.arch, split.arch);
    assert!(merged.ignored.is_empty(), "{:?}", merged.ignored);
    assert_eq!(merged.resident.len(), split.resident.len());
    for (m, s) in merged.resident.iter().zip(&split.resident) {
        assert_eq!(format!("{m:?}"), format!("{s:?}"));
    }
}

/// `nextn_predict_layers = 1` with no head block is a headless file, and must
/// not be offered for speculation.
#[test]
fn a_declared_head_with_no_tensors_does_not_speculate() {
    let bytes = merged_form();
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    let arch = repack::arch_from_gguf(&header).expect("arch");
    assert_eq!(
        repack::gguf_speculation(&header, &arch),
        Some(GgufSpeculation::NoHead)
    );
}
