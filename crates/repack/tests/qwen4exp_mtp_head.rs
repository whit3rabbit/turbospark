//! The `qwen4exp` multi-token-prediction head at install time, on a tiny
//! synthetic GGUF (`build_synthetic_qwen4exp_gguf`): the walk's names and
//! shapes for the head, the headless walk unchanged, the `mtpLayers` layout
//! entry, and the graft onto an existing install.
//!
//! Structure and byte identity only. Nothing here runs the head.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use turbospark_repack::{
    build_synthetic_qwen4exp_gguf, graft_qwen4exp_mtp_head, orchestrate_gguf_checkpoint,
    parse_gguf_header, qwen4exp_mtp_head_stride, GgufRepackOutput, MemoryRangeSource,
    ResidentEntrySpec, StreamingGturboWriter,
};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qwen4exp-mtp-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn walk(bytes: &[u8]) -> GgufRepackOutput {
    let header = parse_gguf_header(bytes, bytes.len() as u64).expect("header");
    orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(bytes)).expect("walk")
}

fn name(e: &ResidentEntrySpec) -> &str {
    match e {
        ResidentEntrySpec::Raw(r) => &r.name,
        ResidentEntrySpec::Int4(t)
        | ResidentEntrySpec::Int8(t)
        | ResidentEntrySpec::Int1(t)
        | ResidentEntrySpec::Int2(t)
        | ResidentEntrySpec::Int5(t)
        | ResidentEntrySpec::Int6(t)
        | ResidentEntrySpec::Lamq(t) => &t.name,
    }
}

type Shape = (u32, u32, u32, u32);
/// `(dtype, shape, bytes)` of one entry.
type Described = (u8, Shape, Vec<u8>);

/// `(dtype, shape, bytes)` of one entry, for comparing two walks.
fn describe(e: &ResidentEntrySpec) -> Described {
    match e {
        ResidentEntrySpec::Raw(r) => (r.dtype, r.shape, r.bytes.clone()),
        ResidentEntrySpec::Int8(t) => {
            let mut b = t.packed.clone();
            for v in t.scales.iter().chain(&t.biases) {
                b.extend_from_slice(&v.to_le_bytes());
            }
            (5, (t.rows, t.cols, 0, 0), b)
        }
        other => panic!("unexpected entry kind for {}", name(other)),
    }
}

fn by_name(out: &[ResidentEntrySpec]) -> BTreeMap<String, Described> {
    out.iter()
        .map(|e| (name(e).to_string(), describe(e)))
        .collect()
}

const MTP_NAMES: [&str; 6] = [
    "mtp.fc.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
];

#[test]
fn the_head_takes_layer_n_trunk_names_and_mtp_adapter_names() {
    let headed = walk(&build_synthetic_qwen4exp_gguf(true, true, 0));
    assert_eq!(headed.arch.num_layers, 1, "numLayers stays the trunk's");
    let res = by_name(&headed.resident);

    let mtp: Vec<&str> = res
        .keys()
        .map(String::as_str)
        .filter(|n| n.starts_with("mtp."))
        .collect();
    assert_eq!(mtp, MTP_NAMES);

    // Layer 1 (the head) carries EXACTLY layer 0's suffixes, with the same
    // dtype and shape: the runtime runs it with the trunk's encoders.
    let suffixes = |layer: usize| -> BTreeMap<String, (u8, Shape)> {
        let prefix = format!("language_model.model.layers.{layer}.");
        res.iter()
            .filter_map(|(n, (d, s, _))| n.strip_prefix(&prefix).map(|x| (x.to_string(), (*d, *s))))
            .collect()
    };
    let (trunk, head) = (suffixes(0), suffixes(1));
    assert_eq!(head.len(), 22, "{:?}", head.keys().collect::<Vec<_>>());
    assert_eq!(trunk, head);
    for s in [
        "self_attn.indexer.index_qk_proj.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
    ] {
        assert!(head.contains_key(s), "{s}");
    }
    // The defuse split: inject is the last `hc count` rows.
    assert_eq!(
        head["attn_hyper_connection.block_inject_weight.weight"].1,
        (2, 128, 0, 0)
    );
    assert_eq!(
        head["attn_hyper_connection.input_mix_weight_down.weight"].1,
        (32, 128, 0, 0)
    );

    // The adapters: Q8_0 fc [out 64, in 128], BF16 norms, mixer like the trunk's.
    assert_eq!(
        (res["mtp.fc.weight"].0, res["mtp.fc.weight"].1),
        (6, (64, 128, 0, 0))
    );
    assert_eq!(res["mtp.pre_fc_norm_embedding.weight"].1, (64, 0, 0, 0));
    assert_eq!(res["mtp.pre_fc_norm_hidden.weight"].1, (128, 0, 0, 0));
    for s in [
        "hc_norm.weight",
        "input_mix_weight_down.weight",
        "input_mix_weight_up.weight",
    ] {
        let trunk = &res[&format!("language_model.model.hyper_connection_mixer.{s}")];
        let head = &res[&format!("mtp.hyper_connection_mixer.{s}")];
        assert_eq!((trunk.0, trunk.1), (head.0, head.1), "{s}");
    }
    // Norms are stored as the GGUF ships them, like the trunk's: the bytes
    // are the F32 source narrowed to BF16, with no -1 applied.
    let enorm = &res["mtp.pre_fc_norm_embedding.weight"].2;
    let first = u16::from_le_bytes([enorm[0], enorm[1]]);
    assert_eq!(first, 0x3F00 | (91 & 0xFF), "enorm element 0 unshifted");

    // Routed experts: the trunk keeps its one layer and stride; the head's
    // are separate, tagged layer 1.
    assert_eq!(headed.layers.len(), 1);
    let (blobs, stride) = headed.mtp_layer.as_ref().expect("head experts");
    assert_eq!(blobs.layer, 1);
    assert_eq!(blobs.experts.len(), 4);
    assert_eq!(stride % 16_384, 0);
    let roles: Vec<(String, String, Vec<u64>)> = blobs.experts[0]
        .sub_tensors
        .iter()
        .map(|s| (s.role.clone(), s.dtype.clone(), s.shape.clone()))
        .collect();
    assert_eq!(
        roles,
        vec![
            ("gate".into(), "q8_0".into(), vec![32, 64]),
            ("up".into(), "q8_0".into(), vec![32, 64]),
            ("down".into(), "q8_0".into(), vec![64, 32]),
        ]
    );
    assert!(headed.ignored.is_empty(), "{:?}", headed.ignored);
}

#[test]
fn a_headless_or_incomplete_head_file_walks_exactly_as_before() {
    let headed = walk(&build_synthetic_qwen4exp_gguf(true, true, 0));
    let headless = walk(&build_synthetic_qwen4exp_gguf(true, false, 0));
    let partial = walk(&build_synthetic_qwen4exp_gguf(true, true, 1));

    let head_names =
        |n: &str| n.starts_with("mtp.") || n.starts_with("language_model.model.layers.1.");
    let mut trunk_of_headed = by_name(&headed.resident);
    trunk_of_headed.retain(|n, _| !head_names(n));
    assert_eq!(by_name(&headless.resident), trunk_of_headed);
    assert_eq!(by_name(&partial.resident), trunk_of_headed);
    for out in [&headless, &partial] {
        assert!(out.mtp_layer.is_none());
        assert_eq!(out.expert_stride, headed.expert_stride);
        assert_eq!(out.layers.len(), 1);
        assert_eq!(out.layers[0].experts.len(), headed.layers[0].experts.len());
    }
    assert!(headless.ignored.is_empty(), "{:?}", headless.ignored);
    // 32 tensors after the defuse split, one dropped: the rest are skipped
    // whole, each with a reason.
    assert_eq!(partial.ignored.len(), 31, "{:?}", partial.ignored);
}

/// Writes an install from a walk the way the streamed walk does, minus the
/// n-gram table (no fixture PLE rows; nothing here reads them).
fn write_install(dir: &Path, out: &GgufRepackOutput) {
    let mut writer =
        StreamingGturboWriter::new(dir, out.expert_stride, out.arch.num_experts as usize).unwrap();
    for layer in &out.layers {
        writer.write_layer(layer).unwrap();
    }
    if let Some((blobs, stride)) = &out.mtp_layer {
        writer.write_mtp_layer(blobs, *stride).unwrap();
    }
    writer
        .finish_streaming(&out.arch, "synthetic/qwen4exp", |w| {
            w.write_all(&turbospark_repack::build_resident_weights_bin_mixed(
                &out.resident,
            ))
        })
        .unwrap();
}

fn layout_json(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("packed_experts/layout.json")).unwrap()).unwrap()
}

#[test]
fn the_head_layer_is_recorded_in_mtp_layers_and_leaves_the_trunk_layout_alone() {
    let root = scratch("layout");
    let (headed_dir, headless_dir) = (root.join("headed"), root.join("headless"));
    write_install(
        &headed_dir,
        &walk(&build_synthetic_qwen4exp_gguf(true, true, 0)),
    );
    write_install(
        &headless_dir,
        &walk(&build_synthetic_qwen4exp_gguf(true, false, 0)),
    );

    let mut headed = layout_json(&headed_dir);
    let mtp = headed
        .as_object_mut()
        .unwrap()
        .remove("mtpLayers")
        .expect("mtpLayers");
    assert_eq!(headed, layout_json(&headless_dir), "trunk layout unchanged");
    assert!(layout_json(&headless_dir).get("mtpLayers").is_none());
    assert_eq!(mtp[0]["file"], "layer_01.bin");
    assert_eq!(mtp[0]["layer"], 1);

    let max = model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES;
    let trunk = model_io::load_packed_experts_layout(&headed_dir, max).unwrap();
    assert_eq!(trunk.num_layers, 1);
    let heads = model_io::load_packed_experts_mtp_layers(&headed_dir, max).unwrap();
    assert_eq!(heads.len(), 1);
    assert_eq!(heads[0].layer, 1);
    assert_eq!(heads[0].experts.len(), 4);
    assert_eq!(heads[0].experts[0].sub_tensors["gate"].dtype, "q8_0");
    assert!(model_io::load_packed_experts_mtp_layers(&headless_dir, max)
        .unwrap()
        .is_empty());
    assert_eq!(
        std::fs::metadata(headed_dir.join("packed_experts/layer_01.bin"))
            .unwrap()
            .len(),
        heads[0].expert_stride * 4
    );

    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(headed_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["numLayers"], 1);
    assert!(manifest["files"]["packed_experts/layer_01.bin"]["sha256"].is_string());
    let _ = std::fs::remove_dir_all(&root);
}

fn hash_tree(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap().to_string_lossy().to_string();
                out.insert(rel, model_io::hash_file(&p, 1 << 16).unwrap());
            }
        }
    }
    out
}

#[test]
fn grafting_a_head_file_onto_a_headless_install_matches_a_headed_walk() {
    let root = scratch("graft");
    let (source, fresh, out) = (root.join("source"), root.join("fresh"), root.join("out"));
    write_install(
        &source,
        &walk(&build_synthetic_qwen4exp_gguf(true, false, 0)),
    );
    write_install(&fresh, &walk(&build_synthetic_qwen4exp_gguf(true, true, 0)));
    // A tokenizer sidecar and a nested directory, to prove the clone.
    std::fs::write(source.join("tokenizer.json"), b"{}").unwrap();
    std::fs::create_dir_all(source.join("ngram_table")).unwrap();
    std::fs::write(source.join("ngram_table/rows.bin"), [7u8; 100]).unwrap();
    let head_file = root.join("mtp.gguf");
    std::fs::write(&head_file, build_synthetic_qwen4exp_gguf(false, true, 0)).unwrap();
    let before = hash_tree(&source);

    let report = graft_qwen4exp_mtp_head(&source, &head_file, &out, |_| {}).expect("graft");
    assert_eq!(hash_tree(&source), before, "source install untouched");
    // The header-only stride a fit reads before installing is the one the
    // graft recorded, and a headless file has none.
    let head_bytes = std::fs::read(&head_file).unwrap();
    let head_header = parse_gguf_header(&head_bytes, head_bytes.len() as u64).unwrap();
    let trunk_arch = turbospark_repack::peek_manifest_arch(&source).unwrap();
    assert_eq!(
        qwen4exp_mtp_head_stride(&head_header, &trunk_arch),
        Ok(report.expert_stride)
    );
    let headless = build_synthetic_qwen4exp_gguf(true, false, 0);
    let headless = parse_gguf_header(&headless, headless.len() as u64).unwrap();
    assert!(qwen4exp_mtp_head_stride(&headless, &trunk_arch).is_err());
    assert_eq!(report.resident.len(), 28);
    assert_eq!(report.expert_file, "layer_01.bin");
    assert_eq!(
        report.cloned, 3,
        "layer_00.bin, tokenizer.json, ngram_table/rows.bin"
    );
    assert!(report
        .skipped
        .iter()
        .any(|s| s.starts_with("token_embd.weight")));

    // Same resident bytes as a fresh headed walk (order aside), the same
    // head expert file, and the trunk's files unchanged.
    let read = |d: &Path| by_name(&turbospark_repack::read_resident_entries(d).unwrap());
    assert_eq!(read(&out), read(&fresh));
    for f in ["packed_experts/layer_00.bin", "packed_experts/layer_01.bin"] {
        assert_eq!(
            std::fs::read(out.join(f)).unwrap(),
            std::fs::read(fresh.join(f)).unwrap(),
            "{f}"
        );
    }
    assert_eq!(layout_json(&out), layout_json(&fresh));
    assert_eq!(
        std::fs::read(out.join("ngram_table/rows.bin")).unwrap(),
        [7u8; 100]
    );

    // Refusals: an existing output, a head already present, a head-less file.
    let again = graft_qwen4exp_mtp_head(&source, &head_file, &out, |_| {});
    assert!(again.unwrap_err().contains("already exists"));
    let twice = graft_qwen4exp_mtp_head(&out, &head_file, &root.join("twice"), |_| {});
    assert!(twice.unwrap_err().contains("already carries"));
    let trunk_file = root.join("trunk.gguf");
    std::fs::write(&trunk_file, build_synthetic_qwen4exp_gguf(true, false, 0)).unwrap();
    let none = graft_qwen4exp_mtp_head(&source, &trunk_file, &root.join("none"), |_| {});
    assert!(none.unwrap_err().contains("no complete qwen4exp head"));
    assert!(!root.join("none").exists() && !root.join("none.partial").exists());
    assert_eq!(hash_tree(&source), before);
    let _ = std::fs::remove_dir_all(&root);
}
