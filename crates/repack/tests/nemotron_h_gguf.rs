//! Nemotron-H's GGUF intake (`nemotron_h_moe`), offline: the derivation, the
//! refusals, and what the walk writes, on a fixture with the published file's
//! names, arrays and block types. The published file itself is the real-model
//! gate's (`docs/NEMOTRON_H_PHASE0.md`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use turbospark_repack::{
    arch_from_gguf, build_synthetic_nemotron_h_gguf, family_for_architecture, gguf_architecture,
    gguf_plan_refusal, map_gguf_name, parse_gguf_header, peek_manifest_arch, tiny_nemotron_h_arch,
    write_gguf_install_streamed, GgufHeader, GgufValue, MemoryRangeSource, DTYPE_FP32,
    DTYPE_GGUF_Q4_1, DTYPE_GGUF_Q5_0, DTYPE_GGUF_Q8_0, GGUF_DEFAULT_MAX_HEADER_BYTES,
};

const VOCAB: i64 = 64;
const PREFIX: &str = "language_model.model.layers.";

fn fixture() -> (Vec<u8>, GgufHeader) {
    let (bytes, _) = build_synthetic_nemotron_h_gguf(VOCAB);
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parses");
    (bytes, header)
}

fn source<'a>(bytes: &'a [u8], header: &GgufHeader, name: &str) -> &'a [u8] {
    let (start, end) = header
        .absolute_range(name)
        .expect("present")
        .expect("range");
    &bytes[start as usize..end as usize]
}

struct Install {
    dir: PathBuf,
    index: model_io::ResidentIndex,
    weights: Vec<u8>,
}

impl Install {
    fn write(bytes: &[u8], header: &GgufHeader) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("turbospark-nh-gguf-{}-{n}", std::process::id()));
        let source = MemoryRangeSource::new(bytes);
        write_gguf_install_streamed(&dir, header, &source, "toy", |_| {}).expect("installs");
        let path = dir.join("model_weights.bin");
        Self {
            index: model_io::load_resident_index(&path).expect("index"),
            weights: std::fs::read(path).expect("weights"),
            dir,
        }
    }

    fn resident(&self, name: &str) -> (u8, &[u8]) {
        let e = &self.index.entries[name];
        let at = e.file_offset as usize;
        (e.dtype, &self.weights[at..at + e.size_bytes as usize])
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let value = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    bytes.chunks_exact(4).map(value).collect()
}

#[test]
fn the_architecture_string_is_the_moe_one() {
    let family = model_io::ModelFamily::NemotronH;
    assert_eq!(gguf_architecture(family), Some("nemotron_h_moe"));
    assert_eq!(family_for_architecture("nemotron_h_moe"), Some(family));
    // The dense Nemotron-H 1 models.
    assert_eq!(family_for_architecture("nemotron_h"), None);
}

/// The published `rope.*` keys are in the fixture and must reach nothing.
#[test]
fn the_metadata_derives_the_arch_the_config_does() {
    let mut want = tiny_nemotron_h_arch(VOCAB);
    want.attention_scale = (want.head_dim as f64).powf(-0.5);
    assert_eq!(arch_from_gguf(&fixture().1).expect("derives"), want);
}

#[test]
fn a_variant_the_flow_does_not_run_is_refused_by_its_key() {
    let zeros = |n: usize| vec![GgufValue::U32(0); n];
    let with = |mut a: Vec<GgufValue>, edits: &[(usize, u32)]| {
        for &(at, v) in edits {
            a[at] = GgufValue::U32(v);
        }
        GgufValue::Array(a)
    };
    for (suffix, value) in [
        ("expert_group_count", GgufValue::U32(2)),
        ("expert_group_used_count", GgufValue::U32(2)),
        ("expert_shared_count", GgufValue::U32(2)),
        ("expert_gating_func", GgufValue::U32(1)),
        ("expert_weights_norm", GgufValue::Bool(false)),
        ("expert_weights_scale", GgufValue::F32(0.0)),
        ("attention.value_length", GgufValue::U32(16)),
        ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
        ("ssm.inner_size", GgufValue::U32(127)),
        ("ssm.time_step_rank", GgufValue::U32(0)),
        ("ssm.group_count", GgufValue::U32(0)),
        ("nextn_predict_layers", GgufValue::U32(1)),
        // A scalar, as a model with one layer kind writes it.
        ("feed_forward_length", GgufValue::U32(64)),
        ("feed_forward_length", with(zeros(5), &[(1, 64), (4, 64)])),
        ("feed_forward_length", with(zeros(6), &[(1, 64), (4, 32)])),
        // An FFN on the attention layer.
        (
            "feed_forward_length",
            with(zeros(6), &[(1, 64), (3, 64), (4, 64)]),
        ),
        ("attention.head_count_kv", with(zeros(6), &[(3, 1), (5, 2)])),
    ] {
        let (_, mut header) = fixture();
        header
            .metadata
            .insert(format!("nemotron_h_moe.{suffix}"), value.clone());
        let err = match arch_from_gguf(&header) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{suffix} = {value:?} was accepted"),
        };
        // A draft block shortens the trunk, so the arrays no longer fit it.
        let named = suffix == "nextn_predict_layers" || err.contains(suffix);
        assert!(named || err.contains("heads"), "{suffix}: {err}");
    }
}

/// A file with no kernel for one tensor is refused from its header.
#[test]
fn an_unrunnable_block_type_is_refused_before_any_weight_is_read() {
    let (_, header) = fixture();
    gguf_plan_refusal(&header).expect("the fixture runs");
    const Q5_1: u32 = 7;
    const Q4_K: u32 = 12;
    const IQ4_XS: u32 = 23;
    const BF16: u32 = 30;
    for (name, ggml_type) in [
        ("blk.1.ffn_up_exps.weight", Q4_K),
        ("blk.4.ffn_down_exps.weight", BF16),
        ("blk.0.ssm_in.weight", Q5_1),
        ("blk.3.attn_q.weight", IQ4_XS),
        ("blk.1.ffn_gate_inp.weight", BF16),
        ("blk.0.ssm_a", BF16),
    ] {
        let mut header = header.clone();
        header.tensors.get_mut(name).expect("present").ggml_type = ggml_type;
        let err = gguf_plan_refusal(&header).expect_err(name).to_string();
        assert!(
            err.contains(name) && err.contains("has no kernel"),
            "{name}: {err}"
        );
    }
}

#[test]
fn a_tensor_of_another_graph_is_refused_by_name() {
    let family = model_io::ModelFamily::NemotronH;
    for name in [
        "blk.1.ffn_latent_in.weight",
        "blk.1.ffn_up.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.0.ssm_in.bias",
        "rope_freqs.weight",
    ] {
        assert!(map_gguf_name(name, family).is_err(), "{name} mapped");
    }
}

#[test]
fn the_selective_scan_scalars_keep_their_f32_values() {
    let (bytes, header) = fixture();
    let install = Install::write(&bytes, &header);
    let read = |tail: &str| {
        let (dtype, data) = install.resident(&format!("{PREFIX}{tail}"));
        assert_eq!(dtype, DTYPE_FP32, "{tail}");
        floats(data)
    };
    for (gguf, tail) in [
        ("blk.0.ssm_d", "0.mamba.D"),
        ("blk.0.ssm_dt.bias", "0.mamba.dt_bias"),
        ("blk.1.ffn_gate_inp.weight", "1.mlp.gate.weight"),
        ("blk.1.exp_probs_b.bias", "1.mlp.e_score_correction_bias"),
    ] {
        assert_eq!(read(tail), floats(source(&bytes, &header, gguf)), "{tail}");
    }
    // Stored as `-exp(A_log)`, whose logs the fixture puts near 0.5.
    let stored = floats(source(&bytes, &header, "blk.0.ssm_a"));
    for (a_log, stored) in read("0.mamba.A_log").into_iter().zip(stored) {
        assert!((0.4..0.6).contains(&a_log), "{a_log}");
        assert!((-a_log.exp() - stored).abs() < 1e-6, "{a_log} {stored}");
    }
}

#[test]
fn a_sign_error_in_ssm_a_is_refused() {
    let (mut bytes, header) = fixture();
    let (start, _) = header.absolute_range("blk.2.ssm_a").unwrap().unwrap();
    bytes[start as usize..start as usize + 4].copy_from_slice(&1.5f32.to_le_bytes());
    let dir = std::env::temp_dir().join(format!("turbospark-nh-sign-{}", std::process::id()));
    let source = MemoryRangeSource::new(&bytes);
    let err = write_gguf_install_streamed(&dir, &header, &source, "toy", |_| {});
    std::fs::remove_dir_all(&dir).ok();
    assert!(err
        .expect_err("refused")
        .to_string()
        .contains("blk.2.ssm_a"));
}

/// Q5_0 has no multi-row resident kernel, so the walk stores it as Q8_0 with
/// every value intact. The embedding and a type that has one are copied.
#[test]
fn q5_0_residents_widen_to_q8_0_without_rounding() {
    let (bytes, header) = fixture();
    let install = Install::write(&bytes, &header);
    for (gguf, tail) in [
        ("blk.0.ssm_in.weight", "0.mamba.in_proj.weight"),
        ("blk.3.attn_q.weight", "3.self_attn.q_proj.weight"),
    ] {
        let stored = source(&bytes, &header, gguf);
        let elements = stored.len() / 22 * 32;
        let (dtype, data) = install.resident(&format!("{PREFIX}{tail}"));
        assert_eq!(dtype, DTYPE_GGUF_Q8_0, "{tail}");
        let want = compute::dequantize_q5_0(stored, elements);
        assert!(want.iter().any(|&v| v < 0.0) && want.iter().any(|&v| v > 0.0));
        assert_eq!(compute::dequantize_q8_0(data, elements), want, "{tail}");
    }
    for (gguf, name, want) in [
        (
            "token_embd.weight",
            "language_model.model.embed_tokens.weight".to_string(),
            DTYPE_GGUF_Q5_0,
        ),
        (
            "blk.3.attn_output.weight",
            format!("{PREFIX}3.self_attn.o_proj.weight"),
            DTYPE_GGUF_Q4_1,
        ),
    ] {
        let stored = source(&bytes, &header, gguf);
        assert_eq!(install.resident(&name), (want, stored), "{name}");
    }
}

/// Blob files are numbered by routed position, and each layer keeps its own
/// block types.
#[test]
fn expert_blobs_follow_the_routed_layers() {
    let (bytes, header) = fixture();
    let install = Install::write(&bytes, &header);
    let layout = model_io::load_packed_experts_layout(&install.dir, model_io::DEFAULT_MAX_BYTES)
        .expect("layout");
    assert_eq!(layout.layers.len(), 2);
    for (position, (checkpoint_layer, down)) in [(1, "q8_0"), (4, "q5_0")].into_iter().enumerate() {
        let layer = &layout.layers[position];
        assert_eq!(layer.layer, position);
        let file = std::fs::read(install.dir.join("packed_experts").join(&layer.file)).unwrap();
        for (role, want) in [("up", "q5_0"), ("down", down)] {
            let tensor = source(
                &bytes,
                &header,
                &format!("blk.{checkpoint_layer}.ffn_{role}_exps.weight"),
            );
            let per_expert = tensor.len() / layer.experts.len();
            for (e, expert) in layer.experts.iter().enumerate() {
                let sub = &expert.sub_tensors[role];
                assert_eq!(sub.dtype, want);
                let at = (expert.offset + sub.offset) as usize;
                assert_eq!(
                    &file[at..at + sub.size as usize],
                    &tensor[e * per_expert..(e + 1) * per_expert],
                    "layer {checkpoint_layer} expert {e} {role}"
                );
            }
        }
    }
}

#[test]
fn the_manifest_states_what_was_written() {
    let (bytes, header) = fixture();
    let install = Install::write(&bytes, &header);
    let arch = arch_from_gguf(&header).unwrap();
    assert_eq!(peek_manifest_arch(&install.dir).expect("manifest"), arch);
    let text = std::fs::read_to_string(install.dir.join("manifest.json")).unwrap();
    let quant = &serde_json::from_str::<serde_json::Value>(&text).unwrap()["quant"];
    assert_eq!(quant["router"]["scheme"], "raw");
    assert_eq!(quant["router"]["weightBits"], 32);
    for (slot, want) in [
        ("embedding", "Q5_0"),
        ("attention", "Q8_0"),
        ("sharedExpert", "Q8_0"),
    ] {
        assert_eq!(quant[slot]["ggmlType"], want, "{slot}");
    }
    assert_eq!(
        quant["routedExpert"]["ggmlTypes"],
        serde_json::json!(["Q5_0", "Q8_0"])
    );
}
