//! Round-trip test: assemble a synthetic `.gturbo` install with
//! `write_gturbo_install`, then read it back through every
//! `turbospark_model_io` loader (manifest, packed-expert layout, resident
//! index) and the full-SHA256 verifier, confirming the writer's output
//! matches what those readers expect byte-for-byte.

use std::sync::atomic::{AtomicU64, Ordering};

use turbospark_repack::{verify_install_full_sha256, ExpertBlob, LayerBlobs, SubTensor};

fn tempdir() -> std::path::PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "turbospark-gturbo-writer-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn toy_arch() -> model_io::ArchConfig {
    model_io::ArchConfig {
        hidden_size: 64,
        intermediate_size: 128,
        moe_intermediate_size: 64,
        num_heads: 2,
        num_kv_heads: 1,
        num_full_kv_heads: 1,
        head_dim: 32,
        full_head_dim: 32,
        vocab_size: 100,
        sliding_window: 16,
        final_logit_softcap: 0.0,
        rope_theta: 10000.0,
        full_rope_theta: 10000.0,
        partial_rotary_factor: 1.0,
        num_layers: 2,
        dense_lead_intermediate_size: 0,
        num_dense_leading_layers: 0,
        num_experts: 2,
        top_k_experts: 1,
        tie_word_embeddings: true,
        attention_k_eq_v: true,
        full_attention_layer_mask: vec![1, 1],
        hidden_activation: "gelu_pytorch_tanh".to_string(),
        family: model_io::ModelFamily::Gemma4,
        attn_output_gate: false,
        attention_scale: 1.0,
        embedding_scaled_by_sqrt_hidden: true,
        router_scaled: true,
        ffn_sandwich_norms: true,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: model_io::LinearAttentionConfig::NONE,
        mla: model_io::MlaConfig::NONE,
        compressed_attention: model_io::CompressedAttentionConfig::NONE,
        hyper_connections: model_io::HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "softmax".to_string(),
        routed_scaling_factor: 1.0,
        swiglu_limit: 0.0,
        rope_scaling: model_io::RopeScalingConfig::NONE,
        vision: model_io::VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: model_io::Mistral5Config::NONE,
        mamba2: model_io::Mamba2Config::NONE,
        ple: model_io::PleConfig::NONE,
    }
}

const EXPERT_STRIDE: u64 = 4096;
const EXPERTS_PER_LAYER: usize = 2;
const NUM_LAYERS: usize = 2;

fn synthetic_layers() -> Vec<LayerBlobs> {
    (0..NUM_LAYERS)
        .map(|layer| LayerBlobs {
            layer,
            experts: (0..EXPERTS_PER_LAYER)
                .map(|expert| ExpertBlob {
                    expert,
                    sub_tensors: vec![
                        SubTensor {
                            role: "gate".to_string(),
                            bytes: vec![(layer * 10 + expert) as u8; 64],
                            dtype: "int4".to_string(),
                            shape: vec![64, 64],
                        },
                        SubTensor {
                            role: "gate_scales".to_string(),
                            bytes: vec![0xAB, 0xCD],
                            dtype: "bf16".to_string(),
                            shape: vec![1],
                        },
                    ],
                })
                .collect(),
        })
        .collect()
}

#[test]
fn writer_output_round_trips_through_every_model_io_loader() {
    let dir = tempdir();
    let arch = toy_arch();
    turbospark_repack::write_gturbo_install(
        &dir,
        &arch,
        "toy-model",
        EXPERT_STRIDE,
        EXPERTS_PER_LAYER,
        &synthetic_layers(),
        &[1, 2, 3, 4],
    )
    .unwrap();

    let manifest = model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES).unwrap();
    assert_eq!(manifest.magic, "GTURBO");
    assert_eq!(manifest.version_major, model_io::MANIFEST_VERSION_MAJOR);
    // No rope factors in this arch, so the writer stamps the base minor.
    assert_eq!(
        manifest.version_minor,
        model_io::MANIFEST_VERSION_MINOR_BASE
    );
    assert_eq!(manifest.num_layers, NUM_LAYERS as i64);
    assert_eq!(manifest.expert_stride, EXPERT_STRIDE);

    // The writer records which build produced the install. `gitRev` is
    // omitted (not null) because the workspace exposes no build-time rev.
    let producer = manifest
        .producer
        .expect("the writer records its provenance");
    assert_eq!(producer.tool, "turbospark-repack");
    assert_eq!(producer.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(producer.git_rev, None);
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        raw["producer"],
        serde_json::json!({"tool": "turbospark-repack", "version": env!("CARGO_PKG_VERSION")})
    );

    let layout = model_io::load_packed_experts_layout(
        &dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .unwrap();
    assert_eq!(layout.expert_stride, EXPERT_STRIDE);
    let entry = layout.expert(1, 0);
    assert_eq!(entry.offset, 0);
    assert_eq!(entry.sub_tensors["gate"].size, 64);

    let weights_path = dir.join("model_weights.bin");
    let index = model_io::load_resident_index(&weights_path).unwrap();
    assert_eq!(index.header.entry_count, 0);
    assert_eq!(index.header.resident_size, 4);
    // The empty index is header plus the format trailer, and the trailer
    // names the layout this reader implements.
    assert_eq!(
        index.header.index_size as usize,
        model_io::HEADER_BYTES + model_io::TRAILER_BYTES
    );
    assert_index_trailer(&std::fs::read(&weights_path).unwrap(), &index);

    verify_install_full_sha256(&dir, &arch).unwrap();
}

/// The last `TRAILER_BYTES` of the index region are the magic, the format
/// version and a zero reserved word.
fn assert_index_trailer(bytes: &[u8], index: &model_io::ResidentIndex) {
    let end = index.header.index_size as usize;
    let trailer = &bytes[end - model_io::TRAILER_BYTES..end];
    assert_eq!(&trailer[..8], &model_io::INDEX_MAGIC);
    assert_eq!(
        u32::from_le_bytes(trailer[8..12].try_into().unwrap()),
        model_io::INDEX_FORMAT_VERSION
    );
    assert_eq!(&trailer[12..16], &[0u8; 4]);
}

#[test]
fn a_named_resident_index_ends_with_the_format_trailer_inside_its_page_padding() {
    use turbospark_repack::{build_resident_weights_bin, ResidentTensorSpec};
    // One INT4 affine tensor: 64 x 64 at 4 bits is 2048 packed bytes with a
    // 2-byte scale and bias per 64-wide group.
    let spec = ResidentTensorSpec {
        name: "layers.0.attn.q.weight".to_string(),
        packed: vec![0u8; 2048],
        scales: vec![0u16; 64],
        biases: vec![0u16; 64],
        rows: 64,
        cols: 64,
    };
    let bytes = build_resident_weights_bin(&[spec]);
    let path = tempdir().join("model_weights.bin");
    std::fs::write(&path, &bytes).unwrap();
    let index = model_io::load_resident_index(&path).unwrap();
    assert_eq!(index.header.entry_count, 1);
    assert_eq!(
        index.header.index_size % 16_384,
        0,
        "index region stays page aligned"
    );
    assert_index_trailer(&bytes, &index);
}

#[test]
fn tampered_layer_file_fails_full_sha256_verification() {
    let dir = tempdir();
    let arch = toy_arch();
    turbospark_repack::write_gturbo_install(
        &dir,
        &arch,
        "toy-model",
        EXPERT_STRIDE,
        EXPERTS_PER_LAYER,
        &synthetic_layers(),
        &[],
    )
    .unwrap();

    let layer_path = dir.join("packed_experts/layer_00.bin");
    let mut bytes = std::fs::read(&layer_path).unwrap();
    bytes[0] ^= 0xFF;
    std::fs::write(&layer_path, bytes).unwrap();

    let err = verify_install_full_sha256(&dir, &arch).unwrap_err();
    assert!(matches!(err, model_io::ModelError::ChecksumMismatch { .. }));
}

#[test]
fn rejects_expert_blob_that_overflows_the_stride() {
    let dir = tempdir();
    let arch = toy_arch();
    let mut layers = synthetic_layers();
    layers[0].experts[0].sub_tensors.push(SubTensor {
        role: "overflow".to_string(),
        bytes: vec![0u8; EXPERT_STRIDE as usize], // pushes this expert past the stride
        dtype: "int4".to_string(),
        shape: vec![1],
    });
    let err = turbospark_repack::write_gturbo_install(
        &dir,
        &arch,
        "toy-model",
        EXPERT_STRIDE,
        EXPERTS_PER_LAYER,
        &layers,
        &[],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        turbospark_repack::WriterError::ExpertOversized { .. }
    ));
}

/// A layer is padded to ITS OWN stride, not to the model-wide maximum
/// (ROADMAP Phase S).
///
/// Nothing in the suite covered this before, because every install written to
/// date is uniform across layers and a uniform-stride assumption is invisible
/// on one. On the Phase S candidate it is not: layer 29's expert blob is 1.6x
/// the other twenty-nine, and padding all thirty to the maximum costs 16.2 GB
/// against 10.3, which turns the phase's -24.2% into a +35% regression.
///
/// The assertion is on the FILE SIZE rather than only on the layout numbers.
/// A writer that recorded a per-layer stride in `layout.json` while still
/// padding to the maximum would pass every metadata check and produce exactly
/// the install this change exists to avoid.
#[test]
fn each_layer_is_padded_to_its_own_stride_not_the_model_wide_maximum() {
    let dir = tempdir();
    let arch = toy_arch();
    // Two pages against one, over a ceiling of four, so all three numbers are
    // distinct and a fallback to any of them is visible.
    const PAGE: u64 = 16_384;
    let narrow = 1_000usize;
    let wide = PAGE as usize + 1_000;
    let layers: Vec<LayerBlobs> = [narrow, wide]
        .iter()
        .enumerate()
        .map(|(layer, &size)| LayerBlobs {
            layer,
            experts: (0..EXPERTS_PER_LAYER)
                .map(|expert| ExpertBlob {
                    expert,
                    sub_tensors: vec![SubTensor {
                        role: "gate".to_string(),
                        bytes: vec![(layer * 10 + expert) as u8; size],
                        dtype: "int4".to_string(),
                        shape: vec![size as u64],
                    }],
                })
                .collect(),
        })
        .collect();

    turbospark_repack::write_gturbo_install(
        &dir,
        &arch,
        "toy-model",
        4 * PAGE,
        EXPERTS_PER_LAYER,
        &layers,
        &[],
    )
    .unwrap();

    let layout = model_io::load_packed_experts_layout(
        &dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .unwrap();
    // The top-level value stays the declared ceiling: it is what the manifest
    // carries and what a consumer wanting one number should read.
    assert_eq!(layout.expert_stride, 4 * PAGE);
    assert_eq!(layout.layers[0].expert_stride, PAGE);
    assert_eq!(layout.layers[1].expert_stride, 2 * PAGE);

    for (layer, want) in [(0usize, PAGE), (1, 2 * PAGE)] {
        let path = dir.join("packed_experts").join(&layout.layers[layer].file);
        let bytes = std::fs::metadata(&path).unwrap().len();
        assert_eq!(
            bytes,
            want * EXPERTS_PER_LAYER as u64,
            "layer {layer} on disk is {bytes} bytes, not {} experts of {want}",
            EXPERTS_PER_LAYER
        );
        // Expert 1 must start one LAYER stride in, which is the addressing a
        // uniform-stride reader would get wrong.
        assert_eq!(layout.expert(layer, 1).offset, want);
    }

    verify_install_full_sha256(&dir, &arch).unwrap();
}

/// `StreamingGturboWriter::adopt_layer` is the resume path (ROADMAP Phase
/// M2) and had zero direct callers under `tests/` before this: the size
/// check it applies is a function of the layer file's byte length alone, so
/// a truncated or differently-strided leftover must be refused rather than
/// silently believed.
#[test]
fn adopt_layer_refuses_a_layer_file_of_the_wrong_size() {
    let dir = tempdir();
    std::fs::create_dir_all(dir.join("packed_experts")).unwrap();
    // Deliberately not the size this walk would write for layer 0.
    std::fs::write(dir.join("packed_experts/layer_00.bin"), vec![0u8; 3]).unwrap();

    let mut writer =
        turbospark_repack::StreamingGturboWriter::new(&dir, EXPERT_STRIDE, EXPERTS_PER_LAYER)
            .unwrap();
    let layers = synthetic_layers();
    let err = writer.adopt_layer(&layers[0]).unwrap_err();
    let turbospark_repack::WriterError::Io { detail, .. } = err else {
        panic!("expected an Io error, got {err:?}");
    };
    assert!(
        detail.contains("cannot resume"),
        "expected a resume refusal, got: {detail}"
    );
}

/// The other half of the resume contract: a placeholder file of the EXACT
/// expected size (zeros, per `adopt_layer`'s own doc comment -- the check
/// is size-only) is adopted rather than refused, and the layout entry it
/// records is byte-identical to the one `write_layer` would have recorded
/// for the real bytes. The entry is a function of sizes, dtypes and shapes,
/// never of content, which is the whole reason a resume can skip the
/// network read.
#[test]
fn adopt_layer_records_the_same_layout_entry_write_layer_would_have() {
    let layers = synthetic_layers();
    let arch = toy_arch();

    // Reference: write the real layer normally, and note its exact size.
    let ref_dir = tempdir();
    let mut ref_writer =
        turbospark_repack::StreamingGturboWriter::new(&ref_dir, EXPERT_STRIDE, EXPERTS_PER_LAYER)
            .unwrap();
    ref_writer.write_layer(&layers[0]).unwrap();
    ref_writer.finish(&arch, "toy-model", &[]).unwrap();
    let ref_layout = std::fs::read_to_string(ref_dir.join("packed_experts/layout.json")).unwrap();
    let real_size = std::fs::metadata(ref_dir.join("packed_experts/layer_00.bin"))
        .unwrap()
        .len();

    // Resume: a same-sized placeholder, adopted instead of written.
    let resume_dir = tempdir();
    std::fs::create_dir_all(resume_dir.join("packed_experts")).unwrap();
    std::fs::write(
        resume_dir.join("packed_experts/layer_00.bin"),
        vec![0u8; real_size as usize],
    )
    .unwrap();
    let mut resume_writer = turbospark_repack::StreamingGturboWriter::new(
        &resume_dir,
        EXPERT_STRIDE,
        EXPERTS_PER_LAYER,
    )
    .unwrap();
    resume_writer.adopt_layer(&layers[0]).unwrap();
    resume_writer.finish(&arch, "toy-model", &[]).unwrap();
    let resume_layout =
        std::fs::read_to_string(resume_dir.join("packed_experts/layout.json")).unwrap();

    assert_eq!(ref_layout, resume_layout);
    // adopt_layer must never write: the placeholder's zero bytes are
    // untouched, which is the whole point of skipping the network read.
    let placeholder = std::fs::read(resume_dir.join("packed_experts/layer_00.bin")).unwrap();
    assert!(placeholder.iter().all(|&b| b == 0));
}

// The reading half of this pair lives in
// `crates/streaming/tests/pread_streamer.rs`: repack does not depend on
// streaming, and the two together are what matter (bytes written narrow,
// bytes read narrow).

/// Linear rope scaling is read by value, and a reader from before it ignores
/// `linearFactor` and decodes with unscaled frequencies. The minor is what
/// makes that reader refuse the install.
#[test]
fn an_install_with_linear_rope_scaling_is_stamped_past_the_base_minor() {
    let dir = tempdir();
    let mut arch = toy_arch();
    arch.rope_scaling.linear_factor = 8.0;
    turbospark_repack::write_gturbo_install(
        &dir,
        &arch,
        "toy-model",
        EXPERT_STRIDE,
        EXPERTS_PER_LAYER,
        &synthetic_layers(),
        &[1, 2, 3, 4],
    )
    .unwrap();
    let manifest = model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES).unwrap();
    assert_eq!(manifest.version_minor, model_io::MANIFEST_VERSION_MINOR);
}
