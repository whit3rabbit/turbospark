//! A command buffer the GPU did not finish must fail the stage that used it,
//! and only that stage. Metal's wait returns normally on such a buffer, so
//! without the check a stale buffer becomes a finished image. The failure is
//! injected where the status is read, so the GPU still runs the work.

use super::*;
use crate::packed::{
    compute_tensor_inventory_sha256, PackedIndex, PackedTensor, PACKED_DATA_NAME,
    PACKED_INDEX_NAME, PACKED_MAGIC, PACKED_VERSION,
};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;

const FAULT: &str = "did not finish command buffer";

// The FFI session shares the backend behind a mutex.
const _: fn() = || {
    fn shared<T: Send>() {}
    shared::<MetalImageBackend>();
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("turbospark-image-fault-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create test directory");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes a packed component holding `shapes` as small patterned F32 values.
fn write_component(root: &Path, shapes: &[(&str, &[usize])]) {
    write_component_scaled(root, shapes, 4000.0);
}

fn write_component_scaled(root: &Path, shapes: &[(&str, &[usize])], divisor: f32) {
    let mut payload = Vec::new();
    let mut tensors = BTreeMap::new();
    for (name, shape) in shapes {
        let offset = payload.len() as u64;
        for index in 0..shape.iter().product::<usize>() {
            let value = ((index * 17 % 101) as f32 - 50.0) / divisor;
            payload.extend_from_slice(&value.to_le_bytes());
        }
        tensors.insert(
            name.to_string(),
            PackedTensor {
                shape: shape.to_vec(),
                source_dtype: "F32".to_string(),
                storage_dtype: "F32".to_string(),
                offset,
                length: payload.len() as u64 - offset,
                quantization: None,
            },
        );
    }
    std::fs::create_dir_all(root).expect("create component");
    std::fs::write(root.join(PACKED_DATA_NAME), &payload).expect("write payload");
    let index = PackedIndex {
        magic: PACKED_MAGIC.to_string(),
        version: PACKED_VERSION,
        data_file: PACKED_DATA_NAME.to_string(),
        data_sha256: model_io::hash_data(&payload),
        tensor_inventory_sha256: compute_tensor_inventory_sha256(&tensors),
        tensors,
    };
    std::fs::write(
        root.join(PACKED_INDEX_NAME),
        serde_json::to_vec(&index).expect("serialize index"),
    )
    .expect("write index");
}

/// A backend over a transformer component with only `shapes`. The install
/// checks at open are skipped: these tests never reach a real checkpoint.
fn backend(
    root: &Path,
    residency: ImageResidency,
    shapes: &[(&str, &[usize])],
) -> MetalImageBackend {
    write_component(&root.join(TRANSFORMER_COMPONENT), shapes);
    std::fs::write(
        root.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}"#,
    )
    .expect("write tokenizer");
    MetalImageBackend {
        context: metal_ops::ImageGpu::new().expect("Metal device"),
        root: root.to_path_buf(),
        tokenizer: MfTokenizer::load_for_embeddings(root).expect("tokenizer"),
        manifest: ImageManifest {
            magic: String::new(),
            version: 1,
            capability: String::new(),
            source: serde_json::Value::Null,
            supported: crate::install::ImageFamily::ZImage.supported(),
            components: BTreeMap::new(),
            files: Vec::new(),
            verification: serde_json::Value::Null,
            resource_envelope: serde_json::Value::Null,
        },
        residency,
        stream_metrics: Arc::new(StreamMetrics::default()),
        work: ImageWorkTracker::default(),
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The timestep embedding stays in use while the modulation computed from it
/// is read, so its own pass is neither waited on nor released by then.
#[test]
fn a_failed_pass_fails_the_read_of_everything_computed_from_it() {
    for residency in [ImageResidency::Resident, ImageResidency::Streamed] {
        let dir = TempDir::new();
        let mut backend = backend(
            &dir.0,
            residency,
            &[
                ("t_embedder.mlp.0.weight", &[1024, Z_IMAGE_TIME_DIM]),
                ("t_embedder.mlp.0.bias", &[1024]),
                ("t_embedder.mlp.2.weight", &[Z_IMAGE_TIME_DIM, 1024]),
                ("t_embedder.mlp.2.bias", &[Z_IMAGE_TIME_DIM]),
                (
                    "layers.0.adaLN_modulation.0.weight",
                    &[4 * Z_IMAGE_DIM, Z_IMAGE_TIME_DIM],
                ),
                ("layers.0.adaLN_modulation.0.bias", &[4 * Z_IMAGE_DIM]),
            ],
        );
        let component = backend.component(TRANSFORMER_COMPONENT).expect("component");
        let run = |backend: &mut MetalImageBackend| -> Result<Vec<u32>, String> {
            backend.context.begin_stage();
            let timestep = backend.time_embedding(&component, 250.0)?;
            component.load_prefix(&backend.context, "layers.0")?;
            let (scale, ..) = backend.modulation(&component, "layers.0", &timestep)?;
            Ok(bits(&metal_ops::read(&backend.context, &scale)?))
        };
        let clean = run(&mut backend).expect("a sound run");
        assert!(clean.iter().any(|&value| value != 0));
        for n in 1..=3 {
            backend.context.inject_fault_after(n);
            let error = run(&mut backend).expect_err("the injected fault");
            assert!(error.contains(FAULT), "{residency:?} pass {n}: {error}");
            // Every pass is checked once, so the failure above was the n-th.
            assert_eq!(run(&mut backend).as_ref(), Ok(&clean), "after pass {n}");
        }
        backend.context.inject_fault_after(4);
        assert_eq!(run(&mut backend).as_ref(), Ok(&clean), "only three passes");
    }
}

/// One failed generation must not fail the next one on the same backend. The
/// component ends after the image embedder, so a sound second call gets past
/// the read that failed and stops at the first missing tensor.
#[test]
fn a_failed_generation_does_not_fail_the_next_one() {
    let dir = TempDir::new();
    let mut backend = backend(
        &dir.0,
        ImageResidency::Resident,
        &[
            ("all_x_embedder.2-1.weight", &[Z_IMAGE_DIM, 64]),
            ("all_x_embedder.2-1.bias", &[Z_IMAGE_DIM]),
        ],
    );
    let request = ImageRequest {
        model_id: String::new(),
        model_revision: String::new(),
        component_revisions: BTreeMap::new(),
        prompt: "a".to_string(),
        width: 512,
        height: 512,
        batch: 1,
        scheduler_steps: crate::install::IMAGE_STEPS,
        guidance_scale: crate::install::IMAGE_GUIDANCE,
        seed: 1,
        quantization: crate::runtime::IMAGE_QUANTIZATION.to_string(),
        noise_provenance: String::new(),
    };
    let mut scheduler = FlowMatchEulerScheduler::default();
    scheduler.set_timesteps(request.scheduler_steps as usize);
    let denoise = |backend: &mut MetalImageBackend| {
        backend
            .denoise(
                &vec![0.5; Z_IMAGE_CAP_DIM],
                &request,
                &scheduler,
                &CancellationToken::new(),
                &mut |_, _| {},
            )
            .expect_err("the component is incomplete")
    };
    backend.context.inject_fault_after(1);
    let failed = denoise(&mut backend);
    assert!(failed.contains(FAULT), "{failed}");
    let next = denoise(&mut backend);
    assert!(next.contains("cap_embedder.0.weight is missing"), "{next}");
}

/// A cancelled stage leaves work nobody waited on, whose failure can arrive
/// after the next stage has started.
#[test]
fn work_of_an_abandoned_stage_cannot_fail_the_next_one() {
    let mut context = metal_ops::ImageGpu::new().expect("Metal device");
    let input = metal_ops::upload(&context, &vec![1.5; 1 << 20]);
    for _ in 0..8 {
        drop(metal_ops::round_bf16(&mut context, &input).expect("commit"));
    }
    // The first check is the drain, the second a pass left over from above.
    context.inject_fault_after(2);
    context.begin_stage();
    let output = metal_ops::round_bf16(&mut context, &input).expect("commit");
    let values = metal_ops::read(&context, &output).expect("a sound stage");
    assert!(values.iter().all(|&value| value == 1.5));
}

/// 576x576 has 36x36 = 1296 image tokens, padded to 1312. A pad row without an
/// id of its own takes the first caption id and shifts every caption row.
#[test]
fn image_pad_rows_have_position_ids_of_their_own() {
    let (image, caption) = position_ids((1, 36, 36), 32, 1296, 1312);
    assert_eq!(image.len(), 1312);
    assert_eq!(image[0], [33, 0, 0]);
    assert_eq!(image[1295], [33, 35, 35]);
    assert!(image[1296..].iter().all(|id| *id == [0, 0, 0]));
    assert_eq!(caption.len(), 32);
    assert_eq!((caption[0], caption[31]), ([1, 0, 0], [32, 0, 0]));
    // 1024x1024 needs no padding.
    assert_eq!(position_ids((1, 64, 64), 32, 4096, 4096).0.len(), 4096);
}

/// The kernel reads one row of angles per token and cannot check the buffer.
#[test]
fn rope_refuses_a_frequency_table_shorter_than_its_rows() {
    let dir = TempDir::new();
    let mut backend = backend(&dir.0, ImageResidency::Resident, &[("norm", &[128])]);
    let component = backend.component(TRANSFORMER_COMPONENT).expect("component");
    let (rows, heads, dim) = (4, 2, 128);
    let input = metal_ops::upload(&backend.context, &vec![0.5; rows * heads * dim]);
    let ids: Vec<_> = (0..rows as i32).map(|row| [row, 0, 0]).collect();
    let mut rope = |ids: &[[i32; 3]]| {
        let freqs = backend.cis_freqs(ids).expect("frequencies");
        let norm = component.weight("norm", &[128]).expect("weight");
        metal_ops::adjacent_rope(
            &mut backend.context,
            &component,
            norm,
            &input,
            &freqs,
            rows,
            heads,
            dim,
            TRANSFORMER_EPS,
        )
        .map(|_| ())
    };
    rope(&ids).expect("a full table");
    let error = rope(&ids[1..]).expect_err("one row is missing");
    assert!(error.contains("frequency table"), "{error}");
}

/// Most accepted sizes give the VAE a latent area that is not a multiple of
/// the kernel's 64 keys: 720x720 is 90x90. A refusal here comes after the
/// whole denoise. Small areas with the same remainders stand in for them.
#[test]
fn vae_attention_matches_the_cpu_at_every_latent_area_remainder() {
    const PREFIX: &str = "decoder.mid_block.attentions.0";
    let dir = TempDir::new();
    let mut backend = backend(&dir.0, ImageResidency::Resident, &[("unused", &[1])]);
    let names = |suffixes: &[&str]| -> Vec<String> {
        suffixes.iter().map(|s| format!("{PREFIX}.{s}")).collect()
    };
    let linear = names(&[
        "to_q.weight",
        "to_k.weight",
        "to_v.weight",
        "to_out.0.weight",
    ]);
    let vector = names(&[
        "group_norm.weight",
        "group_norm.bias",
        "to_q.bias",
        "to_k.bias",
        "to_v.bias",
        "to_out.0.bias",
    ]);
    let shapes: Vec<(&str, &[usize])> = linear
        .iter()
        .map(|name| (name.as_str(), &[512usize, 512][..]))
        .chain(vector.iter().map(|name| (name.as_str(), &[512usize][..])))
        .collect();
    // Large enough that the attention weights are far from uniform.
    write_component_scaled(&dir.0.join(VAE_COMPONENT), &shapes, 100.0);
    let component = backend.component(VAE_COMPONENT).expect("component");
    let load = |suffix: &str| {
        component
            .store
            .load_tensor(&format!("{PREFIX}.{suffix}"))
            .expect("tensor")
    };
    let reference = crate::vae::VaeAttention {
        channels: 512,
        norm_weight: load("group_norm.weight"),
        norm_bias: load("group_norm.bias"),
        q_weight: load("to_q.weight"),
        q_bias: load("to_q.bias"),
        k_weight: load("to_k.weight"),
        k_bias: load("to_k.bias"),
        v_weight: load("to_v.weight"),
        v_bias: load("to_v.bias"),
        out_weight: load("to_out.0.weight"),
        out_bias: load("to_out.0.bias"),
    };
    // Every accepted side is a multiple of 16 pixels, so 2 latents: the area
    // is a multiple of 4. 68, 100 and 132 leave 4, 36 and 4 beyond whole tiles.
    for (height, width) in [(8, 8), (2, 2), (6, 6), (6, 10), (2, 34), (10, 10), (6, 22)] {
        let input: Vec<f32> = (0..512 * height * width)
            .map(|index| ((index * 13 % 97) as f32 - 48.0) / 9.7)
            .collect();
        backend.context.begin_stage();
        let uploaded = metal_ops::upload(&backend.context, &input);
        let output = backend
            .vae_attention(&component, uploaded, height, width)
            .unwrap_or_else(|error| panic!("{height}x{width}: {error}"));
        let actual = metal_ops::read(&backend.context, &output).expect("a sound pass");
        let expected = reference.forward(&input, height, width).expect("reference");
        let max_abs = |other: &[f32]| {
            expected
                .iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        // What the attention itself added sets the scale of the bound. 8x8, a
        // whole tile, measures 3.1e-5 against the CPU's summation order.
        let error = max_abs(&actual) / max_abs(&input);
        println!("{height}x{width}: relative max abs {error:e}");
        assert!(error < 1e-4, "{height}x{width}: relative max abs {error:e}");
    }
}

/// A command buffer that Metal autoreleased lives until a pool drains, and a
/// host thread may have none. Runs in a process of its own because the measure
/// is the process footprint.
#[test]
fn passes_do_not_accumulate_command_buffers() {
    const CHILD: &str = "TURBOSPARK_IMAGE_PASS_POOL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = std::thread::current()
            .name()
            .expect("test name")
            .to_string();
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", &name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("run the child");
        let text = String::from_utf8_lossy(&output.stdout);
        print!("{text}");
        assert!(output.status.success(), "{text}");
        assert!(text.contains("footprint growth"), "the child ran: {text}");
        return;
    }
    let mut context = metal_ops::ImageGpu::new().expect("Metal device");
    let input = metal_ops::upload(&context, &[1.5; 64]);
    let mut run = |passes: usize| {
        for _ in 0..passes {
            let output = metal_ops::round_bf16(&mut context, &input).expect("commit");
            metal_ops::read(&context, &output).expect("a sound pass");
        }
        gpu::process_footprint().expect("footprint")
    };
    let before = run(500);
    let after = run(6000);
    let grown = after.saturating_sub(before) >> 10;
    println!("footprint growth: {grown} KiB over 6000 passes");
    // One retained command buffer is several KiB.
    assert!(grown < 6000, "{grown} KiB over 6000 passes");
}
