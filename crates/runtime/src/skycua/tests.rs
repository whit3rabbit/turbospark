//! The engine against upstream's own PyTorch policy at tiny dimensions.
//!
//! `tests/skycua/generate.py` wrote the outputs in `reference.safetensors`.
//! Neither side stores a weight: both build them from one seeded generator,
//! and the digests in the fixture say whether the two agree. The tolerance of
//! every stage is what BF16 costs upstream itself (`bf16.*` in the fixture),
//! which the FP16 engine has to stay under.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use half::{bf16, f16};
use model_io::{ArchConfig, SafetensorsFile};
use repack::{Gemma4Quant, Gemma4Shards, MemoryRangeSource};
use turbospark_repack as repack;

use super::actions::{Domain, Op, Support};
use super::engine::{FastInput, ImageRows, Position, Reach, SkyCua};
use super::heads::{HeadInput, Heads};
use super::policy::TensorReader;
use crate::producer::LogitProducer;
use crate::real_forward::RealForwardRunner;

const HIDDEN: usize = 128;
const HEADS: usize = 6;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const INTER: usize = 192;
const VOCAB: usize = 512;
const GDN: (usize, usize, usize, usize, usize) = (2, 4, 32, 32, 4);
const LAYERS: usize = 5;
const RANK: usize = 16;
const START: usize = 2;
const WIDTH: usize = 64;
const VISION: usize = 64;
const HISTORY: usize = 6;
const GRID: (usize, usize) = (4, 6);
const PATCHES: usize = 24;
const IMAGE: i32 = 20;
const OPENER: [i32; 4] = [31, 77, 140, 9];

// ---- the generator `generate.py` runs ----

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01B3;

fn fnv(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(FNV_PRIME)
}

/// splitmix64 from the FNV-1a hash of a tensor's name.
fn stream(name: &str) -> impl Iterator<Item = u64> {
    let seed = name.bytes().fold(FNV_OFFSET, |h, b| fnv(h, b.into()));
    (1u64..).map(move |i| {
        let z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}

fn half_width(cols: usize) -> f64 {
    let k = (0..).find(|&k| 4usize.pow(k) >= cols).unwrap();
    2f64.powi(1 - k as i32)
}

fn uniform(name: &str, count: usize, center: f64, half: f64) -> Vec<f32> {
    let value = |raw: u64| (((raw >> 44) as f64 / 2f64.powi(19) - 1.0) * half + center) as f32;
    stream(name).take(count).map(value).collect()
}

fn coarse(name: &str, count: usize, center: f64, half: f64) -> Vec<f32> {
    let value = |raw: u64| (((raw >> 59) as f64 / 16.0 - 1.0) * half + center) as f32;
    stream(name).take(count).map(value).collect()
}

/// The fixture's order-free digest over FP32 values.
#[derive(Default)]
struct Digest(u64);

impl Digest {
    fn add(&mut self, name: &str, values: &[f32]) {
        let h = values
            .iter()
            .fold(FNV_OFFSET, |h, x| fnv(h, x.to_bits().into()));
        self.0 ^= name.bytes().fold(h, |h, b| fnv(h, b.into()));
    }
}

#[derive(Default)]
struct Checkpoint {
    tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    digest: Digest,
}

impl Checkpoint {
    fn bf16(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        let bytes = values
            .iter()
            .flat_map(|x| bf16::from_f32(*x).to_le_bytes())
            .collect();
        self.tensors
            .push((name.to_string(), "BF16", shape.to_vec(), bytes));
    }

    fn vector(&mut self, seed: &str, name: &str, count: usize, center: f64, half: f64) {
        let values = coarse(seed, count, center, half);
        self.digest.add(seed, &values);
        self.bf16(name, &[count], &values);
    }

    /// A norm upstream keeps as `w` of `1 + w`. MLX checkpoints store the sum.
    fn centered_norm(&mut self, seed: &str, name: &str, count: usize) {
        let values = coarse(seed, count, 0.0, 0.25);
        self.digest.add(seed, &values);
        let stored: Vec<f32> = values.iter().map(|w| 1.0 + w).collect();
        self.bf16(name, &[count], &stored);
    }

    /// An MLX affine INT4 group-64 matrix.
    fn affine(&mut self, seed: &str, name: &str, rows: usize, cols: usize, gain: f64) {
        let groups = cols / 64;
        let codes: Vec<u8> = stream(seed)
            .take(rows * cols)
            .map(|raw| (raw >> 60) as u8)
            .collect();
        let scales: Vec<f64> = stream(&format!("{seed}#scale"))
            .take(rows * groups)
            .map(|raw| half_width(cols) * gain / 8.0 * (1.0 + (raw >> 58) as f64 / 64.0))
            .collect();
        let values: Vec<f32> = codes
            .iter()
            .enumerate()
            .map(|(i, &code)| {
                let group = i / cols * groups + i % cols / 64;
                ((f64::from(code) - 8.0) * scales[group]) as f32
            })
            .collect();
        self.digest.add(seed, &values);
        let base = name.strip_suffix(".weight").unwrap();
        let narrow = |gain: f64| -> Vec<u8> {
            scales
                .iter()
                .flat_map(|s| {
                    let exact = (s * gain) as f32;
                    let narrow = bf16::from_f32(exact);
                    assert_eq!(narrow.to_f32(), exact, "{name}");
                    narrow.to_le_bytes()
                })
                .collect()
        };
        let packed = codes.chunks_exact(2).map(|c| c[0] | c[1] << 4).collect();
        for (suffix, dtype, width, bytes) in [
            ("weight", "U32", cols / 8, packed),
            ("scales", "BF16", groups, narrow(1.0)),
            ("biases", "BF16", groups, narrow(-8.0)),
        ] {
            self.tensors
                .push((format!("{base}.{suffix}"), dtype, vec![rows, width], bytes));
        }
    }

    fn bytes(&self) -> Vec<u8> {
        safetensors(&self.tensors)
    }
}

fn safetensors(tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for (name, dtype, shape, bytes) in tensors {
        let end = at + bytes.len();
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    tensors.iter().for_each(|t| out.extend(&t.3));
    out
}

fn arch() -> ArchConfig {
    let mut arch = repack::tiny_qwen_gdn_dense_arch(VOCAB as i64, LAYERS as i64);
    arch.intermediate_size = INTER as i64;
    arch.num_heads = HEADS as i64;
    arch.num_kv_heads = KV_HEADS as i64;
    arch.num_full_kv_heads = KV_HEADS as i64;
    arch.head_dim = HEAD_DIM as i64;
    arch.full_head_dim = HEAD_DIM as i64;
    arch.attention_scale = 0.0625;
    arch
}

fn backbone() -> Checkpoint {
    let mut c = Checkpoint::default();
    c.affine(
        "lm_head.weight",
        "language_model.lm_head.weight",
        VOCAB,
        HIDDEN,
        1.0,
    );
    let seed = |rest: &str| format!("model.language_model.{rest}");
    let name = |rest: &str| format!("language_model.model.{rest}");
    let embed = "embed_tokens.weight";
    c.affine(&seed(embed), &name(embed), VOCAB, HIDDEN, 4.0);
    c.centered_norm(&seed("norm.weight"), &name("norm.weight"), HIDDEN);
    let (k_heads, v_heads, k_dim, v_dim, conv) = GDN;
    let (qkv, value) = (2 * k_heads * k_dim + v_heads * v_dim, v_heads * v_dim);
    for layer in 0..LAYERS {
        let mut matrices = vec![
            ("mlp.gate_proj", INTER, HIDDEN),
            ("mlp.up_proj", INTER, HIDDEN),
            ("mlp.down_proj", HIDDEN, INTER),
        ];
        let mut norms = vec![
            ("input_layernorm.weight", HIDDEN),
            ("post_attention_layernorm.weight", HIDDEN),
        ];
        if layer % 2 == 1 {
            matrices.extend([
                ("self_attn.q_proj", 2 * HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM),
            ]);
            norms.extend([
                ("self_attn.q_norm.weight", HEAD_DIM),
                ("self_attn.k_norm.weight", HEAD_DIM),
            ]);
        } else {
            matrices.extend([
                ("linear_attn.in_proj_qkv", qkv, HIDDEN),
                ("linear_attn.in_proj_z", value, HIDDEN),
                ("linear_attn.in_proj_a", v_heads, HIDDEN),
                ("linear_attn.in_proj_b", v_heads, HIDDEN),
                ("linear_attn.out_proj", HIDDEN, value),
            ]);
            for (role, count, center, half) in [
                ("linear_attn.A_log", v_heads, 1.0, 0.5),
                ("linear_attn.dt_bias", v_heads, -2.0, 1.0),
                ("linear_attn.norm.weight", v_dim, 1.0, 0.25),
            ] {
                let rest = format!("layers.{layer}.{role}");
                c.vector(&seed(&rest), &name(&rest), count, center, half);
            }
            let rest = format!("layers.{layer}.linear_attn.conv1d.weight");
            let values = coarse(&seed(&rest), qkv * conv, 0.0, 0.5);
            c.digest.add(&seed(&rest), &values);
            c.bf16(&name(&rest), &[qkv, conv, 1], &values);
        }
        for (role, rows, cols) in matrices {
            let rest = format!("layers.{layer}.{role}.weight");
            c.affine(&seed(&rest), &name(&rest), rows, cols, 1.0);
        }
        for (role, count) in norms {
            let rest = format!("layers.{layer}.{role}");
            c.centered_norm(&seed(&rest), &name(&rest), count);
        }
    }
    c
}

/// Every policy tensor's name and shape.
fn policy_shapes() -> Vec<(String, Vec<usize>)> {
    let maps = 2 * HEADS;
    let mut out = vec![
        ("action_slots.weight".to_string(), vec![1, HIDDEN]),
        ("latent_slots.weight".to_string(), vec![32, HIDDEN]),
    ];
    let mut head = |name: &str, shape: &[usize], bias: bool| {
        out.push((format!("heads.{name}.weight"), shape.to_vec()));
        if bias {
            out.push((format!("heads.{name}.bias"), vec![shape[0]]));
        }
    };
    head("op_head.0", &[HIDDEN], true);
    head("op_head.1", &[17, HIDDEN], true);
    for (name, n) in [
        ("key", 63),
        ("combo", 35),
        ("direction", 4),
        ("amount", 8),
        ("grounded", 2),
        ("clear", 2),
        ("enter", 2),
        ("select", 2),
    ] {
        head(&format!("arguments.{name}_head"), &[n, HIDDEN], true);
    }
    head("point_embedding", &[18, HIDDEN], false);
    for name in ["pointer.query", "pointer.key", "start_projection"] {
        head(&format!("{name}.0"), &[HIDDEN], true);
        head(&format!("{name}.1"), &[WIDTH, HIDDEN], false);
    }
    head("start_projection.2", &[HIDDEN, WIDTH], false);
    head("router.norm", &[HIDDEN], true);
    head("router.route", &[maps, HIDDEN], false);
    for (name, cols, rows) in [
        ("action", HIDDEN, 256),
        ("visual", HIDDEN, 256),
        ("subpatch", VISION, 128),
        ("attention", maps * 9, 256),
    ] {
        head(&format!("offset.{name}.0"), &[cols], true);
        head(&format!("offset.{name}.1"), &[rows, cols], true);
    }
    head("offset.fuse.0", &[256, 3 * 256 + 4 * 128 + 9], true);
    for (name, n) in [("ox", 8), ("oy", 8), ("res64", 64)] {
        head(&format!("offset.{name}"), &[n, 256], true);
    }
    out.push(("heads.pointer_scale".to_string(), vec![]));
    out.push(("heads.router.cond_scale".to_string(), vec![]));
    out.push(("heads.router.prior".to_string(), vec![maps]));

    let (k_heads, v_heads, k_dim, v_dim, _) = GDN;
    let (qkv, value) = (2 * k_heads * k_dim + v_heads * v_dim, v_heads * v_dim);
    for layer in 0..LAYERS {
        let mut sites = Vec::new();
        if layer % 2 == 1 {
            sites.extend([
                ("self_attn.q_proj", 2 * HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN),
                ("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM),
            ]);
        } else if layer >= START {
            sites.extend([
                ("linear_attn.in_proj_qkv", qkv, HIDDEN),
                ("linear_attn.out_proj", HIDDEN, value),
            ]);
        }
        if layer >= START {
            sites.extend([
                ("mlp.gate_proj", INTER, HIDDEN),
                ("mlp.up_proj", INTER, HIDDEN),
                ("mlp.down_proj", HIDDEN, INTER),
            ]);
        }
        for (site, rows, cols) in sites {
            let name =
                format!("backbone.base_model.model.model.language_model.layers.{layer}.{site}");
            out.push((format!("{name}.lora_A.default.weight"), vec![RANK, cols]));
            out.push((format!("{name}.lora_B.default.weight"), vec![rows, RANK]));
        }
    }
    out
}

fn policy_values(name: &str, shape: &[usize]) -> Vec<f32> {
    let count = shape.iter().product();
    let (center, half) = match name {
        "heads.arguments.grounded_head.bias" => return vec![-4.0, 4.0],
        "heads.pointer_scale" | "heads.router.cond_scale" => (0.5, 0.25),
        "heads.router.prior" => (0.0, 0.125),
        "heads.point_embedding.weight" => (0.0, 0.25),
        _ if name.ends_with("_slots.weight") => (0.0, 0.5),
        _ if shape.len() == 2 => (0.0, half_width(shape[1])),
        _ if name.ends_with(".bias") => (0.0, 0.25),
        _ => (1.0, 0.25),
    };
    uniform(name, count, center, half)
}

fn policy_tensors() -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
    policy_shapes()
        .into_iter()
        .map(|(name, shape)| {
            let values = policy_values(&name, &shape);
            let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            (name, "F32", shape, bytes)
        })
        .collect()
}

fn policy_config() -> serde_json::Value {
    let kinds: Vec<&str> = (0..LAYERS)
        .map(|l| ["linear_attention", "full_attention"][l % 2])
        .collect();
    serde_json::json!({"version": 3, "model": {
        "hidden_size": HIDDEN, "width": WIDTH, "num_latent_slots": 8, "lora_rank": RANK,
        "lora_alpha": 32, "lora_start_layer": START, "lora_all_full_attn": true,
        "layer_types": kinds, "pointer_mode": "attn_fused_v2", "offset_mode": "subpatch_local",
        "offset_decode": "argmax", "drag_end_condition": "start_conditioned",
        "prefix_bidir": true, "variable_browser_scroll": true, "fast_state_feedback": true,
        "fast_keep_last_think": true, "slow_plan_handoff": true,
        "format_version": "qwen38_tool_v1", "action_version": 4,
    }})
}

// ---- the install and the fixture ----

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skycua-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_policy(
    dir: &Path,
    config: &serde_json::Value,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) {
    let policy = dir.join(super::POLICY_DIR);
    std::fs::create_dir_all(&policy).unwrap();
    std::fs::write(
        policy.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    std::fs::write(policy.join("model.safetensors"), safetensors(tensors)).unwrap();
}

/// The trunk install with its policy beside it.
fn install() -> TempDir {
    let dir = TempDir::new();
    let bytes = backbone().bytes();
    let header = repack::parse_header(&bytes, bytes.len() as u64).unwrap();
    let source = MemoryRangeSource::new(&bytes);
    let quant = Gemma4Quant {
        default_bits: 4,
        group_size: 64,
        ..Default::default()
    };
    repack::write_qwen_gdn_dense_install_streamed(
        &dir.0,
        &arch(),
        "skycua-tiny",
        &Gemma4Shards::single(&header, &source),
        &quant,
        |_| {},
    )
    .unwrap();
    write_policy(&dir.0, &policy_config(), &policy_tensors());
    dir
}

fn open_trunk(dir: &Path) -> RealForwardRunner {
    let mut runner = RealForwardRunner::open_with_options(dir, arch(), 512, 1).unwrap();
    // The prompt's rows stand in for the tower, so the fixture has none. The
    // two facts the policy reads off one are set here.
    runner.arch.vision.hidden_size = VISION as i64;
    runner.arch.vision.mrope_section = [11, 11, 10];
    runner
}

struct Fixture {
    file: SafetensorsFile,
    ids: Vec<i32>,
    positions: Vec<Position>,
    merged: Vec<u16>,
    pre_merger: Vec<u16>,
}

fn fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/skycua/reference.safetensors");
    let file = SafetensorsFile::open(&path).unwrap();
    let ints = |name: &str| -> Vec<i32> {
        file.raw_bytes(name)
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let ids = ints("ids");
    let axes = ints("positions");
    let n = ids.len();
    let positions = (0..n)
        .map(|i| (axes[i] as u32, axes[n + i] as u32, axes[2 * n + i] as u32))
        .collect();
    let halfs = |values: Vec<f32>| values.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
    let images = HISTORY + PATCHES;
    let pre = coarse("vision.pre_merger", images * 4 * VISION, 0.0, 1.0);
    Fixture {
        merged: halfs(coarse("vision.merged", images * HIDDEN, 0.0, 0.5)),
        pre_merger: halfs(pre[HISTORY * 4 * VISION..].to_vec()),
        file,
        ids,
        positions,
    }
}

impl Fixture {
    fn get(&self, name: &str) -> Vec<f32> {
        self.file.load_as_f32(name).unwrap()
    }

    fn images(&self) -> Vec<ImageRows<'_>> {
        let first = self.ids.iter().position(|&id| id == IMAGE).unwrap();
        let last = self.ids.iter().rposition(|&id| id == IMAGE).unwrap();
        let (history, current) = self.merged.split_at(HISTORY * HIDDEN);
        vec![
            ImageRows {
                start: first,
                merged: history,
            },
            ImageRows {
                start: last + 1 - PATCHES,
                merged: current,
            },
        ]
    }

    fn input<'a>(&'a self, images: &'a [ImageRows<'a>]) -> FastInput<'a> {
        FastInput {
            ids: &self.ids,
            positions: &self.positions,
            images,
            grid: GRID,
            pre_merger: &self.pre_merger,
        }
    }

    /// What BF16 costs upstream on this output.
    fn bound(&self, name: &str) -> f32 {
        self.file.metadata()[&format!("bf16.{name}")]
            .parse()
            .unwrap()
    }

    /// The largest error against the reference, as a share of that bound.
    fn error(&self, name: &str, got: &[f32]) -> f32 {
        largest_gap(&self.get(name), got) / self.bound(name)
    }
}

/// Masked scores must be masked on both sides.
fn largest_gap(want: &[f32], got: &[f32]) -> f32 {
    assert_eq!(want.len(), got.len());
    want.iter()
        .zip(got)
        .map(|(w, g)| match w.is_finite() && g.is_finite() {
            true => (w - g).abs(),
            false if w == g => 0.0,
            false => f32::INFINITY,
        })
        .fold(0.0, f32::max)
}

// ---- the tests ----

#[test]
fn both_sides_generate_the_same_weights() {
    let fixture = fixture();
    let meta = fixture.file.metadata();
    let trunk = backbone().digest.0;
    assert_eq!(format!("{trunk:016x}"), meta["digest.backbone"]);
    let mut policy = Digest::default();
    for (name, shape) in policy_shapes() {
        policy.add(&name, &policy_values(&name, &shape));
    }
    assert_eq!(format!("{:016x}", policy.0), meta["digest.policy"]);
}

#[test]
fn the_prefix_matches_upstream_on_both_routes() {
    let (fixture, dir) = (fixture(), install());
    let mut trunk = open_trunk(&dir.0);
    let mut policy = SkyCua::attach(&mut trunk, &dir.0).unwrap();
    let mut cua = policy.on(&mut trunk);
    let images = fixture.images();
    let input = fixture.input(&images);
    let n = fixture.ids.len();

    cua.run_prefix(&input, Reach::Causal, false).unwrap();
    let plain = fixture.error("plain.states", &cua.states(0, n));
    cua.run_prefix(&input, Reach::Prefix, true).unwrap();
    let fast = fixture.error("fast.states", &cua.states(0, n));
    let maps = fixture.error("fast.maps", &cua.maps(images[1].start, PATCHES));
    println!("share of the BF16 error: plain {plain}, fast {fast}, maps {maps}");
    assert!(plain < 1.0 && fast < 1.0 && maps < 1.0);

    // The fixture has to tell the modes apart, or the checks above say little.
    for (reach, lora) in [(Reach::Causal, true), (Reach::Prefix, false)] {
        cua.run_prefix(&input, reach, lora).unwrap();
        let wrong = fixture.error("fast.states", &cua.states(0, n));
        assert!(wrong > 2.0, "lora {lora}: {wrong}");
    }
}

/// The heads alone, on upstream's own FP32 states and maps.
#[test]
fn the_heads_match_upstream_exactly_on_its_own_states() {
    let fixture = fixture();
    let dir = TempDir::new();
    let path = dir.0.join("policy.safetensors");
    std::fs::write(&path, safetensors(&policy_tensors())).unwrap();
    let file = SafetensorsFile::open(&path).unwrap();
    let mut tensors = TensorReader::new(&file);
    let heads = Heads::load(&mut tensors, HIDDEN, WIDTH, 2 * HEADS, VISION).unwrap();
    let states = fixture.get("fast.states");
    let first = fixture.images()[1].start;
    let pre: Vec<f32> = fixture
        .pre_merger
        .iter()
        .map(|x| f16::from_bits(*x).to_f32())
        .collect();
    let maps = fixture.get("fast.maps");
    let input = HeadInput {
        h: &states[states.len() - HIDDEN..],
        visual: &states[first * HIDDEN..][..PATCHES * HIDDEN],
        grid: GRID,
        maps: &maps,
        pre_merger: &pre,
    };
    let mut worst = 0.0f32;
    let cases = each_case(&fixture, |case, domain, support, want| {
        let mut seen = Vec::new();
        let got = heads
            .decide(&input, domain, &support, &mut |name, scores| {
                let i = seen.len();
                let gap = largest_gap(&fixture.get(&format!("head.{case}.{i}")), scores);
                worst = worst.max(gap);
                seen.push(name.to_string());
            })
            .unwrap();
        assert_eq!(serde_json::json!(seen), want["decisions"], "case {case}");
        assert_same_action(&serde_json::json!(got.action), &want["action"], case);
        let gate = fixture.get(&format!("head.{case}.gate"));
        worst = worst.max(largest_gap(&gate, &[got.entropy, got.uncertainty]));
    });
    println!("{cases} cases, largest gap {worst}");
    assert!(cases == 17 && worst < 1e-4, "{worst}");
}

#[test]
fn the_engine_decides_and_writes_what_upstream_does() {
    let (fixture, dir) = (fixture(), install());
    let mut trunk = open_trunk(&dir.0);
    let mut policy = SkyCua::attach(&mut trunk, &dir.0).unwrap();
    let mut cua = policy.on(&mut trunk);
    let images = fixture.images();
    let input = fixture.input(&images);
    let mut worst = 0.0f32;
    each_case(&fixture, |case, domain, support, want| {
        let mut i = 0;
        let got = cua
            .decide(&input, domain, &support, &mut |_, scores| {
                worst = worst.max(fixture.error(&format!("head.{case}.{i}"), scores));
                i += 1;
            })
            .unwrap();
        assert_same_action(&serde_json::json!(got.action), &want["action"], case);
    });
    println!("heads: {worst} of the BF16 error");

    let written: Vec<i32> = serde_json::from_str(&fixture.file.metadata()["writer"]).unwrap();
    let mut next = OPENER.to_vec();
    for (step, &want) in written.iter().enumerate() {
        let logits: Vec<f32> = cua
            .write(&next)
            .unwrap()
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let error = fixture.error(&format!("writer.{step}"), &logits);
        println!("writer step {step}: {error} of the BF16 error");
        assert!(error < 1.0, "step {step}: {error}");
        let best = (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        assert_eq!(best, Some(want as usize), "step {step}");
        next = vec![want];
    }
}

/// Runs `check(case, domain, support, metadata)` over the fixture's cases.
fn each_case(
    fixture: &Fixture,
    mut check: impl FnMut(usize, Domain, Support, &serde_json::Value),
) -> usize {
    let meta = fixture.file.metadata();
    let mut case = 0;
    while let Some(want) = meta.get(&format!("head.{case}")) {
        let want: serde_json::Value = serde_json::from_str(want).unwrap();
        let domain = Domain::parse(want["domain"].as_str().unwrap()).unwrap();
        let support = match want["kind"].as_str() {
            Some(kind) => Support::of(&[Op::parse(kind).unwrap()]),
            None => domain.support(),
        };
        check(case, domain, support, &want);
        case += 1;
    }
    case
}

/// Equal, with coordinates to within rounding. Upstream leaves the writer's
/// field empty rather than absent.
fn assert_same_action(got: &serde_json::Value, want: &serde_json::Value, case: usize) {
    let mut want = want.as_object().unwrap().clone();
    want.retain(|name, value| !(matches!(name.as_str(), "text" | "name") && value == ""));
    let got = got.as_object().unwrap();
    assert_eq!(
        got.keys().collect::<std::collections::BTreeSet<_>>(),
        want.keys().collect(),
        "case {case}"
    );
    for (name, want) in &want {
        match want.as_f64() {
            Some(want) => assert!((got[name].as_f64().unwrap() - want).abs() < 1e-9),
            None => assert_eq!(&got[name], want, "case {case}"),
        }
    }
}

/// A fast call leaves the trunk as it found it.
#[test]
fn the_plain_trunk_is_bit_identical_after_a_fast_call() {
    let (fixture, dir) = (fixture(), install());
    let logits = |runner: &mut RealForwardRunner| {
        runner.reset();
        let mut out = vec![f16::ZERO; VOCAB];
        for (i, token) in [5, 9, 300, 41, 7].into_iter().enumerate() {
            runner.produce(token, i, &mut out).unwrap();
        }
        out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    let before = logits(&mut open_trunk(&dir.0));
    let mut trunk = open_trunk(&dir.0);
    let mut policy = SkyCua::attach(&mut trunk, &dir.0).unwrap();
    let mut cua = policy.on(&mut trunk);
    let images = fixture.images();
    cua.run_prefix(&fixture.input(&images), Reach::Prefix, true)
        .unwrap();
    cua.write(&OPENER).unwrap();
    cua.finish();
    assert_eq!(before, logits(cua.runner));
    assert!(cua.write(&OPENER).is_err(), "the prefix is gone");
}

/// The pointer reads FP16 keys, and a packed cache would give it noise.
#[test]
fn a_quantized_cache_is_refused() {
    let dir = install();
    write_policy(&dir.0, &policy_config(), &policy_tensors());
    let mut trunk = RealForwardRunner::open_with_kv_quant(
        &dir.0,
        arch(),
        512,
        model_io::ExpertCacheSlots::Fixed(1),
        crate::families::qwen::DraftPolicies::from_env(),
        crate::steering::SteeringPolicy::default(),
        1,
        model_io::KvQuant::TurboQuant {
            k_bits: 4,
            v_bits: 4,
        },
    )
    .unwrap();
    trunk.arch.vision.hidden_size = VISION as i64;
    let refusal = SkyCua::attach(&mut trunk, &dir.0).err().unwrap();
    assert!(refusal.to_string().contains("--kv-bits off"), "{refusal}");
}

#[test]
fn a_policy_this_port_does_not_know_is_refused() {
    let dir = install();
    let refusal = |config: &serde_json::Value, tensors: &[_]| {
        write_policy(&dir.0, config, tensors);
        match SkyCua::attach(&mut open_trunk(&dir.0), &dir.0) {
            Ok(_) => panic!("the policy was accepted"),
            Err(e) => e.to_string(),
        }
    };
    let (config, tensors) = (policy_config(), policy_tensors());
    for (pointer, value, why) in [
        ("/version", serde_json::json!(4), "version 3"),
        (
            "/model/pointer_mode",
            serde_json::json!("mlp"),
            "pointer_mode",
        ),
        (
            "/model/prefix_bidir",
            serde_json::json!(false),
            "prefix_bidir",
        ),
        (
            "/model/layer_types/0",
            serde_json::json!("full_attention"),
            "different trunk",
        ),
        ("/model/num_latent_slots", serde_json::json!(4), "latent"),
    ] {
        let mut config = config.clone();
        *config.pointer_mut(pointer).unwrap() = value;
        let refusal = refusal(&config, &tensors);
        assert!(refusal.contains(why), "{pointer}: {refusal}");
    }
    let mut extra = policy_tensors();
    extra.push(("heads.refusal.weight".into(), "F32", vec![1], vec![0; 4]));
    assert!(refusal(&config, &extra).contains("heads.refusal.weight"));
    let mut missing = policy_tensors();
    missing.retain(|t| t.0 != "heads.pointer_scale");
    assert!(refusal(&config, &missing).contains("heads.pointer_scale"));
    let mut reshaped = policy_tensors();
    let prior = reshaped
        .iter_mut()
        .find(|t| t.0 == "action_slots.weight")
        .unwrap();
    prior.2 = vec![HIDDEN, 1];
    assert!(refusal(&config, &reshaped).contains("action_slots.weight"));
}
