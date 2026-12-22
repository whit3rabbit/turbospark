//! Weight-layout and weight-read candidates for qwen4_exp's K-quant expert
//! pair: what the matrix-unit grouped pair (`TURBOSPARK_QWEN4_PREFILL_MMA`,
//! the prefill default) would cost if an expert's rows were stored in tile
//! order, and what its wide loads save over byte loads.
//!
//! The candidates (`shaders/moe_kquant_candidates.metal`) instantiate the
//! shipped kernel body with another weight read, on synthetic Q4_K, Q5_K and
//! Q6_K blobs, and must reproduce its bits: a differing arm is an error, not
//! a note. Arms:
//!
//! - `mma`: the shipped pair, the reference every ratio is against.
//! - `exact`: the shipped bit-exact grouped pair.
//! - `mma_one_blob`: the shipped pair with every chunk bound to one expert,
//!   so the weights stay in cache. Its gap to `mma` is the most any change of
//!   memory order alone could win. Its output is meaningless by design.
//! - `mma_bytes`: today's layout read a byte at a time, as `mma` did until
//!   2026-12-22. It holds the wide loads to the old read's bits.
//! - `mma_blocks8`, `mma_strips`: reordered bytes. LAYOUT arms: they price an
//!   install format that does not exist.
//!
//! Shapes are the install's when it is a top-8 qwen4_exp one, else a FIXED
//! CORPUS, Qwen4-35B-A3B's (D 2048, F 512, 256 experts, top-8): the family
//! baseline is the top-10 125B, which the K-quant pair refuses. The three
//! block-type mixes are the ones that checkpoint stores. No weights are read,
//! so `--model shape:qwen4exp` works with nothing installed.

use std::collections::BTreeMap;

use gpu::{
    autorelease_pool, encode_moe_prefill_grouped_phase1_candidate,
    encode_moe_prefill_grouped_phase1_kquant, encode_moe_prefill_grouped_phase2_candidate,
    encode_moe_prefill_grouped_phase2_kquant, encode_moe_prefill_grouped_reduce, group_routes_with,
    moe_prefill_grouped_source, read_buffer_bytes, GroupedRoutes, KquantPrefillType, MetalBuffer,
    MetalContext, MoeExpertOffsets, MoeGroupChunk, MoePrefillRoute, RoutedBlobsGroupedBuffer,
    GROUPED_MMA_PAIRS, GROUPED_PAIRS, MAX_GROUPED_BINDINGS,
};
use half::f16;
use serde_json::json;

use super::moe_routed::plan;
use super::routes::{self, RouteSpec};
use super::support::{f16_bytes, median, Primer};
use super::{BenchOpts, Case, KernelBench, Subject};
use crate::bench::{fnv_hex, ArmCurve, Axis, BenchResult, Point};

pub struct MoeKquant;

pub const ARMS: [&str; 6] = [
    "mma",
    "exact",
    "mma_one_blob",
    "mma_bytes",
    "mma_blocks8",
    "mma_strips",
];
const MMA: usize = 0;
const EXACT: usize = 1;
const ONE_BLOB: usize = 2;

/// Weight bytes one timed pass walks at least, so it streams from memory
/// (the engine's 40 layers do) rather than from the last layer's cache lines.
const MIN_PASS_BYTES: usize = 192 << 20;
/// Distinct expert contents; the buffers are all distinct.
const CONTENTS: usize = 4;

/// One layout's distinct expert contents and where their tensors sit.
type LayoutBlobs = (Vec<Vec<u8>>, MoeExpertOffsets);
/// One layer's expert buffers and the argument buffer they are bound in.
type BoundLayer = (Vec<MetalBuffer>, RoutedBlobsGroupedBuffer);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Layout {
    Blocks,
    Blocks8,
    Strips,
}
const LAYOUTS: [Layout; 3] = [Layout::Blocks, Layout::Blocks8, Layout::Strips];

fn arm_layout(arm: usize) -> usize {
    match ARMS[arm] {
        "mma_blocks8" => 1,
        "mma_strips" => 2,
        _ => 0,
    }
}

fn parse_kind(s: &str) -> Result<KquantPrefillType, String> {
    match s {
        "q4_k" => Ok(KquantPrefillType::Q4K),
        "q5_k" => Ok(KquantPrefillType::Q5K),
        "q6_k" => Ok(KquantPrefillType::Q6K),
        _ => Err(format!("block type {s:?}")),
    }
}

fn block_bytes(kind: KquantPrefillType) -> usize {
    match kind {
        KquantPrefillType::Q4K => 144,
        KquantPrefillType::Q5K => 176,
        KquantPrefillType::Q6K => 210,
    }
}

/// Bytes of one 8-row by 256-column strip record.
fn record_bytes(kind: KquantPrefillType) -> usize {
    match kind {
        KquantPrefillType::Q4K => 1184,
        KquantPrefillType::Q5K => 1440,
        KquantPrefillType::Q6K => 1680,
    }
}

/// Random superblocks with small finite super-scales, as
/// `gpu/tests/moe_prefill_batch_kquant_parity.rs` builds them.
fn synth(kind: KquantPrefillType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let bb = block_bytes(kind);
    let mut state = seed | 1;
    let mut out: Vec<u8> = (0..rows * cols / 256 * bb)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        })
        .collect();
    let scale = |v: f32| f16::from_f32(v).to_bits().to_le_bytes();
    for (i, block) in out.chunks_exact_mut(bb).enumerate() {
        // Not one value for every block: a read of the wrong block must show.
        let v = (1 + i % 3) as f32 / 8192.0;
        if kind == KquantPrefillType::Q6K {
            block[208..210].copy_from_slice(&scale(v));
        } else {
            block[0..2].copy_from_slice(&scale(v));
            block[2..4].copy_from_slice(&scale(v / 2.0));
        }
    }
    out
}

/// Superblocks regrouped by 8-row tile: `[tile][block column][row in tile]`.
fn pack_blocks8(kind: KquantPrefillType, data: &[u8], cols: usize) -> Vec<u8> {
    let (bb, nb) = (block_bytes(kind), cols / 256);
    let mut out = Vec::with_capacity(data.len());
    for tile in data.chunks_exact(8 * nb * bb) {
        for b in 0..nb {
            for r in 0..8 {
                let at = (r * nb + b) * bb;
                out.extend_from_slice(&tile[at..at + bb]);
            }
        }
    }
    out
}

/// The strip records the shader documents.
fn pack_strips(kind: KquantPrefillType, data: &[u8], cols: usize) -> Vec<u8> {
    let (bb, nb, rb) = (block_bytes(kind), cols / 256, record_bytes(kind));
    let mut out = Vec::with_capacity(data.len() / bb * rb / 8);
    for tile in data.chunks_exact(8 * nb * bb) {
        for b in 0..nb {
            let mut rec = vec![0u8; rb];
            for r in 0..8 {
                let at = (r * nb + b) * bb;
                strip_row(kind, &tile[at..at + bb], r, &mut rec);
            }
            out.extend_from_slice(&rec);
        }
    }
    out
}

/// Row `r`'s superblock into its strip record.
fn strip_row(kind: KquantPrefillType, block: &[u8], r: usize, rec: &mut [u8]) {
    let q6 = kind == KquantPrefillType::Q6K;
    if q6 {
        rec[2 * r..2 * r + 2].copy_from_slice(&block[208..210]);
    } else {
        rec[4 * r..4 * r + 4].copy_from_slice(&block[..4]);
    }
    for g in 0..4 {
        for run in 0..4 {
            let slot = 32 * g + 4 * r + run;
            let first = 64 * g + 16 * run;
            if q6 {
                rec[16 + slot] = block[192 + first / 16];
            } else if run % 2 == 0 {
                let (sc, m) = scale_min(first / 32, &block[4..16]);
                let at = 32 + 2 * (16 * g + 2 * r + run / 2);
                rec[at] = sc;
                rec[at + 1] = m;
            }
            let (mut low, mut high) = (0u64, 0u32);
            for t in 0..16 {
                let e = first + t;
                let q = code(kind, block, e) as u64;
                low |= (q & 15) << (4 * t);
                high |= ((q >> 4) as u32) << (if q6 { 2 * t } else { t });
            }
            let codes = if q6 { 144 } else { 160 } + 8 * slot;
            rec[codes..codes + 8].copy_from_slice(&low.to_le_bytes());
            match kind {
                KquantPrefillType::Q4K => {}
                KquantPrefillType::Q5K => rec[1184 + 2 * slot..1186 + 2 * slot]
                    .copy_from_slice(&(high as u16).to_le_bytes()),
                KquantPrefillType::Q6K => {
                    rec[1168 + 4 * slot..1172 + 4 * slot].copy_from_slice(&high.to_le_bytes())
                }
            }
        }
    }
}

/// `q4_k_scale_min`: sub-block `j`'s 6-bit scale and min.
fn scale_min(j: usize, p: &[u8]) -> (u8, u8) {
    if j < 4 {
        (p[j] & 63, p[j + 4] & 63)
    } else {
        (
            (p[j + 4] & 15) | ((p[j - 4] >> 6) << 4),
            (p[j + 4] >> 4) | ((p[j] >> 6) << 4),
        )
    }
}

/// Element `e`'s unsigned code in a stored superblock.
fn code(kind: KquantPrefillType, block: &[u8], e: usize) -> u8 {
    match kind {
        KquantPrefillType::Q4K | KquantPrefillType::Q5K => {
            let (g, i) = (e / 64, e % 64);
            let (hi, lane) = (i / 32, i % 32);
            let quants = if kind == KquantPrefillType::Q4K {
                16
            } else {
                48
            };
            let low = (block[quants + 32 * g + lane] >> (4 * hi)) & 15;
            if kind == KquantPrefillType::Q4K {
                low
            } else {
                low | (((block[16 + lane] >> (2 * g + hi)) & 1) << 4)
            }
        }
        KquantPrefillType::Q6K => {
            let (h, p) = (e / 128, e % 128);
            let low = (block[64 * h + p % 64] >> (4 * (p / 64))) & 15;
            low | (((block[128 + 32 * h + p % 32] >> (2 * (p / 32))) & 3) << 4)
        }
    }
}

/// One expert (gate, up, down) in `layout`, each tensor on a 16-byte bound.
fn expert_blob(
    layout: Layout,
    (gate_up, down): (KquantPrefillType, KquantPrefillType),
    (d, f): (usize, usize),
    seed: u64,
) -> (Vec<u8>, MoeExpertOffsets) {
    let mut blob = Vec::new();
    let mut push = |kind, rows, cols, seed| -> u32 {
        let data = synth(kind, rows, cols, seed);
        blob.resize(blob.len().next_multiple_of(16), 0);
        let at = blob.len() as u32;
        blob.extend(match layout {
            Layout::Blocks => data,
            Layout::Blocks8 => pack_blocks8(kind, &data, cols),
            Layout::Strips => pack_strips(kind, &data, cols),
        });
        at
    };
    let gate_w = push(gate_up, f, d, seed);
    let up_w = push(gate_up, f, d, seed + 1);
    let down_w = push(down, d, f, seed + 2);
    let offsets = MoeExpertOffsets {
        gate_w,
        gate_s: 0,
        gate_b: 0,
        up_w,
        up_s: 0,
        up_b: 0,
        down_w,
        down_s: 0,
        down_b: 0,
    };
    (blob, offsets)
}

/// The shipped pair's source with the candidates appended. One allocation
/// for the process: the pipeline cache wants a `'static` source.
fn candidate_source() -> &'static str {
    static SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        format!(
            "{}\n{}",
            moe_prefill_grouped_source(),
            include_str!("shaders/moe_kquant_candidates.metal")
        )
    })
}

/// The candidate kernel of `arm` for one phase, `None` for a shipped arm.
fn candidate(arm: usize, phase: u8, kind: KquantPrefillType) -> Option<&'static str> {
    macro_rules! names {
        ($p:literal, $s1:literal, $s2:literal, $s3:literal) => {
            match (ARMS[arm], kind) {
                ("mma_bytes", KquantPrefillType::Q4K) => concat!($p, "q4_k", $s1),
                ("mma_bytes", KquantPrefillType::Q5K) => concat!($p, "q5_k", $s1),
                ("mma_bytes", KquantPrefillType::Q6K) => concat!($p, "q6_k", $s1),
                ("mma_blocks8", KquantPrefillType::Q4K) => concat!($p, "q4_k", $s2),
                ("mma_blocks8", KquantPrefillType::Q5K) => concat!($p, "q5_k", $s2),
                ("mma_blocks8", KquantPrefillType::Q6K) => concat!($p, "q6_k", $s2),
                ("mma_strips", KquantPrefillType::Q4K) => concat!($p, "q4_k", $s3),
                ("mma_strips", KquantPrefillType::Q5K) => concat!($p, "q5_k", $s3),
                ("mma_strips", KquantPrefillType::Q6K) => concat!($p, "q6_k", $s3),
                _ => return None,
            }
        };
    }
    Some(if phase == 1 {
        names!(
            "moe_prefill_grouped_mma_phase1_",
            "_bytes",
            "_blocks8_p1",
            "_strips_p1"
        )
    } else {
        names!(
            "moe_prefill_grouped_mma_phase2_",
            "_bytes",
            "_blocks8_p2",
            "_strips_p2"
        )
    })
}

/// (D, F, top-k, experts) and where they came from.
fn shape(subject: &Subject) -> Result<((usize, usize, usize, usize), &'static str), String> {
    let arch = subject.arch()?;
    if arch.family != model_io::ModelFamily::Qwen4Exp {
        return Err("the K-quant grouped expert pair runs on qwen4_exp only".into());
    }
    let (d, f) = (
        arch.hidden_size as usize,
        arch.moe_intermediate_size as usize,
    );
    if arch.top_k_experts == 8 && d % 256 == 0 && f % 256 == 0 {
        return Ok(((d, f, 8, arch.num_experts as usize), "arch_config"));
    }
    Ok(((2048, 512, 8, 256), "fixed_qwen4_35b_a3b"))
}

impl KernelBench for MoeKquant {
    fn name(&self) -> &'static str {
        "moe_kquant"
    }

    fn describe(&self) -> &'static str {
        "qwen4_exp's matrix-unit K-quant expert pair against byte-wide weight loads and tile-ordered layouts, over M tokens; --routes uniform|zipf:<s>|trace:<capture.json>"
    }

    fn flags(&self) -> &'static [&'static str] {
        &["routes"]
    }

    fn cases(&self, subject: &Subject, _opts: &BenchOpts) -> Result<Vec<Case>, String> {
        let ((d, f, k, e), source) = shape(subject)?;
        Ok([("q4_k", "q5_k"), ("q5_k", "q6_k"), ("q4_k", "q6_k")]
            .iter()
            .map(|(gate_up, down)| Case {
                label: format!("{gate_up}_{down}_d{d}_f{f}_k{k}"),
                params: json!({"d": d, "f": f, "top_k": k, "experts": e, "gate_up": gate_up,
                               "down": down, "shape_source": source}),
            })
            .collect())
    }

    fn run(
        &self,
        context: &mut MetalContext,
        _subject: &Subject,
        case: &Case,
        opts: &BenchOpts,
    ) -> Result<BenchResult, String> {
        let u = |k: &str| case.params[k].as_u64().unwrap_or(0) as usize;
        let (d, f, k, e) = (u("d"), u("f"), u("top_k"), u("experts"));
        let kind = |k: &str| parse_kind(case.params[k].as_str().unwrap_or(""));
        let kinds = (kind("gate_up")?, kind("down")?);
        let routes_arg = case.params["routes"].as_str().unwrap_or("uniform");
        let spec = RouteSpec::parse(routes_arg)?;
        let mut capture_fnv = None;
        let trace = match &spec {
            RouteSpec::Uniform => None,
            RouteSpec::Zipf(s) => Some(routes::zipf_default(e, k, *s)),
            RouteSpec::Trace(path) => {
                let text = std::fs::read_to_string(path)
                    .map_err(|err| format!("{}: {err}", path.display()))?;
                capture_fnv = Some(fnv_hex(text.as_bytes()));
                Some(routes::parse_capture(&text, e, k)?)
            }
        };
        let dims = (d as u32, f as u32, k as u32);
        let source = candidate_source();
        let primer = Primer::new(context);

        // Per layout: the contents, then per M as many buffers as it binds.
        let blobs: Vec<LayoutBlobs> = LAYOUTS
            .iter()
            .map(|&layout| {
                let made: Vec<_> = (0..CONTENTS)
                    .map(|c| expert_blob(layout, kinds, (d, f), 7000 + 131 * c as u64))
                    .collect();
                let offsets = made[0].1;
                (made.into_iter().map(|(b, _)| b).collect(), offsets)
            })
            .collect();
        let blob_bytes: Vec<usize> = blobs.iter().map(|(b, _)| b[0].len()).collect();

        let mut points: Vec<Vec<Point>> = vec![Vec::new(); ARMS.len()];
        let (mut routing_rows, mut table, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
        for &m in &opts.rows {
            let (window, mut record) = plan(&spec, trace.as_ref(), e, k, m, MAX_GROUPED_BINDINGS);
            let Some(window) = window else {
                routing_rows.push(record);
                skipped.push(m);
                continue;
            };
            let union = window.union;
            let layers = MIN_PASS_BYTES.div_ceil(union * blob_bytes[0]).clamp(1, 8);
            record["layers_per_pass"] = json!(layers);
            let (pair_order, _) = routes::route_lists(&window.slots);
            let list: Vec<MoePrefillRoute> = pair_order
                .iter()
                .map(|&(token, rank, slot)| MoePrefillRoute { token, rank, slot })
                .collect();
            // Chunk lists: matrix-unit, exact, and matrix-unit on one blob.
            let upload = |max_pairs: usize, one_blob: bool| {
                let (mut chunks, pairs) = group_routes_with(&list, k as u32, max_pairs);
                if one_blob {
                    chunks.iter_mut().for_each(|c| c.binding = 0);
                }
                let bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
                (
                    context.new_buffer_with_data(&MoeGroupChunk::bytes(&chunks)),
                    context.new_buffer_with_data(&bytes),
                    chunks.len() as u32,
                )
            };
            let lists = [
                upload(GROUPED_MMA_PAIRS, false),
                upload(GROUPED_PAIRS, false),
                upload(GROUPED_MMA_PAIRS, true),
            ];
            record["mma_chunks"] = json!(lists[0].2);
            routing_rows.push(record);

            let mut bound: Vec<Vec<BoundLayer>> = Vec::new();
            for (contents, _) in &blobs {
                let mut per_layer = Vec::new();
                for layer in 0..layers {
                    let buffers: Vec<MetalBuffer> = (0..union)
                        .map(|i| context.new_buffer_with_data(&contents[(layer + i) % CONTENTS]))
                        .collect();
                    let routed =
                        RoutedBlobsGroupedBuffer::new(context, true).map_err(|e| e.to_string())?;
                    let refs: Vec<(&MetalBuffer, u64)> =
                        buffers.iter().map(|b| (b, 0u64)).collect();
                    routed
                        .bind(context, true, &refs)
                        .map_err(|e| e.to_string())?;
                    per_layer.push((buffers, routed));
                }
                bound.push(per_layer);
            }

            let x = context.new_buffer_with_data(&f16_bytes(
                (0..m * d).map(|i| ((i as f32) * 0.173).sin() * 0.8),
            ));
            let routing = context.new_buffer_with_data(&f16_bytes(
                (0..m * k).map(|i| 0.03 + 0.07 * ((i % 9) as f32)),
            ));
            let residual = context.new_buffer_with_data(&vec![0u8; m * d * 2]);
            let acts = context.new_output_buffer((m * k * f * 2) as u64);
            let terms = context.new_output_buffer((m * k * d * 4) as u64);
            let y = context.new_output_buffer((m * d * 2) as u64);

            // samples[arm] = (phase 1 ms, phase 2 and reduce ms) per layer.
            let mut samples: Vec<Vec<(f64, f64)>> = vec![Vec::new(); ARMS.len()];
            let mut outputs: Vec<Vec<u8>> = vec![Vec::new(); ARMS.len()];
            for rep in 0..=opts.reps {
                for i in 0..ARMS.len() {
                    // Rotated, so no arm always follows the same one.
                    let arm = (i + rep) % ARMS.len();
                    let layout = arm_layout(arm);
                    let offsets = &blobs[layout].1;
                    let (chunks, pairs, count) = &lists[match arm {
                        EXACT => 1,
                        ONE_BLOB => 2,
                        _ => 0,
                    }];
                    let groups = GroupedRoutes {
                        chunks: (chunks, 0),
                        pairs: (pairs, 0),
                        chunk_count: *count,
                        bound: union as u32,
                        mma: arm != EXACT,
                    };
                    let sample = autorelease_pool(|| -> Result<(f64, f64), String> {
                        let err = |e: gpu::GpuError| e.to_string();
                        let primed = primer.commit(context)?;
                        let first = context.begin_pass_labeled("phase1");
                        for (buffers, routed) in &bound[layout] {
                            for b in buffers {
                                first.use_read_buffer(b);
                            }
                            match candidate(arm, 1, kinds.0) {
                                Some(name) => encode_moe_prefill_grouped_phase1_candidate(
                                    context,
                                    &first,
                                    (source, name),
                                    routed,
                                    offsets,
                                    (&x, 0),
                                    (&acts, 0),
                                    groups,
                                    dims,
                                    true,
                                ),
                                None => encode_moe_prefill_grouped_phase1_kquant(
                                    context,
                                    &first,
                                    kinds.0,
                                    routed,
                                    offsets,
                                    (&x, 0),
                                    (&acts, 0),
                                    groups,
                                    dims.0,
                                    dims.1,
                                    dims.2,
                                    true,
                                ),
                            }
                            .map_err(err)?;
                        }
                        let first = first.commit();
                        let second = context.begin_pass_labeled("phase2");
                        for (buffers, routed) in &bound[layout] {
                            for b in buffers {
                                second.use_read_buffer(b);
                            }
                            match candidate(arm, 2, kinds.1) {
                                Some(name) => encode_moe_prefill_grouped_phase2_candidate(
                                    context,
                                    &second,
                                    (source, name),
                                    routed,
                                    offsets,
                                    (&acts, 0),
                                    (&routing, 0),
                                    (&terms, 0),
                                    groups,
                                    dims,
                                    true,
                                ),
                                None => encode_moe_prefill_grouped_phase2_kquant(
                                    context,
                                    &second,
                                    kinds.1,
                                    routed,
                                    offsets,
                                    (&acts, 0),
                                    (&routing, 0),
                                    (&terms, 0),
                                    groups,
                                    dims.0,
                                    dims.1,
                                    dims.2,
                                    true,
                                ),
                            }
                            .map_err(err)?;
                            encode_moe_prefill_grouped_reduce(
                                context,
                                &second,
                                (&terms, 0),
                                (&residual, 0),
                                (&y, 0),
                                dims.0,
                                dims.2,
                                m as u32,
                                true,
                            )
                            .map_err(err)?;
                        }
                        let p2 = second.commit_and_wait_with_gpu_time();
                        let p1 = first.wait_with_gpu_time();
                        primed.wait_with_gpu_time();
                        let per_layer = 1e3 / layers as f64;
                        Ok((p1 * per_layer, p2 * per_layer))
                    })?;
                    if rep > 0 {
                        samples[arm].push(sample);
                    }
                    if rep == opts.reps {
                        let mut out = read_buffer_bytes(&acts, 0, m * k * f * 2);
                        out.extend(read_buffer_bytes(&y, 0, m * d * 2));
                        outputs[arm] = out;
                    }
                }
            }
            check_outputs(&outputs, m)?;

            let total = |s: &(f64, f64)| s.0 + s.1;
            let mut row = json!({"m": m});
            for (arm, s) in samples.iter().enumerate() {
                let ms = median(&mut s.iter().map(total).collect::<Vec<_>>());
                let mut p = Point::new(m as f64, ms);
                p.gb_s = (arm != ONE_BLOB)
                    .then(|| (union * blob_bytes[arm_layout(arm)]) as f64 / (ms * 1e-3) / 1e9);
                if opts.hash {
                    p.out_fnv = Some(fnv_hex(&outputs[arm]));
                }
                points[arm].push(p);
                // Paired within a repetition, so slow drift cancels.
                let ratio = |pick: &dyn Fn(&(f64, f64)) -> f64| -> Vec<f64> {
                    let mut r: Vec<f64> = s
                        .iter()
                        .zip(&samples[MMA])
                        .map(|(a, b)| pick(a) / pick(b))
                        .collect();
                    r.sort_by(f64::total_cmp);
                    r
                };
                let both = ratio(&total);
                row[ARMS[arm]] = json!({
                    "over_mma": both[both.len() / 2],
                    "over_mma_range": [both[0], both[both.len() - 1]],
                    "phase1_over_mma": median(&mut ratio(&|s| s.0)),
                    "phase2_over_mma": median(&mut ratio(&|s| s.1)),
                    "phase1_ms": median(&mut s.iter().map(|s| s.0).collect::<Vec<_>>()),
                });
            }
            table.push(row);
        }
        if table.is_empty() {
            return Err(format!("no M can run under --routes {routes_arg}"));
        }

        let mut subject = BTreeMap::new();
        for key in [
            "d",
            "f",
            "top_k",
            "experts",
            "gate_up",
            "down",
            "shape_source",
        ] {
            subject.insert(key.to_string(), case.params[key].clone());
        }
        let sizes: BTreeMap<_, _> = LAYOUTS
            .iter()
            .zip(&blob_bytes)
            .map(|(l, b)| (format!("{l:?}").to_lowercase(), *b))
            .collect();
        subject.insert("expert_bytes".into(), json!(sizes));
        subject.insert("routes".into(), json!(routes_arg));
        subject.insert("capture_fnv".into(), json!(capture_fnv));
        subject.insert("routing".into(), json!(routing_rows));
        subject.insert("ratios".into(), json!(table));

        let mut notes: Vec<String> = table
            .iter()
            .map(|row| {
                let cells: Vec<String> = ARMS[1..]
                    .iter()
                    .map(|a| {
                        let r = &row[*a];
                        format!(
                            "{a} {:.3} [{:.3}, {:.3}] (p1 {:.3}, p2 {:.3})",
                            r["over_mma"].as_f64().unwrap_or(f64::NAN),
                            r["over_mma_range"][0].as_f64().unwrap_or(f64::NAN),
                            r["over_mma_range"][1].as_f64().unwrap_or(f64::NAN),
                            r["phase1_over_mma"].as_f64().unwrap_or(f64::NAN),
                            r["phase2_over_mma"].as_f64().unwrap_or(f64::NAN),
                        )
                    })
                    .collect();
                format!("time over mma at M = {}: {}", row["m"], cells.join("; "))
            })
            .collect();
        notes.push(
            "ms is one layer's pair (phase 1, phase 2, reduce); mma_bytes, mma_blocks8 and mma_strips reproduced mma's bits".into(),
        );
        if !skipped.is_empty() {
            notes.push(format!("M = {skipped:?} skipped (see subject.routing)"));
        }
        let label = case.label.clone();
        Ok(BenchResult {
            bench: "moe_kquant".into(),
            case: match spec {
                RouteSpec::Uniform => label,
                RouteSpec::Zipf(s) => format!("{label}@zipf{s}"),
                RouteSpec::Trace(_) => {
                    format!("{label}@trace_{}", capture_fnv.as_deref().unwrap_or(""))
                }
            },
            subject,
            x: Axis::new("m", "tokens", "log2"),
            layout: "gguf_kquant_superblocks".into(),
            arms: points
                .into_iter()
                .zip(ARMS)
                .map(|(points, label)| ArmCurve {
                    label: label.into(),
                    points,
                    fit: None,
                    unsupported: None,
                })
                .collect(),
            break_even: Vec::new(),
            notes,
        })
    }
}

/// Every candidate must reproduce `mma`'s activations and output bit for bit,
/// and both must be finite and not all zero. A packing or indexing mistake
/// times the wrong kernel, so it fails the bench.
fn check_outputs(outputs: &[Vec<u8>], m: usize) -> Result<(), String> {
    let mut nonzero = false;
    for b in outputs[MMA].chunks_exact(2) {
        let v = f16::from_le_bytes([b[0], b[1]]);
        if !v.is_finite() {
            return Err(format!("M = {m}: the shipped pair's output is not finite"));
        }
        nonzero |= v != f16::ZERO;
    }
    if !nonzero {
        return Err(format!("M = {m}: the shipped pair's output is all zero"));
    }
    for (arm, out) in outputs.iter().enumerate() {
        if ![MMA, EXACT, ONE_BLOB].contains(&arm) && *out != outputs[MMA] {
            return Err(format!("M = {m}: {} does not match mma's bits", ARMS[arm]));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [KquantPrefillType; 3] = [
        KquantPrefillType::Q4K,
        KquantPrefillType::Q5K,
        KquantPrefillType::Q6K,
    ];

    #[test]
    fn repacking_keeps_every_byte_and_the_documented_sizes() {
        for kind in KINDS {
            let data = synth(kind, 16, 512, 9);
            let mut a = pack_blocks8(kind, &data, 512);
            assert_ne!(a, data, "{kind:?}");
            let mut b = data.clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{kind:?}");
            let strips = pack_strips(kind, &data, 512);
            assert_eq!(strips.len(), 2 * 2 * record_bytes(kind), "{kind:?}");
        }
    }

    #[test]
    fn a_wrong_candidate_or_a_dead_output_fails_the_bench() {
        let live = vec![0u8, 0x3c];
        let mut outputs = vec![live.clone(); ARMS.len()];
        // The two arms that may differ.
        outputs[EXACT] = vec![1, 0x3c];
        outputs[ONE_BLOB] = vec![2, 0x3c];
        assert!(check_outputs(&outputs, 1).is_ok());
        for arm in 3..ARMS.len() {
            let mut bad = outputs.clone();
            bad[arm] = vec![1, 0x3c];
            assert!(check_outputs(&bad, 1).unwrap_err().contains(ARMS[arm]));
        }
        assert!(check_outputs(&vec![vec![0, 0]; ARMS.len()], 1).is_err());
        assert!(check_outputs(&vec![vec![0, 0x7c]; ARMS.len()], 1).is_err());
    }

    #[test]
    fn it_runs_with_no_install_and_only_on_qwen4() {
        let opts = BenchOpts::default();
        let cases = MoeKquant
            .cases(&Subject::open("shape:qwen4exp").unwrap(), &opts)
            .unwrap();
        assert_eq!(cases.len(), 3);
        assert_eq!(cases[0].params["shape_source"], "fixed_qwen4_35b_a3b");
        let other = Subject::open("shape:gemma4").unwrap();
        assert!(MoeKquant.cases(&other, &opts).is_err());
        assert!(Subject::open("shape:nope").is_err());
    }

    /// Every block type through every arm on the GPU, at a small shape: the
    /// bench itself refuses a candidate whose bits differ.
    #[test]
    fn candidates_match_the_shipped_pair() {
        let mut context = MetalContext::new().expect("Metal device");
        let subject = Subject::open("shape:qwen4exp").unwrap();
        let opts = BenchOpts {
            rows: vec![3],
            reps: 1,
            hash: true,
            ..Default::default()
        };
        for (gate_up, down) in [("q4_k", "q5_k"), ("q5_k", "q6_k"), ("q6_k", "q4_k")] {
            let case = Case {
                label: "small".into(),
                params: json!({"d": 512, "f": 256, "top_k": 8, "experts": 16,
                               "gate_up": gate_up, "down": down, "routes": "zipf:0.8"}),
            };
            let r = MoeKquant.run(&mut context, &subject, &case, &opts).unwrap();
            assert_eq!(r.arms.len(), ARMS.len());
        }
    }
}
