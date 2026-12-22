//! INT4 affine matmul at the install's own shapes: M one-row GEMVs against
//! the scalar batched GEMM, both Steel tiles, the 8-row MMA tile, the
//! small-N prefill route, the Metal 4 tensor-op kernel and the tile on a
//! weight layout no install has yet (64-row strips), over a sweep of M.
//!
//! The port of `crates/gpu/tests/qwen38_int4_prefill_gemm_probe.rs` with the
//! shapes taken from `ArchConfig` instead of Qwen3.8's constants, and the
//! one-row GEMV added as the unit that c(M) is measured against.

use std::collections::BTreeMap;

use gpu::{
    autorelease_pool, encode_dequant_int4_gemm_resident, encode_dequant_int4_gemm_small_n,
    encode_dequant_int4_gemm_steel, encode_dequant_int4_gemm_tensorop,
    encode_dequant_int4_gemv_resident, encode_dequant_int4_mma8_resident,
    encode_dequant_int4_strips_gemv, encode_dequant_int4_strips_mma8, pack_int4_strips,
    read_buffer_bytes, small_n_supports, steel_supports, tensorop_available, tensorop_supports,
    Int4ResidentMatrix, Int4StripMatrix, MetalContext, SteelTile, INT4_MMA8_MAX_ROWS,
    MAX_BATCH_ROWS,
};
use model_io::ArchConfig;
use serde_json::json;

use super::fit::{break_even, c_of_m, fit_affine};
use super::support::{copies_for, f16_activations, int4_blob, median, Primer};
use super::tile_pin::{self, Bucket};
use super::{BenchOpts, Case, KernelBench, Subject};
use crate::bench::{fnv_hex, ArmCurve, Axis, BenchResult, BreakEven, Point};

pub use crate::bench::INT4_AFFINE_LAYOUT as LAYOUT;

/// The engine serves at most this many rows through the tile per call
/// sequence (`encode_gemm_any` batches up to 16 rows in tiles of 8), so the
/// bench does not time the tile at M where nothing would route to it.
const MMA8_BENCH_MAX_M: usize = 2 * INT4_MMA8_MAX_ROWS;

/// Dispatches a timed pass holds at least (see `sweeps` in [`run_shape`]).
const MIN_DISPATCHES_PER_PASS: usize = 64;

pub struct Int4Matmul;

impl KernelBench for Int4Matmul {
    fn name(&self) -> &'static str {
        "int4_matmul"
    }

    fn describe(&self) -> &'static str {
        "INT4 projections at the install's shapes: per-row GEMV, scalar GEMM, Steel tiles, MMA8 tile, tensor-op, 64-row-strip layout over M"
    }

    fn cases(&self, subject: &Subject, _opts: &BenchOpts) -> Result<Vec<Case>, String> {
        let arch = subject.arch()?;
        let (mut shapes, source) =
            super::matmul_shapes(subject, crate::inventory::DTYPE_INT4_AFFINE, || {
                shapes(arch)
            });
        // Routed experts live in packed_experts/, outside the resident index.
        for (rows, cols) in routed_shapes(arch) {
            if !shapes.iter().any(|s| (s.rows, s.cols) == (rows, cols)) {
                shapes.push(super::MatShape {
                    rows,
                    cols,
                    roles: vec!["routed_expert".into()],
                    count: arch.top_k_experts.max(0) as usize,
                });
            }
        }
        if shapes.is_empty() {
            return Err("no INT4 affine projection with a width divisible by 64".into());
        }
        Ok(shapes.iter().map(|s| s.case(source)).collect())
    }

    fn run(
        &self,
        context: &mut MetalContext,
        _subject: &Subject,
        case: &Case,
        opts: &BenchOpts,
    ) -> Result<BenchResult, String> {
        let dim = |k: &str| {
            case.params[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("int4_matmul case {} lacks {k}", case.label))
        };
        let mut r = run_shape(context, &case.label, dim("rows")?, dim("cols")?, opts)?;
        for k in ["roles", "count", "shape_source"] {
            if !case.params[k].is_null() {
                r.subject.insert(k.into(), case.params[k].clone());
            }
        }
        // Tiles against the route the runtime takes: the GEMV for one row,
        // the scalar batched GEMM above. The GEMV itself takes no tile
        // parameter, so at M = 1 the only candidates are other kernels.
        tile_pin::attach(
            &mut r,
            &tile_pin::Plan {
                buckets: vec![
                    (Bucket { lo: 1, hi: 1 }, "gemv_per_row"),
                    (Bucket { lo: 2, hi: 16 }, "scalar_gemm"),
                    (Bucket { lo: 17, hi: 64 }, "scalar_gemm"),
                    (Bucket { lo: 65, hi: 512 }, "scalar_gemm"),
                ],
                candidates: vec!["mma8", "steel_m32", "steel_m64", "small_n"],
            },
        );
        Ok(r)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    /// M separate one-row GEMV dispatches: what M tokens cost unbatched.
    GemvPerRow,
    /// The scalar batched GEMM, `MAX_BATCH_ROWS` rows per dispatch.
    Scalar,
    Steel(SteelTile),
    /// The small-M matrix-unit tile (`TURBOSPARK_INT4_MMA8`), 8 rows a call.
    Mma8,
    /// The prefill route for INT4 matrices too narrow for a whole Steel tile
    /// (`TURBOSPARK_PREFILL_SMALL_N`): the 8-row tile up to a batch of 96,
    /// the Steel edge tile above. Timed at every M; only shapes
    /// `gpu::small_n_supports` takes (the 48-row GDN gates).
    SmallN,
    /// The Metal 4 tensor-op GEMM (`TURBOSPARK_TENSOR_OPS`), the M5 matrix
    /// unit path (`docs/designs/tensor-ops.md`). Unsupported where the OS
    /// cannot compile Metal 4. On M4 it runs as shader code.
    TensorOp,
    /// [`Arm::Mma8`] on weights stored in 64-row strips
    /// (`docs/SPLASH_KERNELS.md`). A LAYOUT arm: it prices an install format
    /// that does not exist, so it is never a tile-pin candidate.
    StripsMma8,
    /// The one-row GEMV on the same strips. Timed at M = 1 only: it stands in
    /// for plain decode, and more rows would run the tile.
    StripsGemv,
}

impl Arm {
    pub fn label(&self) -> String {
        match self {
            Arm::GemvPerRow => "gemv_per_row".into(),
            Arm::Scalar => "scalar_gemm".into(),
            Arm::Steel(SteelTile::M32K32N32) => "steel_m32".into(),
            Arm::Steel(SteelTile::M64K32N64) => "steel_m64".into(),
            Arm::Mma8 => "mma8".into(),
            Arm::SmallN => "small_n".into(),
            Arm::TensorOp => "tensorop".into(),
            Arm::StripsMma8 => "strips_mma8".into(),
            Arm::StripsGemv => "strips_gemv".into(),
        }
    }
}

pub const ARMS: [Arm; 9] = [
    Arm::GemvPerRow,
    Arm::Scalar,
    Arm::Steel(SteelTile::M32K32N32),
    Arm::Steel(SteelTile::M64K32N64),
    Arm::Mma8,
    Arm::SmallN,
    Arm::TensorOp,
    Arm::StripsMma8,
    Arm::StripsGemv,
];

/// The config-derived INT4 shapes, the fallback when the resident index
/// cannot be read: (rows, cols) pairs, deduplicated, restricted to the
/// layout the resident kernels take (cols a multiple of 64), routed-expert
/// shapes included for MoE installs.
pub fn shapes(arch: &ArchConfig) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = arch
        .decode_int4_gemv_shapes()
        .into_iter()
        .map(|(m, n)| (m as usize, n as usize))
        .collect();
    let (h, nh) = (arch.hidden_size, arch.num_heads);
    if arch.has_mla_layers() {
        // MLA projects through latent ranks, so the q/k/v/o rows the
        // generic list computes from `full_head_dim` are not real tensors.
        // Drop them when no layer runs plain attention, and add the latent
        // projections (`docs/DEEPSEEK2.md` shapes, from `MlaConfig`).
        if !arch.full_attention_layer_mask.iter().any(|&m| m <= 1) {
            let fhd = arch.full_head_dim;
            let generic = [
                (nh * fhd, h),
                (arch.num_full_kv_heads * fhd, h),
                (h, nh * fhd),
            ];
            out.retain(|&(r, c)| !generic.contains(&(r as i64, c as i64)));
        }
        let m = &arch.mla;
        let qk = m.nope_head_dim + m.rope_head_dim;
        let mut mla = vec![
            (m.kv_lora_rank + m.rope_head_dim, h),
            (nh * (m.nope_head_dim + m.v_head_dim), m.kv_lora_rank),
            (h, nh * m.v_head_dim),
        ];
        if m.q_lora_rank > 0 {
            mla.push((m.q_lora_rank, h));
            mla.push((nh * qk, m.q_lora_rank));
        } else {
            mla.push((nh * qk, h));
        }
        out.extend(mla.into_iter().map(|(r, c)| (r as usize, c as usize)));
    }
    if arch.num_dense_leading_layers > 0 && arch.dense_lead_intermediate_size > 0 {
        let f = arch.dense_lead_intermediate_size;
        out.push((f as usize, h as usize));
        out.push((h as usize, f as usize));
    }
    // The head: one GEMV per token, the largest one in most installs.
    out.push((arch.vocab_size as usize, h as usize));
    out.extend(routed_shapes(arch));
    if arch.has_linear_attention_layers() {
        // The gated-DeltaNet gate projections (`in_proj_a` and `in_proj_b`):
        // `num_v_heads` rows, so a handful of output rows against the full
        // hidden width. They are absent from `decode_int4_gemv_shapes`, and
        // they are exactly the shape where an 8-row verify pays launch and
        // occupancy latency instead of bandwidth (docs/KAPITSA_KERNELS.md,
        // lever 9), so a bench that skips them cannot see that cost.
        out.push((
            arch.linear_attention.num_v_heads as usize,
            arch.hidden_size as usize,
        ));
    }
    out.retain(|&(r, c)| r > 0 && c > 0 && c % 64 == 0);
    out.sort_unstable();
    out.dedup();
    out
}

/// A routed expert's gate|up and down shapes, for MoE installs.
pub fn routed_shapes(arch: &ArchConfig) -> Vec<(usize, usize)> {
    if arch.num_experts > 0 && arch.moe_intermediate_size > 0 {
        let (h, f) = (
            arch.hidden_size as usize,
            arch.moe_intermediate_size as usize,
        );
        vec![(2 * f, h), (h, f)]
    } else {
        Vec::new()
    }
}

/// Time every arm at every M for one shape.
pub fn run_shape(
    context: &mut MetalContext,
    label: &str,
    rows: usize,
    cols: usize,
    opts: &BenchOpts,
) -> Result<BenchResult, String> {
    // The tile only where the engine routes to it today, on either layout.
    let want = |arm: Arm, m: usize| match arm {
        Arm::Mma8 | Arm::StripsMma8 => m <= MMA8_BENCH_MAX_M,
        Arm::StripsGemv => m == 1,
        _ => true,
    };
    let mut r = run_shape_where(context, label, rows, cols, opts, &want, false)?;
    if opts.rows.iter().any(|&m| m > MMA8_BENCH_MAX_M) {
        r.notes.push(format!(
            "mma8 and strips_mma8 are timed only up to M = {MMA8_BENCH_MAX_M}, the rows the engine routes to it"
        ));
    }
    Ok(r)
}

/// [`run_shape`] over the (arm, M) pairs `want` picks. `by_slices` counts a
/// wide batch's `MAX_BATCH_ROWS` slices as dispatches when sizing a pass, so
/// a 96-row sweep does not hold six times the work of a 16-row one.
pub fn run_shape_where(
    context: &mut MetalContext,
    label: &str,
    rows: usize,
    cols: usize,
    opts: &BenchOpts,
    want: &dyn Fn(Arm, usize) -> bool,
    by_slices: bool,
) -> Result<BenchResult, String> {
    let (ms, reps) = (&opts.rows[..], opts.reps);
    let weight_bytes = rows * cols / 2 + rows * cols / 64 * 4;
    let copies = copies_for(weight_bytes, 256 << 20);
    // A tiny shape's pass is a handful of microsecond dispatches, and the
    // command buffer's own fixed cost then dominates the time per dispatch
    // (the 48-row gate read 157 us against 46 us in the 64-copy bench). Walk
    // the copies more than once per pass until it holds at least this many
    // dispatches; the weights stay distinct within each walk.
    let sweeps_at = |m: usize| {
        let slices = if by_slices {
            m.div_ceil(MAX_BATCH_ROWS)
        } else {
            1
        };
        MIN_DISPATCHES_PER_PASS.div_ceil(copies * slices).max(1)
    };
    // The same weights a second time in strip order, only for a sweep that
    // times a strip arm.
    let wants_strips = ms
        .iter()
        .any(|&m| want(Arm::StripsMma8, m) || want(Arm::StripsGemv, m));
    let mut strips = Vec::new();
    let mats: Vec<_> = (0..copies)
        .map(|i| {
            let (data, scales, biases) = int4_blob(rows, cols, 0xC0FF_EE00 + i as u64);
            if wants_strips {
                let (s, b) = (scales as usize, biases as usize);
                let (mut packed, pairs) =
                    pack_int4_strips(&data[..s], &data[s..b], &data[b..], rows, cols);
                let pairs_offset = packed.len() as u64;
                packed.extend(pairs);
                strips.push((context.new_buffer_with_data(&packed), pairs_offset));
            }
            (context.new_buffer_with_data(&data), scales, biases)
        })
        .collect();
    // A Steel tile needs the row count to fit its tile, and some of the
    // install's real projections do not (the 48-row gated-DeltaNet gates):
    // callers of the engine fall back to the scalar GEMM there. The bench
    // records the arm as unsupported for that shape and times the rest.
    let tensorop = tensorop_available(context);
    let supported: Vec<bool> = {
        let (buffer, scales, biases) = &mats[0];
        let w = Int4ResidentMatrix {
            buffer,
            weights_offset: 0,
            scales_offset: *scales,
            biases_offset: *biases,
            rows,
            cols,
        };
        ARMS.iter()
            .map(|arm| match arm {
                Arm::Steel(tile) => steel_supports(&w, *tile),
                Arm::SmallN => small_n_supports(&w),
                Arm::TensorOp => tensorop && tensorop_supports(&w),
                _ => true,
            })
            .collect()
    };
    let max_m = *ms.iter().max().unwrap_or(&1);
    let x = context.new_buffer_with_data(&f16_activations(max_m * cols, 7));
    let y = context.new_output_buffer((max_m * rows * 2) as u64);
    // Every timed pass is preceded by an untimed primer (`support::Primer`):
    // a pass started on a cold device runs several times slower for its
    // whole length, and M = 1 is measured first with host work between
    // passes, so without it the one-row unit and every c(M) read against it
    // were the device's state and not the kernel.
    let primer = Primer::new(context);
    let mut primer_ms: Vec<f64> = Vec::new();
    // Whether an arm has a point at M: the tile only where the engine would
    // route to it.
    let runs_at = |a: usize, m: usize| supported[a] && want(ARMS[a], m);
    // (m, per-arm median ms, per-arm output hash, per-arm first-row hash)
    #[allow(clippy::type_complexity)]
    let mut table: Vec<(usize, Vec<f64>, Vec<Option<String>>, Vec<Option<String>>)> = Vec::new();
    for &m in ms {
        let mut samples = vec![Vec::new(); ARMS.len()];
        let mut hashes = vec![None; ARMS.len()];
        let mut row_hashes = vec![None; ARMS.len()];
        let sweeps = sweeps_at(m);
        for rep in 0..=reps {
            for (a, &arm) in ARMS.iter().enumerate() {
                if !runs_at(a, m) {
                    continue;
                }
                let (t, p_ms) = autorelease_pool(|| -> Result<(f64, f64), String> {
                    let primed = primer.commit(context)?;
                    let pass = context.begin_pass();
                    for _ in 0..sweeps {
                        for (i, (buffer, scales, biases)) in mats.iter().enumerate() {
                            if matches!(arm, Arm::StripsMma8 | Arm::StripsGemv) {
                                let w = Int4StripMatrix {
                                    buffer: &strips[i].0,
                                    codes_offset: 0,
                                    pairs_offset: strips[i].1,
                                    rows,
                                    cols,
                                };
                                encode_strips(context, &pass, arm, &w, &x, &y, m)?;
                                continue;
                            }
                            let w = Int4ResidentMatrix {
                                buffer,
                                weights_offset: 0,
                                scales_offset: *scales,
                                biases_offset: *biases,
                                rows,
                                cols,
                            };
                            encode_arm(context, &pass, arm, &w, &x, &y, m)?;
                        }
                    }
                    let t = pass.commit_and_wait_with_gpu_time();
                    Ok((t, primed.wait_with_gpu_time() * 1e3))
                })?;
                if rep > 0 {
                    samples[a].push(t * 1e3 / (copies * sweeps) as f64);
                    primer_ms.push(p_ms);
                }
                // The output of the last copy after the last repetition:
                // every copy runs the same seeded weights family, so the
                // bytes are a function of the arm's arithmetic alone.
                if opts.hash && rep == reps {
                    hashes[a] = Some(fnv_hex(&read_buffer_bytes(&y, 0, m * rows * 2)));
                    // Row 0 alone: the same bytes whatever M the arm ran at
                    // when a row's bits do not depend on its batch.
                    row_hashes[a] = Some(fnv_hex(&read_buffer_bytes(&y, 0, rows * 2)));
                }
            }
        }
        let medians: Vec<f64> = samples
            .iter_mut()
            .map(|s| if s.is_empty() { f64::NAN } else { median(s) })
            .collect();
        table.push((m, medians, hashes, row_hashes));
    }

    // One-row GEMV time is the c(M) unit.
    let one_row = table
        .iter()
        .find(|(m, _, _, _)| *m == 1)
        .map(|(_, t, _, _)| t[0])
        .unwrap_or(table[0].1[0] / table[0].0 as f64);
    let flops = |m: usize| 2.0 * m as f64 * rows as f64 * cols as f64;
    let mut arms = Vec::new();
    for (a, arm) in ARMS.iter().enumerate() {
        if !supported[a] {
            arms.push(ArmCurve::unsupported(
                &arm.label(),
                "this shape does not fit the tile",
            ));
            continue;
        }
        let points: Vec<Point> = table
            .iter()
            .filter(|(m, _, _, _)| runs_at(a, *m))
            .map(|(m, t, h, rh)| Point {
                x: *m as f64,
                ms: t[a],
                gb_s: Some(weight_bytes as f64 / (t[a] * 1e-3) / 1e9),
                tflops: Some(flops(*m) / (t[a] * 1e-3) / 1e12),
                c_of_m: Some(c_of_m(t[a], one_row, *m)),
                out_fnv: h[a].clone(),
                row_fnv: rh[a].clone(),
                j: None,
            })
            .collect();
        let fit = fit_affine(&points.iter().map(|p| (p.x, p.ms)).collect::<Vec<_>>());
        arms.push(ArmCurve {
            label: arm.label(),
            points,
            fit,
            unsupported: None,
        });
    }
    let reference = arms[0].fit;
    let break_even_rows: Vec<BreakEven> = arms
        .iter()
        .skip(1)
        .filter_map(|c| {
            Some(BreakEven {
                arm: c.label.clone(),
                against: arms[0].label.clone(),
                above_x: break_even(&reference?, &c.fit?),
            })
        })
        .collect();
    let mut subject = BTreeMap::new();
    subject.insert("rows".into(), json!(rows));
    subject.insert("cols".into(), json!(cols));
    subject.insert("weight_bytes".into(), json!(weight_bytes));
    subject.insert("copies".into(), json!(copies));
    subject.insert("one_row_gemv_ms".into(), json!(one_row));
    subject.insert("primer".into(), Primer::describe(&mut primer_ms));
    let notes = Vec::new();
    Ok(BenchResult {
        bench: "int4_matmul".into(),
        case: label.to_string(),
        subject,
        x: Axis::new("m", "rows", "log2"),
        layout: LAYOUT.into(),
        arms,
        break_even: break_even_rows,
        notes,
    })
}

/// Encode M rows of a strip arm for one weight copy.
fn encode_strips(
    context: &mut MetalContext,
    pass: &gpu::PassEncoder,
    arm: Arm,
    w: &Int4StripMatrix<'_>,
    x: &gpu::MetalBuffer,
    y: &gpu::MetalBuffer,
    m: usize,
) -> Result<(), String> {
    let mut done = 0;
    while done < m {
        let (xo, yo) = ((done * w.cols * 2) as u64, (done * w.rows * 2) as u64);
        let take = if arm == Arm::StripsGemv {
            encode_dequant_int4_strips_gemv(context, pass, w, (x, xo), (y, yo))
                .map_err(|e| e.to_string())?;
            1
        } else {
            let take = (m - done).min(INT4_MMA8_MAX_ROWS);
            encode_dequant_int4_strips_mma8(context, pass, w, (x, xo), (y, yo), take)
                .map_err(|e| e.to_string())?;
            take
        };
        done += take;
    }
    Ok(())
}

/// Encode M rows of one row-major arm for one weight copy.
fn encode_arm(
    context: &mut MetalContext,
    pass: &gpu::PassEncoder,
    arm: Arm,
    w: &Int4ResidentMatrix<'_>,
    x: &gpu::MetalBuffer,
    y: &gpu::MetalBuffer,
    m: usize,
) -> Result<(), String> {
    let (rows, cols) = (w.rows, w.cols);
    let e = |r: Result<(), gpu::GpuError>| r.map_err(|e| e.to_string());
    match arm {
        Arm::GemvPerRow => {
            for r in 0..m {
                e(encode_dequant_int4_gemv_resident(
                    context,
                    pass,
                    w,
                    (x, (r * cols * 2) as u64),
                    (y, (r * rows * 2) as u64),
                ))?;
            }
        }
        Arm::Scalar | Arm::Mma8 => {
            let step = if arm == Arm::Scalar {
                MAX_BATCH_ROWS
            } else {
                INT4_MMA8_MAX_ROWS
            };
            let mut done = 0;
            while done < m {
                let take = (m - done).min(step);
                let (xo, yo) = ((done * cols * 2) as u64, (done * rows * 2) as u64);
                if arm == Arm::Scalar {
                    e(encode_dequant_int4_gemm_resident(
                        context,
                        pass,
                        w,
                        (x, xo),
                        (y, yo),
                        take,
                    ))?;
                } else {
                    e(encode_dequant_int4_mma8_resident(
                        context,
                        pass,
                        w,
                        (x, xo),
                        (y, yo),
                        take,
                    ))?;
                }
                done += take;
            }
        }
        Arm::Steel(tile) => {
            e(encode_dequant_int4_gemm_steel(
                context,
                pass,
                w,
                (x, 0),
                (y, 0),
                m,
                tile,
            ))?;
        }
        Arm::SmallN => {
            e(encode_dequant_int4_gemm_small_n(
                context,
                pass,
                w,
                (x, 0),
                (y, 0),
                m,
            ))?;
        }
        Arm::TensorOp => {
            e(encode_dequant_int4_gemm_tensorop(
                context,
                pass,
                w,
                (x, 0),
                (y, 0),
                m,
            ))?;
        }
        Arm::StripsMma8 | Arm::StripsGemv => {
            return Err(format!(
                "{} reads strips, not {rows}x{cols} rows",
                arm.label()
            ));
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// The tensor-op arm is wired: where Metal 4 compiles it is timed at
    /// every M, otherwise it is recorded as unsupported, never dropped.
    #[test]
    fn tensorop_arm_is_timed_or_reported_unsupported() {
        let mut context = MetalContext::new().expect("Metal device");
        let available = tensorop_available(&mut context);
        let opts = BenchOpts {
            rows: vec![1, 32, 64],
            reps: 1,
            ..BenchOpts::default()
        };
        let r = run_shape(&mut context, "t", 256, 1024, &opts).expect("bench runs");
        let arm = r
            .arms
            .iter()
            .find(|a| a.label == "tensorop")
            .expect("tensorop arm recorded");
        if available {
            assert!(arm.unsupported.is_none(), "{:?}", arm.unsupported);
            assert_eq!(arm.points.len(), 3, "one point per M");
            assert!(arm.points.iter().all(|p| p.ms > 0.0));
        } else {
            assert!(arm.unsupported.is_some());
        }
    }

    /// The strip arms run on the same weights as the row-major ones: the tile
    /// hashes bit-equal to `mma8` where both layouts take one K split, and
    /// each strip arm is timed only at the M it stands for.
    #[test]
    fn strip_arms_read_the_same_weights_and_keep_to_their_rows() {
        let mut context = MetalContext::new().expect("Metal device");
        let opts = BenchOpts {
            rows: vec![1, 8, 32],
            reps: 1,
            hash: true,
            ..BenchOpts::default()
        };
        let r = run_shape(&mut context, "t", 600, 1024, &opts).expect("bench runs");
        let hashes = |label: &str| -> Vec<(f64, Option<String>)> {
            let arm = r.arm(label).expect("arm recorded");
            arm.points
                .iter()
                .map(|p| (p.x, p.out_fnv.clone()))
                .collect()
        };
        let tile = hashes("mma8");
        assert_eq!(tile.len(), 2, "M = 32 is past the tile's rows");
        assert!(tile.iter().all(|(_, h)| h.is_some()));
        assert_eq!(hashes("strips_mma8"), tile);
        let gemv = hashes("strips_gemv");
        assert_eq!(gemv.iter().map(|(x, _)| *x).collect::<Vec<_>>(), [1.0]);
    }
}
