#![cfg(target_os = "macos")]
//! F32 stages over dense BF16 weights on the Steel GEMM: an opt-in per
//! weight (`Music3Weight::steel_for_f32`, set for the ACE Flash DiT) that
//! only bias-free projections with more than 16 rows and a reduction depth
//! that is a multiple of 16 take. The result is a float32 product of the
//! same numbers, in another summation order.
//!
//! ```sh
//! cargo test -p turbospark-gpu --test music3_steel_f32
//! ```
use half::{bf16, f16};
use turbospark_gpu::{Music3DType, Music3Device, Music3Encoding, Music3Weight};

const STEEL: &str = "dense_mixed_steel_64_64_16";

/// Deterministic values in [-1, 1).
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// A BF16 `[out, inn]` weight and the f32 values it holds.
fn bf16_weight(
    device: &Music3Device,
    out: usize,
    inn: usize,
    seed: u64,
) -> (Music3Weight, Vec<f32>) {
    let held: Vec<f32> = values(out * inn, seed)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let bytes: Vec<u8> = held
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let weight = device
        .load_weight(&[out, inn], &bytes, Music3Encoding::Bf16, &[], &[], &[])
        .unwrap();
    (weight, held)
}

#[test]
fn only_opted_in_bf16_f32_projections_take_steel() {
    let device = Music3Device::new().unwrap();
    let f32 = Music3DType::F32;
    let (w, _) = bf16_weight(&device, 96, 256, 1);
    let tiled = w.tiled_for_f32();
    assert_eq!(
        tiled.linear_kernel(173, 256, 96, f32).unwrap(),
        "music3_linear_tiled_32x32"
    );
    let steel = tiled.steel_for_f32();
    for rows in [17, 64, 173] {
        assert_eq!(steel.linear_kernel(rows, 256, 96, f32).unwrap(), STEEL);
    }
    // Small batches keep the 16-row tile; 16-bit stages keep their plan.
    assert_eq!(
        steel.linear_kernel(16, 256, 96, f32).unwrap(),
        "music3_linear_tiled_16x64"
    );
    for dtype in [Music3DType::Bf16, Music3DType::F16] {
        assert_ne!(steel.linear_kernel(173, 256, 96, dtype).unwrap(), STEEL);
    }
    // A reduction depth the K-aligned tile cannot step keeps the old kernel.
    let (odd, _) = bf16_weight(&device, 96, 72, 2);
    let odd = odd.tiled_for_f32().steel_for_f32();
    assert_eq!(
        odd.linear_kernel(173, 72, 96, f32).unwrap(),
        "music3_linear_tiled_32x32"
    );
    // F16 weights ignore the flag: the widening loader reads BF16.
    let bytes: Vec<u8> = values(96 * 256, 3)
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let half = device
        .load_weight(&[96, 256], &bytes, Music3Encoding::F16, &[], &[], &[])
        .unwrap()
        .tiled_for_f32()
        .steel_for_f32();
    assert_ne!(half.linear_kernel(173, 256, 96, f32).unwrap(), STEEL);
}

/// Ragged rows and columns (neither a multiple of 64), through both the
/// synchronous call and a device sequence: each output is within float32
/// summation error of an f64 reference, the two routes agree bit for bit,
/// and a projection with a bias stays on the tiled kernel's bits.
#[test]
fn steel_f32_linear_is_a_float32_product_on_both_routes() {
    let device = Music3Device::new().unwrap();
    let (rows, out, inn) = (173, 200, 2048);
    let (w, held) = bf16_weight(&device, out, inn, 4);
    let tiled = w.tiled_for_f32();
    let (w2, _) = bf16_weight(&device, out, inn, 4);
    let steel = w2.tiled_for_f32().steel_for_f32();
    let x = values(rows * inn, 5);
    let f32 = Music3DType::F32;
    let fast = steel.linear_typed(&x, None, rows, inn, out, f32).unwrap();
    let old = tiled.linear_typed(&x, None, rows, inn, out, f32).unwrap();
    for r in 0..rows {
        for o in 0..out {
            let (mut want, mut magnitude) = (0f64, 0f64);
            for k in 0..inn {
                let p = x[r * inn + k] as f64 * held[o * inn + k] as f64;
                want += p;
                magnitude += p.abs();
            }
            let bound = 2.0 * inn as f64 * f32::EPSILON as f64 * magnitude;
            let got = fast[r * out + o] as f64;
            assert!(
                (got - want).abs() <= bound,
                "[{r},{o}]: {got} vs {want} (bound {bound})"
            );
        }
    }
    // Observed, not promised: both kernels step K through 8-wide matrix
    // units in order, so the outputs also match the tiled kernel's bits.
    let same = fast
        .iter()
        .zip(&old)
        .filter(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "steel equals tiled on {} of {} outputs",
        same.count(),
        fast.len()
    );

    let mut s = device.sequence("steel-f32-test");
    let xi = s.upload(&x).unwrap();
    let y = s.linear(xi, &steel, None, rows, inn, out, f32).unwrap();
    let got = s.finish(&[y]).unwrap().unwrap().remove(0);
    let bad: Vec<_> = (0..got.len())
        .filter(|&i| got[i].to_bits() != fast[i].to_bits())
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {} differ, first {:?}: {:?} vs {:?}, len {} {}",
        bad.len(),
        got.len(),
        bad.first(),
        bad.first().map(|&i| got[i]),
        bad.first().map(|&i| fast[i]),
        got.len(),
        fast.len()
    );

    let bias = values(out, 6);
    let with = steel
        .linear_typed(&x, Some(&bias), rows, inn, out, f32)
        .unwrap();
    let want = tiled
        .linear_typed(&x, Some(&bias), rows, inn, out, f32)
        .unwrap();
    assert!(with
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// Softmax attention in f64 over row-major `q [n, h, d]`, `k`, `v [m, g, d]`.
#[allow(clippy::too_many_arguments)]
fn attention_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    queries: usize,
    keys: usize,
    heads: usize,
    kv: usize,
    dim: usize,
    causal: bool,
) -> Vec<f64> {
    let mut out = vec![0f64; queries * heads * dim];
    let scale = 1.0 / (dim as f64).sqrt();
    for h in 0..heads {
        let g = h / (heads / kv);
        for i in 0..queries {
            let live = if causal { keys.min(i + 1) } else { keys };
            let scores: Vec<f64> = (0..live)
                .map(|j| {
                    (0..dim)
                        .map(|c| {
                            q[(i * heads + h) * dim + c] as f64 * k[(j * kv + g) * dim + c] as f64
                        })
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let peak = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
            let total: f64 = e.iter().sum();
            for c in 0..dim {
                out[(i * heads + h) * dim + c] = (0..live)
                    .map(|j| e[j] / total * v[(j * kv + g) * dim + c] as f64)
                    .sum();
            }
        }
    }
    out
}

/// The GEMM attention against f64 at ragged sizes (neither queries nor keys
/// a multiple of 64), grouped heads, both masks, more keys than queries,
/// and the DiT's head dimension. The per-query F32 kernel is held to the
/// same bound, so the two are interchangeable at float32 precision.
#[test]
fn gemm_attention_matches_f64_and_the_per_query_kernel() {
    let device = Music3Device::new().unwrap();
    for (queries, keys, heads, kv, dim, causal) in [
        (173, 173, 8, 2, 256, false),
        (173, 173, 8, 2, 256, true),
        (70, 131, 4, 4, 64, false),
        (1, 9, 2, 1, 16, false),
    ] {
        let q = values(queries * heads * dim, 7);
        let k = values(keys * kv * dim, 8);
        let v = values(keys * kv * dim, 9);
        let want = attention_f64(&q, &k, &v, queries, keys, heads, kv, dim, causal);
        let got = device
            .attention_gemm_f32(&q, &k, &v, queries, keys, heads, kv, dim, causal)
            .unwrap();
        let old = device
            .attention_typed(
                &q,
                &k,
                &v,
                1,
                queries,
                keys,
                heads,
                kv,
                dim,
                false,
                causal,
                0,
                Music3DType::F32,
            )
            .unwrap();
        let peak = |x: &[f32]| {
            x.iter()
                .zip(&want)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0f64, f64::max)
        };
        let (new_err, old_err) = (peak(&got), peak(&old));
        println!("{queries}x{keys} h{heads}/{kv} d{dim} causal {causal}: gemm {new_err:e}, per-query {old_err:e}");
        for (err, what) in [(new_err, "gemm"), (old_err, "per-query")] {
            assert!(
                err < 2e-6,
                "{what} {queries}x{keys} d{dim} causal {causal}: {err:e}"
            );
        }
    }
    // A head dimension the score GEMM cannot step is refused, not guessed.
    let q = values(4 * 2 * 24, 1);
    assert!(device
        .attention_gemm_f32(&q, &q, &q, 4, 4, 2, 2, 24, false)
        .is_err());
}
