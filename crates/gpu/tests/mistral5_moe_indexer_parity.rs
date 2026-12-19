//! Parity tests, on real Metal hardware, for `mistral_large5`'s gateless
//! MXFP4 expert pair, its sparse-attention indexer, and the existing kernels
//! its decode flow reuses at shapes no other family runs (the INT8 router at
//! 512 experts, the QSA radix select at one-token blocks, indexed attention
//! at 16 query heads over one KV head).
//!
//! Shapes are the real checkpoint's: experts 4096x768, top 10; indexer 4x128,
//! top 2048; attention 16x256.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_compute::{
    bf16_to_f32, dequant_mxfp4_gemv, dsa_score_keys, dsa_select, f32_to_bf16, indexed_attention,
    quantize_int8_affine,
};
use turbospark_gpu::{
    encode_attention_decode_indexed_from_count, encode_dequant_int8_gemv_f32_resident,
    encode_dequant_int8_gemv_resident, encode_dsa_score_keys, encode_layer_norm_bf16w,
    encode_moe_phase1_mxfp4_crelu2, encode_moe_phase2_mxfp4_sum, encode_qsa_topk_positions_radix,
    encode_router_gemv_gemma4, moe_gguf_source, mxfp4_row_bytes, read_buffer_f16, read_f32_buffer,
    write_buffer_bytes, AttentionScratch, Int8ResidentMatrix, MetalBuffer, MetalContext,
    MoeExpertOffsets, RoutedBlobsBuffer, MAX_STREAMED_EXPERTS,
};

const LATENT: usize = 768;
const INTER: usize = 4096;
const TOP_K: usize = 10;
const CLAMP: f32 = 16.0;

/// Independent values in `[-1, 1)` (splitmix64 on the index).
fn unit(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64)
        .wrapping_add(salt.wrapping_mul(0xA076_1D64_78BD_642F))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// `n` values already rounded to half, so CPU and GPU read the same numbers.
fn halfs(n: usize, salt: u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| f16::from_f32(unit(i, salt) * scale).to_f32())
        .collect()
}

fn bf16s(n: usize, salt: u64, center: f32, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let bits: Vec<u16> = (0..n)
        .map(|i| f32_to_bf16(center + unit(i, salt) * scale))
        .collect();
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.iter().map(|&b| bf16_to_f32(b)).collect(),
    )
}

fn half_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| f16::from_f32(*x).to_bits().to_le_bytes())
        .collect()
}

fn buffer(context: &MetalContext, bytes: &[u8]) -> MetalBuffer {
    let b = context.new_output_buffer(bytes.len().max(4) as u64);
    write_buffer_bytes(&b, 0, bytes);
    b
}

fn read_halfs(b: &MetalBuffer, n: usize) -> Vec<f32> {
    read_buffer_f16(b, 0, n)
        .iter()
        .map(|x| x.to_f32())
        .collect()
}

/// `rows` MXFP4 rows of `cols` elements: one shared exponent byte per block
/// in `exponent..exponent + 4`, then 16 bytes of random codes.
fn mxfp4_rows(rows: usize, cols: usize, salt: u64, exponent: u8) -> Vec<u8> {
    (0..rows * mxfp4_row_bytes(cols))
        .map(|i| {
            let r = ((unit(i, salt) + 1.0) * 128.0) as u8;
            if i % 17 == 0 {
                exponent + r % 4
            } else {
                r
            }
        })
        .collect()
}

struct Experts {
    up: Vec<Vec<u8>>,
    down: Vec<Vec<u8>>,
    latent: usize,
    inter: usize,
}

impl Experts {
    fn new(count: usize, latent: usize, inter: usize) -> Self {
        let salt = |e: usize, role: u64| 100 + 10 * e as u64 + role;
        Self {
            up: (0..count)
                .map(|e| mxfp4_rows(inter, latent, salt(e, 1), 122))
                .collect(),
            down: (0..count)
                .map(|e| mxfp4_rows(latent, inter, salt(e, 2), 114))
                .collect(),
            latent,
            inter,
        }
    }

    fn up(&self, e: usize, x: &[f32]) -> Vec<f32> {
        let rows: Vec<&[u8]> = self.up[e].chunks(mxfp4_row_bytes(self.latent)).collect();
        dequant_mxfp4_gemv(&rows, x, self.latent)
    }

    fn down(&self, e: usize, acts: &[f32]) -> Vec<f32> {
        let rows: Vec<&[u8]> = self.down[e].chunks(mxfp4_row_bytes(self.inter)).collect();
        dequant_mxfp4_gemv(&rows, acts, self.inter)
    }

    /// Blobs as the repack walk lays them out: `up`, then `down`, no gate. A
    /// nonzero `gate_w` would be a gate row read out of `down`.
    fn bind(&self, context: &mut MetalContext) -> (Vec<MetalBuffer>, MoeExpertOffsets) {
        let offsets = MoeExpertOffsets {
            gate_w: 0,
            gate_s: 0,
            gate_b: 0,
            up_w: 0,
            up_s: 0,
            up_b: 0,
            down_w: self.up[0].len() as u32,
            down_s: 0,
            down_b: 0,
        };
        let blobs = self
            .up
            .iter()
            .zip(&self.down)
            .map(|(u, d)| buffer(context, &[u.as_slice(), d].concat()))
            .collect();
        (blobs, offsets)
    }
}

/// Runs both phases and returns `(acts, y)`. Slots past the experts bound are
/// poisoned with NaN weights and acts, so a reduce that reads one fails.
fn run_pair(experts: &Experts, x: &[f32], weights: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut context = MetalContext::new().expect("Metal device");
    let top_k = weights.len();
    let (blobs, offsets) = experts.bind(&mut context);
    let routed = RoutedBlobsBuffer::new_for(
        &mut context,
        moe_gguf_source(),
        "moe_phase1_gate_up_act_mxfp4",
        false,
    )
    .expect("argument buffer");
    let views: Vec<(&MetalBuffer, u64)> = blobs.iter().map(|b| (b, 0)).collect();
    routed
        .bind_for(
            &mut context,
            moe_gguf_source(),
            "moe_phase1_gate_up_act_mxfp4",
            false,
            &views,
        )
        .expect("bind");

    let x_buf = buffer(&context, &half_bytes(x));
    let acts = buffer(
        &context,
        &half_bytes(&vec![f32::NAN; MAX_STREAMED_EXPERTS * experts.inter]),
    );
    let mut padded = vec![f32::NAN; MAX_STREAMED_EXPERTS];
    padded[..top_k].copy_from_slice(weights);
    let routing = buffer(&context, &half_bytes(&padded));
    let y = context.new_output_buffer((experts.latent * 2) as u64);

    let (d, f, k) = (experts.latent as u32, experts.inter as u32, top_k as u32);
    let pass = context.begin_pass();
    for blob in &blobs {
        pass.use_read_buffer(blob);
    }
    encode_moe_phase1_mxfp4_crelu2(
        &mut context,
        &pass,
        &routed,
        &offsets,
        (&x_buf, 0),
        (&acts, 0),
        d,
        f,
        k,
        CLAMP,
    )
    .expect("phase 1");
    pass.memory_barrier_with_buffers(&[&acts]);
    encode_moe_phase2_mxfp4_sum(
        &mut context,
        &pass,
        &routed,
        &offsets,
        (&acts, 0),
        (&routing, 0),
        (&y, 0),
        d,
        f,
        k,
    )
    .expect("phase 2");
    pass.commit_and_wait_checked().expect("pass");
    (
        read_halfs(&acts, top_k * experts.inter),
        read_halfs(&y, experts.latent),
    )
}

fn check_pair(top_k: usize, latent: usize, inter: usize) {
    let experts = Experts::new(top_k, latent, inter);
    // Keeps the projection's spread the same at any width, so the narrow
    // shapes reach the clamp too.
    let x = halfs(latent, 7, 2.0 * (LATENT as f32 / latent as f32).sqrt());
    let weights: Vec<f32> = (0..top_k)
        .map(|e| f16::from_f32(0.9 / (1.0 + e as f32)).to_f32())
        .collect();
    let (acts, y) = run_pair(&experts, &x, &weights);

    let mut want = vec![0.0f32; latent];
    let mut l1 = vec![0.0f32; latent];
    let (mut clamped, mut dead) = (0usize, 0usize);
    for e in 0..top_k {
        let up: Vec<f32> = experts
            .up(e, &x)
            .iter()
            .map(|&u| f16::from_f32(u).to_f32())
            .collect();
        clamped += up.iter().filter(|&&u| u > CLAMP).count();
        dead += up.iter().filter(|&&u| u < 0.0).count();
        let reference: Vec<f32> = up
            .iter()
            .map(|&u| f16::from_f32(turbospark_compute::crelu2(u, CLAMP)).to_f32())
            .collect();
        for (f, (&got, &r)) in acts[e * inter..].iter().zip(&reference).enumerate() {
            // `up` differs from the CPU sum by rounding; the square doubles it.
            let tol = 2e-3 + r.abs() * 6e-3;
            assert!(
                (got - r).abs() <= tol,
                "top_k {top_k} slot {e} f {f}: got {got} want {r}"
            );
        }
        for (d, o) in experts.down(e, &reference).into_iter().enumerate() {
            want[d] += weights[e] * o;
            l1[d] += (weights[e] * o).abs();
        }
    }
    // The fixture must reach both ends of the activation, or a missing clamp
    // or relu would pass.
    assert!(clamped > 0 && dead > 0, "clamped {clamped} dead {dead}");
    let mean = want.iter().map(|v| v.abs()).sum::<f32>() / latent as f32;
    assert!(mean > 0.05, "fixture output is near zero: {mean}");
    for d in 0..latent {
        let tol = 4e-3 + l1[d] * 4e-3;
        assert!(
            (y[d] - want[d]).abs() <= tol,
            "top_k {top_k} d {d}: got {} want {}",
            y[d],
            want[d]
        );
    }
}

#[test]
fn the_gateless_pair_matches_the_cpu_reference_at_the_real_shape() {
    check_pair(TOP_K, LATENT, INTER);
}

/// One slot, the old eight-slot width, the width past it, and the ceiling.
#[test]
fn every_slot_count_up_to_the_ceiling_reduces_exactly_its_own_slots() {
    for top_k in [1, 8, 9, MAX_STREAMED_EXPERTS] {
        check_pair(top_k, 64, 256);
    }
}

/// Slot order is reduction order. In FP32, `big - big + small` keeps `small`
/// and `small + big - big` loses it, so swapping slots must move the output.
#[test]
fn the_reduce_runs_in_slot_order() {
    let mut e = Experts::new(3, 64, 256);
    // Slots 0 and 1 share every weight, 2^20 times larger than slot 2's.
    e.up[1] = e.up[0].clone();
    for (i, b) in e.down[0].iter_mut().enumerate() {
        if i % 17 == 0 {
            *b += 26;
        }
    }
    e.down[1] = e.down[0].clone();
    let x = halfs(64, 7, 2.0);
    let (_, cancel_first) = run_pair(&e, &x, &[1.0, -1.0, 0.01]);
    let (_, small) = {
        let only = Experts {
            up: vec![e.up[2].clone()],
            down: vec![e.down[2].clone()],
            latent: 64,
            inter: 256,
        };
        run_pair(&only, &x, &[0.01])
    };
    assert_eq!(cancel_first, small, "big and -big must cancel exactly");

    e.up.rotate_right(1);
    e.down.rotate_right(1);
    let (_, small_first) = run_pair(&e, &x, &[0.01, 1.0, -1.0]);
    assert_ne!(small_first, small, "the reduce ignored slot order");
}

#[test]
fn bad_shapes_are_refused() {
    let mut context = MetalContext::new().expect("Metal device");
    let e = Experts::new(1, 64, 256);
    let (blobs, offsets) = e.bind(&mut context);
    let routed = RoutedBlobsBuffer::new(&mut context, false).expect("argument buffer");
    let b = &blobs[0];
    let pass = context.begin_pass();
    let mut phase1 = |d, k, clamp| {
        encode_moe_phase1_mxfp4_crelu2(
            &mut context,
            &pass,
            &routed,
            &offsets,
            (b, 0),
            (b, 0),
            d,
            256,
            k,
            clamp,
        )
    };
    let over = MAX_STREAMED_EXPERTS as u32 + 1;
    assert!(phase1(64, over, CLAMP).is_err(), "too many slots");
    assert!(phase1(64, 0, CLAMP).is_err(), "no slots");
    assert!(phase1(48, 1, CLAMP).is_err(), "partial block");
    assert!(phase1(64, 1, 0.0).is_err(), "zero clamp");
    for (f, k) in [(256, over), (256, 0), (48, 1)] {
        assert!(encode_moe_phase2_mxfp4_sum(
            &mut context,
            &pass,
            &routed,
            &offsets,
            (b, 0),
            (b, 0),
            (b, 0),
            64,
            f,
            k,
        )
        .is_err());
    }
    for heads in [0, 9] {
        assert!(encode_dsa_score_keys(
            &mut context,
            &pass,
            (b, 0),
            (b, 0),
            (b, 0),
            (b, 0),
            heads,
            128,
            1,
            1.0,
        )
        .is_err());
    }
    pass.commit_and_wait_checked().expect("empty pass");
}

#[test]
fn the_bf16_layer_norm_matches_the_cpu_reference() {
    let mut context = MetalContext::new().expect("Metal device");
    const EPS: f32 = 1e-6;
    for d in [3072usize, 128, 40] {
        let rows = 3;
        // A different offset and spread per row: an RMSNorm, or a mean taken
        // from another row, moves every element.
        let x: Vec<f32> = halfs(rows * d, 31, 1.0)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let r = (i / d) as f32;
                f16::from_f32(v * (1.0 + 4.0 * r) + 2.0 - 3.0 * r).to_f32()
            })
            .collect();
        let (w_bytes, w) = bf16s(d, 32, 1.0, 0.5);
        let (b_bytes, b) = bf16s(d, 33, 0.2, 0.5);
        let (xb, wb, bb) = (
            buffer(&context, &half_bytes(&x)),
            buffer(&context, &w_bytes),
            buffer(&context, &b_bytes),
        );
        let out = context.new_output_buffer((rows * d * 2) as u64);
        let pass = context.begin_pass();
        for target in [&out, &xb] {
            encode_layer_norm_bf16w(
                &mut context,
                &pass,
                (&xb, 0),
                (&wb, 0),
                (&bb, 0),
                (target, 0),
                rows as u32,
                d as u32,
                EPS,
            )
            .expect("layer norm");
            pass.memory_barrier_with_buffers(&[&xb]);
        }
        pass.commit_and_wait_checked().expect("pass");
        let got = read_halfs(&out, rows * d);
        assert_eq!(got, read_halfs(&xb, rows * d), "in place, d {d}");
        for r in 0..rows {
            let want = turbospark_compute::vision::layer_norm(&x[r * d..(r + 1) * d], &w, &b, EPS);
            for i in 0..d {
                let diff = (got[r * d + i] - want[i]).abs();
                assert!(diff <= 3e-3, "d {d} row {r} i {i}: diff {diff}");
            }
        }
    }
}

const HEADS: usize = 4;
const INDEX_DIM: usize = 128;

struct Indexed {
    scores: Vec<f32>,
    positions: Vec<usize>,
    attention: Vec<f32>,
}

/// The decode chain one full layer runs past `top_k` cached keys: score every
/// key, select, and attend over the list, all in one pass.
fn run_indexer(
    (q, k, w): (&[f32], &[f32], &[f32]),
    (aq, ak, av): (&[f32], &[f32], &[f32]),
    top_k: usize,
    scale: f32,
) -> Indexed {
    let mut context = MetalContext::new().expect("Metal device");
    let n = k.len() / INDEX_DIM;
    let bufs: Vec<MetalBuffer> = [q, k, w, aq, ak, av]
        .iter()
        .map(|v| buffer(&context, &half_bytes(v)))
        .collect();
    let scores = context.new_output_buffer((n * 4) as u64);
    let positions = context.new_output_buffer((top_k * 4) as u64);
    let count = context.new_output_buffer(4);
    let status = buffer(&context, &[0; 4]);
    let scratch = AttentionScratch::new(&context, 16, 256);
    let out = context.new_output_buffer(16 * 256 * 2);

    let pass = context.begin_pass();
    encode_dsa_score_keys(
        &mut context,
        &pass,
        (&bufs[0], 0),
        (&bufs[1], 0),
        (&bufs[2], 0),
        (&scores, 0),
        HEADS as u32,
        INDEX_DIM as u32,
        n as u32,
        scale,
    )
    .expect("score");
    encode_qsa_topk_positions_radix(
        &mut context,
        &pass,
        &scores,
        &positions,
        &count,
        &status,
        n as u32,
        n as u32,
        top_k as u32,
        1,
    )
    .expect("select");
    encode_attention_decode_indexed_from_count(
        &mut context,
        &pass,
        (&bufs[3], 0),
        &bufs[4],
        &bufs[5],
        (&positions, 0),
        (&count, 0),
        top_k as u32,
        &scratch,
        (&out, 0),
        256,
        16,
        1,
        1.0 / 16.0,
    )
    .expect("attend");
    pass.commit_and_wait_checked().expect("pass");

    let words = |b: &MetalBuffer, len: usize| -> Vec<u32> {
        read_f32_buffer(b, len)
            .iter()
            .map(|f| f.to_bits())
            .collect()
    };
    assert_eq!(words(&status, 1), [0], "no NaN scores");
    let selected = words(&count, 1)[0] as usize;
    Indexed {
        scores: read_f32_buffer(&scores, n),
        positions: words(&positions, selected)
            .iter()
            .map(|&p| p as usize)
            .collect(),
        attention: read_halfs(&out, 16 * 256),
    }
}

#[test]
fn the_indexer_chain_matches_the_cpu_reference_past_2048_keys() {
    // Not a multiple of the eight keys per threadgroup.
    let n = 5003;
    let top_k = 2048;
    let scale = (INDEX_DIM as f32).powf(-0.5) * (HEADS as f32).powf(-0.5);
    let q = halfs(HEADS * INDEX_DIM, 41, 2.0);
    let mut k = halfs(n * INDEX_DIM, 42, 2.0);
    // Duplicate keys, so equal scores reach the selection's tie rule.
    for t in (0..n - 1).step_by(5) {
        let row = k[t * INDEX_DIM..(t + 1) * INDEX_DIM].to_vec();
        k[(t + 1) * INDEX_DIM..(t + 2) * INDEX_DIM].copy_from_slice(&row);
    }
    let w = [0.8, -0.5, 1.25, 0.3].map(|v| f16::from_f32(v).to_f32());
    let aq = halfs(16 * 256, 43, 1.0);
    let ak = halfs(n * 256, 44, 3.0);
    let av = halfs(n * 256, 45, 1.0);
    let got = run_indexer((&q, &k, &w), (&aq, &ak, &av), top_k, scale);

    let want = dsa_score_keys(&q, &k, &w, INDEX_DIM, scale);
    assert!(want.iter().any(|&s| s < 0.0), "a negative head must show");
    for (t, (g, c)) in got.scores.iter().zip(&want).enumerate() {
        assert!((g - c).abs() <= 2e-4, "key {t}: got {g} want {c}");
    }
    // Selection is exact given the scores the GPU computed.
    let chosen = dsa_select(&got.scores, top_k);
    assert_eq!(chosen.len(), top_k);
    assert_eq!(got.positions, chosen);

    let reference = indexed_attention(&aq, &ak, &av, &chosen, 256, 16, 1, Some(1.0 / 16.0));
    let dense: Vec<usize> = (0..n).collect();
    let all = indexed_attention(&aq, &ak, &av, &dense, 256, 16, 1, Some(1.0 / 16.0));
    let gap = reference
        .iter()
        .zip(&all)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gap > 2e-2, "the fixture cannot see a wrong key set: {gap}");
    for (i, (g, c)) in got.attention.iter().zip(&reference).enumerate() {
        assert!((g - c).abs() <= 2e-3, "element {i}: got {g} want {c}");
    }
}

/// An INT8 affine matrix as `(codes, scales, biases)` bytes, with its product
/// against `x` computed in f64.
fn int8_matrix(rows: usize, x: &[f32], salt: u64, scale: f32) -> ([Vec<u8>; 3], Vec<f32>) {
    let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
    let mut want = Vec::with_capacity(rows);
    for r in 0..rows {
        let row: Vec<f32> = (0..x.len())
            .map(|i| unit(r * x.len() + i, salt) * scale)
            .collect();
        let q = quantize_int8_affine(&row);
        want.push(
            x.iter()
                .enumerate()
                .map(|(i, &xv)| {
                    let (sv, bv) = (bf16_to_f32(q.scales[i / 64]), bf16_to_f32(q.biases[i / 64]));
                    (f64::from(q.packed[i]) * f64::from(sv) + f64::from(bv)) * f64::from(xv)
                })
                .sum::<f64>() as f32,
        );
        w.extend_from_slice(&q.packed);
        s.extend(q.scales.iter().flat_map(|v| v.to_le_bytes()));
        b.extend(q.biases.iter().flat_map(|v| v.to_le_bytes()));
    }
    ([w, s, b], want)
}

/// The router is the INT8 GEMV Gemma's routing uses, at 512 experts with a
/// unit effective scale. It must read every one of the 512 rows.
#[test]
fn the_int8_router_matches_the_cpu_reference_at_512_experts() {
    const EXPERTS: usize = 512;
    const HIDDEN: usize = 3072;
    let mut context = MetalContext::new().expect("Metal device");
    let x = halfs(HIDDEN, 51, 1.5);
    let ([w, s, b], want) = int8_matrix(EXPERTS, &x, 52, 0.04);
    let (ones, _) = bf16s(HIDDEN, 0, 1.0, 0.0);
    let bufs = [&w, &s, &b, &half_bytes(&x), &ones].map(|v| buffer(&context, v));
    let out = context.new_output_buffer((EXPERTS * 4) as u64);
    let pass = context.begin_pass();
    encode_router_gemv_gemma4(
        &mut context,
        &pass,
        (&bufs[0], 0),
        (&bufs[1], 0),
        (&bufs[2], 0),
        (&bufs[3], 0),
        (&bufs[4], 0),
        (&out, 0),
        EXPERTS as u32,
        HIDDEN as u32,
    )
    .expect("router");
    pass.commit_and_wait_checked().expect("pass");
    for (e, (g, c)) in read_f32_buffer(&out, EXPERTS).iter().zip(&want).enumerate() {
        assert!((g - c).abs() <= 1e-3, "expert {e}: got {g} want {c}");
    }
}

/// The head stores FP32: closer to the reference than any half could be, and
/// rounding it to half gives the shared kernel's bits.
#[test]
fn the_fp32_head_keeps_what_the_half_gemv_rounds_away() {
    // Not a multiple of the eight rows per threadgroup.
    const ROWS: usize = 1003;
    const HIDDEN: usize = 3072;
    let mut context = MetalContext::new().expect("Metal device");
    let x = halfs(HIDDEN, 61, 4.0);
    let (planes, want) = int8_matrix(ROWS, &x, 62, 0.15);
    let w_buf = buffer(&context, &planes.concat());
    let w = Int8ResidentMatrix {
        buffer: &w_buf,
        weights_offset: 0,
        scales_offset: planes[0].len() as u64,
        biases_offset: (planes[0].len() + planes[1].len()) as u64,
        rows: ROWS,
        cols: HIDDEN,
    };
    let x_buf = buffer(&context, &half_bytes(&x));
    let full = context.new_output_buffer((ROWS * 4) as u64);
    let rounded = context.new_output_buffer((ROWS * 2) as u64);
    let pass = context.begin_pass();
    encode_dequant_int8_gemv_f32_resident(&mut context, &pass, &w, (&x_buf, 0), (&full, 0))
        .expect("head");
    encode_dequant_int8_gemv_resident(&mut context, &pass, &w, (&x_buf, 0), (&rounded, 0))
        .expect("half gemv");
    pass.commit_and_wait_checked().expect("pass");

    let (full, rounded) = (read_f32_buffer(&full, ROWS), read_halfs(&rounded, ROWS));
    let worst = |v: &[f32]| {
        v.iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    let (full_err, half_err) = (worst(&full), worst(&rounded));
    eprintln!("head worst error: fp32 {full_err:.3e}, half {half_err:.3e}");
    assert!(full_err <= 2e-4, "fp32 head error {full_err}");
    assert!(half_err > 10.0 * full_err, "half error {half_err}");
    for (f, r) in full.iter().zip(&rounded) {
        assert_eq!(f16::from_f32(*f).to_f32(), *r);
    }
}

/// Why the output head needs no FP32-input kernel. The reference runs its
/// streams in BF16, so `unemb_logits_in_fp32` casts a BF16 hidden state up.
/// Every BF16 value in FP16's normal range is exact in FP16, so a half `x`
/// loses nothing the reference still had.
#[test]
fn half_holds_every_bf16_hidden_state_in_its_normal_range() {
    let mut checked = 0;
    for bits in 0..=u16::MAX {
        let v = bf16_to_f32(bits);
        if v.is_finite() && (6.103_515_6e-5..=65504.0).contains(&v.abs()) {
            assert_eq!(f16::from_f32(v).to_f32(), v);
            checked += 1;
        }
    }
    // 30 binades of 128 values, both signs.
    assert_eq!(checked, 30 * 128 * 2);
}
