//! Parity tests, on real Metal hardware, for `gdp.metal` (`mistral_large5`'s
//! gated DeltaProduct) against `turbospark_compute::gdp`. PORT-LOCAL
//! kernels, so the CPU reference is the only contract; the H = 1 case is
//! also pinned BIT FOR BIT to GDN's `gdn_delta_step_decode` /
//! `gdn_delta_step_prefill`, which are what GDP degenerates to with one
//! Householder step.
//!
//! Shapes are the real checkpoint's: 24 heads, Dk 128, Dv 64, H 3.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_compute::{
    bf16_to_f32, f32_to_bf16, gdp_delta_step, gdp_gates, gdp_qk_l2_norm, rms_norm_gated_group,
    silu, GdpDims,
};
use turbospark_gpu::{
    encode_gdn_delta_decode, encode_gdn_delta_prefill, encode_gdp_delta_step,
    encode_gdp_gated_norm, encode_gdp_qk_l2_norm, read_buffer_f16, read_f32_buffer,
    write_buffer_bytes, GdnShape, GdpShape, MetalBuffer, MetalContext,
};

const HEADS: usize = 24;
const DK: usize = 128;
const DV: usize = 64;

fn dims(householder: usize) -> GdpDims {
    GdpDims {
        num_heads: HEADS,
        key_head_dim: DK,
        value_head_dim: DV,
        householder,
    }
}

fn shape(householder: usize) -> GdpShape {
    GdpShape {
        num_heads: HEADS as u32,
        key_head_dim: DK as u32,
        value_head_dim: DV as u32,
        householder: householder as u32,
    }
}

fn deterministic(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state % 20_000) as f32 / 10_000.0) - 1.0) * scale
        })
        .collect()
}

/// FP16 activations: the GPU reads the halfs, the reference their exact
/// values.
fn halfs(seed: u64, n: usize, scale: f32) -> (Vec<f16>, Vec<f32>) {
    let h: Vec<f16> = deterministic(seed, n, scale)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let f = h.iter().map(|x| x.to_f32()).collect();
    (h, f)
}

/// Values exactly representable in BF16, so GDN (BF16 A_log/dt_bias) and
/// GDP (FP32) read the same numbers.
fn bf16_exact(seed: u64, n: usize, scale: f32, center: f32) -> (Vec<u16>, Vec<f32>) {
    let bits: Vec<u16> = deterministic(seed, n, scale)
        .into_iter()
        .map(|v| f32_to_bf16(center + v))
        .collect();
    let f = bits.iter().map(|&b| bf16_to_f32(b)).collect();
    (bits, f)
}

fn half_bytes(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn buffer(context: &MetalContext, bytes: &[u8]) -> MetalBuffer {
    let b = context.new_output_buffer(bytes.len() as u64);
    write_buffer_bytes(&b, 0, bytes);
    b
}

fn read_halfs(b: &MetalBuffer, n: usize) -> Vec<f16> {
    read_buffer_f16(b, 0, n)
}

/// Per-token GDP inputs: a conv_out row whose q/k slices already look
/// L2-normed (so the GDN comparison needs no norm), plus the decay/beta row.
struct Token {
    conv: Vec<f16>,
    gates: Vec<f16>,
}

fn token(seed: u64, householder: usize) -> Token {
    let d = dims(householder);
    let (mut conv, _) = halfs(seed, d.qkv_dim(), 1.0);
    // q/k entries ~ 1/sqrt(Dk) like normed vectors; v stays O(1).
    let qk = HEADS * DK * (1 + householder);
    for x in &mut conv[..qk] {
        *x = f16::from_f32(x.to_f32() * 0.09);
    }
    let (gates, _) = halfs(seed + 99, d.gate_dim(), 2.0);
    Token { conv, gates }
}

/// GDN with one key head per value head is GDP at H = 1: same conv_out
/// layout, `[a | b]` is `decay_beta`. Every y and the state must match BIT
/// FOR BIT across a decode chain, and the prefill form likewise.
#[test]
fn gdp_h1_equals_gdn_delta_step_bit_for_bit() {
    let mut context = MetalContext::new().expect("Metal device");
    let gdn = GdnShape {
        num_k_heads: HEADS as u32,
        num_v_heads: HEADS as u32,
        key_head_dim: DK as u32,
        value_head_dim: DV as u32,
        conv_kernel_size: 4,
    };
    let gdp = shape(1);
    assert_eq!(gdn.qkv_dim(), gdp.qkv_dim());

    let (a_log_bits, a_log) = bf16_exact(7, HEADS, 1.0, 0.0);
    let (dt_bits, dt_bias) = bf16_exact(8, HEADS, 0.5, 0.0);
    let gdn_a_log = buffer(&context, &u16_bytes(&a_log_bits));
    let gdn_dt = buffer(&context, &u16_bytes(&dt_bits));
    let gdp_a_log = buffer(&context, &f32_bytes(&a_log));
    let gdp_dt = buffer(&context, &f32_bytes(&dt_bias));

    // A nonzero starting state, shared.
    let start = deterministic(11, HEADS * DV * DK, 0.5);
    let gdn_state = buffer(&context, &f32_bytes(&start));
    let gdp_state = buffer(&context, &f32_bytes(&start));
    let vd = HEADS * DV;
    let gdn_y = context.new_output_buffer((vd * 2) as u64);
    let gdp_y = context.new_output_buffer((vd * 2) as u64);

    for step in 0..6u64 {
        let t = token(100 + step, 1);
        let conv = buffer(&context, &half_bytes(&t.conv));
        let a = buffer(&context, &half_bytes(&t.gates[..HEADS]));
        let b = buffer(&context, &half_bytes(&t.gates[HEADS..]));
        let gates = buffer(&context, &half_bytes(&t.gates));

        let pass = context.begin_pass();
        encode_gdn_delta_decode(
            &mut context,
            &pass,
            gdn,
            (&conv, 0),
            (&a, 0),
            (&b, 0),
            (&gdn_a_log, 0),
            (&gdn_dt, 0),
            &gdn_state,
            (&gdn_y, 0),
        )
        .expect("gdn");
        encode_gdp_delta_step(
            &mut context,
            &pass,
            gdp,
            (&conv, 0),
            (&gates, 0),
            (&gdp_a_log, 0),
            (&gdp_dt, 0),
            (&gdp_state, 0),
            (&gdp_y, 0),
            1,
        )
        .expect("gdp");
        pass.commit_and_wait();

        let want: Vec<u16> = read_halfs(&gdn_y, vd).iter().map(|x| x.to_bits()).collect();
        let got: Vec<u16> = read_halfs(&gdp_y, vd).iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, want, "step {step}: y bits");
        let ws: Vec<u32> = read_f32_buffer(&gdn_state, HEADS * DV * DK)
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let gs: Vec<u32> = read_f32_buffer(&gdp_state, HEADS * DV * DK)
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(gs, ws, "step {step}: state bits");
        // The chain is not trivially static: the state moved.
        assert!(gs.iter().zip(&start).any(|(g, s)| *g != s.to_bits()));
    }

    // Prefill form: seven rows in one dispatch each side.
    const ROWS: usize = 7;
    let tokens: Vec<Token> = (0..ROWS as u64).map(|r| token(500 + r, 1)).collect();
    let conv: Vec<f16> = tokens.iter().flat_map(|t| t.conv.clone()).collect();
    let a: Vec<f16> = tokens
        .iter()
        .flat_map(|t| t.gates[..HEADS].to_vec())
        .collect();
    let b: Vec<f16> = tokens
        .iter()
        .flat_map(|t| t.gates[HEADS..].to_vec())
        .collect();
    let gates: Vec<f16> = tokens.iter().flat_map(|t| t.gates.clone()).collect();
    let conv = buffer(&context, &half_bytes(&conv));
    let a = buffer(&context, &half_bytes(&a));
    let b = buffer(&context, &half_bytes(&b));
    let gates = buffer(&context, &half_bytes(&gates));
    let gdn_y = context.new_output_buffer((ROWS * vd * 2) as u64);
    let gdp_y = context.new_output_buffer((ROWS * vd * 2) as u64);
    let pass = context.begin_pass();
    encode_gdn_delta_prefill(
        &mut context,
        &pass,
        gdn,
        (&conv, 0),
        (&a, 0),
        (&b, 0),
        (&gdn_a_log, 0),
        (&gdn_dt, 0),
        &gdn_state,
        (&gdn_y, 0),
        ROWS as u32,
    )
    .expect("gdn prefill");
    encode_gdp_delta_step(
        &mut context,
        &pass,
        gdp,
        (&conv, 0),
        (&gates, 0),
        (&gdp_a_log, 0),
        (&gdp_dt, 0),
        (&gdp_state, 0),
        (&gdp_y, 0),
        ROWS as u32,
    )
    .expect("gdp prefill");
    pass.commit_and_wait();
    let want: Vec<u16> = read_halfs(&gdn_y, ROWS * vd)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let got: Vec<u16> = read_halfs(&gdp_y, ROWS * vd)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(got, want, "prefill y bits");
    let ws: Vec<u32> = read_f32_buffer(&gdn_state, HEADS * DV * DK)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let gs: Vec<u32> = read_f32_buffer(&gdp_state, HEADS * DV * DK)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(gs, ws, "prefill state bits");
}

fn assert_close(got: &[f32], want: &[f32], rel: f32, abs: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = (w.abs() * rel).max(abs);
        assert!(
            (g - w).abs() <= tol,
            "{what} element {i}: got {g}, want {w}"
        );
    }
}

struct Layer {
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log_buf: MetalBuffer,
    dt_buf: MetalBuffer,
}

fn layer(context: &MetalContext) -> Layer {
    // A_log in [-0.5, 1.5]: decays from mild to strong, as trained ones are.
    let a_log = deterministic(21, HEADS, 1.0)
        .iter()
        .map(|v| 0.5 + v)
        .collect::<Vec<_>>();
    let dt_bias = deterministic(22, HEADS, 1.0);
    Layer {
        a_log_buf: buffer(context, &f32_bytes(&a_log)),
        dt_buf: buffer(context, &f32_bytes(&dt_bias)),
        a_log,
        dt_bias,
    }
}

/// Raw (un-normed) conv_out rows, O(1) everywhere, like the conv + SiLU
/// output the norm sees.
fn raw_rows(seed: u64, rows: usize, householder: usize) -> (Vec<f16>, Vec<f16>) {
    let d = dims(householder);
    let (conv, _) = halfs(seed, rows * d.qkv_dim(), 1.5);
    let (gates, _) = halfs(seed + 7, rows * d.gate_dim(), 2.0);
    (conv, gates)
}

/// The full GPU step (L2 norm + delta) at H = 3 against the CPU reference
/// over a decode chain. The norm output is compared with the reference's,
/// then the reference recurrence runs on the GPU's normed halfs, so the
/// state comparison isolates the recurrence.
#[test]
fn gdp_h3_matches_cpu_reference_over_a_decode_chain() {
    let mut context = MetalContext::new().expect("Metal device");
    const H: usize = 3;
    let d = dims(H);
    let s = shape(H);
    let l = layer(&context);
    let state = buffer(&context, &vec![0u8; d.state_len() * 4]);
    let y = context.new_output_buffer((d.value_dim() * 2) as u64);
    let mut ref_state = vec![0.0f32; d.state_len()];

    for step in 0..8u64 {
        let (conv, gates) = raw_rows(300 + step, 1, H);
        let conv_buf = buffer(&context, &half_bytes(&conv));
        let gates_buf = buffer(&context, &half_bytes(&gates));
        let pass = context.begin_pass();
        encode_gdp_qk_l2_norm(&mut context, &pass, s, (&conv_buf, 0), 1).expect("norm");
        encode_gdp_delta_step(
            &mut context,
            &pass,
            s,
            (&conv_buf, 0),
            (&gates_buf, 0),
            (&l.a_log_buf, 0),
            (&l.dt_buf, 0),
            (&state, 0),
            (&y, 0),
            1,
        )
        .expect("delta");
        pass.commit_and_wait();

        let gpu_normed: Vec<f32> = read_halfs(&conv_buf, d.qkv_dim())
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let mut ref_normed: Vec<f32> = conv.iter().map(|x| x.to_f32()).collect();
        gdp_qk_l2_norm(&mut ref_normed, d);
        // One half ulp at these magnitudes (|x| <= ~0.3) is under 2.5e-4.
        assert_close(&gpu_normed, &ref_normed, 1e-3, 2.5e-4, "normed q/k");

        let gate_f: Vec<f32> = gates.iter().map(|x| x.to_f32()).collect();
        let (g, beta) = gdp_gates(&gate_f, &l.a_log, &l.dt_bias, d);
        let want = gdp_delta_step(&mut ref_state, &gpu_normed, &g, &beta, d);
        let got: Vec<f32> = read_halfs(&y, d.value_dim())
            .iter()
            .map(|x| x.to_f32())
            .collect();
        assert_close(&got, &want, 4e-3, 1e-3, &format!("step {step} y"));
        let got_state = read_f32_buffer(&state, d.state_len());
        assert_close(
            &got_state,
            &ref_state,
            1e-4,
            2e-5,
            &format!("step {step} state"),
        );
    }
    // The fixture exercised the state: it is far from zero after the chain.
    assert!(ref_state.iter().map(|v| v.abs()).fold(0.0, f32::max) > 0.1);
}

/// One dispatch over seven rows equals seven one-row dispatches, bit for
/// bit, for the norm, every row's y, and the carried state.
#[test]
fn gdp_chunk_equals_n_steps() {
    let mut context = MetalContext::new().expect("Metal device");
    const H: usize = 3;
    const ROWS: usize = 7;
    let d = dims(H);
    let s = shape(H);
    let l = layer(&context);
    let start = deterministic(41, d.state_len(), 0.3);
    let (conv, gates) = raw_rows(900, ROWS, H);
    let (c, gw, vd) = (d.qkv_dim(), d.gate_dim(), d.value_dim());

    // Chunked.
    let chunk_state = buffer(&context, &f32_bytes(&start));
    let chunk_conv = buffer(&context, &half_bytes(&conv));
    let chunk_gates = buffer(&context, &half_bytes(&gates));
    let chunk_y = context.new_output_buffer((ROWS * vd * 2) as u64);
    let pass = context.begin_pass();
    encode_gdp_qk_l2_norm(&mut context, &pass, s, (&chunk_conv, 0), ROWS as u32).expect("norm");
    encode_gdp_delta_step(
        &mut context,
        &pass,
        s,
        (&chunk_conv, 0),
        (&chunk_gates, 0),
        (&l.a_log_buf, 0),
        (&l.dt_buf, 0),
        (&chunk_state, 0),
        (&chunk_y, 0),
        ROWS as u32,
    )
    .expect("delta");
    pass.commit_and_wait();

    // Stepped, one row per dispatch through offsets into the same layout.
    let step_state = buffer(&context, &f32_bytes(&start));
    let step_conv = buffer(&context, &half_bytes(&conv));
    let step_gates = buffer(&context, &half_bytes(&gates));
    let step_y = context.new_output_buffer((ROWS * vd * 2) as u64);
    for r in 0..ROWS {
        let pass = context.begin_pass();
        let conv_at = (r * c * 2) as u64;
        encode_gdp_qk_l2_norm(&mut context, &pass, s, (&step_conv, conv_at), 1).expect("norm");
        encode_gdp_delta_step(
            &mut context,
            &pass,
            s,
            (&step_conv, conv_at),
            (&step_gates, (r * gw * 2) as u64),
            (&l.a_log_buf, 0),
            (&l.dt_buf, 0),
            (&step_state, 0),
            (&step_y, (r * vd * 2) as u64),
            1,
        )
        .expect("delta");
        pass.commit_and_wait();
    }

    let bits16 = |b: &MetalBuffer, n: usize| -> Vec<u16> {
        read_halfs(b, n).iter().map(|x| x.to_bits()).collect()
    };
    let bits32 = |b: &MetalBuffer, n: usize| -> Vec<u32> {
        read_f32_buffer(b, n).iter().map(|x| x.to_bits()).collect()
    };
    assert_eq!(
        bits16(&chunk_conv, ROWS * c),
        bits16(&step_conv, ROWS * c),
        "normed rows"
    );
    assert_eq!(
        bits16(&chunk_y, ROWS * vd),
        bits16(&step_y, ROWS * vd),
        "y rows"
    );
    assert_eq!(
        bits32(&chunk_state, d.state_len()),
        bits32(&step_state, d.state_len()),
        "carried state"
    );
}

/// `rms_norm_gated_group` at the real width (Hv * Dv = 1536, group 64),
/// three rows, with a weight that differs across groups (the checkpoint's
/// `o_norm.weight` is [1536], so a kernel indexing `w[i % 64]` must fail).
/// The fixture is checked to separate the Mamba2 order from Qwen's
/// `rms(x) * w * silu(gate)` by far more than the tolerance, so a kernel
/// with the order swapped cannot pass.
#[test]
fn gdp_gated_norm_matches_mamba2_order() {
    let mut context = MetalContext::new().expect("Metal device");
    const ROWS: usize = 3;
    const GROUP: usize = 64;
    let width = HEADS * DV;
    let eps = 1e-5f32;
    let (x, xf) = halfs(61, ROWS * width, 3.0);
    let (gate, gf) = halfs(62, ROWS * width, 4.0);
    let (w_bits, w) = bf16_exact(63, width, 0.6, 1.0);
    let x_buf = buffer(&context, &half_bytes(&x));
    let g_buf = buffer(&context, &half_bytes(&gate));
    let w_buf = buffer(&context, &u16_bytes(&w_bits));
    let out = context.new_output_buffer((ROWS * width * 2) as u64);

    let pass = context.begin_pass();
    encode_gdp_gated_norm(
        &mut context,
        &pass,
        (&x_buf, 0),
        (&g_buf, 0),
        (&w_buf, 0),
        (&out, 0),
        width as u32,
        GROUP as u32,
        eps,
        ROWS as u32,
    )
    .expect("gated norm");
    pass.commit_and_wait();
    let got: Vec<f32> = read_halfs(&out, ROWS * width)
        .iter()
        .map(|v| v.to_f32())
        .collect();

    let mut want = Vec::new();
    let mut qwen = Vec::new();
    for r in 0..ROWS {
        let row = r * width..(r + 1) * width;
        want.extend(rms_norm_gated_group(
            &xf[row.clone()],
            &gf[row.clone()],
            &w,
            GROUP,
            eps,
        ));
        for (gi, chunk) in xf[row.clone()].chunks(GROUP).enumerate() {
            let ms = chunk.iter().map(|v| v * v).sum::<f32>() / GROUP as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (i, &v) in chunk.iter().enumerate() {
                let at = gi * GROUP + i;
                qwen.push(v * inv * w[at] * silu(gf[r * width + at]));
            }
        }
    }
    assert_close(&got, &want, 4e-3, 2e-3, "gated norm");
    let separated = want
        .iter()
        .zip(&qwen)
        .filter(|(a, b)| (*a - *b).abs() > 0.1 + a.abs() * 0.05)
        .count();
    assert!(
        separated > want.len() / 4,
        "fixture must separate the two norm orders ({separated} of {})",
        want.len()
    );
}
