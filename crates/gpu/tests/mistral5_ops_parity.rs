//! Parity tests, on real Metal hardware, for `mistral5.metal`
//! (`mistral_large5`'s wide residual read / double read / write and its
//! clamped squared ReLU) against `turbospark_compute::wide_residual`.
//! PORT-LOCAL kernels, so the CPU reference is the only contract.
//!
//! Shapes are the real checkpoint's: S = 3 streams of D = 3072.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_compute::{
    bf16_to_f32, crelu2, f32_to_bf16, wide_read_rms, wide_write, StreamDtype,
};
use turbospark_gpu::{
    encode_crelu2, encode_wide_init, encode_wide_read2_rms, encode_wide_read_rms,
    encode_wide_write, read_buffer_f16, read_f32_buffer, write_buffer_bytes, MetalBuffer,
    MetalContext, WideShape, WideStreamType,
};

const S: usize = 3;
const D: usize = 3072;
const ROWS: usize = 3;
const EPS: f32 = 1e-5;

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

fn buffer(context: &MetalContext, bytes: &[u8]) -> MetalBuffer {
    let b = context.new_output_buffer(bytes.len().max(4) as u64);
    write_buffer_bytes(&b, 0, bytes);
    b
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn half_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| f16::from_f32(*x).to_bits().to_le_bytes())
        .collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_halfs(b: &MetalBuffer, n: usize) -> Vec<f32> {
    read_buffer_f16(b, 0, n)
        .iter()
        .map(|x| x.to_f32())
        .collect()
}

fn round_to(io: StreamDtype, v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|x| io.round(x)).collect()
}

fn stream_bytes(io: StreamDtype, v: &[f32]) -> Vec<u8> {
    match io {
        StreamDtype::F16 => half_bytes(v),
        StreamDtype::F32 => f32_bytes(v),
    }
}

fn read_streams(io: StreamDtype, b: &MetalBuffer, n: usize) -> Vec<f32> {
    match io {
        StreamDtype::F16 => read_halfs(b, n),
        StreamDtype::F32 => read_f32_buffer(b, n),
    }
}

fn wide(io: StreamDtype) -> WideShape {
    WideShape {
        num_streams: S as u32,
        hidden: D as u32,
        stream_type: match io {
            StreamDtype::F16 => WideStreamType::F16,
            StreamDtype::F32 => WideStreamType::F32,
        },
    }
}

/// Streams with a different scale per stream and per row (so a kernel that
/// mixed the wrong stream, or read one row's streams for another, moves the
/// norm), and up to ~200 in magnitude, as residual streams grow.
fn streams(seed: u64) -> Vec<f32> {
    let mut v = deterministic(seed, ROWS * S * D, 1.0);
    for (i, x) in v.iter_mut().enumerate() {
        let s = (i / D) % S;
        let r = i / (S * D);
        *x *= [200.0, 3.0, 40.0][s] * (1.0 + r as f32);
    }
    v
}

fn weight(seed: u64) -> (Vec<u16>, Vec<f32>) {
    let bits: Vec<u16> = deterministic(seed, D, 0.5)
        .into_iter()
        .map(|v| f32_to_bf16(1.0 + v))
        .collect();
    let f = bits.iter().map(|&b| bf16_to_f32(b)).collect();
    (bits, f)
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

/// Logits that give each stream a clearly different factor, so a dropped or
/// misweighted stream changes the mix.
const LOGIT1: [f32; S] = [-2.5, 0.7, 1.9];
const LOGIT2: [f32; S] = [1.2, -0.4, -3.0];

/// Every stream of every row starts as that row of `x`, exactly, in both
/// stream types, at an offset input.
#[test]
fn wide_init_copies_each_row_into_every_stream() {
    let mut context = MetalContext::new().expect("Metal device");
    let x = deterministic(11, (ROWS + 1) * D, 40.0);
    let x_buf = buffer(&context, &half_bytes(&x));
    let rows: Vec<f32> = x[D..].iter().map(|v| f16::from_f32(*v).to_f32()).collect();
    let want: Vec<f32> = rows.chunks(D).flat_map(|row| row.repeat(S)).collect();
    for io in [StreamDtype::F16, StreamDtype::F32] {
        let out = context.new_output_buffer((ROWS * S * D * 4) as u64);
        let pass = context.begin_pass();
        encode_wide_init(
            &mut context,
            &pass,
            wide(io),
            (&x_buf, (D * 2) as u64),
            (&out, 0),
            ROWS as u32,
        )
        .expect("init");
        pass.commit_and_wait();
        let got = match io {
            StreamDtype::F16 => read_halfs(&out, ROWS * S * D),
            StreamDtype::F32 => read_f32_buffer(&out, ROWS * S * D),
        };
        assert_eq!(got, want, "{io:?}");
    }
}

#[test]
fn wide_read_matches_cpu_reference() {
    let mut context = MetalContext::new().expect("Metal device");
    for io in [StreamDtype::F16, StreamDtype::F32] {
        let st = round_to(io, streams(1));
        let (w_bits, w) = weight(2);
        let s_buf = buffer(&context, &stream_bytes(io, &st));
        let l_buf = buffer(&context, &f32_bytes(&LOGIT1));
        let w_buf = buffer(&context, &u16_bytes(&w_bits));
        let out = context.new_output_buffer((ROWS * D * 2) as u64);
        let pass = context.begin_pass();
        encode_wide_read_rms(
            &mut context,
            &pass,
            wide(io),
            (&s_buf, 0),
            (&l_buf, 0),
            (&w_buf, 0),
            (&out, 0),
            EPS,
            ROWS as u32,
        )
        .expect("read");
        pass.commit_and_wait();
        let want = wide_read_rms(&st, S, &LOGIT1, &w, EPS, io);
        assert_close(
            &read_halfs(&out, ROWS * D),
            &want,
            2e-3,
            1e-3,
            &format!("read {io:?}"),
        );
    }
}

/// The fused double read equals two single reads BIT FOR BIT (the runtime
/// may pick either), and each output matches its own logits and weight.
#[test]
fn wide_read2_equals_two_reads_bit_for_bit() {
    let mut context = MetalContext::new().expect("Metal device");
    for io in [StreamDtype::F16, StreamDtype::F32] {
        let st = round_to(io, streams(3));
        let (w1_bits, w1) = weight(4);
        let (w2_bits, w2) = weight(5);
        let s_buf = buffer(&context, &stream_bytes(io, &st));
        let l1 = buffer(&context, &f32_bytes(&LOGIT1));
        let l2 = buffer(&context, &f32_bytes(&LOGIT2));
        let w1_buf = buffer(&context, &u16_bytes(&w1_bits));
        let w2_buf = buffer(&context, &u16_bytes(&w2_bits));
        let bytes = (ROWS * D * 2) as u64;
        let (f1, f2) = (
            context.new_output_buffer(bytes),
            context.new_output_buffer(bytes),
        );
        let (s1, s2) = (
            context.new_output_buffer(bytes),
            context.new_output_buffer(bytes),
        );
        let pass = context.begin_pass();
        encode_wide_read2_rms(
            &mut context,
            &pass,
            wide(io),
            (&s_buf, 0),
            (&l1, 0),
            (&w1_buf, 0),
            (&f1, 0),
            (&l2, 0),
            (&w2_buf, 0),
            (&f2, 0),
            EPS,
            ROWS as u32,
        )
        .expect("read2");
        for (l, w, o) in [(&l1, &w1_buf, &s1), (&l2, &w2_buf, &s2)] {
            encode_wide_read_rms(
                &mut context,
                &pass,
                wide(io),
                (&s_buf, 0),
                (l, 0),
                (w, 0),
                (o, 0),
                EPS,
                ROWS as u32,
            )
            .expect("read");
        }
        pass.commit_and_wait();
        let bits = |b: &MetalBuffer| -> Vec<u16> {
            read_buffer_f16(b, 0, ROWS * D)
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(bits(&f1), bits(&s1), "{io:?}: first read");
        assert_eq!(bits(&f2), bits(&s2), "{io:?}: second read");
        let want1 = wide_read_rms(&st, S, &LOGIT1, &w1, EPS, io);
        let want2 = wide_read_rms(&st, S, &LOGIT2, &w2, EPS, io);
        assert_close(
            &read_halfs(&f1, ROWS * D),
            &want1,
            2e-3,
            1e-3,
            "read2 first",
        );
        assert_close(
            &read_halfs(&f2, ROWS * D),
            &want2,
            2e-3,
            1e-3,
            "read2 second",
        );
    }
}

#[test]
fn wide_write_matches_cpu_reference() {
    let mut context = MetalContext::new().expect("Metal device");
    let write_logit = [0.3f32, -1.7, 2.2];
    let retention_logit = [-3.0f32, 0.5, 4.0];
    let max_forget = 0.1f32;
    for io in [StreamDtype::F16, StreamDtype::F32] {
        let st = round_to(io, streams(6));
        let update: Vec<f32> = deterministic(7, ROWS * D, 30.0)
            .into_iter()
            .map(|v| f16::from_f32(v).to_f32())
            .collect();
        let s_buf = buffer(&context, &stream_bytes(io, &st));
        let u_buf = buffer(&context, &half_bytes(&update));
        let wl = buffer(&context, &f32_bytes(&write_logit));
        let rl = buffer(&context, &f32_bytes(&retention_logit));
        let pass = context.begin_pass();
        encode_wide_write(
            &mut context,
            &pass,
            wide(io),
            (&s_buf, 0),
            (&u_buf, 0),
            (&wl, 0),
            (&rl, 0),
            max_forget,
            ROWS as u32,
        )
        .expect("write");
        pass.commit_and_wait();
        let mut want = st.clone();
        wide_write(
            &mut want,
            S,
            D,
            &update,
            &write_logit,
            &retention_logit,
            max_forget,
            io,
        );
        let (rel, abs) = match io {
            StreamDtype::F16 => (1e-3, 1e-3),
            StreamDtype::F32 => (1e-6, 1e-5),
        };
        assert_close(
            &read_streams(io, &s_buf, ROWS * S * D),
            &want,
            rel,
            abs,
            &format!("write {io:?}"),
        );
    }
}

/// Across the FP16 range: saturation at +-65504, the clamp boundary, the
/// sign change, subnormals and signed zero. Exact up to one half ulp of the
/// square (tanh is the only transcendental).
#[test]
fn crelu2_matches_cpu_reference_across_the_range() {
    let mut context = MetalContext::new().expect("Metal device");
    let mut x: Vec<f32> = vec![
        65504.0, -65504.0, 1000.0, -1000.0, 16.0, -16.0, 8.0, 1.0, 0.5, 1e-3, 6e-8, 0.0, -0.0,
        -1e-3, -0.5, -8.0,
    ];
    x.extend(deterministic(9, 4096, 40.0));
    let x: Vec<f32> = x.into_iter().map(|v| f16::from_f32(v).to_f32()).collect();
    for clamp in [16.0f32, 4.0] {
        let in_buf = buffer(&context, &half_bytes(&x));
        let out = context.new_output_buffer((x.len() * 2) as u64);
        let pass = context.begin_pass();
        encode_crelu2(
            &mut context,
            &pass,
            (&in_buf, 0),
            (&out, 0),
            x.len() as u32,
            clamp,
        )
        .expect("crelu2");
        pass.commit_and_wait();
        let got = read_halfs(&out, x.len());
        let want: Vec<f32> = x.iter().map(|&v| crelu2(v, clamp)).collect();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "clamp {clamp}: non-finite"
        );
        assert_eq!(got[0], clamp * clamp, "clamp {clamp}: saturation");
        assert_eq!(got[1], 0.0, "clamp {clamp}: negative saturation");
        assert_close(&got, &want, 2e-3, 1e-6, &format!("crelu2 clamp {clamp}"));
    }
}

/// The read rounds the mix to the stream type BEFORE the norm. That rounding
/// is under `wide_read_matches_cpu_reference`'s tolerance, so this fixture
/// is built to see it: one FP16 stream (the mix is then a single product,
/// the same f32 on both sides), a factor no half can hold, and a weight of
/// 1.5 so the double rounding (mix, then output) lands on a different half
/// than one rounding does for a large share of elements. The kernel must
/// agree with the rounded reference almost everywhere, and the fixture must
/// separate it from the unrounded one.
#[test]
fn wide_read_rounds_the_mix_to_the_stream_type() {
    let mut context = MetalContext::new().expect("Metal device");
    let io = StreamDtype::F16;
    let rows = 2usize;
    let st: Vec<f32> = deterministic(31, rows * D, 4.0)
        .into_iter()
        .map(|v| f16::from_f32(v).to_f32())
        .collect();
    let logit = [0.37f32];
    let w_bits = vec![f32_to_bf16(1.5); D];
    let w = vec![1.5f32; D];
    let shape = WideShape {
        num_streams: 1,
        hidden: D as u32,
        stream_type: WideStreamType::F16,
    };
    let s_buf = buffer(&context, &half_bytes(&st));
    let l_buf = buffer(&context, &f32_bytes(&logit));
    let w_buf = buffer(&context, &u16_bytes(&w_bits));
    let out = context.new_output_buffer((rows * D * 2) as u64);
    let pass = context.begin_pass();
    encode_wide_read_rms(
        &mut context,
        &pass,
        shape,
        (&s_buf, 0),
        (&l_buf, 0),
        (&w_buf, 0),
        (&out, 0),
        EPS,
        rows as u32,
    )
    .expect("read");
    pass.commit_and_wait();
    let got = read_halfs(&out, rows * D);
    let rounded = wide_read_rms(&st, 1, &logit, &w, EPS, io);
    let unrounded = wide_read_rms(&st, 1, &logit, &w, EPS, StreamDtype::F32);
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let n = rows * D;
    assert!(
        differ(&rounded, &unrounded) > n / 10,
        "fixture must separate the rounded mix from the unrounded one ({} of {n})",
        differ(&rounded, &unrounded)
    );
    assert!(
        differ(&got, &rounded) < n / 50,
        "kernel disagrees with the rounded-mix reference on {} of {n}",
        differ(&got, &rounded)
    );
}
