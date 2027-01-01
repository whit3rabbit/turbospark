//! Parity, on real Metal hardware, for `nemotron_h.metal`: the Mamba-2 mixer
//! against `turbospark_compute::mamba2` at the published shape, the gateless
//! experts against the CPU block decoders in every format, and the two places
//! a chunk could part from the token walk.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_compute::{
    bf16_to_f32, dequantize_iq4_nl, dequantize_q4_0, dequantize_q4_1, dequantize_q5_0,
    dequantize_q5_1, dequantize_q8_0, f32_to_bf16, mamba2_conv_step, mamba2_state_step,
    rms_norm_gated_group, Mamba2Dims,
};
use turbospark_gpu::{
    encode_gateless_expert_down, encode_gateless_expert_up, encode_gdp_gated_norm_strided,
    encode_mamba2_conv, encode_mamba2_state_step, encode_nemotron_h_moe_close,
    encode_nemotron_h_relu2, group_gateless_routes, read_buffer_f16, read_f32_buffer,
    write_buffer_bytes, GatelessExpertFormat, GatelessGroups, Mamba2Shape, MetalBuffer,
    MetalContext, MoeExpertOffsets, MoeGroupChunk, MoePrefillRoute, RoutedBlobsGroupedBuffer,
};

const SHAPE: Mamba2Shape = Mamba2Shape {
    num_heads: 64,
    head_dim: 64,
    state_size: 128,
    num_groups: 8,
    taps: 4,
};
const DIMS: Mamba2Dims = Mamba2Dims {
    num_heads: 64,
    head_dim: 64,
    state_size: 128,
    num_groups: 8,
};
const INNER: usize = 4096;
const CONV: usize = 6144;
const WIDE: usize = 10304;
const GROUP: usize = INNER / 8;
const EPS: f32 = 1e-5;
/// The flow's own (`families/nemotron_h/state.rs`).
const Y_SCALE: f32 = 1.0 / 16.0;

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

fn halfs(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn through_half(values: Vec<f32>) -> Vec<f32> {
    values.iter().map(|&v| f16::from_f32(v).to_f32()).collect()
}

fn bf16(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bits: Vec<u16> = values.iter().map(|&v| f32_to_bf16(v)).collect();
    (
        bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
        bits.iter().map(|&b| bf16_to_f32(b)).collect(),
    )
}

fn buffer(context: &MetalContext, bytes: &[u8]) -> MetalBuffer {
    let b = context.new_output_buffer(bytes.len() as u64);
    write_buffer_bytes(&b, 0, bytes);
    b
}

fn read_half_bits(b: &MetalBuffer, n: usize) -> Vec<u16> {
    read_buffer_f16(b, 0, n)
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], rel: f32, abs: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= abs + rel * w.abs(),
            "{what}[{i}]: {g} vs {w}"
        );
    }
}

/// One layer's parameters, as CPU values and GPU buffers.
struct Layer {
    w: (MetalBuffer, Vec<f32>),
    bias: (MetalBuffer, Vec<f32>),
    norm: (MetalBuffer, Vec<f32>),
    a_log: (MetalBuffer, Vec<f32>),
    d: (MetalBuffer, Vec<f32>),
    dt_bias: (MetalBuffer, Vec<f32>),
}

fn layer(context: &MetalContext) -> Layer {
    let narrow = |v: Vec<f32>| {
        let (bytes, values) = bf16(&v);
        (buffer(context, &bytes), values)
    };
    let wide = |v: Vec<f32>| (buffer(context, &floats(&v)), v);
    let offset = |v: Vec<f32>, by: f32| v.iter().map(|x| x + by).collect::<Vec<_>>();
    Layer {
        w: narrow(deterministic(1, CONV * 4, 0.6)),
        bias: narrow(deterministic(2, CONV, 0.7)),
        norm: narrow(offset(deterministic(3, INNER, 0.5), 1.0)),
        // Every head its own rate, step and skip, so a head index that is
        // off by one is off by more than the tolerance.
        a_log: wide(offset(deterministic(4, 64, 1.4), 1.4)),
        d: wide(offset(deterministic(5, 64, 1.0), 1.0)),
        dt_bias: wide(offset(deterministic(6, 64, 2.0), -3.0)),
    }
}

/// The mixer between its two projections, over `rows` rows at byte offset 0.
struct Mixer {
    tail: MetalBuffer,
    state: MetalBuffer,
    conv_out: MetalBuffer,
    y: MetalBuffer,
    out: MetalBuffer,
}

impl Mixer {
    fn new(context: &MetalContext, rows: usize, tail: &[f32], state: &[f32]) -> Self {
        let halfs_of = |n: usize| context.new_output_buffer((rows * n * 2) as u64);
        Self {
            tail: buffer(context, &halfs(tail)),
            state: buffer(context, &floats(state)),
            conv_out: halfs_of(CONV),
            y: halfs_of(INNER),
            out: halfs_of(INNER),
        }
    }

    /// Rows `first..first + rows` of `projected`, written to the same rows.
    fn run(
        &self,
        context: &mut MetalContext,
        l: &Layer,
        projected: &MetalBuffer,
        first: usize,
        rows: usize,
    ) {
        let row = |width: usize| (first * width * 2) as u64;
        let u = row(WIDE);
        let rows = rows as u32;
        let pass = context.begin_pass();
        encode_mamba2_conv(
            context,
            &pass,
            SHAPE,
            (&self.tail, 0),
            (projected, u + INNER as u64 * 2),
            (&l.w.0, 0),
            (&l.bias.0, 0),
            (&self.conv_out, row(CONV)),
            rows,
        )
        .expect("conv");
        encode_mamba2_state_step(
            context,
            &pass,
            SHAPE,
            (&self.conv_out, row(CONV)),
            (projected, u + (INNER + CONV) as u64 * 2),
            (&l.a_log.0, 0),
            (&l.d.0, 0),
            (&l.dt_bias.0, 0),
            (&self.state, 0),
            (&self.y, row(INNER)),
            Y_SCALE,
            rows,
        )
        .expect("state");
        encode_gdp_gated_norm_strided(
            context,
            &pass,
            (&self.y, row(INNER)),
            (projected, u, WIDE as u32),
            (&l.norm.0, 0),
            (&self.out, row(INNER)),
            INNER as u32,
            GROUP as u32,
            EPS * Y_SCALE * Y_SCALE,
            rows,
        )
        .expect("norm");
        pass.commit_and_wait();
    }
}

fn projected(rows: usize) -> Vec<f32> {
    through_half(deterministic(21, rows * WIDE, 2.0))
}

/// Six tokens from a nonzero tail and state, each stage held to the CPU
/// reference fed by the GPU's own previous stage.
#[test]
fn the_mixer_matches_the_reference_at_the_published_shape() {
    const ROWS: usize = 6;
    assert_eq!(SHAPE.in_proj_rows() as usize, WIDE);
    assert_eq!(DIMS.conv_channels(), CONV);
    let mut context = MetalContext::new().expect("Metal device");
    let l = layer(&context);
    let rows = projected(ROWS);
    let input = buffer(&context, &halfs(&rows));
    let mut tail = through_half(deterministic(31, 3 * CONV, 1.0));
    let mut state = deterministic(32, DIMS.state_len(), 0.5);
    let mixer = Mixer::new(&context, ROWS, &tail, &state);

    for (t, row) in rows.chunks(WIDE).enumerate() {
        mixer.run(&mut context, &l, &input, t, 1);
        let at = |b: &MetalBuffer, n: usize| -> Vec<f32> {
            read_buffer_f16(b, t * n * 2, n)
                .iter()
                .map(|v| v.to_f32())
                .collect()
        };
        let conv_in = &row[INNER..INNER + CONV];
        let want = mamba2_conv_step(&mut tail, conv_in, &l.w.1, &l.bias.1);
        let conv = at(&mixer.conv_out, CONV);
        assert_close(&conv, &want, 2e-3, 1e-5, &format!("row {t} conv"));

        let want = mamba2_state_step(
            &mut state,
            &conv,
            &row[INNER + CONV..],
            &l.a_log.1,
            &l.d.1,
            &l.dt_bias.1,
            DIMS,
        );
        let y: Vec<f32> = at(&mixer.y, INNER).iter().map(|v| v / Y_SCALE).collect();
        assert_close(&y, &want, 2e-3, 2e-3, &format!("row {t} y"));
        let got = read_f32_buffer(&mixer.state, DIMS.state_len());
        assert_close(&got, &state, 1e-4, 1e-5, &format!("row {t} state"));

        let want = rms_norm_gated_group(&y, &row[..INNER], &l.norm.1, GROUP, EPS);
        let out = at(&mixer.out, INNER);
        assert_close(&out, &want, 2e-3, 1e-4, &format!("row {t} out"));
    }
    let carried: Vec<f32> = read_buffer_f16(&mixer.tail, 0, 3 * CONV)
        .iter()
        .map(|v| v.to_f32())
        .collect();
    assert_eq!(carried, tail, "the conv tail holds the last three raw rows");
}

/// Any split of a chunk equals one dispatch per token, bit for bit, with the
/// carried tail and state. The splits cover a chunk shorter than the tail.
#[test]
fn a_chunk_equals_the_token_walk() {
    const ROWS: usize = 9;
    let mut context = MetalContext::new().expect("Metal device");
    let l = layer(&context);
    let input = buffer(&context, &halfs(&projected(ROWS)));
    let tail = through_half(deterministic(41, 3 * CONV, 1.0));
    let state = deterministic(42, DIMS.state_len(), 0.5);
    let mut run = |splits: &[usize]| {
        let m = Mixer::new(&context, ROWS, &tail, &state);
        let mut first = 0;
        for &rows in splits {
            m.run(&mut context, &l, &input, first, rows);
            first += rows;
        }
        assert_eq!(first, ROWS);
        let state: Vec<u32> = read_f32_buffer(&m.state, DIMS.state_len())
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (
            read_half_bits(&m.out, ROWS * INNER),
            read_half_bits(&m.tail, 3 * CONV),
            state,
        )
    };
    let walk = run(&[1; ROWS]);
    for splits in [&[9usize][..], &[2, 7], &[1, 5, 3]] {
        assert!(run(splits) == walk, "{splits:?} differs from the walk");
    }
}

// --- gateless experts -------------------------------------------------------

/// Five and seven affine groups: one four-group block plus a remainder each.
const D: usize = 320;
const F: usize = 448;

/// Random bytes, with a small finite half in front of every block.
fn blocks(seed: u64, rows: usize, cols: usize, bytes: usize, halves: usize) -> Vec<u8> {
    let n = rows * cols / 32;
    let noise = deterministic(seed, n * bytes, 128.0);
    let scales = deterministic(seed + 1, n * halves, 0.01);
    let mut out: Vec<u8> = noise.iter().map(|v| (*v as i32 + 128) as u8).collect();
    for b in 0..n {
        for k in 0..halves {
            let at = b * bytes + k * 2;
            out[at..at + 2].copy_from_slice(&f16::from_f32(scales[b * halves + k]).to_le_bytes());
        }
    }
    out
}

/// One projection's planes and its decoded matrix.
fn plane(
    format: GatelessExpertFormat,
    seed: u64,
    rows: usize,
    cols: usize,
) -> ([Vec<u8>; 3], Vec<f32>) {
    let n = rows * cols;
    let simple = |bytes: usize, halves: usize, decode: fn(&[u8], usize) -> Vec<f32>| {
        let raw = blocks(seed, rows, cols, bytes, halves);
        let w = decode(&raw, n);
        ([raw, Vec::new(), Vec::new()], w)
    };
    match format {
        GatelessExpertFormat::Q4_0 => simple(18, 1, dequantize_q4_0),
        GatelessExpertFormat::Q4_1 => simple(20, 2, dequantize_q4_1),
        GatelessExpertFormat::Q5_0 => simple(22, 1, dequantize_q5_0),
        GatelessExpertFormat::Q5_1 => simple(24, 2, dequantize_q5_1),
        GatelessExpertFormat::Q8_0 => simple(34, 1, dequantize_q8_0),
        GatelessExpertFormat::Iq4Nl => simple(18, 1, dequantize_iq4_nl),
        GatelessExpertFormat::Affine4 => {
            let codes: Vec<u8> = deterministic(seed, n / 2, 128.0)
                .iter()
                .map(|v| (*v as i32 + 128) as u8)
                .collect();
            let (sb, s) = bf16(&deterministic(seed + 1, n / 64, 0.02));
            let (bb, b) = bf16(&deterministic(seed + 2, n / 64, 0.1));
            let w = (0..n)
                .map(|i| {
                    let q = (codes[i / 2] >> (4 * (i % 2))) & 15;
                    f32::from(q) * s[i / 64] + b[i / 64]
                })
                .collect();
            ([codes, sb, bb], w)
        }
    }
}

struct Experts {
    blobs: Vec<MetalBuffer>,
    offsets: MoeExpertOffsets,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
}

fn experts(
    context: &MetalContext,
    up: GatelessExpertFormat,
    down: GatelessExpertFormat,
    n: usize,
) -> Experts {
    let mut e = Experts {
        blobs: Vec::new(),
        offsets: MoeExpertOffsets::default(),
        up: Vec::new(),
        down: Vec::new(),
    };
    for i in 0..n as u64 {
        let (up_planes, up_w) = plane(up, 100 + 10 * i, F, D);
        let (down_planes, down_w) = plane(down, 500 + 10 * i, D, F);
        let mut blob = vec![0u8; 8]; // a nonzero first offset
        let mut at = [0u32; 6];
        for (slot, bytes) in at.iter_mut().zip(up_planes.iter().chain(&down_planes)) {
            blob.resize(blob.len().next_multiple_of(4), 0);
            *slot = blob.len() as u32;
            blob.extend_from_slice(bytes);
        }
        e.offsets = MoeExpertOffsets {
            up_w: at[0],
            up_s: at[1],
            up_b: at[2],
            down_w: at[3],
            down_s: at[4],
            down_b: at[5],
            ..Default::default()
        };
        e.blobs.push(buffer(context, &blob));
        e.up.push(up_w);
        e.down.push(down_w);
    }
    e
}

/// Both phases for `routes`, as FP32 terms `[rows * top_k, D]`. `together`
/// groups the routes as prefill does; otherwise every route is its own pass.
fn terms(
    context: &mut MetalContext,
    e: &Experts,
    formats: (GatelessExpertFormat, GatelessExpertFormat),
    x: &MetalBuffer,
    route_w: &MetalBuffer,
    routes: &[MoePrefillRoute],
    top_k: u32,
    together: bool,
) -> Vec<f32> {
    let routed = RoutedBlobsGroupedBuffer::new(context, false).expect("argument buffer");
    let bound: Vec<(&MetalBuffer, u64)> = e.blobs.iter().map(|b| (b, 0)).collect();
    routed.bind(context, false, &bound).expect("bind");
    let out = context.new_output_buffer((routes.len() * D * 4) as u64);
    let acts = context.new_output_buffer((routes.len() * F * 4) as u64);
    let passes: Vec<&[MoePrefillRoute]> = if together {
        vec![routes]
    } else {
        routes.chunks(1).collect()
    };
    for routes in passes {
        let (chunks, pairs) = group_gateless_routes(routes, top_k);
        let chunk_buffer = buffer(context, &MoeGroupChunk::bytes(&chunks));
        let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
        let pair_buffer = buffer(context, &pair_bytes);
        let groups = GatelessGroups {
            routed: &routed,
            chunks: &chunks,
            chunk_buffer: (&chunk_buffer, 0),
            pairs: (&pair_buffer, 0),
            top_k,
        };
        let pass = context.begin_pass();
        for b in &e.blobs {
            pass.use_read_buffer(b);
        }
        let dims = (D as u32, F as u32);
        encode_gateless_expert_up(
            context,
            &pass,
            groups,
            formats.0,
            &e.offsets,
            (x, 0),
            (&acts, 0),
            dims,
        )
        .expect("up");
        encode_gateless_expert_down(
            context,
            &pass,
            groups,
            formats.1,
            &e.offsets,
            (&acts, 0),
            (route_w, 0),
            (&out, 0),
            dims,
        )
        .expect("down");
        pass.commit_and_wait();
    }
    read_f32_buffer(&out, routes.len() * D)
}

fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Every format on both sides, and the grouped widths against one pair at a
/// time. 23 rows of two experts out of three give chunks of several widths,
/// one of them past 16 pairs.
#[test]
fn gateless_experts_match_the_reference_in_every_format() {
    use GatelessExpertFormat::{Affine4, Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
    const ROWS: usize = 23;
    const TOP_K: usize = 2;
    let mut context = MetalContext::new().expect("Metal device");
    let x = through_half(deterministic(71, ROWS * D, 1.5));
    let x_buf = buffer(&context, &halfs(&x));
    let w: Vec<f32> = deterministic(72, ROWS * TOP_K, 1.0)
        .iter()
        .map(|v| v + 1.25)
        .collect();
    let w_buf = buffer(&context, &floats(&w));
    let routes: Vec<MoePrefillRoute> = (0..ROWS * TOP_K)
        .map(|pair| {
            let (row, rank) = (pair / TOP_K, pair % TOP_K);
            // Expert 0's five leftover pairs sit right before expert 1's
            // two, which run first: a spare place written by the wide
            // chunk lands on finished activations.
            let pick = if row < 21 { [2, 0] } else { [1, 2] };
            MoePrefillRoute {
                token: row as u32,
                rank: rank as u32,
                slot: pick[rank] as u32,
            }
        })
        .collect();

    for formats in [
        (Affine4, Affine4),
        (Q4_0, Q4_1),
        (Q5_0, Q8_0),
        (Q5_1, Q5_0),
        (Iq4Nl, Q4_0),
        (Q8_0, Iq4Nl),
        (Q4_1, Q5_1),
    ] {
        let e = experts(&context, formats.0, formats.1, 3);
        let mut run = |together| {
            terms(
                &mut context,
                &e,
                formats,
                &x_buf,
                &w_buf,
                &routes,
                TOP_K as u32,
                together,
            )
        };
        let grouped = run(true);
        for r in &routes {
            let pair = (r.token * TOP_K as u32 + r.rank) as usize;
            let row = &x[r.token as usize * D..][..D];
            let acts: Vec<f32> = matvec(&e.up[r.slot as usize], row)
                .iter()
                .map(|v| v.max(0.0).powi(2))
                .collect();
            let want: Vec<f32> = matvec(&e.down[r.slot as usize], &acts)
                .iter()
                .map(|v| v * w[pair])
                .collect();
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(scale > 1e-3, "{formats:?}: a fixture of zeros");
            assert_close(
                &grouped[pair * D..][..D],
                &want,
                1e-5,
                2e-5 * scale,
                &format!("{formats:?} pair {pair}"),
            );
        }
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(
            bits(grouped) == bits(run(false)),
            "{formats:?}: a grouped pair differs from a lone one"
        );
    }
}

/// A projection of 2000 squares to 4e6, far past FP16's 65504. The prescale
/// keeps it finite and the closing sum restores it; ranks add in order.
#[test]
fn the_shared_expert_scale_survives_fp16() {
    let mut context = MetalContext::new().expect("Metal device");
    let scale = 2f32.powi(-3);
    let act = buffer(&context, &halfs(&[2000.0, -5.0, 0.5, 0.0]));
    let pass = context.begin_pass();
    encode_nemotron_h_relu2(&mut context, &pass, (&act, 0), 4, scale).expect("relu2");
    pass.commit_and_wait();
    let got: Vec<f32> = read_buffer_f16(&act, 0, 4)
        .iter()
        .map(|v| v.to_f32())
        .collect();
    // 62500 rounds to the nearest half.
    assert_eq!(got, vec![62496.0, 0.0, 0.25 / 64.0, 0.0]);

    // Two rows, two channels, two ranks.
    let x = buffer(&context, &halfs(&[1.0, 2.0, 3.0, 4.0]));
    let terms = buffer(
        &context,
        &floats(&[10.0, 20.0, 100.0, 200.0, -1.0, -2.0, 0.5, 0.25]),
    );
    let shared = buffer(&context, &halfs(&[1.0, 0.0, 0.0, 2.0]));
    let pass = context.begin_pass();
    encode_nemotron_h_moe_close(
        &mut context,
        &pass,
        (&x, 0),
        (&terms, 0),
        (&shared, 0),
        2,
        2,
        64.0,
        2,
    )
    .expect("close");
    pass.commit_and_wait();
    let got: Vec<f32> = read_buffer_f16(&x, 0, 4)
        .iter()
        .map(|v| v.to_f32())
        .collect();
    assert_eq!(got, vec![175.0, 222.0, 2.5, 130.25]);
}
