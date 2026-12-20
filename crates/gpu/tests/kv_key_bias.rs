//! Qwen2's split K bias (`model_io::splits_key_bias`) on the GPU: the score
//! term the decode kernel adds back, against
//! `turbospark_compute::kv_quant_attention`, and the angle rows it reads.
#![cfg(target_os = "macos")]

use half::f16;
use model_io::KvQuant;
use turbospark_compute::kv_quant::{quantize_row, QuantizedRow, KEY_SEED, VALUE_SEED};
use turbospark_compute::kv_quant_attention::{causal_attention_tq_with_offsets, TqTables};
use turbospark_gpu::{
    encode_attention_decode_tq_key_bias, KvCacheManager, KvQuantTables, MetalContext,
    TqAttentionScratch, TqKeyBias,
};

/// Independent pseudo-random values in `[-1, 1)`, as `attention_tq_parity.rs`.
fn unit(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64)
        .wrapping_add(salt)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

struct Fixture {
    q: Vec<f32>,
    k_rows: Vec<QuantizedRow>,
    v_rows: Vec<QuantizedRow>,
    k_tables_cpu: TqTables,
    v_tables_cpu: TqTables,
}

fn build_fixture(
    dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    k_bits: u8,
    v_bits: u8,
) -> Fixture {
    let k_tables_cpu = TqTables::new(dim, k_bits, KEY_SEED);
    let v_tables_cpu = TqTables::new(dim, v_bits, VALUE_SEED);

    let q: Vec<f32> = (0..num_q_heads * dim).map(|i| unit(i, 1)).collect();

    let mut k_rows = Vec::with_capacity(seq_len * num_kv_heads);
    let mut v_rows = Vec::with_capacity(seq_len * num_kv_heads);
    for p in 0..seq_len {
        for h in 0..num_kv_heads {
            let base = (p * num_kv_heads + h) * dim;
            let k_row: Vec<f32> = (0..dim).map(|d| unit(base + d, 2) * 3.0).collect();
            let v_row: Vec<f32> = (0..dim).map(|d| unit(base + d, 3)).collect();
            k_rows.push(quantize_row(
                &k_row,
                &k_tables_cpu.signs,
                &k_tables_cpu.midpoints,
                k_bits,
            ));
            v_rows.push(quantize_row(
                &v_row,
                &v_tables_cpu.signs,
                &v_tables_cpu.midpoints,
                v_bits,
            ));
        }
    }

    Fixture {
        q,
        k_rows,
        v_rows,
        k_tables_cpu,
        v_tables_cpu,
    }
}

fn pack_rows(rows: &[QuantizedRow], packed_words: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * (1 + packed_words) * 4);
    for r in rows {
        out.extend_from_slice(&r.norm.to_bits().to_le_bytes());
        assert_eq!(r.words.len(), packed_words);
        for w in &r.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn half_bytes(v: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    out
}

fn read_half(buffer: &metal::Buffer, len: usize) -> Vec<f16> {
    let ptr = buffer.contents() as *const u16;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    slice.iter().map(|&b| f16::from_bits(b)).collect()
}

fn to_f32(v: &[f16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

fn to_le_bf16(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
    }
    out
}

fn bf16_round(x: f32) -> f32 {
    f32::from_bits((x.to_bits() >> 16) << 16)
}

/// K rows quantized WITHOUT their projection bias, plus the kernel's split
/// term, against the CPU reference handed `q . R(p)b` outright. The bias is
/// large and differs per KV head, so a wrong head, a wrong row or a swapped
/// cos and sin half all move the scores by whole units.
fn run_key_bias_case(num_q_heads: usize, num_kv_heads: usize, seq_len: usize) {
    let dim = 64usize;
    let (k_bits, v_bits) = (4u8, 4u8);
    let mut context = MetalContext::new().expect("Metal device available on this machine");
    let quant = KvQuant::TurboQuant { k_bits, v_bits };
    let tables = KvQuantTables::new(context.device(), dim, quant).expect("tq tables build");
    let fixture = build_fixture(dim, num_q_heads, num_kv_heads, seq_len, k_bits, v_bits);
    let scale = 1.0 / (dim as f32).sqrt();
    let half_dim = dim / 2;

    let bias: Vec<f32> = (0..num_kv_heads * dim)
        .map(|i| bf16_round(unit(i, 4) * 2.0))
        .collect();
    let angles: Vec<f32> = (0..seq_len)
        .flat_map(|p| {
            let angle = move |i: usize| p as f32 * 10_000f32.powf(-(i as f32) / half_dim as f32);
            (0..half_dim)
                .map(move |i| angle(i).cos())
                .chain((0..half_dim).map(move |i| angle(i).sin()))
        })
        .collect();
    let group = num_q_heads / num_kv_heads;
    let offsets: Vec<f32> = (0..num_q_heads * seq_len)
        .map(|at| {
            let (head, p) = (at / seq_len, at % seq_len);
            let b = &bias[head / group * dim..][..dim];
            let q = &fixture.q[head * dim..][..dim];
            let row = &angles[p * dim..][..dim];
            (0..half_dim)
                .map(|i| {
                    let (cos, sin) = (row[i], row[i + half_dim]);
                    q[i] * (b[i] * cos - b[i + half_dim] * sin)
                        + q[i + half_dim] * (b[i] * sin + b[i + half_dim] * cos)
                })
                .sum()
        })
        .collect();
    let reference = |offsets: Option<&[f32]>| {
        causal_attention_tq_with_offsets(
            &fixture.q,
            &fixture.k_rows,
            &fixture.v_rows,
            dim,
            num_q_heads,
            num_kv_heads,
            seq_len,
            Some(scale),
            None,
            &fixture.k_tables_cpu,
            &fixture.v_tables_cpu,
            offsets,
        )
    };
    let cpu = reference(Some(&offsets));
    let without = turbospark_compute::max_abs_diff(&cpu, &reference(None));
    assert!(
        without > 0.05,
        "the bias must move this fixture's output, or dropping it would pass: {without}"
    );

    let words = model_io::tq_packed_words(dim as i64, k_bits) as usize;
    let q_buffer = context.new_buffer_with_data(&half_bytes(&to_f16(&fixture.q)));
    let k_buffer = context.new_buffer_with_data(&pack_rows(&fixture.k_rows, words));
    let v_buffer = context.new_buffer_with_data(&pack_rows(&fixture.v_rows, words));
    let bias_buffer = context.new_buffer_with_data(&to_le_bf16(&bias));
    let angle_buffer = context.new_buffer_with_data(&half_bytes(&to_f16(&angles)));
    let scratch = TqAttentionScratch::new(&context, num_q_heads as u32, dim as u32);
    let out_buffer = context.new_output_buffer((num_q_heads * dim * 2) as u64);
    let pass = context.begin_pass();
    encode_attention_decode_tq_key_bias(
        &mut context,
        &pass,
        (&q_buffer, 0),
        &k_buffer,
        &v_buffer,
        &scratch,
        (&out_buffer, 0),
        dim as u32,
        num_q_heads as u32,
        num_kv_heads as u32,
        seq_len as u32,
        0,
        scale,
        &tables,
        None,
        Some(TqKeyBias {
            bias: (&bias_buffer, 0),
            angles: (&angle_buffer, 0),
        }),
    )
    .expect("dispatch succeeds");
    pass.commit_and_wait();

    let gpu = to_f32(&read_half(&out_buffer, num_q_heads * dim));
    let err = turbospark_compute::max_abs_diff(&gpu, &cpu);
    assert!(err < 0.01, "seq_len={seq_len}: err={err}");
}

#[test]
fn split_key_bias_matches_cpu_reference_gqa() {
    run_key_bias_case(4, 2, 12);
}

#[test]
fn split_key_bias_matches_cpu_reference_over_multiple_chunks() {
    run_key_bias_case(4, 2, 300);
}

fn toy_arch(family: model_io::ModelFamily) -> model_io::ArchConfig {
    let mut arch = model_io::known_architecture(model_io::ModelFamily::Llama);
    arch.family = family;
    arch.num_layers = 2;
    arch.full_attention_layer_mask = vec![1, 1];
    arch.full_head_dim = 64;
    arch
}

/// The angle rows exist only where the K rows leave their bias out, and the
/// buffer holds one row for every position the cache does.
#[test]
fn key_angle_rows_exist_only_for_a_quantized_qwen2_cache() {
    let context = MetalContext::new().unwrap();
    let kv4 = KvQuant::TurboQuant {
        k_bits: 4,
        v_bits: 4,
    };
    let open = |family, quant| {
        let arch = toy_arch(family);
        KvCacheManager::new_with_kv_quant(context.device(), &arch, 32, false, None, 8, None, quant)
            .expect("open")
    };
    let qwen2 = open(model_io::ModelFamily::Qwen2Dense, kv4);
    let (buffer, offset) = qwen2.key_angle_slot(31).expect("angle rows");
    assert_eq!(offset, 31 * 64 * 2);
    assert_eq!(buffer.length(), 32 * 64 * 2);
    assert!(open(model_io::ModelFamily::Qwen2Dense, KvQuant::Off)
        .key_angle_slot(0)
        .is_none());
    assert!(open(model_io::ModelFamily::Llama, kv4)
        .key_angle_slot(0)
        .is_none());
}
