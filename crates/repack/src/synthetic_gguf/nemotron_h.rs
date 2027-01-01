//! A tiny `nemotron_h_moe` GGUF with the published Q4_K_M file's names,
//! per-layer arrays and block types, at `tiny_nemotron_h_arch`'s shapes: Q5_0
//! beside Q8_0, and a second routed layer whose `down` is another type than
//! the first's. Rows are too short for the K-quants the real file also has.

use super::{GgufBuilder, GgufFileAndRanges};
use crate::gguf_header::GgufValue;
use crate::gguf_quantize::Target;
use crate::synthetic_tensors::deterministic_row;

const Q4_1: u32 = 3;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;

fn f32s(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

/// Returns the file and its tensors' byte ranges.
pub fn build_synthetic_nemotron_h_gguf(vocab_size: i64) -> GgufFileAndRanges {
    let arch = crate::tiny_nemotron_h_arch(vocab_size);
    let m = &arch.mamba2;
    let mask = &arch.full_attention_layer_mask;
    let of_kind = |kind: u8, value: i64| {
        let per_layer = mask.iter().map(|&k| if k == kind { value } else { 0 });
        GgufValue::Array(per_layer.map(|v| GgufValue::U32(v as u32)).collect())
    };
    let key = |suffix: &str| format!("nemotron_h_moe.{suffix}");
    let mut b = GgufBuilder::new().metadata_str("general.architecture", "nemotron_h_moe");
    for (suffix, value) in [
        ("block_count", arch.num_layers),
        ("embedding_length", arch.hidden_size),
        ("attention.head_count", arch.num_heads),
        ("attention.key_length", arch.head_dim),
        ("attention.value_length", arch.head_dim),
        // Published, and applied by nothing.
        ("rope.dimension_count", 84),
        ("expert_count", arch.num_experts),
        ("expert_used_count", arch.top_k_experts),
        ("expert_group_count", 1),
        ("expert_group_used_count", 1),
        ("expert_feed_forward_length", arch.moe_intermediate_size),
        ("expert_shared_feed_forward_length", arch.intermediate_size),
        ("expert_shared_count", 1),
        ("ssm.conv_kernel", m.conv_kernel_size),
        ("ssm.state_size", m.state_size),
        ("ssm.group_count", m.num_groups),
        ("ssm.inner_size", m.inner_size()),
        ("ssm.time_step_rank", m.num_heads),
    ] {
        b = b.metadata_u32(&key(suffix), value as u32);
    }
    b = b
        .metadata(
            &key("feed_forward_length"),
            of_kind(9, arch.moe_intermediate_size),
        )
        .metadata(
            &key("attention.head_count_kv"),
            of_kind(1, arch.num_kv_heads),
        )
        .metadata(&key("expert_weights_norm"), GgufValue::Bool(true))
        .metadata_f32(
            &key("expert_weights_scale"),
            arch.routed_scaling_factor as f32,
        )
        .metadata_f32(&key("rope.freq_base"), 10_000.0)
        .metadata_f32(&key("attention.layer_norm_rms_epsilon"), 1e-5);

    let blocks = |b: GgufBuilder, name: &str, ty: u32, dims: &[i64], seed: u64| {
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        let values = deterministic_row(seed, dims.iter().product::<u64>() as usize);
        let data = match ty {
            Q8_0 => compute::quantize_q8_0(&values),
            _ => Target::from_ggml_id(ty)
                .expect("a block type with an encoder")
                .encode(&values),
        };
        b.tensor(name, ty, &dims, data)
    };
    // BF16-exact around `center`, as the converter's upcast leaves them.
    let floats = |b: GgufBuilder, name: &str, dims: &[i64], center: f32, seed: u64| {
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        let n = dims.iter().product::<u64>() as usize;
        let exact = |j: f32| compute::bf16_to_f32(compute::f32_to_bf16(center + j * 0.05));
        b.tensor(
            name,
            0,
            &dims,
            f32s(deterministic_row(seed, n).into_iter().map(exact)),
        )
    };

    let hidden = arch.hidden_size;
    b = blocks(b, "token_embd.weight", Q5_0, &[hidden, vocab_size], 1);
    b = blocks(b, "output.weight", Q8_0, &[hidden, vocab_size], 2);
    b = floats(b, "output_norm.weight", &[hidden], 1.0, 3);
    let first_routed = arch.routed_layers()[0];
    for (l, &kind) in mask.iter().enumerate() {
        let n = |suffix: &str| format!("blk.{l}.{suffix}");
        let seed = 1000 * (l as u64 + 1);
        b = floats(b, &n("attn_norm.weight"), &[hidden], 1.0, seed);
        match kind {
            8 => {
                let (inner, channels) = (m.inner_size(), m.conv_channels());
                let (heads, groups) = (m.num_heads, m.num_groups);
                b = blocks(
                    b,
                    &n("ssm_in.weight"),
                    Q5_0,
                    &[hidden, m.in_proj_rows()],
                    seed + 1,
                );
                b = blocks(b, &n("ssm_out.weight"), Q8_0, &[inner, hidden], seed + 2);
                let taps = m.conv_kernel_size;
                b = floats(b, &n("ssm_conv1d.weight"), &[taps, channels], 0.0, seed + 3);
                b = floats(b, &n("ssm_conv1d.bias"), &[channels], 0.25, seed + 4);
                let a_log = deterministic_row(seed + 5, heads as usize);
                let ssm_a = f32s(a_log.iter().map(|j| -(0.5 + j * 0.05).exp()));
                b = b.tensor(&n("ssm_a"), 0, &[1, heads as u64], ssm_a);
                b = floats(b, &n("ssm_d"), &[1, heads], 1.0, seed + 6);
                b = floats(b, &n("ssm_dt.bias"), &[heads], -2.0, seed + 7);
                b = floats(
                    b,
                    &n("ssm_norm.weight"),
                    &[inner / groups, groups],
                    1.0,
                    seed + 8,
                );
            }
            1 => {
                let q = arch.num_heads * arch.head_dim;
                let kv = arch.num_kv_heads * arch.head_dim;
                b = blocks(b, &n("attn_q.weight"), Q5_0, &[hidden, q], seed + 1);
                b = blocks(b, &n("attn_k.weight"), Q8_0, &[hidden, kv], seed + 2);
                b = blocks(b, &n("attn_v.weight"), Q8_0, &[hidden, kv], seed + 3);
                b = blocks(b, &n("attn_output.weight"), Q4_1, &[q, hidden], seed + 4);
            }
            _ => {
                let (experts, moe) = (arch.num_experts, arch.moe_intermediate_size);
                let shared = arch.intermediate_size;
                b = floats(
                    b,
                    &n("ffn_gate_inp.weight"),
                    &[hidden, experts],
                    0.0,
                    seed + 1,
                );
                let bias = f32s(deterministic_row(seed + 2, experts as usize).into_iter());
                b = b.tensor(&n("exp_probs_b.bias"), 0, &[experts as u64], bias);
                let down = if l == first_routed { Q8_0 } else { Q5_0 };
                b = blocks(
                    b,
                    &n("ffn_up_exps.weight"),
                    Q5_0,
                    &[hidden, moe, experts],
                    seed + 3,
                );
                b = blocks(
                    b,
                    &n("ffn_down_exps.weight"),
                    down,
                    &[moe, hidden, experts],
                    seed + 4,
                );
                b = blocks(
                    b,
                    &n("ffn_up_shexp.weight"),
                    Q8_0,
                    &[hidden, shared],
                    seed + 5,
                );
                b = blocks(
                    b,
                    &n("ffn_down_shexp.weight"),
                    Q8_0,
                    &[shared, hidden],
                    seed + 6,
                );
            }
        }
    }
    b.build()
}
