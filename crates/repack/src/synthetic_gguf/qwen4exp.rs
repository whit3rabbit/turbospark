//! A tiny `qwen4exp` GGUF: one full-attention (QSA) trunk layer and,
//! optionally, the multi-token-prediction head as `blk.1`, in llama.cpp's
//! post-#32102 merged form (`hc_*_down_inject`). Shapes follow the real
//! `Qwen4-35B-A3B` files scaled down (hidden 64, hyper-connection count 2 at
//! rank 32, 4 experts of width 32); see `docs/QWEN4_EXP.md`.
//!
//! What the head carries is read off `unsloth/Qwen4-35B-A3B-GGUF`'s
//! `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2026-12-07): the trunk layer's
//! full-attention tensor set (no PLE, no norm sandwich) plus six `nextn.*`
//! adapters. Structure only: the values are meaningless.

use super::GgufBuilder;
use crate::gguf_header::GgufValue;

pub const QWEN4EXP_GGUF_HIDDEN: u64 = 64;
pub const QWEN4EXP_GGUF_HC: u64 = 2;
pub const QWEN4EXP_GGUF_HC_RANK: u64 = 32;
pub const QWEN4EXP_GGUF_EXPERTS: u64 = 4;
pub const QWEN4EXP_GGUF_EXPERT_WIDTH: u64 = 32;

const BF16: u32 = 30;

fn bf16_bytes(elements: u64, seed: u8) -> Vec<u8> {
    (0..elements)
        .flat_map(|i| (0x3C00u16 | ((i as u16).wrapping_add(seed as u16) & 0x00FF)).to_le_bytes())
        .collect()
}

/// The layer tensors shared by a trunk full-attention layer and the head.
fn qsa_layer(mut b: GgufBuilder, block: usize, seed: u8) -> GgufBuilder {
    let h = QWEN4EXP_GGUF_HIDDEN;
    let wide = h * QWEN4EXP_GGUF_HC;
    let rank = QWEN4EXP_GGUF_HC_RANK;
    let e = QWEN4EXP_GGUF_EXPERTS;
    let w = QWEN4EXP_GGUF_EXPERT_WIDTH;
    let p = |s: &str| format!("blk.{block}.{s}");
    // 2 heads of 32, gated query (`attnOutputGate`), 1 KV head.
    b = b
        .q8_0_tensor(&p("attn_q.weight"), &[h, 128], seed)
        .q8_0_tensor(&p("attn_k.weight"), &[h, 32], seed + 1)
        .q8_0_tensor(&p("attn_v.weight"), &[h, 32], seed + 2)
        .q8_0_tensor(&p("attn_output.weight"), &[64, h], seed + 3)
        .f32_upcast_bf16_tensor(&p("attn_q_norm.weight"), &[32], seed)
        .f32_upcast_bf16_tensor(&p("attn_k_norm.weight"), &[32], seed + 1);
    // Indexer: 2 heads of 32. BF16 in every published file.
    b = b
        .tensor(
            &p("indexer.q_proj.weight"),
            BF16,
            &[h, 64],
            bf16_bytes(h * 64, seed),
        )
        .tensor(
            &p("indexer.k_proj.weight"),
            BF16,
            &[h, 32],
            bf16_bytes(h * 32, seed + 1),
        )
        .f32_upcast_bf16_tensor(&p("indexer.q_norm.weight"), &[32], seed + 2)
        .f32_upcast_bf16_tensor(&p("indexer.k_norm.weight"), &[32], seed + 3);
    // Router, gated shared expert, routed experts.
    b = b
        .f32_tensor(&p("ffn_gate_inp.weight"), &[h, e], seed)
        .f32_tensor(&p("ffn_gate_inp_shexp.weight"), &[h], seed + 1)
        .q8_0_tensor(&p("ffn_gate_shexp.weight"), &[h, w], seed + 4)
        .q8_0_tensor(&p("ffn_up_shexp.weight"), &[h, w], seed + 5)
        .q8_0_tensor(&p("ffn_down_shexp.weight"), &[w, h], seed + 6)
        .q8_0_tensor(&p("ffn_gate_exps.weight"), &[h, w, e], seed + 7)
        .q8_0_tensor(&p("ffn_up_exps.weight"), &[h, w, e], seed + 8)
        .q8_0_tensor(&p("ffn_down_exps.weight"), &[w, h, e], seed + 9);
    // Hyper-connections, `down | inject` merged as llama.cpp writes them.
    for (kind, s) in [("attn", seed + 10), ("ffn", seed + 20)] {
        b = b
            .f32_upcast_bf16_tensor(&p(&format!("hc_{kind}_norm.weight")), &[wide], s)
            .q8_0_tensor(&p(&format!("hc_{kind}_up.weight")), &[rank, wide], s + 1)
            .q8_0_tensor(
                &p(&format!("hc_{kind}_down_inject.weight")),
                &[wide, rank + QWEN4EXP_GGUF_HC],
                s + 2,
            );
    }
    b
}

/// The file. `head` adds `blk.1` (the head); `head_suffixes_dropped` removes
/// that many of its tensors from the end of the list, to build an
/// incomplete head. `trunk` adds the trunk layer and the model-scope
/// tensors; a head-only file (`trunk == false`) still carries
/// `token_embd`/`output` like the published one.
pub fn build_synthetic_qwen4exp_gguf(trunk: bool, head: bool, head_dropped: usize) -> Vec<u8> {
    let h = QWEN4EXP_GGUF_HIDDEN;
    let wide = h * QWEN4EXP_GGUF_HC;
    let rank = QWEN4EXP_GGUF_HC_RANK;
    let u = |v: u32| GgufValue::U32(v);
    let mut b = GgufBuilder::new()
        .metadata_str("general.architecture", "qwen4exp")
        .metadata("qwen4exp.block_count", u(2))
        .metadata("qwen4exp.nextn_predict_layers", u(1))
        .metadata("qwen4exp.context_length", u(4096))
        .metadata("qwen4exp.embedding_length", u(h as u32))
        .metadata("qwen4exp.attention.head_count", u(2))
        .metadata("qwen4exp.attention.head_count_kv", u(1))
        .metadata("qwen4exp.attention.key_length", u(32))
        .metadata("qwen4exp.attention.value_length", u(32))
        .metadata("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0))
        .metadata("qwen4exp.rope.dimension_count", u(8))
        .metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        )
        .metadata("qwen4exp.expert_count", u(QWEN4EXP_GGUF_EXPERTS as u32))
        .metadata("qwen4exp.expert_used_count", u(2))
        .metadata(
            "qwen4exp.expert_feed_forward_length",
            u(QWEN4EXP_GGUF_EXPERT_WIDTH as u32),
        )
        .metadata(
            "qwen4exp.expert_shared_feed_forward_length",
            u(QWEN4EXP_GGUF_EXPERT_WIDTH as u32),
        )
        .metadata("qwen4exp.ssm.conv_kernel", u(4))
        .metadata("qwen4exp.ssm.state_size", u(32))
        .metadata("qwen4exp.ssm.group_count", u(1))
        .metadata("qwen4exp.ssm.time_step_rank", u(2))
        .metadata("qwen4exp.ssm.inner_size", u(64))
        .metadata(
            "qwen4exp.attention.recurrent_layers",
            GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(false)]),
        )
        .metadata("qwen4exp.full_attention_interval", u(1))
        .metadata(
            "qwen4exp.hyper_connection.count",
            u(QWEN4EXP_GGUF_HC as u32),
        )
        .metadata("qwen4exp.hyper_connection.low_rank", u(rank as u32))
        .metadata("qwen4exp.attention.indexer.head_count", u(2))
        .metadata("qwen4exp.attention.indexer.key_length", u(32))
        .metadata("qwen4exp.attention.indexer.top_k", u(8))
        .metadata(
            "qwen4exp.attention.compress_ratios",
            GgufValue::Array(vec![GgufValue::U32(4), GgufValue::U32(4)]),
        );
    if trunk {
        b = b
            .metadata(
                "qwen4exp.ple.layers",
                GgufValue::Array(vec![GgufValue::U32(0)]),
            )
            .metadata("qwen4exp.ple.ngram_size", u(2))
            .metadata("qwen4exp.ple.heads_per_ngram", u(1))
            .metadata("qwen4exp.ple.conv_kernel", u(4))
            .metadata("qwen4exp.ple.eos_token_id", u(0))
            .metadata("qwen4exp.embedding_length_per_layer_input", u(32));
    }
    b = b
        .q8_0_tensor("token_embd.weight", &[h, 32], 1)
        .q8_0_tensor("output.weight", &[h, 32], 2);
    if trunk {
        b = b
            .f32_upcast_bf16_tensor("output_hc_norm.weight", &[wide], 3)
            .q8_0_tensor("output_hc_down.weight", &[wide, rank], 4)
            .q8_0_tensor("output_hc_up.weight", &[rank, wide], 5);
        b = qsa_layer(b, 0, 10);
    }
    if head {
        let mut hb = qsa_layer(GgufBuilder::new(), 1, 60)
            .q8_0_tensor("blk.1.nextn.eh_proj.weight", &[2 * h, h], 90)
            .f32_upcast_bf16_tensor("blk.1.nextn.enorm.weight", &[h], 91)
            .f32_upcast_bf16_tensor("blk.1.nextn.hnorm.weight", &[wide], 92)
            .f32_upcast_bf16_tensor("blk.1.nextn.hc_head_norm.weight", &[wide], 93)
            .q8_0_tensor("blk.1.nextn.hc_head_down.weight", &[wide, rank], 94)
            .q8_0_tensor("blk.1.nextn.hc_head_up.weight", &[rank, wide], 95);
        let keep = hb.tensors.len() - head_dropped;
        hb.tensors.truncate(keep);
        b.tensors.extend(hb.tensors);
    }
    b.build().0
}
