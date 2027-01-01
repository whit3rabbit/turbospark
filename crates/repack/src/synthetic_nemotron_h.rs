//! Builds a tiny `nemotron_h` install through the REAL checkpoint walk, in
//! the published MLX conversion's own form: `backbone.*` names, affine 4-bit
//! group-64 matrices, gateless stacked experts (`mixer.switch_mlp.fc1`/`fc2`),
//! a raw BF16 router, an F32 selection bias and bare `A_log`/`D`/`dt_bias`.
//!
//! Layers are `MEM*EM`, so the routed layers are checkpoint layers 1 and 4 and
//! their blobs are positions 0 and 1. The last layer keeps state, so every row
//! of a chunk that attention or the MoE gets wrong reaches later logits. Heads per group (4), groups (2), head
//! width (16) and hidden size differ from each other, so a swapped index
//! reads the wrong element instead of the right one.
//!
//! Weights are deterministic but NOT trained: assert on structure, never on
//! generated text (AGENTS.md Gotcha 12).

use model_io::ArchConfig;

use crate::gemma4_checkpoint::{write_gemma4_install_streamed, Gemma4Shards};
use crate::nemotron_h_config::{canonicalize_nemotron_h_header, parse_nemotron_h_quantization};
use crate::ranged_download::MemoryRangeSource;
use crate::safetensors_header::parse_header;
use crate::synthetic_tensors::{
    assemble_safetensors, bf16_vector, deterministic_row, expert_int4_triple, int4_triple, Tensor,
};

/// Every layer kind, with a Mamba-2 layer after the attention and last MoE.
pub const TINY_NEMOTRON_H_PATTERN: &str = "MEM*EM";

/// A tiny `nemotron_h` config: the published behaviour at fixture shapes.
pub fn tiny_nemotron_h_arch(vocab_size: i64) -> ArchConfig {
    let mut a = model_io::nemotron_h_30b_a3b();
    a.hidden_size = 64;
    a.intermediate_size = 128;
    a.moe_intermediate_size = 64;
    a.num_heads = 2;
    a.num_kv_heads = 1;
    a.num_full_kv_heads = 1;
    // 32 is not a square, and `validate_arch` compares the scale with `!=`
    // (AGENTS.md Gotcha 24), so the scale stays the baseline's.
    a.head_dim = 32;
    a.full_head_dim = 32;
    a.vocab_size = vocab_size;
    a.full_attention_layer_mask =
        model_io::nemotron_h_layer_mask(TINY_NEMOTRON_H_PATTERN).expect("tiny pattern parses");
    a.num_layers = a.full_attention_layer_mask.len() as i64;
    a.num_experts = 8;
    a.top_k_experts = 2;
    a.mamba2.num_heads = 8;
    a.mamba2.head_dim = 16;
    a.mamba2.state_size = 32;
    a.mamba2.num_groups = 2;
    a
}

fn shaped(mut t: Tensor, shape: &[usize]) -> Tensor {
    t.shape = shape.iter().map(|&d| d as u64).collect();
    t
}

/// Writes a tiny `nemotron_h` `.gturbo` install and returns the config to
/// open it.
pub fn build_synthetic_nemotron_h_install(
    dir: &std::path::Path,
    vocab_size: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    let arch = tiny_nemotron_h_arch(vocab_size);
    let usize_of = |v: i64| v as usize;
    let (hidden, vocab) = (usize_of(arch.hidden_size), usize_of(vocab_size));
    let (experts, moe, shared) = (
        usize_of(arch.num_experts),
        usize_of(arch.moe_intermediate_size),
        usize_of(arch.intermediate_size),
    );
    let m = &arch.mamba2;
    let (heads, inner) = (usize_of(m.num_heads), usize_of(m.inner_size()));
    let (channels, taps) = (usize_of(m.conv_channels()), usize_of(m.conv_kernel_size));
    let q = usize_of(arch.num_heads * arch.head_dim);
    let kv = usize_of(arch.num_kv_heads * arch.head_dim);

    let mut ts: Vec<Tensor> = Vec::new();
    ts.extend(int4_triple("backbone.embeddings.weight", vocab, hidden, 1));
    ts.extend(int4_triple("lm_head.weight", vocab, hidden, 2));
    ts.push(bf16_vector("backbone.norm_f.weight", hidden, 1.0, 3));
    for (l, &kind) in arch.full_attention_layer_mask.iter().enumerate() {
        let layer = format!("backbone.layers.{l}");
        let x = format!("{layer}.mixer");
        let seed = 1000 * (l as u64 + 1);
        let matrix = |name: &str, rows: usize, cols: usize, s: u64| {
            int4_triple(&format!("{x}.{name}.weight"), rows, cols, seed + s)
        };
        ts.push(bf16_vector(
            &format!("{layer}.norm.weight"),
            hidden,
            1.0,
            seed,
        ));
        match kind {
            8 => {
                ts.extend(matrix("in_proj", usize_of(m.in_proj_rows()), hidden, 1));
                ts.extend(matrix("out_proj", hidden, inner, 2));
                ts.push(shaped(
                    bf16_vector(
                        &format!("{x}.conv1d.weight"),
                        channels * taps,
                        0.0,
                        seed + 3,
                    ),
                    &[channels, taps, 1],
                ));
                ts.push(bf16_vector(
                    &format!("{x}.conv1d.bias"),
                    channels,
                    0.25,
                    seed + 4,
                ));
                // `A_log` and `dt_bias` near the published range, so a state
                // decays over several tokens rather than in one.
                ts.push(bf16_vector(&format!("{x}.A_log"), heads, 0.5, seed + 5));
                ts.push(bf16_vector(&format!("{x}.D"), heads, 1.0, seed + 6));
                ts.push(bf16_vector(&format!("{x}.dt_bias"), heads, -2.0, seed + 7));
                ts.push(bf16_vector(
                    &format!("{x}.norm.weight"),
                    inner,
                    1.0,
                    seed + 8,
                ));
            }
            1 => {
                ts.extend(matrix("q_proj", q, hidden, 1));
                ts.extend(matrix("k_proj", kv, hidden, 2));
                ts.extend(matrix("v_proj", kv, hidden, 3));
                ts.extend(matrix("o_proj", hidden, q, 4));
            }
            _ => {
                ts.push(shaped(
                    bf16_vector(&format!("{x}.gate.weight"), experts * hidden, 0.0, seed + 1),
                    &[experts, hidden],
                ));
                ts.push(Tensor {
                    name: format!("{x}.gate.e_score_correction_bias"),
                    dtype: "F32",
                    shape: vec![experts as u64],
                    bytes: deterministic_row(seed + 2, experts)
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                });
                for (name, rows, cols, s) in [
                    ("fc1", moe, hidden, seed + 3),
                    ("fc2", hidden, moe, seed + 4),
                ] {
                    ts.extend(expert_int4_triple(
                        &format!("{x}.switch_mlp.{name}.weight"),
                        experts,
                        rows,
                        cols,
                        s,
                    ));
                }
                ts.extend(matrix("shared_experts.up_proj", shared, hidden, 5));
                ts.extend(matrix("shared_experts.down_proj", hidden, shared, 6));
            }
        }
    }

    let quant = parse_nemotron_h_quantization(
        r#"{"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}"#,
    )?;
    let blob = assemble_safetensors(&ts);
    let source = MemoryRangeSource::new(&blob);
    let mut header = parse_header(&blob, crate::safetensors_header::DEFAULT_MAX_HEADER_BYTES)?;
    canonicalize_nemotron_h_header(&mut header)?;
    let shards = Gemma4Shards::single(&header, &source);
    write_gemma4_install_streamed(dir, &arch, model_id, &shards, &quant, |_| {})?;
    Ok(arch)
}
