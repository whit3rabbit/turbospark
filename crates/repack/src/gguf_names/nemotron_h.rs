//! Nemotron-H MoE (`nemotron_h_moe`) GGUF tensor names.
//!
//! Every row was read off the published
//! `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` Q4_K_M header
//! (docs/NEMOTRON_H_PHASE0.md), and the right-hand names are the ones
//! `nemotron_h_canonical_name` gives the MLX conversion, so one flow reads
//! both installs.
//!
//! A layer carries one mixer: the `ssm_*` set, the `attn_*` projections or the
//! router with its experts, each behind the one `attn_norm`. A name outside
//! this table is refused: `ffn_latent_*` (Nemotron 3 Super and Ultra) and the
//! dense `ffn_up`/`ffn_down` of Nemotron-H 1 belong to graphs the flow does
//! not run.

use super::{layer_prefix, GgufMapping};

pub fn map_layer(suffix: &str, layer: usize) -> Option<GgufMapping> {
    let tail = match suffix {
        "attn_norm.weight" => "input_layernorm.weight",
        "ssm_in.weight" => "mamba.in_proj.weight",
        "ssm_conv1d.weight" => "mamba.conv1d.weight",
        "ssm_conv1d.bias" => "mamba.conv1d.bias",
        // Stored as `-exp(A_log)`; `apply_source_convention` undoes it.
        "ssm_a" => "mamba.A_log",
        "ssm_d" => "mamba.D",
        "ssm_dt.bias" => "mamba.dt_bias",
        "ssm_norm.weight" => "mamba.norm.weight",
        "ssm_out.weight" => "mamba.out_proj.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "exp_probs_b.bias" => "mlp.e_score_correction_bias",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
        "ffn_up_exps.weight" => return Some(GgufMapping::Routed { layer, role: "up" }),
        "ffn_down_exps.weight" => {
            return Some(GgufMapping::Routed {
                layer,
                role: "down",
            })
        }
        _ => return None,
    };
    Some(GgufMapping::Resident(format!(
        "{}{tail}",
        layer_prefix(layer)
    )))
}
