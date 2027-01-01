//! Maps GGUF tensor names onto the canonical HF-style names the rest of the
//! repack pipeline already speaks, so [`crate::classify_for_family`], the
//! routed marker, the resident ordering, and `RealForwardRunner`'s lookups
//! all stay shared between the safetensors and GGUF intakes.
//!
//! EVERY ROW HERE WAS READ OFF A REAL FILE, not inferred from the format
//! docs. The left column comes from the ranged header fetch in
//! `tests/gguf_checkpoint_network.rs` against `ggml-org`'s conversions of
//! both supported architectures; the right column comes from the resident
//! index of the corresponding `.gturbo` install this port already runs.
//! Where the two disagreed, the install won, because it is what the runtime
//! actually looks up.
//!
//! Three findings from that comparison are load-bearing:
//!
//! 1. **Gemma 4 fuses gate and up into one routed tensor**
//!    (`ffn_gate_up_exps`, `[in, 2 * ffn, experts]`) where the MLX
//!    checkpoint keeps them separate. Qwen 3.6 does NOT fuse. So the split
//!    is one family's problem, not a general one.
//! 2. **Gemma 4's global-attention layers have no V projection at all.**
//!    Layers 5, 11, 17, 23, 29 carry `attn_k` at `[2816, 1024]` and simply
//!    omit `attn_v`. This is a property of the model, not of GGUF: the MLX
//!    install is missing `v_proj` on exactly those five layers too. A
//!    mapping that treated a missing per-layer tensor as an error would
//!    reject a perfectly good checkpoint.
//! 3. **Gemma 4 ties its embeddings and Qwen 3.6 does not.** Gemma's GGUF
//!    has no `output.weight` and its install has no `lm_head.weight`; Qwen
//!    has both. Again the two intakes agree, so nothing special is needed
//!    beyond not requiring the tensor.
//!
//! AGENTS.md Gotcha 26 is respected here rather than rediscovered: Qwen's
//! `linear_attn.A_log` and `linear_attn.dt_bias` take NO `.weight` suffix,
//! and the rows below spell them out.

mod deepseek2;
mod gemma3;
mod gemma4;
mod gpt_oss;
mod lfm3;
mod llama;
mod minimax;
mod muse;
mod nemotron_h;
mod qwen;
mod spark;

pub use qwen::{map_qwen4_exp_mtp_nextn, QWEN4EXP_MTP_HEAD_SUFFIXES};
pub(crate) use qwen::{map_qwen_gdn_dense_mtp_head, QWEN_GDN_DENSE_MTP_HEAD_TENSORS};

use model_io::ModelFamily;

/// [`map_gguf_name`], plus the dense `qwen35` multi-token-prediction head
/// block at index `num_layers`, which maps to `mtp.*` instead of a phantom
/// trunk layer. Only for names `plan::classify` already placed in
/// `Plan::resident`: classify decides whether a head is ingested at all, and
/// this only has to agree with it on the canonical name.
pub(crate) fn map_gguf_name_with_head(
    name: &str,
    family: ModelFamily,
    num_layers: usize,
) -> Result<GgufMapping, GgufNameError> {
    if family == ModelFamily::QwenGdnDense {
        let head = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .filter(|(idx, _)| idx.parse::<usize>().ok() == Some(num_layers))
            .and_then(|(_, suffix)| map_qwen_gdn_dense_mtp_head(suffix));
        if let Some(canonical) = head {
            return Ok(GgufMapping::Resident(canonical));
        }
    }
    // `qwen4exp`: only the `nextn.*` adapters take `mtp.*` names. The head's
    // layer tensors fall through to the trunk table at index `num_layers`
    // (`language_model.model.layers.<num_layers>.*`), by contract.
    if family == ModelFamily::Qwen4Exp {
        let head = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .filter(|(idx, _)| idx.parse::<usize>().ok() == Some(num_layers))
            .and_then(|(_, suffix)| map_qwen4_exp_mtp_nextn(suffix));
        if let Some(canonical) = head {
            return Ok(GgufMapping::Resident(canonical));
        }
    }
    map_gguf_name(name, family)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufNameError {
    /// A name this port has no row for. Never downgraded to a skip: an
    /// unrecognized routed marker is the silent failure Gotcha 26 records,
    /// where every expert quietly becomes a resident tensor and the install
    /// runs correctly at many times the intended footprint.
    Unmapped { name: String, family: &'static str },
    /// `blk.<n>.` did not parse, or named a layer past `block_count`.
    BadLayerIndex { name: String },
    /// A pre-merge Mixtral conversion: one tensor per expert
    /// (`blk.0.ffn_down.3.weight`) where current llama.cpp writes one 3-D
    /// `ffn_down_exps`. Refused BY NAME rather than skipped, because the two
    /// layouts hold the same weights in the same order and misreading one as
    /// the other is silent (ROADMAP Phase M2).
    PreMergeExperts { name: String },
    /// `rope_freqs.weight`: a LEARNED per-dimension RoPE frequency scaling
    /// vector (Llama 3.1's, `[64]` F32), which this port's two rope kernels
    /// cannot express -- they take a scalar theta (ROADMAP M4).
    ///
    /// Refused BY NAME rather than ignored, and the distinction is the whole
    /// point. It WAS ignored, on the reading that RoPE frequencies are
    /// derived from `rope_theta` at runtime, which is true of every file
    /// that omits this tensor and false of every file that ships it. Dropping
    /// it produces an install that loads, decodes, and is wrong only at long
    /// context -- the failure mode with no symptom at the length anyone
    /// smoke-tests. Harmless until ROADMAP M4 made dense `llama` installs
    /// runnable, at which point a Llama 3.1 checkpoint became reachable.
    UnsupportedRopeScaling { name: String },
}

impl std::fmt::Display for GgufNameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufNameError::Unmapped { name, family } => {
                write!(f, "GGUF tensor {name} has no {family} mapping")
            }
            GgufNameError::BadLayerIndex { name } => {
                write!(f, "GGUF tensor {name} has an unparseable layer index")
            }
            GgufNameError::PreMergeExperts { name } => write!(
                f,
                "GGUF tensor {name} is a pre-merge per-expert tensor: this \
                 conversion predates llama.cpp merging experts into one 3-D \
                 ffn_*_exps, and this port reads only the merged layout. \
                 Re-convert the checkpoint, or fetch a build published after \
                 the merge"
            ),
            GgufNameError::UnsupportedRopeScaling { name } => write!(
                f,
                "GGUF tensor {name} is a learned per-dimension RoPE frequency \
                 scaling vector (Llama 3.1's), and this port's rope kernels take \
                 a scalar theta for this family. Carrying the checkpoint without \
                 it would decode with unscaled frequencies, so it is refused \
                 instead. Only the `llama` family reads this vector (as per-pair \
                 rope divisors)"
            ),
        }
    }
}

impl std::error::Error for GgufNameError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufMapping {
    /// A resident tensor, carried into `model_weights.bin` verbatim under
    /// this canonical name.
    Resident(String),
    /// A routed-expert tensor for one layer and one role, sliced per expert.
    Routed { layer: usize, role: &'static str },
    /// Gemma 4's fused routed tensor: gate and up concatenated along the
    /// output dimension. Split into two roles by the walk.
    RoutedFusedGateUp { layer: usize },
    /// Recognized and deliberately not carried. `reason` is reported so a
    /// dropped tensor is a visible decision rather than a silent omission.
    Ignored { reason: &'static str },
    /// `lfm3`'s and `gemma4`'s `rope_freqs.weight`: llama.cpp's encoding of a zero-tail
    /// partial rotation (ones over the rotated pairs, 1e30 over the rest),
    /// which this port expresses as `partial_rotary_factor`. Not carried,
    /// and not accepted by NAME either: the walk reads the vector and
    /// refuses any value but that exact pattern, because the same tensor
    /// name in Llama 3.1 is learned scaling (`UnsupportedRopeScaling`).
    ZeroTailRopeFreqs,
    /// `llama`'s `rope_freqs.weight`: Llama 3.x rope scaling as one divisor
    /// per rotated pair. Not a resident tensor: the walk reads it by value
    /// into `ArchConfig::rope_freq_factors` (checked: F32, one finite
    /// positive value per pair), and the llama flow binds it as a frequency
    /// table. Every other family still refuses the name.
    LlamaRopeFreqFactors,
    /// Muse Glimmer's synthesized `attn_q_norm` / `attn_k_norm`: a constant
    /// vector the converter fills with `qk_scale_factor` (Q) or ones (K). The
    /// flow keeps both as constants, so the tensors are not carried, and not
    /// accepted by NAME either: the walk checks every element first
    /// (`gguf_checkpoint::muse_qk_norms`).
    MuseQkNorm { is_q: bool },
}

/// Canonical prefix for per-layer tensors.
pub(crate) fn layer_prefix(layer: usize) -> String {
    format!("language_model.model.layers.{layer}.")
}

/// Rows shared by both families.
fn map_top_level(name: &str) -> Option<GgufMapping> {
    Some(match name {
        "token_embd.weight" => {
            GgufMapping::Resident("language_model.model.embed_tokens.weight".to_string())
        }
        "output_norm.weight" => {
            GgufMapping::Resident("language_model.model.norm.weight".to_string())
        }
        "output.weight" => GgufMapping::Resident("language_model.lm_head.weight".to_string()),
        // `phi3`'s LongRoPE factor vectors: learned per-pair divisors, stored
        // as exact FP32 residents (a BF16 round would move every angle).
        "rope_factors_short.weight" => {
            GgufMapping::Resident("language_model.model.rope_factors_short".to_string())
        }
        "rope_factors_long.weight" => {
            GgufMapping::Resident("language_model.model.rope_factors_long".to_string())
        }
        _ => return None,
    })
}

/// Map one GGUF tensor name for `family`.
pub fn map_gguf_name(name: &str, family: ModelFamily) -> Result<GgufMapping, GgufNameError> {
    let unmapped = || GgufNameError::Unmapped {
        name: name.to_string(),
        family: family.as_str(),
    };

    if let Some(rest) = name.strip_prefix("blk.") {
        let (idx, suffix) = rest
            .split_once('.')
            .ok_or_else(|| GgufNameError::BadLayerIndex {
                name: name.to_string(),
            })?;
        let layer: usize = idx.parse().map_err(|_| GgufNameError::BadLayerIndex {
            name: name.to_string(),
        })?;
        if family == ModelFamily::Llama && llama::is_pre_merge_expert(suffix) {
            return Err(GgufNameError::PreMergeExperts {
                name: name.to_string(),
            });
        }
        return match family {
            ModelFamily::Gemma4 => gemma4::map_gemma4_layer(suffix, layer),
            ModelFamily::Gemma3 => gemma3::map_gemma3_layer(suffix, layer),
            // Gemma 2's tensors are Gemma 3's minus the q/k norms, which a
            // Gemma 2 file simply does not carry.
            ModelFamily::Gemma2 => gemma3::map_gemma3_layer(suffix, layer),
            ModelFamily::Qwen4Exp => qwen::map_qwen4_exp_layer(suffix, layer),
            ModelFamily::QwenGdnMoe => qwen::map_qwen_gdn_moe_layer(suffix, layer),
            ModelFamily::Llama => llama::map_llama_layer(suffix, layer),
            ModelFamily::Qwen2Dense => llama::map_qwen2_layer(suffix, layer),
            ModelFamily::Qwen3Moe => qwen::map_qwen3moe_layer(suffix, layer),
            ModelFamily::GptOss => gpt_oss::map_gpt_oss_layer(suffix, layer),
            ModelFamily::QwenGdnDense => qwen::map_qwen_gdn_dense_layer(suffix, layer),
            ModelFamily::Spark25 => spark::map_spark_layer(suffix, layer),
            ModelFamily::Qwen3Dense => qwen::map_qwen3_dense_layer(suffix, layer),
            // The text trunk of Qwen3-VL is dense `qwen3`'s: same 11 tensors per
            // layer under the same names (read off the real 4B header).
            ModelFamily::Qwen3Vl => qwen::map_qwen3_dense_layer(suffix, layer),
            ModelFamily::MiniMaxM2 => minimax::map_layer(suffix, layer),
            ModelFamily::Deepseek2 => deepseek2::map_deepseek2_layer(suffix, layer),
            ModelFamily::Lfm3 => lfm3::map_lfm3_layer(suffix, layer),
            ModelFamily::MuseGlimmer => muse::map_muse_layer(suffix, layer),
            ModelFamily::NemotronH => nemotron_h::map_layer(suffix, layer),
            // Neither of the first two is published as a GGUF; an unmapped
            // name is the right answer rather than a neighbour's table,
            // which would map names these families do not have.
            //
            // `qwen4_exp` IS published as a GGUF and is unmapped anyway. Its
            // trunk names would largely fall out of Qwen 3.6's table, and
            // that is exactly the trap: borrowing it would map the shared
            // two thirds and silently drop the n-gram shards, the
            // hyper-connections and the indexer, which is a partial install
            // that opens. Unmapped until the whole file has a table.
            //
            // `qwen3_vl` is in `qwen4_exp`'s position: real GGUFs exist
            // (llama.cpp has carried the architecture since 2025), its trunk
            // names would largely fall out of a neighbour's table, and a
            // converter's tower naming is unparsed here. This port ingests
            // its MLX safetensors, so unmapped until the whole file has a
            // table.
            ModelFamily::DeepseekV4Flash
            | ModelFamily::Flint
            | ModelFamily::UnlimitedOcr2
            | ModelFamily::Inkling2Loop
            // No GGUF exists; MLX-safetensors intake only.
            | ModelFamily::MistralLarge5
            | ModelFamily::AceFlashLoop => None,
        }
        .ok_or_else(unmapped);
    }

    // `lfm3`'s own top-level rows come first. There `rope_freqs.weight` maps
    // to `ZeroTailRopeFreqs`, whose bytes the walk verifies before writing.
    if family == ModelFamily::Lfm3 {
        if let Some(mapping) = lfm3::map_lfm3_top_level(name) {
            return Ok(mapping);
        }
    }
    // `gemma4` carries the same zero-tail encoding as `lfm3`, for its full
    // layers' partial rotation (read off the 26B and 31B files: 64 ones,
    // then 192 x 1e30). The walk verifies the bytes before dropping it.
    if family == ModelFamily::Gemma4 && name == "rope_freqs.weight" {
        return Ok(GgufMapping::ZeroTailRopeFreqs);
    }
    // `llama` (Llama 3.x) carries it as per-pair rope divisors, read by
    // value at the walk. Only the `Llama` family: Qwen2/Qwen3/MiniMax share
    // the flow but publish no such vector, so for them it stays a refusal.
    if family == ModelFamily::Llama && name == "rope_freqs.weight" {
        return Ok(GgufMapping::LlamaRopeFreqFactors);
    }
    // Refused for every other family, before the table, so no family can
    // grow a row for it by accident. See `UnsupportedRopeScaling`: this used
    // to be an `Ignored` row, which is the one disposition that produces a
    // wrong model rather than an error.
    if name == "rope_freqs.weight" {
        return Err(GgufNameError::UnsupportedRopeScaling {
            name: name.to_string(),
        });
    }
    if family == ModelFamily::Qwen4Exp {
        if name == "per_layer_token_embd.weight" {
            return Ok(GgufMapping::Ignored {
                reason: "streamed to the Qwen4Exp IQ4_NL n-gram row store",
            });
        }
        if let Some(mapping) = qwen::map_qwen4_exp_top_level(name) {
            return Ok(mapping);
        }
    }
    map_top_level(name).ok_or_else(unmapped)
}

/// The GGUF `general.architecture` string for a family.
///
/// NOT the family's own `as_str()`. llama.cpp named Qwen 3.6's converter
/// after the 3.5 series it shares a graph with, so a real Qwen 3.6 GGUF
/// reports `qwen35moe`. Deriving this from `ModelFamily::as_str` would
/// silently fail to recognize every Qwen GGUF in the wild.
pub fn gguf_architecture(family: ModelFamily) -> Option<&'static str> {
    match family {
        ModelFamily::Gemma4 => Some("gemma4"),
        // Read off `ggml-org/gemma-3-1b-it-GGUF`.
        ModelFamily::Gemma3 => Some("gemma3"),
        ModelFamily::Gemma2 => Some("gemma2"),
        ModelFamily::QwenGdnMoe => Some("qwen35moe"),
        ModelFamily::Llama => Some("llama"),
        ModelFamily::Qwen3Moe => Some("qwen3moe"),
        ModelFamily::GptOss => Some("gpt-oss"),
        // The dense half drops the `moe` suffix rather than sharing the
        // string, which is what keeps `family_for_architecture` injective.
        // Read off `ornith-ai/Ornith-1.5-9B-GGUF`.
        ModelFamily::QwenGdnDense => Some("qwen35"),
        // Read off `XHToken/Spark-X2.5-4B-GGUF`'s Q4_K_M: the GGUF
        // architecture string and the HF `model_type` agree here, and the
        // conventions are an upstream llama.cpp merge rather than a fork.
        ModelFamily::Spark25 => Some("spark2_5"),
        // Read off llama.cpp's own `gguf-py/gguf/constants.py`
        // (`MODEL_ARCH.QWEN3 => "qwen3"`) and confirmed against the real
        // `Qwen/Qwen3-4B-GGUF` header, distinct from `qwen3moe` above.
        ModelFamily::Qwen3Dense => Some("qwen3"),
        ModelFamily::MiniMaxM2 => Some("minimax-m2"),
        ModelFamily::Qwen2Dense => Some("qwen2"),
        // Read off the V2-Lite header itself (`general.architecture`), and
        // the same spelling the HF `model_type` takes modulo the underscore.
        ModelFamily::Deepseek2 => Some("deepseek2"),
        // Read off `LiquidAI/LFM3-1.7B-GGUF`; agrees with the HF
        // `model_type`.
        ModelFamily::Lfm3 => Some("lfm3"),
        // Read off `ggml-org/Muse-Glimmer-30B-GGUF`: llama.cpp HYPHENATES it,
        // where the HF `model_type` is `muse_glimmer`.
        ModelFamily::MuseGlimmer => Some("muse-glimmer"),
        // Read off `Qwen/Qwen3-VL-4B-Instruct-GGUF`: llama.cpp's text-trunk
        // architecture, distinct from `qwen3vlmoe` (the MoE family's row).
        ModelFamily::Qwen3Vl => Some("qwen3vl"),
        // Read off `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`. llama.cpp
        // writes the dense Nemotron-H 1 models as `nemotron_h`, which stays
        // unrecognized.
        ModelFamily::NemotronH => Some("nemotron_h_moe"),
        // Neither of the first two is published as a GGUF. `None` is the
        // honest answer: inventing a string here would make
        // `family_for_architecture` claim to recognize a file that does not
        // exist.
        //
        // `qwen4_exp` is the opposite case and lands on the same answer.
        // Real GGUFs exist (unsloth's, bartowski's), so a string COULD be
        // read off one -- but this function feeds `family_for_architecture`,
        // whose whole contract is the architectures that RUN, and this port
        // refuses the GGUF at `gguf_config`. `Some` here would let a caller
        // mistake recognition for support, which is the distinction this
        // table exists to keep.
        //
        // `qwen3_vl` is in `qwen4_exp`'s position: GGUFs exist and this
        // port ingests the MLX safetensors instead.
        ModelFamily::DeepseekV4Flash
        | ModelFamily::Qwen4Exp
        // llama.cpp's port (ggml-org/llama.cpp#30928) is unmerged and the
        // published Q4_1 is not an executable block type here.
        | ModelFamily::Flint
        // No GGUF conversion exists, and llama.cpp has no DASH attention.
        | ModelFamily::UnlimitedOcr2
        // GGUFs exist, but this port ingests the HF safetensors (the GGUF
        // walk refuses it at `gguf_config`), so recognizing one would claim
        // support that is not there.
        | ModelFamily::Inkling2Loop
        // No GGUF conversion exists.
        | ModelFamily::MistralLarge5
        | ModelFamily::AceFlashLoop => None,
    }
}

/// Resolve a GGUF `general.architecture` string to a family, for the
/// architectures that RUN.
///
/// The table lives in `crate::arch_registry`, which also carries the
/// recognized-but-unported strings; those return `None` here on purpose, so
/// no caller can mistake recognition for support (ROADMAP Phase M Stage 1).
pub fn family_for_architecture(arch: &str) -> Option<ModelFamily> {
    match crate::arch_registry::gguf_arch_support(arch) {
        Some(crate::arch_registry::ArchSupport::Supported(family)) => Some(family),
        _ => None,
    }
}
