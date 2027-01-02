//! Quantize-on-install: present an UNQUANTIZED safetensors checkpoint to the
//! MLX walk as the exact checkpoint `mlx_lm.convert` would have published.
//!
//! **Why a source layer and not a writer arm.** Every writer in
//! `gemma4_checkpoint` already ingests MLX-quantized shards, and repack's
//! both-writers rule (`crates/repack/AGENTS.md`) says a new arm must exist in
//! the streamed and the one-shot writer alike or a fixture tests a path no
//! real install takes. Rewriting the SOURCE instead (headers plus a
//! [`RangeSource`] that serves synthesized bytes) leaves every writer, the
//! MTP path and the vision path untouched, and makes the claim testable on
//! bytes: the virtual view of `mlx-community/...-bf16` must equal the real
//! `mlx-community/...-4bit` file tensor for tensor
//! (`tests/mlx_quantize_parity_network.rs`).
//!
//! What the view does, per tensor of the `language_model.` trunk:
//!
//! - A rank-2 float `.weight` whose columns are whole 64-element groups is
//!   replaced by the `U32` weight plus BF16 `.scales` / `.biases` triple
//!   [`compute::quant_mlx`] produces, which is `mx.quantize` byte for byte.
//! - For a checkpoint in the HF transformers layout, the five trunk RMSNorm
//!   kinds get `+1`, which mlx-vlm's `sanitize` bakes in and the runtime
//!   expects (`docs/MTP.md`). `linear_attn.norm` does NOT, and neither does
//!   anything under `mtp.`. Both relations were read off the real HF and MLX
//!   copies of the same weights, not remembered.
//! - Everything else (norms in MLX layout, `conv1d`, `A_log`, `dt_bias`, the
//!   vision tower, the MTP head) is served verbatim and takes the walk's own
//!   narrowing path.
//!
//! Admission is per family ([`family_admits_quantize_on_install`]) and needs
//! that family's own real gate, not this module's say-so. Plain dense
//! `qwen3` was gated by `tests/qwen3_quantize_parity_local.rs` against
//! `Qwen/Qwen3-4B` and `mlx-community/Qwen3-4B-4bit`.

use std::cell::RefCell;
use std::collections::BTreeMap;

use model_io::ModelFamily;

use crate::ranged_download::{DownloadError, RangeSource};
use crate::safetensors_header::{SafetensorsHeader, TensorInfo};

/// Bit widths quantize-on-install can write. Each has kernels only at its own
/// group size ([`group_for`]), the shapes `is_supported_affine_shape` admits.
pub fn is_supported_quantize_bits(bits: u32) -> bool {
    matches!(bits, 2 | 4 | 8)
}

/// The group size the kernels dispatch for `bits`: 64 for 4- and 8-bit, 128
/// for 2-bit.
pub fn group_for(bits: u32) -> u32 {
    if bits == 2 {
        128
    } else {
        64
    }
}

/// The companion (scales and biases) dtype the walk reads for `bits`: the
/// 1- and 2-bit paths require F16, the 4- and 8-bit paths take BF16.
fn companion_dtype(bits: u32) -> &'static str {
    if bits <= 2 {
        "F16"
    } else {
        "BF16"
    }
}

/// Families whose unquantized checkpoints may be quantized on install.
///
/// Each was admitted against its own tensor relations, not qwen35's: see
/// [`shifts_norms`] and [`canonicalize_for_family`].
pub fn family_admits_quantize_on_install(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::QwenGdnDense
            | ModelFamily::QwenGdnMoe
            | ModelFamily::Qwen2Dense
            | ModelFamily::Qwen3Dense
            | ModelFamily::Qwen3Vl
            | ModelFamily::Gemma4
            | ModelFamily::MuseGlimmer
    )
}

/// A reason this CONFIG cannot be quantized on install, for the families
/// where some variants share a `model_type` with a supported one.
///
/// Gemma4 is admitted for the dense text trunk of `gemma-4-31B-it` only
/// (the one layout read off real bytes). The same family also covers variants
/// whose tensors this view does not model, and `parse_gemma4_config` ignores
/// the fields that mark them, so without this an install would be written
/// and run with wrong output:
///
/// - per-layer embeddings (`hidden_size_per_layer_input > 0`: E2B, E4B),
///   which the runtime hardcodes off (`PleConfig::NONE`);
/// - shared KV layers (`num_kv_shared_layers > 0`, the same models);
/// - the MoE block (`enable_moe_block`: 26B-A4B), whose rank-3 experts and
///   INT8 router are not synthesized for Gemma4;
/// - the `gemma4_unified` root (12B), whose HF layout was not read.
pub fn quantize_refusal(family: ModelFamily, config: &serde_json::Value) -> Option<String> {
    if config.get("model_type").and_then(|v| v.as_str()) == Some("minicpmv4_6") {
        // The upstream BF16 repo spells the tower `model.vision_tower.*` with
        // a channels-first patch embedding, neither of which the walk reads,
        // and no BF16 conversion of this wrapper was ever quantized here.
        return Some(
            "quantize-on-install is not wired for the minicpmv4_6 wrapper; use a 4-bit or \
             8-bit MLX conversion (mlx-community/MiniCPM-V-4.6-4bit)"
                .into(),
        );
    }
    if family == ModelFamily::MuseGlimmer {
        // The family string also reaches the DFlash drafter
        // (`Muse-Glimmer-30B-assistant`) and any wrapper; only the plain
        // model's layout was read.
        let root = config.get("model_type").and_then(|v| v.as_str());
        if root.is_some() && root != Some("muse_glimmer") {
            return Some(format!(
                "quantize-on-install is verified for model_type muse_glimmer only, not {}",
                root.unwrap_or_default()
            ));
        }
        return None;
    }
    if family == ModelFamily::Llama {
        // The Idefics3 / SmolVLM wrappers install pre-quantized only: their
        // trunk spelling and tower were never run through quantize-on-install
        // (`docs/IDEFICS3_VISION_PHASE0.md`).
        let root = config.get("model_type").and_then(|v| v.as_str());
        if matches!(root, Some("idefics3") | Some("smolvlm")) {
            return Some(
                "quantize-on-install is not wired for the idefics3 / smolvlm wrappers; use a \
                 4-bit or 8-bit MLX conversion"
                    .into(),
            );
        }
        return None;
    }
    if family != ModelFamily::Gemma4 {
        return None;
    }
    let tc = config.get("text_config").unwrap_or(config);
    let num = |k: &str| tc.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    if num("hidden_size_per_layer_input") > 0 {
        return Some(
            "this Gemma 4 variant uses per-layer embeddings (E2B/E4B), which quantize-on-install              does not support"
                .into(),
        );
    }
    if num("num_kv_shared_layers") > 0 {
        return Some(
            "this Gemma 4 variant shares KV across layers, which quantize-on-install does not \
             support"
                .into(),
        );
    }
    if tc.get("enable_moe_block").and_then(|v| v.as_bool()) == Some(true) || num("num_experts") > 0
    {
        return Some(
            "quantize-on-install is not wired for the Gemma 4 MoE variant (26B-A4B); only the \
             dense text trunk is"
                .into(),
        );
    }
    let root = config.get("model_type").and_then(|v| v.as_str());
    if root != Some("gemma4") && root.is_some() {
        return Some(format!(
            "quantize-on-install is verified for model_type gemma4 only, not {}",
            root.unwrap_or_default()
        ));
    }
    None
}

/// Whether `family` can write `bits` through quantize-on-install. The Qwen
/// MoE routed kernels read 3- or 4-bit experts only, and 3-bit has no group-64
/// affine writer here, so a MoE install is 4-bit.
pub fn family_supports_bits(family: ModelFamily, bits: u32) -> bool {
    is_supported_quantize_bits(bits) && (family != ModelFamily::QwenGdnMoe || bits == 4)
}

/// Tensors `mlx_lm.convert` quantizes at 8 bits whatever the model's width:
/// the Qwen MoE router and the shared-expert gate (read off the published
/// `mlx-community/Qwen3.6-35B-A3B-4bit` config, which lists exactly these two
/// per layer; the shared-expert projections stay at the default width).
fn forced_bits(family: ModelFamily, name: &str, bits: u32) -> u32 {
    if family == ModelFamily::QwenGdnMoe
        && (name.ends_with(".mlp.gate.weight") || name.ends_with(".mlp.shared_expert_gate.weight"))
    {
        8
    } else {
        bits
    }
}

/// Whether the family's MLX conversion bakes a `+1` into its trunk RMSNorms.
///
/// The qwen35 GDN trunks, dense and MoE, are zero-centred (`docs/MTP.md`; the
/// MoE relation was read off Qwen/Qwen3.6-35B-A3B against its mlx-community
/// 4-bit copy: +1 on the five trunk norms, none on `linear_attn.norm`). The
/// Qwen2 and Qwen3-VL runtime reads plain `x * w` norms
/// (`encode_rms_norm_bf16w`), so HF and MLX carry the same bytes there and the
/// view must not shift them.
pub fn shifts_norms(family: ModelFamily) -> bool {
    matches!(family, ModelFamily::QwenGdnDense | ModelFamily::QwenGdnMoe)
}

/// Rename a checkpoint's HF trunk spelling onto the MLX one the walk
/// classifies, by family. The returned layout only ever drives the norm shift
/// and the conv relabel, so a family without either always answers `Mlx`.
///
/// Qwen2 text-only checkpoints spell the trunk `model.*` in BOTH HF and MLX;
/// `canonicalize_qwen2_header` renames that and runs later in the install
/// walk, so nothing happens here (running the qwen35 map first would turn a
/// bare `lm_head.` into `language_model.lm_head.` and make that second pass
/// refuse the file as mixed). A Qwen2.5-VL export uses
/// `model.language_model.*`, which the shared map handles.
pub fn canonicalize_for_family(
    family: ModelFamily,
    headers: &mut [SafetensorsHeader],
) -> Result<SourceLayout, String> {
    match family {
        ModelFamily::QwenGdnDense | ModelFamily::QwenGdnMoe => {
            canonicalize_qwen35_hf_headers(headers)
        }
        ModelFamily::Qwen3Vl => {
            canonicalize_qwen35_hf_headers(headers)?;
            Ok(SourceLayout::Mlx)
        }
        // Text-only Qwen3 spells the trunk `model.*` in HF and MLX alike, and
        // its norms are plain `x * w`, so nothing happens here; the later
        // `canonicalize_qwen2_header` does the rename.
        ModelFamily::Qwen3Dense => Ok(SourceLayout::Mlx),
        ModelFamily::Qwen2Dense => {
            let nested = headers.iter().any(|h| {
                h.tensors
                    .keys()
                    .any(|k| k.starts_with("model.language_model."))
            });
            if nested {
                canonicalize_qwen35_hf_headers(headers)?;
            }
            Ok(SourceLayout::Mlx)
        }
        ModelFamily::Gemma4 => canonicalize_gemma4_hf_headers(headers),
        ModelFamily::MuseGlimmer => canonicalize_muse_hf_headers(headers),
        other => Err(format!(
            "quantize-on-install is not wired for the {} family",
            other.as_str()
        )),
    }
}

/// HF transformers to MLX spelling for a Gemma 4 checkpoint, across all
/// shards. Read off `google/gemma-4-31B-it` against
/// `mlx-community/gemma-4-31b-it-4bit`: the trunk moves from
/// `model.language_model.*` to `language_model.model.*`, the towers from
/// `model.vision_tower.*` / `model.embed_vision.*` to their bare names (the
/// walk then buckets them as excluded), layer tensor names are identical, and
/// norms and `layer_scalar` carry the same bytes in both, so the layout is
/// always [`SourceLayout::Mlx`]. A name still under `model.` afterwards is one
/// this mapping has not seen, and is refused rather than passed on.
pub fn canonicalize_gemma4_hf_headers(
    headers: &mut [SafetensorsHeader],
) -> Result<SourceLayout, String> {
    const MAP: [(&str, &str); 5] = [
        ("model.language_model.", "language_model.model."),
        ("model.vision_tower.", "vision_tower."),
        ("model.embed_vision.", "embed_vision."),
        ("model.audio_tower.", "audio_tower."),
        ("lm_head.", "language_model.lm_head."),
    ];
    let any = |pred: &dyn Fn(&str) -> bool| {
        headers
            .iter()
            .any(|h| h.tensors.keys().any(|k| pred(k.as_str())))
    };
    let has_hf = any(&|k| MAP.iter().any(|(src, _)| k.starts_with(src)));
    if has_hf && any(&|k| k.starts_with("language_model.")) {
        return Err(
            "checkpoint mixes the HF (model.language_model.*) and MLX (language_model.*) \
             tensor namespaces"
                .into(),
        );
    }
    if !has_hf {
        return Ok(SourceLayout::Mlx);
    }
    for header in headers.iter_mut() {
        let mut renamed = BTreeMap::new();
        for (name, info) in std::mem::take(&mut header.tensors) {
            let canonical = MAP
                .iter()
                .find_map(|(src, dst)| name.strip_prefix(src).map(|t| format!("{dst}{t}")))
                .unwrap_or(name);
            if canonical.starts_with("model.") {
                return Err(format!(
                    "{canonical}: a Gemma 4 tensor outside the trunk and tower prefixes this \
                     mapping was read against"
                ));
            }
            if renamed.insert(canonical.clone(), info).is_some() {
                return Err(format!("renaming creates duplicate tensor {canonical}"));
            }
        }
        header.tensors = renamed;
    }
    Ok(SourceLayout::Mlx)
}

/// HF to MLX spelling for a Muse Glimmer checkpoint, read off
/// `meta-models/Muse-Glimmer-30B` against `mlx-community/Muse-Glimmer-30B-4bit`:
/// the same prefix map as qwen35 (`model.language_model.` to
/// `language_model.model.`, bare `lm_head.` to `language_model.lm_head.`), and
/// the four per-layer norms plus the final norm are byte-identical in both
/// (centered values stored as they are), so there is no shift.
///
/// The vision tensors are DROPPED, in either spelling, so the install is
/// text-only. The MLX conversion quantizes the three vision-adapter matrices
/// and the combined-vision reader expects that; the HF tower's layout against
/// the MLX one was not read, so carrying it would build an install the reader
/// refuses or, worse, mis-reads. Vision comes from `pull-vision`.
pub fn canonicalize_muse_hf_headers(
    headers: &mut [SafetensorsHeader],
) -> Result<SourceLayout, String> {
    const VISION: [&str; 6] = [
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
        "vision_tower.",
        "vision_adapter.",
        "vision_projection.",
    ];
    for header in headers.iter_mut() {
        header
            .tensors
            .retain(|name, _| !VISION.iter().any(|p| name.starts_with(p)));
    }
    canonicalize_qwen35_hf_headers(headers)?;
    Ok(SourceLayout::Mlx)
}

/// Drop a stray `lm_head.weight` from a checkpoint whose config ties the
/// head to the embedding (mlx-lm's `sanitize` does the same). Left in, the
/// view would quantize it into a second matrix the tied install never reads.
pub fn drop_tied_lm_head(headers: &mut [SafetensorsHeader]) {
    for h in headers {
        h.tensors.remove("language_model.lm_head.weight");
    }
}

/// Where a qwen3_5 checkpoint's tensors live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceLayout {
    /// `language_model.model.*`, norms already shifted (mlx-community bf16).
    Mlx,
    /// `model.language_model.*` and a bare `lm_head.*` (a transformers
    /// export). Norms are zero-centred and need the shift.
    HfTransformers,
}

const HF_PREFIXES: [(&str, &str); 2] = [
    ("model.language_model.", "language_model.model."),
    ("lm_head.", "language_model.lm_head."),
];

/// Rename a qwen3_5 checkpoint's HF transformers trunk names onto the MLX
/// spelling the walk classifies, across ALL shards, and say which layout it
/// was. `model.visual.` is left for `canonicalize_vision_header`, and
/// `mtp.` is already the walk's spelling.
///
/// A checkpoint mixing the two layouts is refused: one half would get the
/// norm shift and the other would not.
pub fn canonicalize_qwen35_hf_headers(
    headers: &mut [SafetensorsHeader],
) -> Result<SourceLayout, String> {
    let any = |pred: &dyn Fn(&str) -> bool| {
        headers
            .iter()
            .any(|h| h.tensors.keys().any(|k| pred(k.as_str())))
    };
    let has_hf = any(&|k| HF_PREFIXES.iter().any(|(src, _)| k.starts_with(src)));
    let has_mlx = any(&|k| k.starts_with("language_model."));
    if has_hf && has_mlx {
        return Err(
            "checkpoint mixes the HF (model.language_model.*) and MLX (language_model.*) \
             tensor namespaces"
                .into(),
        );
    }
    if !has_hf {
        return Ok(SourceLayout::Mlx);
    }
    for header in headers.iter_mut() {
        let mut renamed = BTreeMap::new();
        for (name, info) in std::mem::take(&mut header.tensors) {
            let canonical = HF_PREFIXES
                .iter()
                .find_map(|(src, dst)| name.strip_prefix(src).map(|t| format!("{dst}{t}")))
                .unwrap_or(name);
            if renamed.insert(canonical.clone(), info).is_some() {
                return Err(format!("renaming creates duplicate tensor {canonical}"));
            }
        }
        header.tensors = renamed;
    }
    Ok(SourceLayout::HfTransformers)
}

/// Trunk RMSNorms that carry mlx-vlm's `+1`, matched on the canonical name.
fn takes_norm_shift(name: &str) -> bool {
    name.starts_with("language_model.")
        && (name.ends_with(".input_layernorm.weight")
            || name.ends_with(".post_attention_layernorm.weight")
            || name.ends_with(".self_attn.q_norm.weight")
            || name.ends_with(".self_attn.k_norm.weight")
            || name == "language_model.model.norm.weight")
}

/// A trunk matrix this view quantizes at `bits` (columns must be whole groups).
fn quantizes(name: &str, info: &TensorInfo, bits: u32) -> bool {
    name.starts_with("language_model.")
        && name.ends_with(".weight")
        && info.shape.len() == 2
        && matches!(info.dtype.as_str(), "BF16" | "F16" | "F32")
        && info.shape[1] % group_for(bits) as u64 == 0
}

/// A rank-2 float trunk matrix the view would have to serve raw because its
/// columns are not whole groups. Serving it raw yields an install with no
/// kernel for it, so refuse instead.
fn is_unalignable_trunk_matrix(name: &str, info: &TensorInfo, bits: u32) -> bool {
    name.starts_with("language_model.")
        && name.ends_with(".weight")
        && info.shape.len() == 2
        && matches!(info.dtype.as_str(), "BF16" | "F16" | "F32")
        && info.shape[1] % group_for(bits) as u64 != 0
}

/// `(prefix, role)` of a fused HF routed-expert tensor
/// (`<prefix>.experts.gate_up_proj` or `<prefix>.experts.down_proj`, rank 3,
/// no `.weight` suffix).
fn fused_experts(name: &str, info: &TensorInfo) -> Option<(String, &'static str)> {
    if !name.starts_with("language_model.")
        || info.shape.len() != 3
        || !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32")
    {
        return None;
    }
    [("gate_up_proj", "gate_up"), ("down_proj", "down")]
        .iter()
        .find_map(|(tail, role)| {
            name.strip_suffix(&format!(".experts.{tail}"))
                .map(|p| (p.to_string(), *role))
        })
}

/// `<prefix>.experts.<N>.<proj>.weight`: the per-expert HF spelling of an
/// older MoE export. Not read off any real checkpoint here, so it is refused
/// rather than guessed at.
fn is_per_expert_name(name: &str) -> bool {
    name.split(".experts.")
        .nth(1)
        .and_then(|t| t.split('.').next())
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
}

fn elem_bytes(dtype: &str) -> Result<usize, String> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        d => Err(format!("unsupported float dtype {d}")),
    }
}

fn decode_into(dtype: &str, raw: &[u8], out: &mut Vec<f32>) {
    out.clear();
    match dtype {
        "BF16" => out.extend(
            raw.chunks_exact(2)
                .map(|c| compute::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        "F16" => out.extend(
            raw.chunks_exact(2)
                .map(|c| compute::quant_1bit::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        "F32" => out.extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        _ => unreachable!("dtype checked by quantizes()"),
    }
}

/// The mean of every trunk `input_layernorm` / `post_attention_layernorm`
/// element, the cross-check on the layout decision. mlx layout sits near 1,
/// a zero-centred export near 0 (measured: +1.03 / -0.11 per kind against
/// +0.03 / -0.11 + 1 on the same weights). The name prefix DECIDES the shift;
/// this only refuses a checkpoint whose bytes contradict its names
/// (precedent: `fish_drama3`'s aggregate-mean refusal).
pub fn check_norm_layout(
    headers: &[SafetensorsHeader],
    sources: &[&dyn RangeSource],
    layout: SourceLayout,
) -> Result<f32, String> {
    let mut sum = 0f64;
    let mut n = 0usize;
    let mut buf = Vec::new();
    for (h, s) in headers.iter().zip(sources) {
        for (name, info) in &h.tensors {
            if !(name.starts_with("language_model.")
                && (name.ends_with(".input_layernorm.weight")
                    || name.ends_with(".post_attention_layernorm.weight")))
            {
                continue;
            }
            elem_bytes(&info.dtype).map_err(|e| format!("{name}: {e}"))?;
            let (a, b) = h
                .absolute_range(name)
                .ok_or_else(|| format!("{name}: range"))?;
            let raw = s.read_range(a, b).map_err(|e| format!("{name}: {e}"))?;
            decode_into(&info.dtype, &raw, &mut buf);
            sum += buf.iter().map(|&v| v as f64).sum::<f64>();
            n += buf.len();
        }
    }
    if n == 0 {
        return Err("no trunk layernorms found to check the norm layout against".into());
    }
    let mean = (sum / n as f64) as f32;
    let looks_shifted = mean > 0.5;
    match (layout, looks_shifted) {
        (SourceLayout::Mlx, true) | (SourceLayout::HfTransformers, false) => Ok(mean),
        (SourceLayout::Mlx, false) => Err(format!(
            "tensor names are the MLX layout (norms expected pre-shifted, mean near 1) but the \
             trunk layernorms average {mean:.3}; refusing rather than guessing the shift"
        )),
        (SourceLayout::HfTransformers, true) => Err(format!(
            "tensor names are the HF layout (norms expected zero-centred, mean near 0) but the \
             trunk layernorms average {mean:.3}; refusing rather than applying a second +1"
        )),
    }
}

#[derive(Debug, Clone)]
enum Item {
    /// Serve the source bytes at this absolute range.
    Verbatim { start: u64 },
    /// Serve the source tensor with every element `+1`, in its own dtype.
    Shifted { start: u64, end: u64, dtype: String },
    /// One plane of the quantized triple for `base`.
    Plane { base: String, plane: Plane },
    /// One plane of a rank-3 routed-expert tensor `[experts, out_rows, ..]`
    /// cut out of the quantized fused matrix `base`
    /// (`[experts * src_rows, cols]` as rows). Quantization is per row, so
    /// quantizing the fused matrix once and gathering rows `row_off..row_off +
    /// out_rows` of every expert gives exactly what quantizing the split
    /// tensor would.
    Expert {
        base: String,
        plane: Plane,
        experts: usize,
        out_rows: usize,
        src_rows: usize,
        row_off: usize,
    },
}

/// A float source tensor the view quantizes, as a `rows x cols` matrix.
#[derive(Debug, Clone)]
struct QSource {
    dtype: String,
    rows: usize,
    cols: usize,
    start: u64,
    end: u64,
    bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plane {
    Weight,
    Scales,
    Biases,
}

pub(crate) struct Quantized {
    pub(crate) weight: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) biases: Vec<u8>,
}

/// One shard as the walk should see it.
pub struct QuantizedShard<'a> {
    header: SafetensorsHeader,
    inner: &'a dyn RangeSource,
    /// `(virtual absolute start, end, item)`, sorted by start.
    items: Vec<(u64, u64, Item)>,
    sources: BTreeMap<String, QSource>,
    /// `(base, bits)` for every tensor quantized at a width other than the
    /// install's default, which the writer needs as `bits_overrides`.
    overrides: Vec<(String, u32)>,
    /// The most recent quantized bases, oldest first. The walk reads a
    /// triple's planes back to back, and a routed layer's gate and up planes
    /// are both cut from one fused matrix, so a few entries turn many
    /// quantizations into one.
    cache: RefCell<Vec<(String, std::rc::Rc<Quantized>)>>,
}

/// Quantized matrices kept at once: the fused gate_up matrix and the down
/// matrix of one routed layer, plus one spare.
const CACHE_ENTRIES: usize = 3;

impl<'a> QuantizedShard<'a> {
    /// The virtual header to register in `Gemma4Shards`.
    pub fn header(&self) -> &SafetensorsHeader {
        &self.header
    }

    /// The source tensors this shard quantizes, for the install log.
    pub fn quantized_count(&self) -> usize {
        self.sources.len()
    }

    /// `(base path, bits)` for every tensor written at a width other than the
    /// install's default (the Qwen MoE router and shared-expert gate), to be
    /// merged into the writer's `Gemma4Quant::bits_overrides`.
    pub fn bits_overrides(&self) -> &[(String, u32)] {
        &self.overrides
    }

    fn planes(&self, base: &str) -> Result<std::rc::Rc<Quantized>, DownloadError> {
        // A separate statement: an `if let` on the borrow would hold it across
        // the `borrow_mut` below.
        let hit_at = self.cache.borrow().iter().position(|(b, _)| b == base);
        if let Some(i) = hit_at {
            let mut c = self.cache.borrow_mut();
            let hit = c.remove(i);
            let q = hit.1.clone();
            c.push(hit);
            return Ok(q);
        }
        let src = self
            .sources
            .get(base)
            .ok_or_else(|| DownloadError::Request(format!("no source for {base}")))?;
        let raw = self.inner.read_range(src.start, src.end)?;
        let q = std::rc::Rc::new(quantize_matrix(
            &src.dtype, &raw, src.rows, src.cols, src.bits,
        ));
        let mut c = self.cache.borrow_mut();
        if c.len() >= CACHE_ENTRIES {
            c.remove(0);
        }
        c.push((base.to_string(), q.clone()));
        Ok(q)
    }
}

/// Quantize a row-major `rows x cols` matrix, rows split across threads.
pub(crate) fn quantize_matrix(
    dtype: &str,
    raw: &[u8],
    rows: usize,
    cols: usize,
    bits: u32,
) -> Quantized {
    let eb = if dtype == "F32" { 4 } else { 2 };
    let row_w = cols * bits as usize / 8;
    let row_g = cols / group_for(bits) as usize * 2;
    let mut weight = vec![0u8; rows * row_w];
    let mut scales = vec![0u8; rows * row_g];
    let mut biases = vec![0u8; rows * row_g];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(rows.max(1));
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (((w, sc), bi), r) in weight
            .chunks_mut(per * row_w)
            .zip(scales.chunks_mut(per * row_g))
            .zip(biases.chunks_mut(per * row_g))
            .zip(raw.chunks(per * cols * eb))
        {
            s.spawn(move || {
                let mut row = Vec::with_capacity(cols);
                for (i, src) in r.chunks_exact(cols * eb).enumerate() {
                    decode_into(dtype, src, &mut row);
                    // Exhaustive on purpose: a new width must not fall into
                    // the 8-bit arm.
                    let (p, sv, bv) = match bits {
                        2 => {
                            let q = compute::quant_mlx::quantize_int2_affine_mlx(&row);
                            (q.packed, q.scales, q.biases)
                        }
                        4 => {
                            let q = compute::quant_mlx::quantize_int4_affine_mlx(&row);
                            (q.packed, q.scales, q.biases)
                        }
                        8 => {
                            let q = compute::quant_mlx::quantize_int8_affine_mlx(&row);
                            (q.packed, q.scales, q.biases)
                        }
                        other => unreachable!("bits {other} checked by is_supported_quantize_bits"),
                    };
                    w[i * row_w..(i + 1) * row_w].copy_from_slice(&p);
                    for (j, (s16, b16)) in sv.iter().zip(&bv).enumerate() {
                        let o = i * row_g + j * 2;
                        sc[o..o + 2].copy_from_slice(&s16.to_le_bytes());
                        bi[o..o + 2].copy_from_slice(&b16.to_le_bytes());
                    }
                }
            });
        }
    });
    Quantized {
        weight,
        scales,
        biases,
    }
}

fn shift_bytes(dtype: &str, raw: &[u8]) -> Vec<u8> {
    match dtype {
        "BF16" => raw
            .chunks_exact(2)
            .flat_map(|c| {
                let v = compute::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) + 1.0;
                compute::f32_to_bf16(v).to_le_bytes()
            })
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .flat_map(|c| {
                let v = compute::quant_1bit::f16_to_f32(u16::from_le_bytes([c[0], c[1]])) + 1.0;
                compute::quant_1bit::f32_to_f16(v).to_le_bytes()
            })
            .collect(),
        "F32" => raw
            .chunks_exact(4)
            .flat_map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + 1.0).to_le_bytes())
            .collect(),
        _ => unreachable!("dtype checked at build"),
    }
}

impl RangeSource for QuantizedShard<'_> {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        let idx = self.items.partition_point(|(s, _, _)| *s <= start);
        let bad = || DownloadError::InvalidRange {
            start,
            end_exclusive,
        };
        let (vs, ve, item) = idx.checked_sub(1).map(|i| &self.items[i]).ok_or_else(bad)?;
        if end_exclusive > *ve || end_exclusive < start {
            return Err(bad());
        }
        let (lo, hi) = ((start - vs) as usize, (end_exclusive - vs) as usize);
        let bytes = match item {
            Item::Verbatim { start: a } => {
                return self.inner.read_range(a + lo as u64, a + hi as u64)
            }
            Item::Shifted {
                start: a,
                end: b,
                dtype,
            } => shift_bytes(dtype, &self.inner.read_range(*a, *b)?),
            Item::Plane { base, plane } => {
                let q = self.planes(base)?;
                let v = match plane {
                    Plane::Weight => &q.weight,
                    Plane::Scales => &q.scales,
                    Plane::Biases => &q.biases,
                };
                return Ok(v[lo..hi].to_vec());
            }
            Item::Expert {
                base,
                plane,
                experts,
                out_rows,
                src_rows,
                row_off,
            } => {
                let q = self.planes(base)?;
                let src = &self.sources[base];
                let v = match plane {
                    Plane::Weight => &q.weight,
                    Plane::Scales => &q.scales,
                    Plane::Biases => &q.biases,
                };
                // Bytes of one row of this plane, then walk the requested
                // byte range one output row at a time.
                let row_w = v.len() / src.rows;
                debug_assert_eq!(src.rows, experts * src_rows);
                let mut out = Vec::with_capacity(hi - lo);
                let mut pos = lo;
                while pos < hi {
                    let r = pos / row_w;
                    let within = pos % row_w;
                    let take = (row_w - within).min(hi - pos);
                    let (e, i) = (r / out_rows, r % out_rows);
                    let s = (e * src_rows + row_off + i) * row_w + within;
                    out.extend_from_slice(&v[s..s + take]);
                    pos += take;
                }
                return Ok(out);
            }
        };
        Ok(bytes[lo..hi].to_vec())
    }
}

/// Build the quantized view of every shard. `headers` must already be
/// canonicalized (trunk renamed, vision renamed); `layout` comes from
/// [`canonicalize_qwen35_hf_headers`] and only decides the norm shift.
pub fn quantize_on_install_shards<'a>(
    headers: &[SafetensorsHeader],
    sources: &[&'a dyn RangeSource],
    bits: u32,
    layout: SourceLayout,
) -> Result<Vec<QuantizedShard<'a>>, String> {
    quantize_on_install_shards_for(ModelFamily::QwenGdnDense, headers, sources, bits, layout)
}

/// [`quantize_on_install_shards`] for a named family, which decides the
/// tensors served at a forced width (`forced_bits`) and the routed-expert
/// synthesis of the Qwen MoE.
pub fn quantize_on_install_shards_for<'a>(
    family: ModelFamily,
    headers: &[SafetensorsHeader],
    sources: &[&'a dyn RangeSource],
    bits: u32,
    layout: SourceLayout,
) -> Result<Vec<QuantizedShard<'a>>, String> {
    if !family_supports_bits(family, bits) {
        return Err(format!(
            "quantize-on-install writes 4- or 8-bit at group 64 or 2-bit at group 128, and \
             only 4-bit for the Qwen MoE (its routed kernels read 3- or 4-bit experts); \
             not {bits}-bit for {}",
            family.as_str()
        ));
    }
    let default_bits = bits;
    let mut out = Vec::with_capacity(headers.len());
    for (h, &src) in headers.iter().zip(sources) {
        // A real header never carries an MLX companion next to a float
        // matrix; if one does, this is not the checkpoint the probe saw.
        if let Some(k) = h
            .tensors
            .keys()
            .find(|k| k.ends_with(".scales") || k.ends_with(".biases"))
        {
            return Err(format!(
                "{k}: an unquantized checkpoint should carry no MLX companion planes"
            ));
        }
        let mut tensors = BTreeMap::new();
        let mut items = Vec::new();
        let mut qsources = BTreeMap::new();
        let mut overrides: Vec<(String, u32)> = Vec::new();
        // Virtual data region starts right after an empty header.
        let header_len = 0u64;
        let base_abs = 8 + header_len;
        let mut cursor = 0u64;
        let mut push = |name: String,
                        dtype: &str,
                        shape: Vec<u64>,
                        len: u64,
                        item: Item,
                        tensors: &mut BTreeMap<String, TensorInfo>,
                        items: &mut Vec<(u64, u64, Item)>| {
            tensors.insert(
                name,
                TensorInfo {
                    dtype: dtype.to_string(),
                    shape,
                    data_offsets: (cursor, cursor + len),
                },
            );
            items.push((base_abs + cursor, base_abs + cursor + len, item));
            cursor += len;
        };
        for (name, info) in &h.tensors {
            let (a, b) = h
                .absolute_range(name)
                .ok_or_else(|| format!("{name}: range overflows"))?;
            if family == ModelFamily::QwenGdnMoe && is_per_expert_name(name) {
                return Err(format!(
                    "{name}: per-expert routed weights are not supported; quantize-on-install \
                     reads the fused experts.gate_up_proj / experts.down_proj layout of the \
                     published Qwen 3.6 MoE checkpoints"
                ));
            }
            if family == ModelFamily::QwenGdnMoe {
                if let Some((prefix, role)) = fused_experts(name, info) {
                    let (experts, rows, cols) = (
                        info.shape[0] as usize,
                        info.shape[1] as usize,
                        info.shape[2] as usize,
                    );
                    let eb = elem_bytes(&info.dtype)?;
                    if (b - a) as usize != experts * rows * cols * eb {
                        return Err(format!("{name}: byte length does not match its shape"));
                    }
                    if cols % group_for(bits) as usize != 0 {
                        return Err(format!(
                            "{name}: {cols} columns are not a multiple of the group size {}",
                            group_for(bits)
                        ));
                    }
                    // (output name, rows per expert out, first source row)
                    let parts: Vec<(&str, usize, usize)> = if role == "gate_up" {
                        if rows % 2 != 0 {
                            return Err(format!("{name}: fused gate_up rows {rows} are odd"));
                        }
                        // gate is the first half of the fused rows, up the
                        // second (the transformers `chunk(2)` order).
                        vec![("gate_proj", rows / 2, 0), ("up_proj", rows / 2, rows / 2)]
                    } else {
                        vec![("down_proj", rows, 0)]
                    };
                    qsources.insert(
                        name.clone(),
                        QSource {
                            dtype: info.dtype.clone(),
                            rows: experts * rows,
                            cols,
                            start: a,
                            end: b,
                            bits,
                        },
                    );
                    let w_cols = (cols * bits as usize / 32) as u64;
                    let g = (cols / group_for(bits) as usize) as u64;
                    for (proj, out_rows, row_off) in parts {
                        let base = format!("{prefix}.switch_mlp.{proj}");
                        let (e, r) = (experts as u64, out_rows as u64);
                        for (suffix, plane, dtype, last, width) in [
                            ("weight", Plane::Weight, "U32", w_cols, 4u64),
                            ("scales", Plane::Scales, companion_dtype(bits), g, 2),
                            ("biases", Plane::Biases, companion_dtype(bits), g, 2),
                        ] {
                            push(
                                format!("{base}.{suffix}"),
                                dtype,
                                vec![e, r, last],
                                e * r * last * width,
                                Item::Expert {
                                    base: name.clone(),
                                    plane,
                                    experts,
                                    out_rows,
                                    src_rows: rows,
                                    row_off,
                                },
                                &mut tensors,
                                &mut items,
                            );
                        }
                    }
                    continue;
                }
            }
            let bits = forced_bits(family, name, bits);
            if is_unalignable_trunk_matrix(name, info, bits) {
                return Err(format!(
                    "{name}: shape {:?} has columns that are not a multiple of the {}-bit \
                     group size {}; the install has no kernel for an unquantized matrix, so \
                     this checkpoint cannot be quantized at {bits}-bit",
                    info.shape,
                    bits,
                    group_for(bits)
                ));
            }
            if quantizes(name, info, bits) {
                let rows = info.shape[0] as usize;
                let cols = info.shape[1] as usize;
                let eb = elem_bytes(&info.dtype)?;
                if (b - a) as usize != rows * cols * eb {
                    return Err(format!("{name}: byte length does not match its shape"));
                }
                let base = name.strip_suffix(".weight").unwrap().to_string();
                let w_cols = (cols * bits as usize / 32) as u64;
                let g = (cols / group_for(bits) as usize) as u64;
                let r = rows as u64;
                push(
                    name.clone(),
                    "U32",
                    vec![r, w_cols],
                    r * w_cols * 4,
                    Item::Plane {
                        base: base.clone(),
                        plane: Plane::Weight,
                    },
                    &mut tensors,
                    &mut items,
                );
                for (suffix, plane) in [("scales", Plane::Scales), ("biases", Plane::Biases)] {
                    push(
                        format!("{base}.{suffix}"),
                        companion_dtype(bits),
                        vec![r, g],
                        r * g * 2,
                        Item::Plane {
                            base: base.clone(),
                            plane,
                        },
                        &mut tensors,
                        &mut items,
                    );
                }
                if bits != default_bits {
                    overrides.push((base.clone(), bits));
                }
                qsources.insert(
                    base,
                    QSource {
                        dtype: info.dtype.clone(),
                        rows,
                        cols,
                        start: a,
                        end: b,
                        bits,
                    },
                );
            } else if layout == SourceLayout::HfTransformers && takes_norm_shift(name) {
                elem_bytes(&info.dtype).map_err(|e| format!("{name}: {e}"))?;
                push(
                    name.clone(),
                    &info.dtype,
                    info.shape.clone(),
                    b - a,
                    Item::Shifted {
                        start: a,
                        end: b,
                        dtype: info.dtype.clone(),
                    },
                    &mut tensors,
                    &mut items,
                );
            } else {
                // mlx sanitize moves conv1d's kernel axis last: HF writes
                // `[C, 1, K]`, MLX `[C, K, 1]`. The middle axis is 1, so the
                // bytes are identical and only the label moves.
                let shape = if layout == SourceLayout::HfTransformers
                    && name.ends_with(".linear_attn.conv1d.weight")
                    && info.shape.len() == 3
                    && info.shape[1] == 1
                {
                    vec![info.shape[0], info.shape[2], 1]
                } else {
                    info.shape.clone()
                };
                push(
                    name.clone(),
                    &info.dtype,
                    shape,
                    b - a,
                    Item::Verbatim { start: a },
                    &mut tensors,
                    &mut items,
                );
            }
        }
        items.sort_by_key(|(s, _, _)| *s);
        out.push(QuantizedShard {
            header: SafetensorsHeader {
                tensors,
                metadata: h.metadata.clone(),
                header_len,
            },
            inner: src,
            items,
            sources: qsources,
            overrides,
            cache: RefCell::new(Vec::new()),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranged_download::MemoryRangeSource;

    /// Build a one-file safetensors blob from `(name, dtype, shape, bytes)`.
    fn blob(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> (SafetensorsHeader, Vec<u8>) {
        let mut map = BTreeMap::new();
        let mut data = Vec::new();
        for (n, d, s, b) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(b);
            map.insert(
                n.to_string(),
                TensorInfo {
                    dtype: d.to_string(),
                    shape: s.clone(),
                    data_offsets: (start, data.len() as u64),
                },
            );
        }
        let mut file = vec![0u8; 8];
        file.extend(data);
        (
            SafetensorsHeader {
                tensors: map,
                metadata: None,
                header_len: 0,
            },
            file,
        )
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| compute::f32_to_bf16(x).to_le_bytes())
            .collect()
    }

    fn matrix(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 400.0)
            .collect()
    }

    fn view(
        tensors: &[(&str, &str, Vec<u64>, Vec<u8>)],
    ) -> (Vec<SafetensorsHeader>, Vec<u8>, SourceLayout) {
        let (h, file) = blob(tensors);
        let mut hs = vec![h];
        let layout = canonicalize_qwen35_hf_headers(&mut hs).unwrap();
        (hs, file, layout)
    }

    #[test]
    fn a_matrix_becomes_the_mlx_triple_byte_for_byte() {
        let m = matrix(3, 128);
        let (hs, file, layout) = view(&[(
            "language_model.model.layers.0.mlp.up_proj.weight",
            "BF16",
            vec![3, 128],
            bf16_bytes(&m),
        )]);
        let src = MemoryRangeSource::new(&file);
        let shards = quantize_on_install_shards(&hs, &[&src], 4, layout).unwrap();
        let s = &shards[0];
        let h = s.header();
        let w = &h.tensors["language_model.model.layers.0.mlp.up_proj.weight"];
        assert_eq!((w.dtype.as_str(), w.shape.clone()), ("U32", vec![3, 16]));
        let (a, b) = h
            .absolute_range("language_model.model.layers.0.mlp.up_proj.weight")
            .unwrap();
        let got = s.read_range(a, b).unwrap();
        let (sa, sb) = h
            .absolute_range("language_model.model.layers.0.mlp.up_proj.scales")
            .unwrap();
        let got_s = s.read_range(sa, sb).unwrap();
        for r in 0..3 {
            let row: Vec<f32> = m[r * 128..(r + 1) * 128]
                .iter()
                .map(|&x| compute::bf16_to_f32(compute::f32_to_bf16(x)))
                .collect();
            let q = compute::quant_mlx::quantize_int4_affine_mlx(&row);
            assert_eq!(&got[r * 64..(r + 1) * 64], &q.packed[..]);
            let sc: Vec<u8> = q.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(&got_s[r * 4..(r + 1) * 4], &sc[..]);
        }
    }

    #[test]
    fn two_bit_writes_f16_companions_at_group_128() {
        let name = "language_model.model.layers.0.mlp.up_proj";
        let wname = format!("{name}.weight");
        let m = matrix(3, 256);
        let (hs, file, layout) = view(&[(&wname, "BF16", vec![3, 256], bf16_bytes(&m))]);
        let src = MemoryRangeSource::new(&file);
        let shards = quantize_on_install_shards(&hs, &[&src], 2, layout).unwrap();
        let s = &shards[0];
        let h = s.header();
        let t = &h.tensors;
        assert_eq!(
            (t[&wname].dtype.as_str(), t[&wname].shape.clone()),
            ("U32", vec![3, 16])
        );
        for plane in ["scales", "biases"] {
            let i = &t[&format!("{name}.{plane}")];
            assert_eq!((i.dtype.as_str(), i.shape.clone()), ("F16", vec![3, 2]));
        }
        let read = |n: &str| {
            let (a, b) = h.absolute_range(n).unwrap();
            s.read_range(a, b).unwrap()
        };
        let (w, sc) = (read(&wname), read(&format!("{name}.scales")));
        for r in 0..3 {
            let row: Vec<f32> = m[r * 256..(r + 1) * 256]
                .iter()
                .map(|&x| compute::bf16_to_f32(compute::f32_to_bf16(x)))
                .collect();
            let q = compute::quant_mlx::quantize_int2_affine_mlx(&row);
            assert_eq!(&w[r * 64..(r + 1) * 64], &q.packed[..]);
            let want: Vec<u8> = q.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(&sc[r * 4..(r + 1) * 4], &want[..]);
        }
    }

    #[test]
    fn a_trunk_matrix_that_is_not_whole_groups_is_refused() {
        // 64 columns is one group at 4-bit but not a whole 2-bit group, and
        // serving it raw would leave an install with no kernel for it.
        let (hs, file, layout) = view(&[(
            "language_model.model.layers.0.mlp.narrow.weight",
            "BF16",
            vec![2, 64],
            bf16_bytes(&matrix(2, 64)),
        )]);
        let src = MemoryRangeSource::new(&file);
        assert!(quantize_on_install_shards(&hs, &[&src], 4, layout).is_ok());
        let err = quantize_on_install_shards(&hs, &[&src], 2, layout)
            .err()
            .expect("2-bit must refuse a 64-column matrix");
        assert!(err.contains("not a multiple"), "{err}");
    }

    #[test]
    fn plain_norm_families_keep_their_names_and_their_norms() {
        // Qwen2 text-only: HF and MLX both say `model.*`; the shared qwen35
        // map must not touch it (it would rename a bare lm_head and break
        // the later qwen2 canonicalizer).
        let norm = bf16_bytes(&[0.25f32; 64]);
        let (h, _) = blob(&[
            (
                "model.layers.0.input_layernorm.weight",
                "BF16",
                vec![64],
                norm.clone(),
            ),
            (
                "lm_head.weight",
                "BF16",
                vec![2, 64],
                bf16_bytes(&matrix(2, 64)),
            ),
        ]);
        let mut hs = vec![h];
        let layout = canonicalize_for_family(ModelFamily::Qwen2Dense, &mut hs).unwrap();
        assert_eq!(layout, SourceLayout::Mlx);
        assert!(hs[0].tensors.contains_key("lm_head.weight"));
        // Qwen3-VL HF: trunk renamed, but never shifted.
        let (h, _) = blob(&[(
            "model.language_model.layers.0.input_layernorm.weight",
            "BF16",
            vec![64],
            norm,
        )]);
        let mut hs = vec![h];
        let layout = canonicalize_for_family(ModelFamily::Qwen3Vl, &mut hs).unwrap();
        assert_eq!(layout, SourceLayout::Mlx);
        assert!(hs[0]
            .tensors
            .contains_key("language_model.model.layers.0.input_layernorm.weight"));
        assert!(!shifts_norms(ModelFamily::Qwen3Vl));
        assert!(!shifts_norms(ModelFamily::Qwen2Dense));
        assert!(shifts_norms(ModelFamily::QwenGdnDense));
    }

    #[test]
    fn qwen3_dense_is_admitted_and_keeps_its_plain_norms() {
        // Mutation check: dropping the admission arm must fail this test.
        assert!(family_admits_quantize_on_install(ModelFamily::Qwen3Dense));
        assert!(!shifts_norms(ModelFamily::Qwen3Dense));
        assert!(family_supports_bits(ModelFamily::Qwen3Dense, 4));
        assert!(quantize_refusal(ModelFamily::Qwen3Dense, &serde_json::json!({})).is_none());
        // Text-only Qwen3 is `model.*` in HF and MLX: untouched here, renamed
        // later by `canonicalize_qwen2_header`.
        let (h, _) = blob(&[(
            "model.layers.0.self_attn.q_norm.weight",
            "BF16",
            vec![64],
            bf16_bytes(&[0.25f32; 64]),
        )]);
        let mut hs = vec![h];
        let layout = canonicalize_for_family(ModelFamily::Qwen3Dense, &mut hs).unwrap();
        assert_eq!(layout, SourceLayout::Mlx);
        assert!(hs[0]
            .tensors
            .contains_key("model.layers.0.self_attn.q_norm.weight"));
    }

    #[test]
    fn families_without_a_gate_stay_unadmitted() {
        for f in [
            ModelFamily::Qwen3Moe,
            ModelFamily::Llama,
            ModelFamily::Flint,
            ModelFamily::Lfm3,
        ] {
            assert!(!family_admits_quantize_on_install(f), "{f:?}");
        }
    }

    #[test]
    fn hf_layout_renames_and_shifts_only_the_trunk_norms() {
        let norm = vec![0.25f32; 64];
        let (hs, file, layout) = view(&[
            (
                "model.language_model.layers.0.input_layernorm.weight",
                "BF16",
                vec![64],
                bf16_bytes(&norm),
            ),
            (
                "model.language_model.layers.0.linear_attn.norm.weight",
                "BF16",
                vec![64],
                bf16_bytes(&norm),
            ),
            ("mtp.norm.weight", "BF16", vec![64], bf16_bytes(&norm)),
            (
                "lm_head.weight",
                "BF16",
                vec![2, 64],
                bf16_bytes(&matrix(2, 64)),
            ),
        ]);
        assert_eq!(layout, SourceLayout::HfTransformers);
        let src = MemoryRangeSource::new(&file);
        let shards = quantize_on_install_shards(&hs, &[&src], 4, layout).unwrap();
        let s = &shards[0];
        let read = |n: &str| {
            let (a, b) = s.header().absolute_range(n).unwrap();
            s.read_range(a, b).unwrap()
        };
        assert_eq!(
            read("language_model.model.layers.0.input_layernorm.weight"),
            bf16_bytes(&[1.25f32; 64])
        );
        assert_eq!(
            read("language_model.model.layers.0.linear_attn.norm.weight"),
            bf16_bytes(&norm)
        );
        assert_eq!(read("mtp.norm.weight"), bf16_bytes(&norm));
        assert_eq!(
            s.header().tensors["language_model.lm_head.weight"].dtype,
            "U32"
        );
    }

    #[test]
    fn mlx_layout_norms_are_not_shifted() {
        let norm = vec![1.25f32; 64];
        let (hs, file, layout) = view(&[(
            "language_model.model.layers.0.input_layernorm.weight",
            "BF16",
            vec![64],
            bf16_bytes(&norm),
        )]);
        assert_eq!(layout, SourceLayout::Mlx);
        let src = MemoryRangeSource::new(&file);
        let shards = quantize_on_install_shards(&hs, &[&src], 4, layout).unwrap();
        let (a, b) = shards[0]
            .header()
            .absolute_range("language_model.model.layers.0.input_layernorm.weight")
            .unwrap();
        assert_eq!(shards[0].read_range(a, b).unwrap(), bf16_bytes(&norm));
    }

    #[test]
    fn a_mixed_namespace_is_refused() {
        let (h, _) = blob(&[
            (
                "model.language_model.norm.weight",
                "BF16",
                vec![64],
                vec![0; 128],
            ),
            (
                "language_model.model.norm.weight",
                "BF16",
                vec![64],
                vec![0; 128],
            ),
        ]);
        assert!(canonicalize_qwen35_hf_headers(&mut [h]).is_err());
    }

    #[test]
    fn a_norm_mean_that_contradicts_the_names_is_refused() {
        let (h, file) = blob(&[(
            "language_model.model.layers.0.input_layernorm.weight",
            "BF16",
            vec![64],
            bf16_bytes(&[0.02f32; 64]),
        )]);
        let src = MemoryRangeSource::new(&file);
        // MLX names, zero-centred bytes: someone skipped the shift.
        assert!(check_norm_layout(std::slice::from_ref(&h), &[&src], SourceLayout::Mlx).is_err());
        assert!(check_norm_layout(&[h], &[&src], SourceLayout::HfTransformers).is_ok());
    }

    #[test]
    fn eight_bit_planes_have_the_mlx_shapes() {
        let m = matrix(2, 64);
        let (hs, file, layout) = view(&[(
            "language_model.model.embed_tokens.weight",
            "BF16",
            vec![2, 64],
            bf16_bytes(&m),
        )]);
        let src = MemoryRangeSource::new(&file);
        let shards = quantize_on_install_shards(&hs, &[&src], 8, layout).unwrap();
        let h = shards[0].header();
        assert_eq!(
            h.tensors["language_model.model.embed_tokens.weight"].shape,
            vec![2, 16]
        );
        assert_eq!(
            h.tensors["language_model.model.embed_tokens.scales"].shape,
            vec![2, 1]
        );
        assert!(quantize_on_install_shards(&hs, &[&src], 6, layout).is_err());
    }
}
