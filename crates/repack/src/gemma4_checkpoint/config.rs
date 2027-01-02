//! Gemma 4 and Qwen 3.6 config and quantization spec parsing.

use model_io::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig, MlaConfig,
    ModelFamily, PleConfig, RopeScalingConfig, VisionConfig,
};

use crate::ranged_download::DownloadError;

#[derive(Debug)]
pub enum Gemma4Error {
    Config(String),
    MissingTensor(String),
    MissingCompanion(String),
    UnsupportedDtype {
        tensor: String,
        dtype: String,
    },
    ShapeMismatch {
        tensor: String,
        detail: String,
    },
    /// A tensor this walk RECOGNIZES and has no destination for yet.
    ///
    /// Distinct from [`Self::UnknownTensor`] on purpose, and the difference is
    /// who has to act: an unknown name means the classifier needs an arm,
    /// while this means the classifier has one and the WRITER does not. Both
    /// stop the walk, and conflating them would send a reader to the wrong
    /// file.
    UnsupportedTensor {
        /// The tensor's name in the source checkpoint.
        tensor: String,
        /// What is missing, in one clause.
        detail: String,
    },
    UnknownTensor(String),
    Download(DownloadError),
}

impl std::fmt::Display for Gemma4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Gemma4Error::Config(detail) => write!(f, "config.json invalid: {detail}"),
            Gemma4Error::MissingTensor(name) => write!(f, "missing tensor: {name}"),
            Gemma4Error::MissingCompanion(name) => {
                write!(f, "missing .scales/.biases companion for: {name}")
            }
            Gemma4Error::UnsupportedDtype { tensor, dtype } => {
                write!(f, "tensor {tensor} has unsupported dtype {dtype}")
            }
            Gemma4Error::ShapeMismatch { tensor, detail } => {
                write!(f, "tensor {tensor}: {detail}")
            }
            Gemma4Error::UnsupportedTensor { tensor, detail } => {
                write!(
                    f,
                    "tensor {tensor} is recognized but cannot be written: {detail}"
                )
            }
            Gemma4Error::UnknownTensor(name) => write!(f, "unclassifiable tensor: {name}"),
            Gemma4Error::Download(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Gemma4Error {}

impl From<DownloadError> for Gemma4Error {
    fn from(e: DownloadError) -> Self {
        Gemma4Error::Download(e)
    }
}

// ---------------------------------------------------------------------------
// config.json -> ArchConfig
// ---------------------------------------------------------------------------

/// Parses a Gemma 4 `config.json` (the `text_config` wrapper form the
/// multimodal checkpoints ship) into an [`ArchConfig`], mirroring the Swift
/// `ArchInfo.loadGemma4`: `layer_types` maps to the layer mask
/// (`full_attention` = 1, anything else = 0), the two `rope_parameters`
/// sub-objects supply the full/SWA thetas and the partial rotary factor,
/// and every family-extension field takes Gemma 4's fixed value.
///
/// The MoE keys are the family's one dense/MoE switch, and the dense form is
/// real: `cowWhySo/humanizer-12b-mlx-8bit` (@ baea046b, a Gemma 4 12B trunk
/// fine-tune) ships `num_experts`/`top_k_experts`/`moe_intermediate_size` as
/// JSON `null` under `enable_moe_block: false`, with the hybrid attention
/// schedule and per-kind `rope_parameters` the 26B-A4B carries. A `null`
/// MoE key parses as zero, and a present `enable_moe_block` must agree with
/// `num_experts`, so a config claiming both a dense trunk and experts is
/// refused rather than resolved to whichever key the parser saw last.
pub fn parse_gemma4_config(json: &str) -> Result<ArchConfig, Gemma4Error> {
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|e| Gemma4Error::Config(e.to_string()))?;
    crate::arch_registry::refuse_foreign_config(&root, ModelFamily::Gemma4)
        .map_err(Gemma4Error::Config)?;
    let tc = root
        .get("text_config")
        .ok_or_else(|| Gemma4Error::Config("no text_config".to_string()))?;

    let i = |k: &str| -> Result<i64, Gemma4Error> {
        tc.get(k)
            .and_then(|v| v.as_i64())
            .ok_or_else(|| Gemma4Error::Config(format!("missing {k}")))
    };
    // The MoE keys are nullable where the shape keys are not: JSON `null`
    // (and absence) means the component does not exist, which is zero.
    let i_or_zero = |k: &str| -> Result<i64, Gemma4Error> {
        match tc.get(k) {
            None | Some(serde_json::Value::Null) => Ok(0),
            Some(v) => v
                .as_i64()
                .ok_or_else(|| Gemma4Error::Config(format!("{k} is neither an integer nor null"))),
        }
    };
    let d = |k: &str| -> Result<f64, Gemma4Error> {
        tc.get(k)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| Gemma4Error::Config(format!("missing {k}")))
    };

    let num_experts = i_or_zero("num_experts")?;
    let enable_moe_block = tc.get("enable_moe_block").and_then(|v| v.as_bool());
    if let Some(moe) = enable_moe_block {
        if moe != (num_experts > 0) {
            return Err(Gemma4Error::Config(format!(
                "enable_moe_block is {moe} but num_experts is {num_experts}; a config \
                 cannot claim both a dense trunk and routed experts"
            )));
        }
    }

    let mask: Vec<u8> = tc
        .get("layer_types")
        .and_then(|v| v.as_array())
        .map(|types| {
            types
                .iter()
                .map(|t| (t.as_str() == Some("full_attention")) as u8)
                .collect()
        })
        .unwrap_or_default();

    let rope = tc.get("rope_parameters");
    let rope_sub = |kind: &str, key: &str, fallback: f64| -> f64 {
        rope.and_then(|r| r.get(kind))
            .and_then(|s| s.get(key))
            .and_then(|v| v.as_f64())
            .unwrap_or(fallback)
    };
    let prf = rope_sub("full_attention", "partial_rotary_factor", 0.25);
    let full_theta = rope_sub("full_attention", "rope_theta", 1_000_000.0);
    let swa_theta = rope_sub("sliding_attention", "rope_theta", 10_000.0);

    let b = |k: &str| tc.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
    let act = tc
        .get("hidden_activation")
        .and_then(|v| v.as_str())
        .unwrap_or("gelu_pytorch_tanh")
        .to_string();

    Ok(ArchConfig {
        hidden_size: i("hidden_size")?,
        intermediate_size: i("intermediate_size")?,
        moe_intermediate_size: i_or_zero("moe_intermediate_size")?,
        num_heads: i("num_attention_heads")?,
        num_kv_heads: i("num_key_value_heads")?,
        num_full_kv_heads: i("num_global_key_value_heads")?,
        head_dim: i("head_dim")?,
        full_head_dim: i("global_head_dim")?,
        vocab_size: i("vocab_size")?,
        sliding_window: i("sliding_window")?,
        final_logit_softcap: d("final_logit_softcapping")?,
        rope_theta: swa_theta,
        full_rope_theta: full_theta,
        partial_rotary_factor: prf,
        num_layers: i("num_hidden_layers")?,
        dense_lead_intermediate_size: 0,
        num_dense_leading_layers: 0,
        num_experts,
        top_k_experts: i_or_zero("top_k_experts")?,
        tie_word_embeddings: b("tie_word_embeddings"),
        attention_k_eq_v: b("attention_k_eq_v"),
        full_attention_layer_mask: mask,
        hidden_activation: act,
        family: ModelFamily::Gemma4,
        attn_output_gate: false,
        attention_scale: 1.0,
        embedding_scaled_by_sqrt_hidden: true,
        router_scaled: true,
        ffn_sandwich_norms: true,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: LinearAttentionConfig::NONE,
        mla: MlaConfig::NONE,
        compressed_attention: CompressedAttentionConfig::NONE,
        hyper_connections: HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "softmax".to_string(),
        routed_scaling_factor: 1.0,
        swiglu_limit: 0.0,
        rope_scaling: RopeScalingConfig::NONE,
        vision: VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: model_io::Mistral5Config::NONE,
        mamba2: model_io::Mamba2Config::NONE,
        ple: PleConfig::NONE,
    })
}

/// Per-tensor quantization widths, parsed from the checkpoint's own
/// `config.json -> quantization` object (MLX convention: a global
/// `group_size`/`bits` pair plus per-tensor override entries keyed by the
/// tensor base path -- an object with its own `bits`, or `false` for
/// tensors left unquantized, which pass-through handles by dtype anyway).
#[derive(Debug, Clone)]
pub struct Gemma4Quant {
    pub default_bits: u32,
    pub group_size: u32,
    pub bits_overrides: std::collections::HashMap<String, u32>,
    /// The checkpoint-wide scheme. Overrides are always affine: MLX writes
    /// `mode` only at the top level, and the one mxfp4 checkpoint here
    /// (`mlx-community/MiniCPM-V-4.7-35B-A3B-mxfp4`) records its overrides as
    /// `affine:8:g64` in its own `validation.json`.
    pub mode: QuantMode,
    /// Per-tensor group sizes that differ from [`Self::group_size`]. Only an
    /// mxfp4 checkpoint can carry them (its affine overrides sit at group 64
    /// under a 32-element mxfp4 default); an affine checkpoint that declares
    /// one is still refused, since its kernels assume one group size.
    pub group_overrides: std::collections::HashMap<String, u32>,
    /// Store 5- and 6-bit matrices at their own width
    /// ([`Self::stores_native`]) instead of widening them to INT8. Set only by
    /// the parser of a family whose real-model gates ran on that form.
    pub native_widths: bool,
}

/// `config.json -> quantization -> mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantMode {
    /// MLX's default when `mode` is absent.
    #[default]
    Affine,
    /// OCP MXFP4: E2M1 codes, one E8M0 exponent per 32, no biases. Accepted
    /// only at 4 bits and group 32, the one shape MLX defines.
    Mxfp4,
}

/// The only `(bits, group_size)` MLX's mxfp4 mode has.
pub const MXFP4_BITS: u32 = 4;
pub const MXFP4_GROUP_SIZE: u32 = 32;

impl Default for Gemma4Quant {
    /// 4-bit, 64-element groups, no overrides: the base mode this port's
    /// GEMV kernels assume.
    fn default() -> Self {
        Gemma4Quant {
            default_bits: 4,
            group_size: 64,
            bits_overrides: std::collections::HashMap::new(),
            mode: QuantMode::Affine,
            group_overrides: std::collections::HashMap::new(),
            native_widths: false,
        }
    }
}

impl Gemma4Quant {
    pub fn bits_for(&self, base_name: &str) -> u32 {
        // Overrides are keyed by the source path without the `.weight`
        // suffix, which every caller already strips before calling this.
        self.bits_overrides
            .get(base_name)
            .copied()
            .unwrap_or(self.default_bits)
    }

    /// The group size `base_name` was quantized at.
    pub fn group_for(&self, base_name: &str) -> u32 {
        self.group_overrides
            .get(base_name)
            .copied()
            .unwrap_or(self.group_size)
    }

    /// True when `base_name` is written as the source's own 5- or 6-bit
    /// codes. Not the embedding table: the native kernel is a matrix product
    /// and there is no row lookup at these widths.
    pub(crate) fn stores_native(&self, base_name: &str) -> bool {
        self.native_widths
            && matches!(self.bits_for(base_name), 5 | 6)
            && matches!(self.group_for(base_name), 64 | 128)
            && !base_name.ends_with("embed_tokens")
    }

    /// The width `base_name` is WRITTEN at: its own where it has kernels,
    /// else that of its lossless form.
    pub(crate) fn written_bits(&self, base_name: &str) -> u32 {
        let (bits, group) = (self.bits_for(base_name), self.group_for(base_name));
        if is_supported_affine_shape(bits, group) || self.stores_native(base_name) {
            bits
        } else if affine_fits_q4_1(bits, group) {
            4
        } else {
            reexpressed_affine_bits(bits, group).unwrap_or(bits)
        }
    }

    /// True when `base_name`'s packed weight is mxfp4 rather than affine.
    /// Says nothing about unquantized tensors, which callers tell apart by
    /// their dtype before asking.
    pub fn is_mxfp4(&self, base_name: &str) -> bool {
        self.mode == QuantMode::Mxfp4 && !self.bits_overrides.contains_key(base_name)
    }
}

/// Parses `config.json -> quantization` into a [`Gemma4Quant`]. A missing
/// `quantization` object yields the 4-bit/group-64 default.
pub fn parse_gemma4_quantization(json: &str) -> Result<Gemma4Quant, Gemma4Error> {
    parse_quantization_admitting(json, |_, _, _| false)
}

/// [`parse_gemma4_quantization`], additionally admitting the per-tensor
/// `(name, bits, group_size)` overrides `extra` accepts. A family whose
/// kernels cover a width for SOME tensors only (Flint's 3-bit routed experts)
/// widens it here for those names, rather than widening
/// [`is_supported_affine_shape`] for every tensor of every family.
pub(crate) fn parse_quantization_admitting(
    json: &str,
    extra: impl Fn(&str, u32, u32) -> bool,
) -> Result<Gemma4Quant, Gemma4Error> {
    parse_quantization_with(json, extra, false)
}

/// `qwen4_exp`'s quantization block. Its MLX conversions (mlx-community's
/// `oQ*e` mixes, unsloth's MLX 4-bit) carry several widths and two group
/// sizes in one checkpoint: 3/5/6-bit projections, 8-bit group-128 shared
/// experts, and PLE shards at their own group. Each is admitted where it has
/// a reader:
///
/// - routed `switch_mlp` projections at 3, 4, 5, 6 or 8 bits, group 64
///   (`moe_phase*_int3`, the INT4 pair, `moe_phase*_int{5,6,8}`);
/// - n-gram table shards at any MLX width (`dequant_ngram_row_bits`), whose
///   width and group `write_ngram_table` reads off the shard itself;
/// - every other tensor where [`reexpressed_affine_bits`] has a lossless
///   INT4 or INT8 group-64 form, which `pass_through_packed` writes.
///
/// Per-tensor group sizes are recorded rather than refused, so the writer
/// knows each tensor's source group.
pub fn parse_qwen4_quantization(json: &str) -> Result<Gemma4Quant, Gemma4Error> {
    let mut quant = parse_quantization_with(json, qwen4_admits_affine_shape, true)?;
    // Override keys follow the header's spelling, so a `model.*` checkpoint
    // names them `model.*` too; the walk looks them up by the canonical name
    // `canonicalize_qwen4_header` gives the tensor.
    let rename = |map: std::collections::HashMap<String, u32>| {
        map.into_iter()
            .map(|(k, v)| (super::classify::qwen4_canonical_name(&k).unwrap_or(k), v))
            .collect()
    };
    quant.bits_overrides = rename(std::mem::take(&mut quant.bits_overrides));
    quant.group_overrides = rename(std::mem::take(&mut quant.group_overrides));
    Ok(quant)
}

/// `(name, bits, group)` shapes [`parse_qwen4_quantization`] admits beyond
/// [`is_supported_affine_shape`].
pub fn qwen4_admits_affine_shape(name: &str, bits: u32, group: u32) -> bool {
    if name.contains(super::classify::NGRAM_CONTAINER) {
        return matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && group > 0;
    }
    if name.contains(".switch_mlp.") {
        return matches!(bits, 3 | 4 | 5 | 6 | 8) && group == AFFINE_GROUP_SIZE;
    }
    reexpressed_affine_bits(bits, group).is_some()
}

/// The `qwen3_5` dense family's quantization block. Its MLX conversions are
/// not all 4- or 8-bit: `VisualInference/Lumine2-MLX-6bit` (a Qwen3.5-9B
/// fine-tune) is 6-bit group 64 on every matrix, embedding and head included,
/// because its publisher measured every 4-bit recipe shifting the agent to
/// idle actions. A dense family has no routed experts or n-gram table, so the
/// extra shapes admitted are the ones [`reexpressed_affine_bits`] rewrites
/// losslessly to INT4/INT8 group 64, and a group-32 embedding table
/// (`pewdsiepie/Ajax-9B-MLX-4bit`), which [`affine_fits_q4_1`] holds exactly.
/// A group-32 projection is still refused: this family's batched prefill has
/// not been measured on Q4_1 matrices.
pub fn parse_qwen_gdn_dense_quantization(json: &str) -> Result<Gemma4Quant, Gemma4Error> {
    parse_quantization_with(json, qwen_gdn_dense_admits_affine_shape, true)
}

/// `(name, bits, group)` shapes [`parse_qwen_gdn_dense_quantization`] admits
/// beyond [`is_supported_affine_shape`].
pub fn qwen_gdn_dense_admits_affine_shape(name: &str, bits: u32, group: u32) -> bool {
    reexpressed_affine_bits(bits, group).is_some()
        || (name.ends_with("embed_tokens") && affine_fits_q4_1(bits, group))
}

/// The resident width a `(bits, group)` MLX affine tensor is rewritten to
/// without loss: each code is copied unchanged into a wider slot, and each
/// group's scale and bias is repeated over the group-64 groups it covers.
/// 3 and 4 bits become INT4, 5, 6 and 8 bits INT8; the group must be a
/// whole number of 64-value groups. `None` for anything else.
///
/// The cost is size, not accuracy: a 3-bit tensor grows by a third and a
/// 5-bit one by three fifths, and group-128 companions double.
pub fn reexpressed_affine_bits(bits: u32, group: u32) -> Option<u32> {
    if group == 0 || group % AFFINE_GROUP_SIZE != 0 {
        return None;
    }
    match bits {
        3 | 4 => Some(4),
        5 | 6 | 8 => Some(8),
        _ => None,
    }
}

/// True for an affine shape that GGUF Q4_1 holds exactly: 3- or 4-bit codes,
/// one scale and bias per 32 values (`w = q * d + m`, `d` and `m` FP16). The
/// BF16 companions are checked value by value when the tensor is written.
pub fn affine_fits_q4_1(bits: u32, group: u32) -> bool {
    matches!(bits, 3 | 4) && group == 32
}

/// `(name, bits, group)` shapes [`parse_muse_glimmer_quantization`] admits
/// beyond [`is_supported_affine_shape`]. OptiQ picks a width per projection
/// (`mlx-community/Muse-Glimmer-1.5-30B-OptiQ-4bit` mixes 3 to 8 bits at
/// groups 32, 64 and 128), and every one of them is written losslessly:
/// group 32 as Q4_1, 5 and 6 bits as they are
/// (`Gemma4Quant::native_widths`), the rest as INT4 or INT8 at group 64.
pub fn muse_glimmer_admits_affine_shape(_name: &str, bits: u32, group: u32) -> bool {
    reexpressed_affine_bits(bits, group).is_some() || affine_fits_q4_1(bits, group)
}

/// The MLX quantization block of a `muse_glimmer` `config.json`:
/// `quantization`, or `quantization_config` when `quantization` is absent.
///
/// mlx-lm writes both keys with the same content; a repack that writes only
/// the transformers-side key (`quantization_config`) is still MLX affine,
/// and reading `quantization` alone would answer the 4-bit/group-64 default
/// for it whatever it declares. A `quantization_config` that is not MLX
/// shaped (it names a `quant_method`, as GPTQ, AWQ and FP8 exports do, or
/// lacks integer `bits`/`group_size`) is not this block, and is left for the
/// caller to treat as no MLX quantization at all.
pub fn muse_glimmer_quant_block(
    root: &serde_json::Value,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    if let Some(q) = root.get("quantization").and_then(|v| v.as_object()) {
        return Some(q);
    }
    let q = root.get("quantization_config")?.as_object()?;
    let mlx_shaped = !q.contains_key("quant_method")
        && q.get("bits").is_some_and(serde_json::Value::is_u64)
        && q.get("group_size").is_some_and(serde_json::Value::is_u64);
    mlx_shaped.then_some(q)
}

/// True for a `muse_glimmer` quantization override key that names a vision
/// module (the tower, its adapter, or the projection into the trunk).
fn is_muse_tower_key(key: &str) -> bool {
    key == "vision_projection"
        || ["vision_tower.", "vision_adapter.", "vision_projection."]
            .iter()
            .any(|p| key.starts_with(p))
}

/// The first (by name) vision module a `muse_glimmer` checkpoint declares
/// quantized, as `(name, bits, group_size)`, or `None` for a BF16 tower.
///
/// `seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` quantizes its tower at
/// group 32 (4-bit q/k/proj/fc1, 8-bit v_proj/fc2), a shape neither the
/// shared parser nor the Muse tower reader takes. Only a per-module override
/// is seen here; a tower quantized at the checkpoint default with no
/// override of its own is not.
pub fn muse_glimmer_quantized_tower_module(
    json: &str,
) -> Result<Option<(String, u64, u64)>, Gemma4Error> {
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|e| Gemma4Error::Config(e.to_string()))?;
    let Some(q) = muse_glimmer_quant_block(&root) else {
        return Ok(None);
    };
    let default_group = q.get("group_size").and_then(|v| v.as_u64()).unwrap_or(64);
    let default_bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4);
    let mut tower: Vec<(String, u64, u64)> = q
        .iter()
        .filter(|(k, v)| is_muse_tower_key(k) && v.is_object())
        .map(|(k, v)| {
            let bits = v
                .get("bits")
                .and_then(|b| b.as_u64())
                .unwrap_or(default_bits);
            let group = v
                .get("group_size")
                .and_then(|g| g.as_u64())
                .unwrap_or(default_group);
            (k.clone(), bits, group)
        })
        .collect();
    tower.sort();
    Ok(tower.into_iter().next())
}

/// `muse_glimmer`'s quantization block ([`muse_glimmer_quant_block`]).
///
/// `with_vision` says whether the install carries the tower. A text-only
/// install ignores the tower's per-module overrides: the walk never reads
/// those tensors, and their group-32 shapes would otherwise refuse the whole
/// checkpoint. An install that carries the tower refuses a quantized one by
/// name, because the Muse tower is read from BF16 weights only.
///
/// Override keys are renamed as `muse_canonical_name` renames the header,
/// so a bare `lm_head` override reaches the tensor the walk looks up.
pub fn parse_muse_glimmer_quantization(
    json: &str,
    with_vision: bool,
) -> Result<Gemma4Quant, Gemma4Error> {
    if with_vision {
        if let Some((name, bits, group)) = muse_glimmer_quantized_tower_module(json)? {
            return Err(Gemma4Error::Config(format!(
                "this Muse Glimmer checkpoint quantizes its vision tower ({name} is \
                 {bits}-bit at group {group}); the Muse tower installs from BF16 weights \
                 only, so install this checkpoint text-only"
            )));
        }
    }
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|e| Gemma4Error::Config(e.to_string()))?;
    let Some(block) = muse_glimmer_quant_block(&root) else {
        return Ok(Gemma4Quant::default());
    };
    let mut block = block.clone();
    block.retain(|k, _| !is_muse_tower_key(k));
    let mut quant = parse_quantization_block(&block, muse_glimmer_admits_affine_shape, true)?;
    quant.native_widths = true;
    let rename = |map: std::collections::HashMap<String, u32>| {
        map.into_iter()
            .map(|(k, v)| (super::classify::muse_canonical_name(&k).unwrap_or(k), v))
            .collect()
    };
    quant.bits_overrides = rename(std::mem::take(&mut quant.bits_overrides));
    quant.group_overrides = rename(std::mem::take(&mut quant.group_overrides));
    Ok(quant)
}

fn parse_quantization_with(
    json: &str,
    extra: impl Fn(&str, u32, u32) -> bool,
    record_groups: bool,
) -> Result<Gemma4Quant, Gemma4Error> {
    let root: serde_json::Value =
        serde_json::from_str(json).map_err(|e| Gemma4Error::Config(e.to_string()))?;
    let Some(q) = root.get("quantization").and_then(|v| v.as_object()) else {
        return Ok(Gemma4Quant::default());
    };
    parse_quantization_block(q, extra, record_groups)
}

/// [`parse_quantization_with`] on an already-selected quantization object.
fn parse_quantization_block(
    q: &serde_json::Map<String, serde_json::Value>,
    extra: impl Fn(&str, u32, u32) -> bool,
    record_groups: bool,
) -> Result<Gemma4Quant, Gemma4Error> {
    let default_bits = q.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as u32;
    let group_size = q.get("group_size").and_then(|v| v.as_u64()).unwrap_or(64) as u32;
    let mode = match q.get("mode").map(|v| v.as_str()) {
        None | Some(Some("affine")) => QuantMode::Affine,
        Some(Some("mxfp4")) => QuantMode::Mxfp4,
        Some(other) => {
            return Err(Gemma4Error::Config(format!(
                "quantization mode {other:?} has no kernels in this port (affine and mxfp4 do)"
            )))
        }
    };
    if mode == QuantMode::Mxfp4 && (default_bits, group_size) != (MXFP4_BITS, MXFP4_GROUP_SIZE) {
        return Err(Gemma4Error::Config(format!(
            "mxfp4 at {default_bits}-bit group {group_size}; MLX's mxfp4 is \
             {MXFP4_BITS}-bit at group {MXFP4_GROUP_SIZE} and nothing else"
        )));
    }
    let mut bits_overrides = std::collections::HashMap::new();
    let mut group_overrides = std::collections::HashMap::new();
    for (key, value) in q {
        if key == "bits" || key == "group_size" || key == "mode" {
            continue;
        }
        if let Some(obj) = value.as_object() {
            if obj
                .get("mode")
                .and_then(|v| v.as_str())
                .is_some_and(|m| m != "affine")
            {
                return Err(Gemma4Error::Config(format!(
                    "per-tensor quantization mode for {key} is not affine; only a \
                     checkpoint-wide mode is supported"
                )));
            }
            if let Some(bits) = obj.get("bits").and_then(|v| v.as_u64()) {
                bits_overrides.insert(key.clone(), bits as u32);
            }
            if let Some(gs) = obj.get("group_size").and_then(|v| v.as_u64()) {
                // The n-gram table declares ITS OWN group size (32) against
                // the trunk's (64) by design -- 160 values (one head's row)
                // is not divisible by 64, only by 32 (`ngram.rs`'s
                // `NGRAM_GROUP_SIZE` doc). `write_ngram_table` never reads
                // this struct's `group_size`/`bits_overrides` for the n-gram
                // table at all; it hardcodes `NGRAM_GROUP_SIZE`/`NGRAM_BITS`
                // directly, so this exemption only has to stop a REAL
                // declared value from being refused, never store it anywhere.
                let is_ngram_own_group_size = key.contains(super::classify::NGRAM_CONTAINER)
                    && gs == super::ngram::NGRAM_GROUP_SIZE;
                // An mxfp4 checkpoint's overrides are affine and so cannot
                // share mxfp4's 32-element group; each is recorded and held
                // to the affine shape list below like any other width.
                if (mode == QuantMode::Mxfp4 || record_groups) && gs as u32 != group_size {
                    group_overrides.insert(key.clone(), gs as u32);
                } else if gs as u32 != group_size && !is_ngram_own_group_size {
                    return Err(Gemma4Error::Config(format!(
                        "per-tensor group_size {gs} for {key} differs from the \
                         global {group_size}; this port's kernels assume one group size"
                    )));
                }
            }
        }
    }
    // Every EFFECTIVE (bits, group_size) pair has to be a shape with kernels,
    // the default and each override alike -- an override is the one way a
    // single checkpoint can carry two widths (Gemma's routers are 8-bit under
    // 4-bit weights), and at one bit an override to 4 would ask for a shape
    // that exists at neither group size.
    //
    // Under mxfp4 the default is not affine (checked above), so only the
    // overrides are, each at its own group size.
    let affine_default = (mode == QuantMode::Affine).then_some(("<default>", default_bits));
    for (name, bits) in affine_default
        .into_iter()
        .chain(bits_overrides.iter().map(|(k, v)| (k.as_str(), *v)))
    {
        let group_size = group_overrides.get(name).copied().unwrap_or(group_size);
        if !is_supported_affine_shape(bits, group_size) && !extra(name, bits, group_size) {
            return Err(Gemma4Error::Config(format!(
                "unsupported affine quantization for {name}: {bits}-bit at group \
                 {group_size}; this port's kernels implement 4- or 8-bit at group \
                 {AFFINE_GROUP_SIZE}, 1-bit at group {AFFINE_1BIT_GROUP_SIZE} and \
                 2-bit at group {AFFINE_2BIT_GROUP_SIZE}"
            )));
        }
    }
    // An mxfp4 override that names a group size but no width would otherwise
    // inherit mxfp4's 4 bits and be treated as mxfp4 by `is_mxfp4`.
    if let Some(name) = group_overrides
        .keys()
        .find(|k| !bits_overrides.contains_key(*k))
    {
        return Err(Gemma4Error::Config(format!(
            "per-tensor override for {name} sets group_size without bits"
        )));
    }
    Ok(Gemma4Quant {
        default_bits,
        group_size,
        bits_overrides,
        mode,
        group_overrides,
        native_widths: false,
    })
}

/// The group size the INT4/INT8 GEMV kernels are compiled against.
pub const AFFINE_GROUP_SIZE: u32 = 64;
/// The group size the 1-bit GEMV kernels take, and the one the published
/// 1-bit checkpoint declares (`turbospark_compute::quant_1bit`).
pub const AFFINE_1BIT_GROUP_SIZE: u32 = 128;
/// The group size the 2-bit GEMV kernels take, and the one the published
/// ternary checkpoint declares (`turbospark_compute::quant_2bit`).
///
/// Equal to [`AFFINE_1BIT_GROUP_SIZE`] and deliberately a SECOND constant
/// rather than a shared one: the two are equal because one publisher chose 128
/// twice, not because sub-4-bit implies 128. A 2-bit checkpoint at group 64
/// would move this one alone.
pub const AFFINE_2BIT_GROUP_SIZE: u32 = 128;

/// True for the `(bits, group_size)` pairs this port has kernels for.
///
/// The pairs are checked TOGETHER rather than as two independent lists, and
/// `model_io::validate_quant` states the same rule at the other end of the
/// pipeline for the same reason: a checkpoint's bit width and group size
/// travel together, so `1`-bit at 64 and `4`-bit at 128 are combinations no
/// real file has and no kernel implements. Widening either list alone would
/// admit them.
pub fn is_supported_affine_shape(bits: u32, group_size: u32) -> bool {
    matches!(
        (bits, group_size),
        (4 | 8, AFFINE_GROUP_SIZE) | (1, AFFINE_1BIT_GROUP_SIZE) | (2, AFFINE_2BIT_GROUP_SIZE)
    )
}

#[cfg(test)]
mod qwen4_quant_tests {
    use super::{parse_gemma4_quantization, parse_qwen4_quantization};

    /// The shape of mlx-community's oQ3e block: 3-bit default, 5/6/8-bit
    /// overrides, 8-bit group-128 shared experts, 4-bit group-32 PLE shards.
    const OQ: &str = r#"{"quantization": {"group_size": 64, "bits": 3, "mode": "affine",
        "language_model.model.layers.0.linear_attn.in_proj_qkv": {"group_size": 64, "bits": 5},
        "language_model.model.layers.0.linear_attn.out_proj": {"group_size": 64, "bits": 6},
        "language_model.model.layers.0.mlp.shared_expert.up_proj": {"group_size": 128, "bits": 8},
        "language_model.model.layers.0.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 5},
        "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0": {"group_size": 32, "bits": 5}
    }}"#;

    #[test]
    fn qwen4_parser_admits_and_records_the_oq_mix() {
        let q = parse_qwen4_quantization(OQ).expect("admitted");
        assert_eq!(q.default_bits, 3);
        assert_eq!(
            q.group_for("language_model.model.layers.0.mlp.shared_expert.up_proj"),
            128
        );
        assert_eq!(
            q.bits_for("language_model.model.layers.0.mlp.switch_mlp.down_proj"),
            5
        );
        // The shared parser still refuses the same block.
        assert!(parse_gemma4_quantization(OQ).is_err());
    }

    /// unsloth's MLX config keys its overrides `model.*` / `lm_head`, the
    /// spelling of its header; lookups use the canonical names.
    #[test]
    fn qwen4_parser_renames_model_spelled_override_keys() {
        let json = r#"{"quantization": {"group_size": 64, "bits": 4,
            "model.layers.0.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 5},
            "lm_head": {"group_size": 64, "bits": 8}
        }}"#;
        let q = parse_qwen4_quantization(json).expect("admitted");
        assert_eq!(
            q.bits_for("language_model.model.layers.0.mlp.switch_mlp.down_proj"),
            5
        );
        assert_eq!(q.bits_for("language_model.lm_head"), 8);
        assert_eq!(q.bits_for("model.layers.0.mlp.switch_mlp.down_proj"), 4);
    }

    #[test]
    fn qwen4_parser_refuses_routed_experts_off_group_64_and_odd_widths() {
        let routed128 = r#"{"quantization": {"group_size": 64, "bits": 4,
            "language_model.model.layers.0.mlp.switch_mlp.up_proj": {"group_size": 128, "bits": 4}}}"#;
        assert!(parse_qwen4_quantization(routed128).is_err());
        let seven = r#"{"quantization": {"group_size": 64, "bits": 7}}"#;
        assert!(parse_qwen4_quantization(seven).is_err());
        let resident32 = r#"{"quantization": {"group_size": 64, "bits": 4,
            "language_model.model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4}}}"#;
        assert!(parse_qwen4_quantization(resident32).is_err());
    }
}

#[cfg(test)]
mod qwen_gdn_dense_quant_tests {
    use super::{parse_gemma4_quantization, parse_qwen_gdn_dense_quantization};

    /// `VisualInference/Lumine2-MLX-6bit`'s block, verbatim.
    const LUMINE2_6BIT: &str =
        r#"{"quantization": {"group_size": 64, "bits": 6, "mode": "affine"}}"#;

    #[test]
    fn dense_parser_admits_a_six_bit_checkpoint_the_shared_parser_refuses() {
        let q = parse_qwen_gdn_dense_quantization(LUMINE2_6BIT).expect("admitted");
        assert_eq!((q.default_bits, q.group_size), (6, 64));
        assert!(parse_gemma4_quantization(LUMINE2_6BIT).is_err());
    }

    /// Only shapes with a lossless INT4/INT8 group-64 form are widened.
    #[test]
    fn dense_parser_refuses_widths_with_no_lossless_form() {
        for bits in [7, 9] {
            let json = format!(r#"{{"quantization": {{"group_size": 64, "bits": {bits}}}}}"#);
            assert!(
                parse_qwen_gdn_dense_quantization(&json).is_err(),
                "{bits}-bit"
            );
        }
        let group32 = r#"{"quantization": {"group_size": 32, "bits": 6}}"#;
        assert!(parse_qwen_gdn_dense_quantization(group32).is_err());
    }
}
