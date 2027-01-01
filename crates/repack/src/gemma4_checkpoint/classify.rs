//! Tensor classification and within-layer slot ordering across families.

use model_io::ModelFamily;

use crate::safetensors_header::SafetensorsHeader;

/// Classification bucket for a Gemma 4 source checkpoint tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gemma4Bucket {
    /// Text model resident tensor loaded permanently into RAM/VRAM.
    LmResident,
    /// Routed expert tensor with role ('gate', 'up', 'down') and layer index.
    RoutedExpert {
        /// Role of the expert tensor ('gate', 'up', or 'down').
        role: &'static str,
        /// Layer index containing the expert.
        layer: usize,
    },
    /// Multimodal vision or audio tensor excluded from the text language model.
    ExcludedMultimodal,
    /// A multi-token-prediction head tensor (`mtp.*`), ingested as a
    /// speculative drafter (`docs/MTP_SPECULATIVE.md`).
    MtpHead,
    /// A DFlash2 block-diffusion drafter tensor (`dflash.*`), the second
    /// speculative drafter this walk knows (`docs/DFLASH2.md`).
    DflashDrafter,
    /// A `qwen3_5` vision-tower tensor (`vision_tower.*`), ingested rather
    /// than dropped (ROADMAP M-V3). Distinct from [`Self::ExcludedMultimodal`]
    /// by FAMILY, not by prefix: the same `vision_tower.` string is a Gemma or
    /// `muse_glimmer` tower this port still has no kernels for.
    VisionTower,
    /// One plane of one shard of `qwen4_exp`'s hashed n-gram PLE table.
    ///
    /// **THE REASON THIS BUCKET EXISTS IS THAT THE FALLBACK IS 32 GB IN THE
    /// WRONG FILE.** These names sit under `language_model.`, so without an
    /// arm they take [`Self::LmResident`] and the whole table lands in
    /// `model_weights.bin` -- which is `crates/repack` Gotcha 15's
    /// unrecognized-marker failure ("loads and generates fine, just with the
    /// whole expert table pinned") at a size that cannot be pinned at all:
    /// 30.8% of the checkpoint, against a 3.8 GB resident core.
    ///
    /// 128 shards x three planes = 384 tensors, of 2,500,012 rows each.
    NgramShard {
        /// `weight`, `scales` or `biases`.
        role: &'static str,
        /// Which of `split_ngram_parts` shards.
        shard: usize,
    },
    /// One of the three int64 BUFFERS describing the n-gram table's hashing:
    /// `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`.
    ///
    /// **SEPARATE FROM [`Self::LmResident`] BECAUSE THE RESIDENT WALK NARROWS
    /// TO BF16** (Gotcha 9), and these are int64. A 20-million-entry prime
    /// vocabulary size rounded through BF16 is not a near miss, it is a
    /// different modulus, so every hash lands on the wrong row -- with no
    /// error, because the bytes are the right width for the tensor they were
    /// written as.
    ///
    /// They are the table's own statement of its hashing, and the reference
    /// recomputes them from `seed` only as a fallback. Carrying them means
    /// this port never has to derive a convention it could get wrong, which
    /// is the control-vector lesson (Gotcha 11) applied before it costs
    /// anything.
    NgramMeta {
        /// The buffer's leaf name.
        field: &'static str,
    },
    /// A prism Hadamard contract's sign vector (`*.signs` under
    /// `language_model.`, the Bonsai-2 line). SEPARATE FROM
    /// [`Self::LmResident`] for the n-gram reason one level up: the fallback
    /// would narrow each F32 +/-1 vector to BF16 and file it into the
    /// resident set as a weight nothing reads, while the actual consumer --
    /// the install's `hadamard.bin` -- went unwritten.
    HadamardSign,
    /// Tensor not matching known language model or multimodal patterns.
    Unknown,
}

/// The prefix the multi-token-prediction head's tensors carry.
pub const MTP_PREFIX: &str = "mtp.";

/// The prefix the vision tower's tensors carry in the SOURCE checkpoint.
///
/// Both `qwen3_5` publishers use it, and so do Gemma 4 and `muse_glimmer` --
/// which is exactly why the arm reading it is family-gated. It is NOT the
/// prefix the tower's resident tensors get in the INSTALL: that is
/// `VISION_INSTALL_PREFIX`, and the two differ on purpose (see there).
pub const VISION_PREFIX: &str = "vision_tower.";

/// Where `mistral_large5` keeps its MTP head: inside the language model, not
/// at the top level as [`MTP_PREFIX`].
pub const MISTRAL5_MTP_PREFIX: &str = "language_model.mtp.";

/// The prefix the tower's resident tensors carry in the WRITTEN install.
///
/// Shorter than the source's, and the rename is load-bearing twice over.
/// `crates/runtime`'s FP16 exception is scoped to this exact string, so it has
/// to be one nothing else can collide with; and `lm_order_key` sorts resident
/// names on `layer_index`, which finds `.layers.` in anything spelled like a
/// block -- the tower is kept out of `resident_bases` for that reason
/// (`ClassifiedNames::vision_bases`), and a distinct namespace makes the
/// separation visible to every later reader of the index.
pub const VISION_INSTALL_PREFIX: &str = "vision.";

/// The HF-native spelling of [`VISION_PREFIX`], as an HF-native repository or
/// a standalone `vision.safetensors` export keeps the module path intact
/// (`model.visual.blocks.0.norm1.weight` rather than
/// `vision_tower.blocks.0.norm1.weight`). Every checkpoint this walk has
/// actually read is an MLX conversion under [`VISION_PREFIX`], so this second
/// spelling exists for the vision SIDECAR path (which reads an HF-native
/// repository directly, with no MLX conversion step in between) rather than
/// for anything the combined-install walk has needed so far.
pub const VISION_SOURCE_PREFIXES: [&str; 2] = [VISION_PREFIX, "model.visual."];

/// Renames every `model.visual.*` tensor in `header` onto [`VISION_PREFIX`]'s
/// naming, in place, so [`super::vision::read_vision_entries`] -- which is
/// keyed on [`VISION_PREFIX`] alone -- never has to know a second spelling
/// exists. A no-op on a header that carries only the canonical prefix
/// already, which is every checkpoint this walk has read so far.
///
/// Refuses, NAMING BOTH PREFIXES, a header that carries tensors under both
/// spellings at once. That header is not a checkpoint this walk has ever
/// seen: it reads either as two different towers accidentally concatenated,
/// or as a file already partway through some other tool's rename, and
/// silently preferring one prefix over the other would produce an install
/// that is missing half a tower or duplicates roles under two names, neither
/// of which fails until a dispatch four layers in.
pub fn canonicalize_vision_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    const HF_PREFIX: &str = "model.visual.";
    let has_canonical = header.tensors.keys().any(|k| k.starts_with(VISION_PREFIX));
    let has_hf = header.tensors.keys().any(|k| k.starts_with(HF_PREFIX));
    if has_canonical && has_hf {
        return Err(super::config::Gemma4Error::Config(format!(
            "checkpoint carries vision tensors under both {VISION_PREFIX:?} and \
             {HF_PREFIX:?}; refusing an ambiguous or already-mixed source"
        )));
    }
    if !has_hf {
        return Ok(());
    }
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        match name.strip_prefix(HF_PREFIX) {
            Some(tail) => {
                renamed.insert(format!("{VISION_PREFIX}{tail}"), info);
            }
            None => {
                renamed.insert(name, info);
            }
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// Renames the text-only MLX Qwen2 namespace onto the canonical install
/// namespace. MLX exports the trunk as `model.*`, while this repack pipeline
/// intentionally uses `language_model.*` for every installed language model.
/// Refuse a header that mixes the two spellings or creates a collision after
/// renaming.
pub fn canonicalize_qwen2_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    const SOURCE_PREFIXES: [&str; 4] = [
        "model.embed_tokens.",
        "model.layers.",
        "model.norm.",
        "lm_head.",
    ];
    const CANONICAL_PREFIXES: [&str; 4] = [
        "language_model.model.embed_tokens.",
        "language_model.model.layers.",
        "language_model.model.norm.",
        "language_model.lm_head.",
    ];

    let has_source = header
        .tensors
        .keys()
        .any(|name| SOURCE_PREFIXES.iter().any(|p| name.starts_with(p)));
    let has_canonical = header
        .tensors
        .keys()
        .any(|name| CANONICAL_PREFIXES.iter().any(|p| name.starts_with(p)));
    if has_source && has_canonical {
        return Err(super::config::Gemma4Error::Config(
            "Qwen2 checkpoint mixes model.* and language_model.* tensor namespaces".into(),
        ));
    }
    if !has_source {
        return Ok(());
    }

    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        let canonical = SOURCE_PREFIXES
            .iter()
            .zip(CANONICAL_PREFIXES)
            .find_map(|(source, target)| {
                name.strip_prefix(source)
                    .map(|tail| format!("{target}{tail}"))
            })
            .unwrap_or(name);
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "Qwen2 tensor namespace normalization creates duplicate tensor {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// The `language_model.` spelling of one `qwen4_exp` source name, or `None`
/// when it is already canonical (or not a trunk name at all).
///
/// mlx-community's plain and `-text` conversions and unsloth's MLX repo
/// write the trunk as `model.*` and the head as `lm_head.*`, where the oQ
/// conversions (and every name the walk classifies) use
/// `language_model.model.*` and `language_model.lm_head.*`. A tower nested
/// under the trunk (`model.vision_tower.*`) is moved to the top-level
/// `vision_tower.*` the other conversions use, not into the trunk.
pub fn qwen4_canonical_name(name: &str) -> Option<String> {
    if let Some(tail) = name.strip_prefix("model.vision_tower.") {
        return Some(format!("vision_tower.{tail}"));
    }
    if let Some(tail) = name.strip_prefix("model.") {
        return Some(format!("language_model.model.{tail}"));
    }
    if name == "lm_head" {
        return Some("language_model.lm_head".to_string());
    }
    name.strip_prefix("lm_head.")
        .map(|tail| format!("language_model.lm_head.{tail}"))
}

/// Renames a `qwen4_exp` header onto the canonical namespace
/// (`qwen4_canonical_name`). Refuses a header that carries both spellings,
/// which would otherwise merge two trunks by name.
///
/// Returns whether anything was renamed: the `model.*` spelling marks an
/// mlx-lm conversion, whose zero-centred norms carry a baked `+1`
/// (`Qwen4NormUnshift`).
pub fn canonicalize_qwen4_header(
    header: &mut SafetensorsHeader,
) -> Result<bool, super::config::Gemma4Error> {
    let has_source = header
        .tensors
        .keys()
        .any(|n| qwen4_canonical_name(n).is_some());
    if !has_source {
        return Ok(false);
    }
    if header
        .tensors
        .keys()
        .any(|n| n.starts_with("language_model."))
    {
        return Err(super::config::Gemma4Error::Config(
            "qwen4_exp checkpoint mixes model.* and language_model.* tensor namespaces".into(),
        ));
    }
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        let canonical = qwen4_canonical_name(&name).unwrap_or(name);
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "qwen4_exp tensor namespace normalization creates duplicate tensor {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(true)
}

/// The trunk roots an OptiQ `muse_glimmer` conversion spells bare. Listed
/// rather than taking all of `model.`, so a transformers export's
/// `model.language_model.*` stays with quantize-on-install
/// (`canonicalize_muse_hf_headers`) and an unknown name is still refused.
const MUSE_BARE_TRUNK_ROOTS: [&str; 3] = ["model.embed_tokens", "model.layers", "model.norm"];

fn is_muse_bare_trunk_name(name: &str) -> bool {
    MUSE_BARE_TRUNK_ROOTS.iter().any(|root| {
        name.strip_prefix(root)
            .is_some_and(|tail| tail.is_empty() || tail.starts_with('.'))
    })
}

/// The `language_model.` spelling of a bare `muse_glimmer` text name, or
/// `None` for every other name.
///
/// mlx-community's 1.0 and 1.5 conversions write `language_model.model.*`
/// and `language_model.lm_head.*`. Two repacks differ:
/// `seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` writes the head alone
/// as `lm_head.*`, and `mlx-community/Muse-Glimmer-1.5-30B-OptiQ-4bit`
/// writes the trunk as `model.*` too. The rename is all either needs: the
/// OptiQ norms are byte-identical to the plain conversion's, without the
/// `+1` mlx-lm bakes into some families' zero-centred norms.
pub fn muse_canonical_name(name: &str) -> Option<String> {
    if is_muse_bare_trunk_name(name) {
        return Some(format!("language_model.{name}"));
    }
    if name == "lm_head" {
        return Some("language_model.lm_head".to_string());
    }
    name.strip_prefix("lm_head.")
        .map(|tail| format!("language_model.lm_head.{tail}"))
}

/// Renames a bare `muse_glimmer` head and trunk onto the canonical namespace
/// (`muse_canonical_name`) across ALL shards. Refuses a checkpoint that
/// carries both spellings of either, even split over two shards (one
/// tensor's planes would come from two places), and any rename that
/// collides.
///
/// Returns whether anything was renamed.
pub fn canonicalize_muse_headers(
    headers: &mut [SafetensorsHeader],
) -> Result<bool, super::config::Gemma4Error> {
    let names = || headers.iter().flat_map(|h| h.tensors.keys());
    let has_source = names().any(|n| muse_canonical_name(n).is_some());
    if !has_source {
        return Ok(false);
    }
    let bare_head = names().any(|n| n == "lm_head" || n.starts_with("lm_head."));
    let bare_trunk = names().any(|n| is_muse_bare_trunk_name(n));
    if bare_trunk && names().any(|n| n.starts_with("language_model.model.")) {
        return Err(super::config::Gemma4Error::Config(
            "Muse Glimmer checkpoint spells its trunk both model.* and language_model.model.*"
                .into(),
        ));
    }
    if bare_head
        && names()
            .any(|n| n == "language_model.lm_head" || n.starts_with("language_model.lm_head."))
    {
        return Err(super::config::Gemma4Error::Config(
            "Muse Glimmer checkpoint spells its head both lm_head.* and \
             language_model.lm_head.*"
                .into(),
        ));
    }
    // With the canonical spelling absent, a renamed name can only collide
    // with another renamed one: the same plane in two shards.
    let mut seen = std::collections::BTreeSet::new();
    for header in headers.iter_mut() {
        let mut renamed = std::collections::BTreeMap::new();
        for (name, info) in std::mem::take(&mut header.tensors) {
            let canonical = match muse_canonical_name(&name) {
                Some(canonical) => {
                    if !seen.insert(canonical.clone()) {
                        return Err(super::config::Gemma4Error::Config(format!(
                            "Muse Glimmer name normalization creates duplicate tensor \
                             {canonical}"
                        )));
                    }
                    canonical
                }
                None => name,
            };
            renamed.insert(canonical, info);
        }
        header.tensors = renamed;
    }
    Ok(true)
}

/// Splits the plain MLX conversions' fused hyper-connection down projection
/// into the two tensors the walk reads, by header rewrite alone.
///
/// mlx-community's plain/`-text` repos and unsloth's MLX repo ship
/// `*_hyper_connection.input_mix_weight_down` with `lowrank + mult` rows and
/// no `block_inject_weight`; the oQ repos ship the two apart. Rows
/// `0..lowrank` are the low-rank down and the last `mult` rows are the
/// inject: the GGUF defuse order, and confirmed on real bytes by correlating
/// the plain 3-bit rows against oQ4e's separate tensors (0.96+ in that order,
/// about 0 in the other). A row-major row slice is a contiguous byte range,
/// so both halves are views into the source and no byte is copied.
///
/// A tensor with exactly `lowrank` rows is already split and left alone; any
/// other row count is left for the shape checks downstream to refuse.
///
/// Returns the `(down, inject)` base names it split, so the caller can give
/// the inject the down's per-tensor width: unsloth's repo quantizes the
/// fused tensor at 8 bits under a 4-bit default, and the new inject name has
/// no override of its own.
pub fn split_qwen4_fused_hc_down(
    header: &mut SafetensorsHeader,
    lowrank: u64,
    mult: u64,
) -> Result<Vec<(String, String)>, super::config::Gemma4Error> {
    const DOWN: &str = "_hyper_connection.input_mix_weight_down.";
    const INJECT: &str = "_hyper_connection.block_inject_weight.";
    let err = |detail: String| super::config::Gemma4Error::Config(detail);
    if lowrank == 0 || mult == 0 {
        return Ok(Vec::new());
    }
    let fused = lowrank + mult;
    let mut splits = Vec::new();
    for (name, info) in &header.tensors {
        let Some((stem, role)) = name.split_once(DOWN) else {
            continue;
        };
        if !matches!(role, "weight" | "scales" | "biases") {
            continue;
        }
        if info.shape.first() != Some(&fused) {
            continue;
        }
        let inject = format!("{stem}{INJECT}{role}");
        if header.tensors.contains_key(&inject) {
            return Err(err(format!(
                "{name} carries {fused} rows and {inject} also exists; the inject rows would \
                 be read twice"
            )));
        }
        let (start, end) = info.data_offsets;
        let bytes = end
            .checked_sub(start)
            .ok_or_else(|| err(format!("{name}: inverted data range")))?;
        if bytes % fused != 0 {
            return Err(err(format!(
                "{name}: {bytes} bytes is not a whole number of {fused} rows"
            )));
        }
        let cut = start + lowrank * (bytes / fused);
        splits.push((name.clone(), inject, cut));
    }
    let mut bases = Vec::new();
    for (name, inject, cut) in splits {
        let info = header.tensors.get_mut(&name).expect("collected above");
        let mut inject_info = info.clone();
        inject_info.shape[0] = mult;
        inject_info.data_offsets.0 = cut;
        info.shape[0] = lowrank;
        info.data_offsets.1 = cut;
        if let (Some(d), Some(i)) = (name.strip_suffix(".weight"), inject.strip_suffix(".weight")) {
            bases.push((d.to_string(), i.to_string()));
        }
        header.tensors.insert(inject, inject_info);
    }
    Ok(bases)
}

/// Renames the `internvl` wrapper's doubled trunk namespace onto the
/// canonical install namespace, exactly as mlx-vlm's `Model.sanitize` does
/// (`internvl/internvl.py`): the mlx-vlm wrapper nests the trunk under
/// `language_model.model.` while its Qwen3 module is itself `model`, so the
/// published conversion spells every trunk tensor
/// `language_model.model.model.*` and the head
/// `language_model.model.lm_head.*`. The walk reads
/// `language_model.model.*` and `language_model.lm_head.*`.
///
/// A no-op on a header that carries no doubled spelling, which is every
/// `internvl_chat` conversion (its trunk is already canonical). Refuse a
/// header that mixes the two spellings or whose rename would collide.
pub fn canonicalize_internvl_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    const DOUBLED: &str = "language_model.model.model.";
    const CANONICAL: &str = "language_model.model.";
    const DOUBLED_HEAD: &str = "language_model.model.lm_head.";
    const CANONICAL_HEAD: &str = "language_model.lm_head.";
    let has_doubled = header
        .tensors
        .keys()
        .any(|n| n.starts_with(DOUBLED) || n.starts_with(DOUBLED_HEAD));
    if !has_doubled {
        return Ok(());
    }
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        let canonical = if let Some(tail) = name.strip_prefix(DOUBLED) {
            format!("{CANONICAL}{tail}")
        } else if let Some(tail) = name.strip_prefix(DOUBLED_HEAD) {
            format!("{CANONICAL_HEAD}{tail}")
        } else {
            name.clone()
        };
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "InternVL trunk rename creates duplicate tensor {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// Renames the Idefics3 / SmolVLM wrappers' trunk namespace onto the one the
/// llama flow reads, exactly as mlx-vlm's `Model.sanitize` does
/// (`idefics3/idefics3.py`): the conversion nests the Llama module under
/// `language_model.`, so every trunk tensor is spelled
/// `language_model.layers.*`, `language_model.embed_tokens.*` and
/// `language_model.norm.*`, where the walk reads them under
/// `language_model.model.*`. The head is already canonical: the sanitize
/// maps a bare `lm_head.` onto `language_model.lm_head.`, the spelling
/// `families/llama` reads, so it is deliberately NOT renamed here.
///
/// A no-op on a header that carries no single-prefixed spelling, which is
/// every plain Llama conversion (its trunk is already canonical) and every
/// InternVL one. Refuse a header whose rename would collide.
pub fn canonicalize_idefics3_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    const SOURCE_PREFIXES: [&str; 3] = [
        "language_model.layers.",
        "language_model.embed_tokens.",
        "language_model.norm.",
    ];
    let has_source = header
        .tensors
        .keys()
        .any(|name| SOURCE_PREFIXES.iter().any(|p| name.starts_with(p)));
    if !has_source {
        return Ok(());
    }
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        // The tail keeps `layers.` / `norm.` / `embed_tokens.`: only the
        // `language_model.` namespace gains `model.`.
        let canonical = if SOURCE_PREFIXES.iter().any(|p| name.starts_with(p)) {
            name.replacen("language_model.", "language_model.model.", 1)
        } else {
            name
        };
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "Idefics3 trunk rename creates duplicate tensor {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// The quantization block's half of [`canonicalize_deepseek_vl2_header`]:
/// renames per-tensor overrides keyed by the plural `mlp.shared_experts.` onto
/// the singular spelling the renamed header uses.
///
/// Without it a mixed-width conversion (`Xylolabs/Unlimited-SVG-MLX-4bit`:
/// 4-bit routed experts, 8-bit shared experts) loses the shared expert's
/// override, because the walk looks the override up by the RENAMED tensor
/// name, and the 8-bit tensor is then checked against the 4-bit default's
/// group geometry. Two keys that collapse onto one are refused.
pub fn canonicalize_deepseek_vl2_quant(
    quant: &mut super::config::Gemma4Quant,
) -> Result<(), super::config::Gemma4Error> {
    const PLURAL: &str = ".mlp.shared_experts.";
    const SINGULAR: &str = ".mlp.shared_expert.";
    let mut renamed = std::collections::HashMap::new();
    for (key, bits) in std::mem::take(&mut quant.bits_overrides) {
        // A key is a module path (`...mlp.shared_experts.gate_proj`), so the
        // container is always followed by a projection name and its dot.
        let canonical = key.replacen(PLURAL, SINGULAR, 1);
        if renamed.insert(canonical.clone(), bits).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "shared-expert rename creates duplicate quantization override {canonical}"
            )));
        }
    }
    quant.bits_overrides = renamed;
    Ok(())
}

/// Renames the DeepSeek-VL2 MLX checkpoint's fused shared-expert container
/// onto the spelling the `deepseek2` flow reads.
///
/// The MLX conversion calls it `mlp.shared_experts.*` (plural, mlx-lm's
/// `DeepseekV2MoE.shared_experts`); the flow, written against llama.cpp's
/// `ffn_*_shexp` mapping, reads `mlp.shared_expert.*`. The checkpoint already
/// stores the two experts FUSED (`[1792, ...]`), so the rename is the whole
/// adaptation. A header that carries both spellings, or whose rename would
/// collide, is refused.
pub fn canonicalize_deepseek_vl2_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    const PLURAL: &str = ".mlp.shared_experts.";
    const SINGULAR: &str = ".mlp.shared_expert.";
    let has_plural = header.tensors.keys().any(|n| n.contains(PLURAL));
    let has_singular = header.tensors.keys().any(|n| n.contains(SINGULAR));
    if has_plural && has_singular {
        return Err(super::config::Gemma4Error::Config(
            "DeepSeek-VL2 checkpoint mixes mlp.shared_experts. and mlp.shared_expert. spellings"
                .into(),
        ));
    }
    if !has_plural {
        return Ok(());
    }
    let mut renamed = std::collections::BTreeMap::new();
    for (name, info) in std::mem::take(&mut header.tensors) {
        let canonical = name.replacen(PLURAL, SINGULAR, 1);
        if renamed.insert(canonical.clone(), info).is_some() {
            return Err(super::config::Gemma4Error::Config(format!(
                "shared-expert rename creates duplicate tensor {canonical}"
            )));
        }
    }
    header.tensors = renamed;
    Ok(())
}

/// Removes `gemma4_unified`'s audio projector from a shard header and returns
/// the names, so the caller can report what the install will not carry. Audio
/// is not ported.
///
/// The CALLER gates this on `config.json`'s root `model_type`: the E2B/E4B
/// Gemma 4 checkpoints spell their projector the same way, and the walk must
/// keep refusing it there. Only the three known names are removed, so a new
/// audio tensor still reaches `Unknown`.
pub fn drop_gemma4_unified_audio(header: &mut SafetensorsHeader) -> Vec<String> {
    ["weight", "scales", "biases"]
        .iter()
        .map(|part| format!("embed_audio.embedding_projection.{part}"))
        .filter(|name| header.tensors.remove(name).is_some())
        .collect()
}

/// Renames Flint's text-only MLX namespace onto the canonical install
/// namespace (the `qwen2` rename, reused) and re-labels its U8-packed
/// quantized weights as the U32-packed form the walk reads.
///
/// **`flint-int4` packs its quantized weights as `U8`, not MLX's usual
/// `U32`**, so `[4096, 1024] U8` is the same bytes as `[4096, 256] U32`. The
/// affine layout is identical: elements fill each word from the low bits up,
/// and a little-endian `u32` over four consecutive bytes reproduces exactly
/// the nibble order a byte-wise low-nibble-first packing writes (INT4: byte
/// `k` holds elements `2k` low and `2k+1` high; word `w` holds elements
/// `8w..8w+7` low to high). INT8 is one element per byte in both. So the
/// change is a header edit only: the dtype label and the last dimension
/// divided by four, with the byte offsets untouched. A weight is only
/// re-labelled when its `.scales` companion exists, so an unrelated `U8`
/// tensor is refused instead of being silently reinterpreted.
pub fn canonicalize_flint_header(
    header: &mut SafetensorsHeader,
) -> Result<(), super::config::Gemma4Error> {
    canonicalize_qwen2_header(header).map_err(|e| match e {
        super::config::Gemma4Error::Config(msg) => {
            super::config::Gemma4Error::Config(msg.replace("Qwen2", "Flint"))
        }
        other => other,
    })?;
    let packed: Vec<String> = header
        .tensors
        .iter()
        .filter(|(name, info)| name.ends_with(".weight") && info.dtype == "U8")
        .map(|(name, _)| name.clone())
        .collect();
    for name in packed {
        let base = name.strip_suffix(".weight").unwrap_or(&name);
        if !header.tensors.contains_key(&format!("{base}.scales")) {
            return Err(super::config::Gemma4Error::UnsupportedDtype {
                tensor: name,
                dtype: "U8 without a .scales companion (not an affine-packed weight)".into(),
            });
        }
        let info = header.tensors.get_mut(&name).expect("name was just listed");
        let last = *info
            .shape
            .last()
            .ok_or_else(|| super::config::Gemma4Error::ShapeMismatch {
                tensor: name.clone(),
                detail: "rank-0 packed weight".into(),
            })?;
        if last % 4 != 0 {
            return Err(super::config::Gemma4Error::ShapeMismatch {
                tensor: name.clone(),
                detail: format!("U8 last dimension {last} is not a multiple of 4"),
            });
        }
        let n = info.shape.len();
        info.shape[n - 1] = last / 4;
        info.dtype = "U32".to_string();
    }
    Ok(())
}

/// The prefix a DFlash2 drafter's tensors carry once they reach a walk.
///
/// **The published repository spells its tensors BARE** (`layers.0.*`,
/// `fc.weight`, `candidate_selector.*`), which no `classify_for_family` arm
/// could ever match: the CALLER renames the shard header's names onto this
/// prefix before handing the pair to `Gemma4Shards`, for the same reason the
/// official Qwen shard's `model.language_model.` spelling is renamed by being
/// read through the conversion instead. Keeping the namespace HERE rather
/// than classifying bare names is what keeps `fc.weight` -- a name any model
/// could carry -- from colliding with a future trunk tensor.
pub const DFLASH_PREFIX: &str = "dflash.";

/// Extracts the layer index from a layer-scoped tensor name (e.g. `...layers.12...`).
pub fn layer_index(name: &str) -> Option<usize> {
    let tail = &name[name.find(".layers.")? + ".layers.".len()..];
    tail[..tail.find('.')?].parse().ok()
}

/// The container path a family's routed (per-expert) weights live under.
pub fn routed_marker(family: ModelFamily) -> &'static str {
    match family {
        // `qwen3_5` is DENSE -- one `mlp.{gate,up,down}_proj` per layer and
        // no routed tensors at all -- so this marker never fires on it. It
        // takes Qwen 3.6's rather than Gemma's because it is that family's
        // safetensors sibling, and because a marker that could only ever
        // match the wrong thing is worse than one that cannot match.
        // `qwen4_exp` spells its routed container identically, which is one
        // of the things that made most of its expert half free here: the
        // checkpoint's per-expert tensors are
        // `model.layers.N.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`.
        // `flint` spells its routed container the same way: the stacked
        // `model.layers.N.mlp.switch_mlp.{gate,up,down}_proj` [256, ...]
        // planes of the published `flint-int4` header.
        //
        // `deepseek2` was GGUF-only (its routed tensors are mapped by NAME in
        // `gguf_names`, so this marker never fired) until the DeepSeek-VL2
        // MLX conversion, which stacks its experts under the same mlx-lm
        // `mlp.switch_mlp.` container (`[64, 896, 160]` planes).
        ModelFamily::QwenGdnMoe
        | ModelFamily::QwenGdnDense
        // Dense too, with the same layer names.
        | ModelFamily::AceFlashLoop
        | ModelFamily::Qwen4Exp
        | ModelFamily::Deepseek2
        | ModelFamily::Flint
        // The MLX conversion's stacked `switch_mlp` planes, as Flint's.
        | ModelFamily::UnlimitedOcr2
        // `mistral_large5` stacks its experts the same way, but with TWO
        // planes and no gate: `mlp.switch_mlp.{w1,w2}` [512, ...].
        | ModelFamily::MistralLarge5
        // `nemotron_h`'s `mixer.switch_mlp.{fc1,fc2}`, renamed to `up_proj`
        // and `down_proj` (`canonicalize_nemotron_h_header`).
        | ModelFamily::NemotronH => ".mlp.switch_mlp.",
        // `inkling2_loop` does not go through this classifier: its experts are
        // one stacked tensor per projection (`mlp.experts.w13_weight`), which
        // its own repack splits into blobs. A marker that matches nothing is
        // the safe answer if a caller ever routes it here.
        ModelFamily::Inkling2Loop => ".mlp.experts.inkling2_unrouted.",
        // A GGUF-derived Llama or Qwen3-MoE never reaches this classifier
        // (the GGUF walk maps routed tensors by NAME, in `gguf_names.rs`),
        // and neither has a safetensors path. DeepSeek V4 has no repack path
        // either; Gemma's marker is the default for all of them.
        // `muse_glimmer` is DENSE too, and unlike `qwen3_5` it has no MoE
        // sibling whose marker it could borrow, so it takes the default for
        // the same reason the GGUF-only families do: the marker can never
        // match, and one that could only ever match the wrong thing is worse
        // than one that cannot match. `spark2_5` is dense in the same way
        // and is GGUF-intake-only this pass, so it rides along.
        ModelFamily::Gemma4
        // `gemma3` is DENSE and GGUF-only this pass; the marker can never match.
        | ModelFamily::Gemma3
        // `gemma2` is dense and GGUF-only too.
        | ModelFamily::Gemma2
        | ModelFamily::DeepseekV4Flash
        | ModelFamily::Llama
        | ModelFamily::Qwen3Moe
        | ModelFamily::GptOss
        | ModelFamily::MuseGlimmer
        // Dense `qwen3` is GGUF-intake-only for the same reason
        // (`docs/QWEN3_PHASE0.md`) and has no MoE sibling marker to borrow
        // either, so it rides along too.
        | ModelFamily::Spark25
        | ModelFamily::Qwen3Dense
        | ModelFamily::Qwen2Dense
        // `qwen3_vl` is DENSE too and MLX-safetensors-only, with no MoE
        // sibling marker to borrow: the default arm for the same reason.
        | ModelFamily::MiniMaxM2
        | ModelFamily::Qwen3Vl
        // `lfm3` is DENSE with no MoE sibling (its FFN is
        // `feed_forward.w{1,2,3}`), so the marker can never match.
        | ModelFamily::Lfm3 => ".experts.switch_glu.",
    }
}

fn is_dense_family(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::QwenGdnDense
            | ModelFamily::AceFlashLoop
            | ModelFamily::Gemma3
            | ModelFamily::Gemma2
            | ModelFamily::MuseGlimmer
            | ModelFamily::Spark25
            | ModelFamily::Qwen3Dense
            | ModelFamily::Qwen2Dense
            | ModelFamily::Qwen3Vl
            | ModelFamily::Lfm3
    )
}

/// The container `qwen4_exp`'s sharded n-gram embedding lives under.
///
/// Every name below it is one of two things and NOTHING else, which is what
/// makes an exhaustive match here safe: 128 x 3 shard planes, and three int64
/// buffers. Read off the published index of
/// `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`, all 3,215 names.
pub const NGRAM_CONTAINER: &str = ".ple.ple_embedding.";

/// The shard sub-container inside [`NGRAM_CONTAINER`], singular with an
/// underscore before the index (`shard_37.weight`).
const NGRAM_SHARD_MARKER: &str = "ngram_embedding.shard_";
/// The SAME sub-container, spelled plural with a dot before the index
/// (`shards.37.weight`) -- `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`'s
/// own convention, confirmed against a real streamed install: a name under
/// this spelling that missed both markers fell through to `LmResident` and
/// reached `pass_through_packed` with the trunk's group size (64) instead of
/// the table's own (32, `ngram.rs`'s `NGRAM_GROUP_SIZE`), refusing with a
/// shape-mismatch error that named a group-size arithmetic problem rather
/// than the real classification miss. Checked FIRST below, because it is the
/// one an actual install needs; both are kept because the singular form's
/// own doc cites a different publisher as its source and nothing here
/// confirms that publisher stopped using it.
const NGRAM_SHARDS_MARKER: &str = "ngram_embedding.shards.";

/// `qwen4_exp`'s n-gram table, split into its two shapes.
///
/// `None` for any other `ple.` tensor -- `key_proj`, `value_proj`, the three
/// norms and `conv1d` are ordinary per-layer weights and belong in the
/// resident index like every other small tensor.
///
/// **AN UNRECOGNIZED NAME UNDER THIS CONTAINER RETURNS `None` AND SO BECOMES
/// RESIDENT, WHICH IS THE WRONG DIRECTION**, so the two arms below are written
/// to cover the container exhaustively rather than to match what was expected.
/// `every_real_ngram_name_is_classified` walks the published index's own name
/// patterns and asserts nothing under it falls through.
fn classify_qwen4_ngram(name: &str) -> Option<Gemma4Bucket> {
    let tail = name.split_once(NGRAM_CONTAINER)?.1;

    let rest = tail
        .strip_prefix(NGRAM_SHARDS_MARKER)
        .or_else(|| tail.strip_prefix(NGRAM_SHARD_MARKER));
    if let Some(rest) = rest {
        // `<index>.<role>`, e.g. `37.scales`.
        let (index, role) = rest.split_once('.')?;
        let shard = index.parse().ok()?;
        let role = match role {
            "weight" => "weight",
            "scales" => "scales",
            "biases" => "biases",
            // A fourth plane would be a layout this walk has never seen.
            // `None` here files it resident, so it is refused by name instead.
            _ => return None,
        };
        return Some(Gemma4Bucket::NgramShard { role, shard });
    }

    // The plain MLX conversions keep one table per hash head
    // (`ngram_embedding.<head>.<role>`) instead of the padded 128-way split.
    // Filed as shards keyed by head index; `write_ngram_table` tells the two
    // layouts apart by the hashing buffers, which only the split one ships.
    if let Some((index, role)) = tail
        .strip_prefix("ngram_embedding.")
        .and_then(|rest| rest.split_once('.'))
    {
        if let Ok(shard) = index.parse() {
            let role = match role {
                "weight" => "weight",
                "scales" => "scales",
                "biases" => "biases",
                _ => return None,
            };
            return Some(Gemma4Bucket::NgramShard { role, shard });
        }
    }

    // The three int64 buffers, matched EXACTLY rather than by prefix: they
    // describe the hashing, and a near-miss name silently becoming resident
    // would leave the table addressed by recomputed values while the
    // checkpoint's own sat unread (`Gemma4Bucket::NgramMeta`).
    let field = match tail {
        "layer_multipliers" => "layer_multipliers",
        "ngram_heads_offsets" => "ngram_heads_offsets",
        "ngram_heads_vocab_sizes" => "ngram_heads_vocab_sizes",
        _ => return None,
    };
    Some(Gemma4Bucket::NgramMeta { field })
}

/// Classifies source tensor name under specified model family contract.
pub fn classify_for_family(name: &str, num_layers: usize, family: ModelFamily) -> Gemma4Bucket {
    if name.starts_with("language_model.") {
        // THE N-GRAM TABLE, before the routed check and long before the
        // `LmResident` fallback, and family-gated so no other checkpoint can
        // reach it on a string collision.
        //
        // It is checked FIRST among the `language_model.` arms because it is
        // the only one whose fallback is unrecoverable: a routed expert
        // misfiled as resident makes a fat install, and this makes one that
        // cannot open. Order is cheap insurance rather than a requirement --
        // `ngram_embedding.` shares no substring with the routed marker.
        if family == ModelFamily::Qwen4Exp {
            if let Some(bucket) = classify_qwen4_ngram(name) {
                return bucket;
            }
        }
        // `mistral_large5`'s MTP head lives INSIDE `language_model.`
        // (`language_model.mtp.layers.0.mlp.switch_mlp.*`), so it must be
        // claimed before the routed check: its `layers.0` would otherwise
        // file the head's 512 experts as trunk layer 0's.
        if family == ModelFamily::MistralLarge5 {
            if let Some(tail) = name.strip_prefix(MISTRAL5_MTP_PREFIX) {
                return super::mistral5_mtp::classify(tail, num_layers);
            }
        }
        // A prism Hadamard sign vector, before the LmResident fallback that
        // would otherwise claim it (see [`Gemma4Bucket::HadamardSign`]).
        if name.ends_with(".signs") {
            return Gemma4Bucket::HadamardSign;
        }
        let looks_routed = name.contains(routed_marker(family));
        if looks_routed && is_dense_family(family) {
            // A dense checkpoint has no valid destination for an expert
            // tensor. Refuse the contradictory name instead of filing it as
            // resident or letting a zero-expert layout reach the writer.
            return Gemma4Bucket::Unknown;
        }
        if looks_routed {
            // Gateless `relu2` experts: `w1` is the up side, `w2` the down.
            let role = if family == ModelFamily::MistralLarge5 {
                if name.contains(".switch_mlp.w1.") {
                    Some("up")
                } else if name.contains(".switch_mlp.w2.") {
                    Some("down")
                } else {
                    None
                }
            } else if name.contains(".gate_proj.") {
                Some("gate")
            } else if name.contains(".up_proj.") {
                Some("up")
            } else if name.contains(".down_proj.") {
                Some("down")
            } else {
                None
            };
            if let (Some(role), Some(layer)) = (role, layer_index(name)) {
                if layer < num_layers {
                    return Gemma4Bucket::RoutedExpert { role, layer };
                }
            }
        }
        return Gemma4Bucket::LmResident;
    }
    // The loop's own weights (`model_io::ace_flash_loop_config`), which ship
    // in a second file under bare names; `ace_flash_lm` puts them under this
    // prefix before the walk. Any other family carrying them is a looped
    // checkpoint misread as a plain one, and `Unknown` refuses it.
    if name.starts_with("loop.") && family == ModelFamily::AceFlashLoop {
        return Gemma4Bucket::LmResident;
    }
    // THE MULTI-TOKEN-PREDICTION HEAD, gated on the family rather than
    // accepted everywhere: an `mtp.` tensor under a family that has no
    // drafter is a checkpoint this walk has never seen, and falling
    // through to `Unknown` refuses it by name rather than ingesting a head
    // no decode flow would look for.
    //
    // **BOTH HALVES OF `qwen3_5`, not just the dense one.** This read
    // `== QwenGdnDense` until ROADMAP Phase 3, on the true observation
    // that `Qwen/Qwen3.8-27B` was the only published carrier. It is
    // AGENTS.md Gotcha 61's shape -- one arm of a shared architecture
    // naming one family -- and the MoE half is a real carrier now:
    // Ornith-1.5-35B-A3B's BF16 repo ships a head in its last shard.
    //
    // Widening admits nothing that exists today. Every mlx conversion of
    // the MoE half DROPS `mtp.*` (verified off the published indexes:
    // `Qwen3.6-35B-A3B-4bit` and `Ornith-1.5-35B-A3B-MLX-4bit` carry zero),
    // so no install on disk grows a head by this arm existing. What it
    // enables is the fixture the batched routed verify is gated by, and
    // eventually the real head. NOTE the head it would ingest from Ornith
    // is itself MoE where `MtpState::REQUIRED` names DENSE FFN tensors, so
    // that stream still fails at open naming the tensor it wanted -- which
    // is the loud failure, and better than reporting no head at all.
    if name.starts_with(MTP_PREFIX)
        && matches!(family, ModelFamily::QwenGdnDense | ModelFamily::QwenGdnMoe)
    {
        return Gemma4Bucket::MtpHead;
    }
    // `qwen4_exp`'s head (mlx-community's `oQ*e-mtp` conversions carry one)
    // is a full QSA + routed-MoE decoder layer with its own hyper-connections
    // (`docs/QWEN4_EXP.md`, "MTP speculative decoding"), and this family has
    // no draft step or verify rollback to run it. Left out like any other
    // tensor the walk does not ingest, so the trunk still installs; the
    // install must be re-streamed the day a qwen4 draft flow lands.
    if name.starts_with(MTP_PREFIX) && family == ModelFamily::Qwen4Exp {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    // THE DFLASH2 DRAFTER, gated the same way and for the same reason: the
    // published checkpoints target this family's 27B model
    // (`incoai/Qwen3.8-27B-DFlash2`), the MoE half's 35B-A3B
    // (`incoai/Qwen3.6-35B-A3B-DFlash2`) and Muse Glimmer 1.5
    // (`meta-models/Muse-Glimmer-1.5-30B-assistant`), and a `dflash.` tensor
    // under any other family is a pairing this walk has never seen, which
    // `Unknown` refuses by name rather than ingesting a drafter no decode
    // flow would look for. The drafter's taps and mask id are NOT tensors: the caller
    // writes its config.json beside the install (`dflash2/config.json`).
    if name.starts_with(DFLASH_PREFIX)
        && matches!(
            family,
            ModelFamily::QwenGdnDense | ModelFamily::QwenGdnMoe | ModelFamily::MuseGlimmer
        )
    {
        return Gemma4Bucket::DflashDrafter;
    }
    // THE VISION TOWER (ROADMAP M-V3), and it must come BEFORE the drop list
    // below, which matches the same prefix for every family.
    //
    // `matches!` over variants rather than `==` one, and that is AGENTS.md
    // Gotcha 61 applied rather than quoted: `qwen35`, `qwen35moe` and
    // `qwen3_vl` share this file, and separate `==` conditions elsewhere were
    // each a latent bug for exactly as long as no sibling existed to exercise
    // them. All three families ship the SigLIP-class tower the runtime runs
    // (the dense and MoE halves the identical 333-tensor one; `qwen3_vl` the
    // depth-24 tower plus its 18 deepstack merger tensors). `qwen4_exp`
    // carries the dense tower at out_hidden 2560, quantized to 4 bits on the
    // MLX conversion; `vision::read_vision_entries_quantized` dequantizes it
    // (`docs/QWEN4EXP_VISION_PHASE0.md` item 1).
    //
    // Gemma 4 joins them with its own tower (`vision_gemma4.rs`), and its
    // projector lives under a second prefix, `embed_vision.`, claimed here
    // for Gemma 4 alone. Whether the bucket is then INGESTED is the caller's
    // request (`vision_should_ingest`), so a text-only Gemma install still
    // drops these by name, as before.
    //
    // `muse_glimmer` keeps `ExcludedMultimodal` on the same string: this port
    // has no kernels for its tower, and ingesting one because the prefix
    // matched would write an install carrying weights nothing can dispatch.
    if name.starts_with(VISION_PREFIX)
        && matches!(
            family,
            ModelFamily::QwenGdnDense
                | ModelFamily::QwenGdnMoe
                | ModelFamily::Qwen3Vl
                | ModelFamily::Qwen4Exp
                | ModelFamily::Qwen2Dense
                | ModelFamily::Gemma4
                | ModelFamily::Lfm3
                | ModelFamily::MuseGlimmer
                // The `internvl` wrapper (InternVL3.5) over a plain dense
                // `qwen3` trunk carries its InternViT under `vision_tower.`;
                // whether it is INGESTED is `vision_should_ingest`'s call,
                // so a text-only install still drops these.
                | ModelFamily::Qwen3Dense
        )
    {
        return Gemma4Bucket::VisionTower;
    }
    // `mistral_large5`'s Pixtral projector. The tower itself is dropped by
    // the generic `vision_tower.` arm below; vision is a later phase.
    if name.starts_with("multi_modal_projector.") && family == ModelFamily::MistralLarge5 {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    // LFM3-VL's projector sits beside its tower under `multi_modal_projector.`.
    if name.starts_with(super::vision_lfm3::LFM3_PROJECTOR_PREFIX) && family == ModelFamily::Lfm3 {
        return Gemma4Bucket::VisionTower;
    }
    // The `internvl` wrapper's projector shares the LFM3 prefix spelling
    // (`multi_modal_projector.`), so it is claimed for the dense `qwen3`
    // trunk it wraps, beside the tower arm above.
    if name.starts_with(super::vision_internvl::INTERNVL_PROJECTOR_PREFIX)
        && family == ModelFamily::Qwen3Dense
    {
        return Gemma4Bucket::VisionTower;
    }
    // The `internvl_chat` wrapper (InternVL2.5/3) over a dense Qwen2 trunk
    // spells its tower `vision_model.` and its projector `mlp1.` (the mlx-vlm
    // module list). Whether they are INGESTED is `vision_should_ingest`'s
    // call, so a text-only install still drops them.
    if family == ModelFamily::Qwen2Dense
        && (name.starts_with(super::vision_internvl::INTERNVL_CHAT_TOWER_PREFIX)
            || name.starts_with(super::vision_internvl::INTERNVL_CHAT_PROJECTOR_PREFIX))
    {
        return Gemma4Bucket::VisionTower;
    }
    // The Idefics3 / SmolVLM wrappers over a llama trunk spell their tower
    // `vision_model.` (the same string DeepSeek-OCR's drop arm excludes, for
    // a different family) and their connector `connector.` -- the tower arm
    // sits BEFORE the generic drop list below, which would otherwise refuse
    // both as unknown names. Whether they are INGESTED is
    // `vision_should_ingest`'s call, so a text-only install still drops
    // them.
    if family == ModelFamily::Llama
        && (name.starts_with(super::vision_idefics3::IDEFICS3_TOWER_PREFIX)
            || name.starts_with(super::vision_idefics3::IDEFICS3_CONNECTOR_PREFIX))
    {
        return Gemma4Bucket::VisionTower;
    }
    // LFM3-Omni's audio half (`vision_lfm3::LFM3_OMNI_AUDIO_TENSOR_PREFIXES`'s
    // doc): the LFM3-Audio encoder, the audio projector, the MaskGIT depth
    // decoder and the codec's codebook embedding, shipped in every published
    // omni checkpoint beside the tower this family DOES ingest. The arm sits
    // BEFORE the generic drop list below, which would also catch
    // `audio_tower.`, so the exclusion is this family's own decision, stated
    // beside the arm that ingests its tower, and the streamed writer reports
    // the drop by name. Audio intake is refused; nothing here ingests it.
    if family == ModelFamily::Lfm3
        && super::vision_lfm3::LFM3_OMNI_AUDIO_TENSOR_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
    {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    // Muse-Glimmer splits its vision side three ways (`vision_tower.` above,
    // then the adapter and the projection into the trunk). All three are one
    // tower to the runtime; whether they are INGESTED is the caller's request
    // (`vision_should_ingest`), and a text-only install still drops them.
    if (name.starts_with("vision_adapter.") || name.starts_with("vision_projection."))
        && family == ModelFamily::MuseGlimmer
    {
        return Gemma4Bucket::VisionTower;
    }
    if name.starts_with(super::vision_gemma4::EMBED_VISION_PREFIX) && family == ModelFamily::Gemma4
    {
        return Gemma4Bucket::VisionTower;
    }
    // `gemma4_unified`'s encoder-free embedder, beside `embed_vision.` above.
    // Gemma 4 only; ingested or dropped by name like the rest of the tower.
    if name.starts_with(super::vision_gemma4_unified::GEMMA4_UNIFIED_EMBEDDER_PREFIX)
        && family == ModelFamily::Gemma4
    {
        return Gemma4Bucket::VisionTower;
    }
    // Unlimited-OCR-2's tower has its own file (`unlimited_ocr2_tower`), so the
    // resident walk drops it by name.
    if name.starts_with(crate::unlimited_ocr2_config::UOCR2_TOWER_PREFIX)
        && family == ModelFamily::UnlimitedOcr2
    {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    // MiniCPM-V's two adapters ride beside its `vision_tower.`: the 2x2
    // window attention-merger and the final merger. Bucketed as the tower for
    // the Qwen trunk it wraps (MoE for 4.7, dense for 4.6); the walk drops
    // the bucket when no tower is requested, so a text-only install is
    // unchanged, and no other qwen3.5 checkpoint carries a top-level
    // `merger.` or `vit_merger.` (Qwen's own merger is `vision_tower.merger.`).
    if matches!(family, ModelFamily::QwenGdnMoe | ModelFamily::QwenGdnDense)
        && (name.starts_with(super::vision_minicpm::VIT_MERGER_PREFIX)
            || name.starts_with(super::vision_minicpm::MERGER_PREFIX))
    {
        return Gemma4Bucket::VisionTower;
    }
    // THIS LIST IS READ OFF REAL CHECKPOINT HEADERS, one prefix per
    // publisher's naming, and it is not guesswork: an unlisted prefix falls
    // through to `Gemma4Bucket::Unknown`, which the walk refuses. That is the
    // right failure mode and it is an EXPENSIVE one to discover, because
    // nothing sees it until a multi-GB stream reaches the shard the tensor
    // lives in.
    //
    // The last three are `mlx-community/Muse-Glimmer-30B-4bit`'s, enumerated
    // from its `model.safetensors.index.json` before any bytes moved: it
    // splits its vision side three ways where Gemma keeps it under one
    // prefix (806 `vision_tower.` tensors, 6 `vision_adapter.`, 3
    // `vision_projection.`). `perception_emb_norm` is deliberately NOT here
    // -- the reference makes it a no-scale RMSNorm, which has no weight, so
    // it appears in no checkpoint.
    //
    // `vit_merger.` and `merger.` are `mlx-community/MiniCPM-V-4.7-35B-A3B-mxfp4`'s
    // (16 and 6 tensors), whose own `vision_tower.` is claimed by the arm
    // above for its Qwen trunk; `vit_merger.` and `merger.` are claimed as
    // the tower for both qwen3.5 trunks just before this list, so these two
    // arms only ever drop them under another family.
    if name.starts_with("vision_tower.")
        || name.starts_with("embed_vision.")
        || name.starts_with("audio_tower.")
        || name.starts_with("vision_adapter.")
        || name.starts_with("vision_projection.")
        || name.starts_with("vit_merger.")
        || name.starts_with("merger.")
    {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    // DeepSeek-VL2 (`mlx-community/deepseek-vl2-tiny-4bit`, enumerated from
    // its index before any bytes moved): the SigLIP tower sits under
    // `vision.vision_tower.` (this namespace prefix is the SOURCE's; the
    // install's own `vision.` residents are written by the tower arm), the
    // downsample MLP under `projector.`, and the two layout embeddings are
    // bare top-level names. Family-gated so no other checkpoint can reach
    // them on a string collision.
    //
    // DeepSeek-OCR (`mlx-community/DeepSeek-OCR-4bit`, header enumerated before
    // any bytes moved, `docs/DEEPSEEK_OCR_VISION_PHASE0.md`) adds `sam_model.`
    // and `vision_model.` (the SAM and CLIP-L towers, BF16) and shares the
    // projector and the two layout rows.
    if family == ModelFamily::Deepseek2
        && (name.starts_with("vision.")
            || name.starts_with("sam_model.")
            || name.starts_with("vision_model.")
            || name.starts_with("projector.")
            || name == "image_newline"
            || name == "view_separator")
    {
        return Gemma4Bucket::ExcludedMultimodal;
    }
    Gemma4Bucket::Unknown
}

/// Classify a source tensor name under the Gemma 4 family contract: the
/// text tower lives under `language_model.`, routed experts under
/// `.experts.switch_glu.`, and the vision/audio towers are excluded.
pub fn classify_gemma4(name: &str, num_layers: usize) -> Gemma4Bucket {
    classify_for_family(name, num_layers, ModelFamily::Gemma4)
}

/// Within-layer slot order, mirroring `RepackPlanner.swift`'s Gemma table.
pub fn slot_rank(n: &str) -> usize {
    const CONTAINS: [&str; 12] = [
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
        ".router.proj.weight",
        ".router.scale",
        ".router.per_expert_scale",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    ];
    for (rank, pat) in CONTAINS.iter().enumerate() {
        if n.contains(pat) {
            return rank;
        }
    }
    const SUFFIXES: [&str; 8] = [
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".pre_feedforward_layernorm.weight",
        ".pre_feedforward_layernorm_2.weight",
        ".post_feedforward_layernorm.weight",
        ".post_feedforward_layernorm_1.weight",
        ".post_feedforward_layernorm_2.weight",
        ".layer_scalar",
    ];
    for (j, pat) in SUFFIXES.iter().enumerate() {
        if n.ends_with(pat) {
            return CONTAINS.len() + j;
        }
    }
    100
}

/// Stable resident order: embedding first, then per-layer groups in layer
/// order (slot-ranked within a layer), then top-level extras, the final
/// norm, and `lm_head` last.
pub fn lm_order_key(n: &str) -> (usize, usize, usize, &str) {
    match n {
        "language_model.model.embed_tokens.weight" => (0, 0, 0, n),
        "language_model.model.norm.weight" => (3, 0, 0, n),
        "language_model.lm_head.weight" => (4, 0, 0, n),
        _ => match layer_index(n) {
            Some(li) => (1, li, slot_rank(n), n),
            None => (2, 0, 0, n),
        },
    }
}
