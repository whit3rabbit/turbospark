//! The `qwen3_5` vision tower's ingest (ROADMAP M-V3).
//!
//! **This is the walk's first arm whose output goes to TWO destinations.**
//! Every other name group lands entirely in the resident index (`mtp.*`,
//! `dflash.*`) or entirely in packed blobs (the routed experts). The tower
//! splits: its 27 transformer blocks are packed into
//! `packed_vision/blobs.bin` and streamed at inference, while
//! `patch_embed.*`, `pos_embed` and `merger.*` become resident entries. The
//! split is the whole point of the design -- a block is ~32 MiB and only two
//! are live at once (double-buffered), so peak vision residency is bounded by
//! the SLOT COUNT rather than by the tower's 0.858 GiB.
//!
//! **The blocks reuse `PackedExpertsLayout` verbatim and that is not a pun.**
//! `StreamLayout` interprets nothing: a "layer" is a file and an "expert" is a
//! fixed-stride blob inside it, which is exactly what a block loop wants. So
//! the tower is ONE layer of `depth` experts, and it gets
//! `PreadExpertStreamer`, `ExpertCache` and the whole read pool with no new
//! I/O code.
//!
//! **It is also the walk's only FP16 destination**, against `narrow.rs`'s BF16
//! default for every text tensor. See `convert_raw_to_fp16` for why the rule
//! points the other way here and for the overflow refusal that comes with it.

use model_io::{ArchConfig, VisionConfig};

use super::classify::{VISION_INSTALL_PREFIX, VISION_PREFIX};
use super::config::{Gemma4Error, Gemma4Quant};
use super::narrow::{convert_raw_to_fp16, ConvertedFp16};
use super::shards::{shape4, Gemma4Shards, GTURBO_PAGE_BYTES};
use crate::gturbo_writer::{ExpertBlob, LayerBlobs, SubTensor};
use crate::qwen36_config::SUPPORTED_VISION_DEPTHS;
use crate::resident_writer::{RawTensorSpec, ResidentEntrySpec};

/// One block's twelve sub-tensors: `(role in the blob, suffix in the
/// checkpoint)`.
///
/// **The ORDER is the blob's byte order and the roles are what a kernel asks
/// for**, so the two halves of each pair answer different questions and
/// neither is derivable from the other. The order follows the forward pass --
/// norm1, qkv, proj, norm2, fc1, fc2 -- which costs nothing and means a
/// hexdump of a blob reads in the order the block executes.
///
/// Read off the real checkpoint header rather than from the reference's
/// module names (`docs/VISION_PHASE0.md` item 1). Twelve per block times 27
/// blocks is 324, plus the nine non-block tensors below, is the 333 the
/// published index declares -- an arithmetic check `the_role_table_covers_the_
/// published_tower` makes rather than leaves to this comment.
pub const BLOCK_ROLES: [(&str, &str); 12] = [
    ("ln1_w", "norm1.weight"),
    ("ln1_b", "norm1.bias"),
    ("qkv_w", "attn.qkv.weight"),
    ("qkv_b", "attn.qkv.bias"),
    ("proj_w", "attn.proj.weight"),
    ("proj_b", "attn.proj.bias"),
    ("ln2_w", "norm2.weight"),
    ("ln2_b", "norm2.bias"),
    ("fc1_w", "mlp.linear_fc1.weight"),
    ("fc1_b", "mlp.linear_fc1.bias"),
    ("fc2_w", "mlp.linear_fc2.weight"),
    ("fc2_b", "mlp.linear_fc2.bias"),
];

/// The Qwen2.5-VL tower's twelve per-block sub-tensors, in forward order:
/// RMSNorm (weight only), fused qkv, proj, RMSNorm, then the gated MLP's gate,
/// up and down, every projection with a bias. Read off
/// `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` (`docs/QWEN25_VL_VISION_PHASE0.md`).
pub const QWEN25_BLOCK_ROLES: [(&str, &str); 12] = [
    ("n1_w", "norm1.weight"),
    ("qkv_w", "attn.qkv.weight"),
    ("qkv_b", "attn.qkv.bias"),
    ("proj_w", "attn.proj.weight"),
    ("proj_b", "attn.proj.bias"),
    ("n2_w", "norm2.weight"),
    ("gate_w", "mlp.gate_proj.weight"),
    ("gate_b", "mlp.gate_proj.bias"),
    ("up_w", "mlp.up_proj.weight"),
    ("up_b", "mlp.up_proj.bias"),
    ("down_w", "mlp.down_proj.weight"),
    ("down_b", "mlp.down_proj.bias"),
];

/// The Qwen2.5-VL tower's non-block tensors, resident. The patch embedding is
/// `[out, T, P, P, C]` on the MLX conversion, the same `(T, P_h, P_w, C)` row
/// order `crates/vision-io` emits, so it is copied without a permutation (see
/// [`RESIDENT_TENSORS`]). The merger is `ln_q` (an RMSNorm over each patch
/// row) then a two-layer MLP, `mlp.0` and `mlp.2`.
pub const QWEN25_RESIDENT_TENSORS: [&str; 6] = [
    "patch_embed.proj.weight",
    "merger.ln_q.weight",
    "merger.mlp.0.weight",
    "merger.mlp.0.bias",
    "merger.mlp.2.weight",
    "merger.mlp.2.bias",
];

/// The Qwen2-VL tower's twelve per-block sub-tensors, in forward order:
/// LayerNorm (weight AND bias, unlike the 2.5 tower's RMSNorm weight-only),
/// fused qkv with bias, proj with bias, LayerNorm, then the PLAIN two-layer
/// MLP's fc1 and fc2 (no gate/up split). Read off
/// `mlx-community/Qwen2-VL-2B-Instruct-4bit`
/// (`docs/QWEN2VL_VISION_PHASE0.md`).
pub const QWEN2_VL_BLOCK_ROLES: [(&str, &str); 12] = [
    ("n1_w", "norm1.weight"),
    ("n1_b", "norm1.bias"),
    ("qkv_w", "attn.qkv.weight"),
    ("qkv_b", "attn.qkv.bias"),
    ("proj_w", "attn.proj.weight"),
    ("proj_b", "attn.proj.bias"),
    ("n2_w", "norm2.weight"),
    ("n2_b", "norm2.bias"),
    ("fc1_w", "mlp.fc1.weight"),
    ("fc1_b", "mlp.fc1.bias"),
    ("fc2_w", "mlp.fc2.weight"),
    ("fc2_b", "mlp.fc2.bias"),
];

/// The Qwen2-VL tower's non-block tensors, resident. Same shapes and order
/// story as [`QWEN25_RESIDENT_TENSORS`], with the merger's `ln_q` carrying a
/// BIAS (a LayerNorm here, an RMSNorm on 2.5): patch embedding weight only
/// (the conv is bias-free), then the merger's LayerNorm pair and its two
/// MLP linears.
pub const QWEN2_VL_RESIDENT_TENSORS: [&str; 7] = [
    "patch_embed.proj.weight",
    "merger.ln_q.weight",
    "merger.ln_q.bias",
    "merger.mlp.0.weight",
    "merger.mlp.0.bias",
    "merger.mlp.2.weight",
    "merger.mlp.2.bias",
];

/// The tower's non-block tensors, which become RESIDENT entries.
///
/// Nine of them, and they are resident rather than streamed because each is
/// read exactly once per image and two of them are large: the merger's
/// `linear_fc1` is [4608, 4608] and its `linear_fc2` [5120, 4608], about
/// 90 MiB between them. Streaming a tensor used once buys nothing -- the whole
/// point of the block loop is that a block is read 27 times per tower run and
/// only two need to be live.
///
/// **`patch_embed.proj.weight` IS COPIED VERBATIM, WITH NO PERMUTATION**, and
/// that is a decision `crates/vision-io` already paid for. Its shape is
/// [1152, 2, 16, 16, 3] -- `(out, T, P_h, P_w, C)` -- and M-V1 chose to emit
/// patch rows in `(T, P_h, P_w, C)` order for exactly this reason, where the
/// mlx-vlm reference carries `(C, T, P_h, P_w)`. Permuting here would make the
/// preprocessing and the GEMM disagree, and nothing would crash: the patch
/// embedding would simply mix the wrong channels into the wrong positions and
/// the tower would produce fluent, wrong embeddings.
pub const RESIDENT_TENSORS: [&str; 9] = [
    "patch_embed.proj.weight",
    "patch_embed.proj.bias",
    "pos_embed.weight",
    "merger.norm.weight",
    "merger.norm.bias",
    "merger.linear_fc1.weight",
    "merger.linear_fc1.bias",
    "merger.linear_fc2.weight",
    "merger.linear_fc2.bias",
];

/// The `vision_tower.deepstack_merger_list.{k}.*` tensors, resident like the
/// main merger's nine. Six per merger (the main merger's structure minus
/// nothing: norm/fc1/fc2, each weight+bias), one merger per
/// `vision_config.deepstack_visual_indexes` entry -- 18 tensors on the
/// `qwen3_vl`-4B tower's three. Written ONLY when the config declares
/// indexes, per `vision_should_ingest`'s artifact-versus-config rule applied
/// one level down: a checkpoint that ships merger tensors without declaring
/// them falls into the unknown-name refusal, and one that declares indexes
/// without shipping the tensors is refused as MISSING rather than silently
/// injecting nothing.
///
/// The suffixes are shared with the main merger's names under
/// [`RESIDENT_TENSORS`], so the runtime resolves a deepstack merger with the
/// same six-role table at a different prefix.
pub const DEEPSTACK_MERGER_PREFIX: &str = "deepstack_merger_list.";
pub const DEEPSTACK_MERGER_SUFFIXES: [&str; 6] = [
    "norm.weight",
    "norm.bias",
    "linear_fc1.weight",
    "linear_fc1.bias",
    "linear_fc2.weight",
    "linear_fc2.bias",
];

/// The tower's ingest: streamed blocks, resident non-block tensors, and what
/// the FP16 conversion cost.
pub struct VisionRead {
    /// The resident entries: the nine main tensors plus, when the config
    /// declares deepstack indexes, six tensors per merger, all
    /// [`crate::DTYPE_FP16`].
    pub entries: Vec<ResidentEntrySpec>,
    /// The 27 blocks as one `LayerBlobs` at layer 0.
    pub blocks: LayerBlobs,
    /// Bytes per block blob, page-aligned. The model-wide stride and the
    /// layer's own are equal here and always will be, because there is
    /// exactly one layer -- the distinction `model-io` Gotcha 2 draws exists
    /// for a MIXED install and a tower is uniform by construction.
    pub block_stride: u64,
    /// One `(tensor, values that lost bits)` row per lossily-converted tensor.
    /// EMPTY for an F16 source. See `convert_raw_to_fp16`: a BF16 source is
    /// exact in FP16's normal range, so a nonzero row here means values in
    /// the subnormal range, not a wholesale precision loss.
    pub lossy_conversion: Vec<(String, usize)>,
}

/// Whether this walk should ingest a tower at all, given the arch the caller
/// asked for and the names the checkpoint actually carries.
///
/// **BOTH TERMS ARE LOAD-BEARING AND THEY FAIL IN OPPOSITE DIRECTIONS.**
///
/// `arch.vision.is_active()` is the CALLER's request. Every existing caller
/// passes `VisionConfig::NONE`, so every existing walk keeps writing the
/// text-only install it always did, even on a checkpoint whose 333 vision
/// tensors this file now knows how to read. That is what keeps M-V3 from
/// changing a single byte of any install anyone has already built.
///
/// `!vision_bases.is_empty()` is the ARTIFACT's answer, and it is the term
/// that stops a correct request from producing a broken install.
/// `ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` declares a full `vision_config` --
/// the same depth 27, hidden 1152, intermediate 4304 tower the `qwen3_5`
/// checkpoints declare, verified against the published file -- and ships NO
/// `vision_tower.` tensors at all. Ingesting on the config alone would write
/// a manifest claiming a tower, and `validate_manifest` would then demand
/// `packed_vision/` files the walk never wrote, so a working install would
/// stop opening.
pub fn vision_should_ingest(arch: &ArchConfig, vision_bases: &[&str]) -> bool {
    arch.vision.is_active() && !vision_bases.is_empty()
}

/// The `ArchConfig` the manifest should DECLARE, given what was ingested.
///
/// Zeroes `vision` when no tower was written, so the manifest states what the
/// install HAS rather than what its architecture supports. That is the MTP
/// head's rule -- whether an install carries a drafter is answered by whether
/// `mtp.fc.weight` is in the resident index, with no flag that could disagree
/// with the bytes -- applied to a component that does have a manifest field.
///
/// Shared by both writers rather than written twice, because the two would
/// then have to agree on a condition, and `crates/repack`'s own history says
/// what happens when a vision-or-drafter arm exists in one writer and not the
/// other: the MTP head shipped a byte-identical HEADLESS install for a
/// release that way.
pub fn vision_arch_for_manifest<'a>(
    arch: &'a ArchConfig,
    ingested: bool,
) -> std::borrow::Cow<'a, ArchConfig> {
    if ingested || !arch.vision.is_active() {
        std::borrow::Cow::Borrowed(arch)
    } else {
        let mut zeroed = arch.clone();
        zeroed.vision = VisionConfig::NONE;
        std::borrow::Cow::Owned(zeroed)
    }
}

/// The shape a vision resident entry records, flattening anything past rank 4.
///
/// **`shape4` TRUNCATES, and `patch_embed.proj.weight` IS RANK 5.** Its shape
/// is `[1152, 2, 16, 16, 3]` -- `(out, T, P_h, P_w, C)` -- so `shape4` would
/// record `(1152, 2, 16, 16)` and drop the channel count, leaving an index
/// whose recorded shape's PRODUCT no longer equals the tensor's element count.
/// The bytes would be intact and every length check would pass; a later reader
/// computing `rows * cols` off the index would simply get a smaller number
/// than the tensor has.
///
/// Flattening the trailing dims is not a workaround for the truncation, it is
/// the shape the tensor is actually USED at. The patch embedding's conv has
/// kernel == stride (`docs/VISION_PHASE0.md`), so it is a plain
/// `[N, C*T*P*P] x [C*T*P*P, out]` GEMM and no convolution kernel exists or is
/// wanted. Recording `(1152, 1536)` states that, and it is the same collapse
/// `crates/vision-io` already performs when it emits patch rows in
/// `(T, P_h, P_w, C)` order -- which is why the tensor needs no permutation.
///
/// Every other vision tensor is rank 1 or 2 and passes through unchanged.
///
/// The shape is checkpoint header data and nothing upstream ties a raw
/// tensor's shape to its byte length, so a dim or flattened product past
/// `u32::MAX` is refused by name instead of truncated into the index.
pub(super) fn resident_shape(
    name: &str,
    shape: &[u64],
) -> Result<(u32, u32, u32, u32), Gemma4Error> {
    let too_wide = || Gemma4Error::ShapeMismatch {
        tensor: name.to_string(),
        detail: format!("shape {shape:?} exceeds the 32-bit resident index shape fields"),
    };
    if shape.len() <= 4 {
        if shape.iter().any(|&d| d > u64::from(u32::MAX)) {
            return Err(too_wide());
        }
        return Ok(shape4(shape));
    }
    let rows = u32::try_from(shape[0]).map_err(|_| too_wide())?;
    let cols = shape[1..]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .and_then(|cols| u32::try_from(cols).ok())
        .ok_or_else(too_wide)?;
    Ok((rows, cols, 0, 0))
}

/// The declared depth, refused when the artifact cannot carry it: every block
/// of every tower has at least one tensor. The readers allocate per declared
/// block, and a failed allocation aborts the process.
pub(super) fn checked_depth(
    vision: &VisionConfig,
    vision_bases: &[&str],
) -> Result<usize, Gemma4Error> {
    usize::try_from(vision.depth)
        .ok()
        .filter(|depth| *depth <= vision_bases.len())
        .ok_or_else(|| {
            Gemma4Error::Config(format!(
                "vision depth {} but the checkpoint carries {} tower tensor(s)",
                vision.depth,
                vision_bases.len()
            ))
        })
}

/// Reads the tower, converting every tensor to FP16.
///
/// `vision_bases` comes from `ClassifiedNames::vision_bases` and is in plain
/// lexicographic order, which is NOT block order. That is deliberate and
/// costs nothing: this function addresses blocks by the index parsed out of
/// each name, so where a name sat in the input list cannot affect where its
/// bytes land. Anything under the prefix that is neither a known block role
/// nor a known non-block tensor is REFUSED by name -- the same rule
/// `classify_for_family`'s `Unknown` arm applies one level up, and for the
/// same reason: a publisher who adds a tensor has changed the tower, and
/// silently dropping it would produce an install that loads and computes
/// something else.
pub fn read_vision_entries(
    shards: &Gemma4Shards<'_>,
    vision_bases: &[&str],
    vision: &VisionConfig,
) -> Result<VisionRead, Gemma4Error> {
    read_vision_entries_quantized(shards, vision_bases, vision, None)
}

/// [`read_vision_entries`] for a checkpoint whose tower may carry MLX affine
/// planes (`U32` weight plus BF16 `.scales`/`.biases`), dequantized to FP16
/// with the bits and group `quant` declares for each tensor.
///
/// The `qwen4_exp` MLX conversion quantized its tower
/// (`docs/QWEN4EXP_VISION_PHASE0.md` item 1). The runtime tower is FP16 end to
/// end, so dequantizing here costs no kernel and the install has the same
/// layout as a BF16 source. With `quant` = `None` a `U32` tensor is refused by
/// dtype, which is what every caller that never saw a quantized tower gets.
pub fn read_vision_entries_quantized(
    shards: &Gemma4Shards<'_>,
    vision_bases: &[&str],
    vision: &VisionConfig,
    quant: Option<&Gemma4Quant>,
) -> Result<VisionRead, Gemma4Error> {
    // The Gemma 4 tower has its own names and roles; every caller reaches it
    // through here so no call site can pick the wrong reader. It ships no
    // packed planes this reader has seen, so `quant` is not passed on.
    if vision.tower == model_io::VisionTowerKind::Gemma4 {
        return super::vision_gemma4::read_gemma4_vision_entries(shards, vision_bases, vision);
    }
    // The encoder-free `gemma4_unified` embedder: one blob, no blocks.
    if vision.tower == model_io::VisionTowerKind::Gemma4Unified {
        return super::vision_gemma4_unified::read_gemma4_unified_vision_entries(
            shards,
            vision_bases,
            vision,
            quant,
        );
    }
    // CLIP (LLaVA) likewise: its own names, its own fused q/k/v, its own
    // dropped tail. It ships unquantized planes only.
    if matches!(
        vision.tower,
        model_io::VisionTowerKind::Clip | model_io::VisionTowerKind::ClipNext
    ) {
        return super::vision_clip::read_clip_vision_entries(shards, vision_bases, vision);
    }
    // The MiniCPM-V tower: three source prefixes (`vision_tower.`,
    // `vit_merger.`, `merger.`) and its own block roles.
    if vision.tower.is_minicpm_v() {
        return super::vision_minicpm::read_minicpm_vision_entries(shards, vision_bases, vision);
    }
    // Pixtral likewise: its own names, its own fused q/k/v, no biases.
    if vision.tower == model_io::VisionTowerKind::Pixtral {
        return super::vision_pixtral::read_pixtral_vision_entries(shards, vision_bases, vision);
    }
    // SigLIP (DeepSeek-VL2): fused qkv already, packed planes dequantized,
    // a projector and two learned embeddings beside the tower.
    if vision.tower == model_io::VisionTowerKind::SigLip {
        return super::vision_siglip::read_siglip_vision_entries(
            shards,
            vision_bases,
            vision,
            quant,
        );
    }
    // DeepSeek-OCR: a SAM tower (resident) and a CLIP-L (streamed blocks)
    // with a quantized linear projector and two learned rows.
    if vision.tower == model_io::VisionTowerKind::DeepseekOcr {
        return super::vision_deepseek_ocr::read_deepseek_ocr_vision_entries(
            shards,
            vision_bases,
            vision,
            quant,
        );
    }
    // LLaVA-OneVision's SigLIP: CLIP's source names, a bias on the patch conv,
    // no class row, and a top-level image_newline.
    if vision.tower == model_io::VisionTowerKind::SigLipOv {
        return super::vision_onevision::read_onevision_vision_entries(
            shards,
            vision_bases,
            vision,
        );
    }
    // The LFM3-VL tower likewise: two block kinds, a second source prefix
    // for its projector, no packed planes.
    if vision.tower == model_io::VisionTowerKind::Lfm3Vl {
        return super::vision_lfm3::read_lfm3_vl_vision_entries(shards, vision_bases, vision);
    }
    // Inkling 2: CLIP-style names, a class row, layer scale folded and q/k
    // permuted at ingest so the runtime runs the Muse block.
    if vision.tower == model_io::VisionTowerKind::Inkling2 {
        return super::vision_inkling2::read_inkling2_vision_entries(shards, vision_bases, vision);
    }
    // InternViT (the InternVL wrappers): two flavors under two prefixes, a
    // fourteen-role block (the qwen twelve plus the layer-scale rows), and
    // packed planes only on the projector.
    if vision.tower == model_io::VisionTowerKind::InternViT {
        return super::vision_internvl::read_internvl_vision_entries(
            shards,
            vision_bases,
            vision,
            quant,
        );
    }
    // The variable-size SigLIP tower (the Idefics3 and SmolVLM wrappers):
    // ONE prefix for both wrappers, the qwen twelve minus the layer-scale
    // rows, and packed planes wherever the publisher quantized them (the
    // SmolVLM builds quantize tower, position table and projector alike).
    if vision.tower == model_io::VisionTowerKind::SigLipNaViT {
        return super::vision_idefics3::read_idefics3_vision_entries(
            shards,
            vision_bases,
            vision,
            quant,
        );
    }
    // Muse-Glimmer spreads its tower over three prefixes, fuses q/k/v, and
    // quantizes the adapter and projection, so it has its own reader.
    if vision.tower == model_io::VisionTowerKind::MuseGlimmer {
        return super::vision_muse::read_muse_vision_entries(shards, vision_bases, vision, quant);
    }
    // Mage-ViT: `encoder.layers.N.` names and a LayerNorm ahead of block 0.
    if vision.tower == model_io::VisionTowerKind::MageVit {
        return super::vision_mage::read_mage_vl_vision_entries(shards, vision_bases, vision);
    }
    // The Qwen2.5-VL and Qwen2-VL towers share this reader's walk and differ
    // in their role tables and supported depths.
    let qwen25 = vision.tower == model_io::VisionTowerKind::Qwen25Vl;
    let qwen2 = vision.tower == model_io::VisionTowerKind::Qwen2Vl;
    let (block_roles, resident_tensors): (&[(&str, &str)], &[&str]) = if qwen25 {
        (&QWEN25_BLOCK_ROLES, &QWEN25_RESIDENT_TENSORS)
    } else if qwen2 {
        (&QWEN2_VL_BLOCK_ROLES, &QWEN2_VL_RESIDENT_TENSORS)
    } else {
        (&BLOCK_ROLES, &RESIDENT_TENSORS)
    };
    let supported_depths: &[i64] = if qwen25 {
        &crate::qwen36_config::SUPPORTED_QWEN25_VISION_DEPTHS
    } else if qwen2 {
        &crate::qwen36_config::SUPPORTED_QWEN2_VL_VISION_DEPTHS
    } else {
        &SUPPORTED_VISION_DEPTHS
    };
    let depth = usize::try_from(vision.depth).map_err(|_| {
        Gemma4Error::Config(format!(
            "vision depth {} cannot be represented as a block count",
            vision.depth
        ))
    })?;
    if !supported_depths.contains(&vision.depth) {
        return Err(Gemma4Error::Config(format!(
            "vision depth {} is unsupported; expected one of {supported_depths:?}",
            vision.depth
        )));
    }

    // Establish that the artifact actually contains every declared block
    // before allocating the per-block buckets. This pass is intentionally
    // independent of `depth`: malformed metadata cannot make its memory use
    // proportional to an attacker-controlled number.
    let mut present_blocks = vec![false; depth];
    for &name in vision_bases {
        let Some(rest) = name
            .strip_prefix(VISION_PREFIX)
            .and_then(|tail| tail.strip_prefix("blocks."))
        else {
            continue;
        };
        let (index, _) = rest.split_once('.').ok_or_else(|| {
            Gemma4Error::UnknownTensor(format!("{name}: no block index and suffix"))
        })?;
        let index: usize = index.parse().map_err(|_| {
            Gemma4Error::UnknownTensor(format!("{name}: block index is not a number"))
        })?;
        if index >= depth {
            return Err(Gemma4Error::ShapeMismatch {
                tensor: name.to_string(),
                detail: format!("block {index} is past the declared depth of {depth}"),
            });
        }
        present_blocks[index] = true;
    }
    if let Some(index) = present_blocks.iter().position(|present| !present) {
        return Err(Gemma4Error::MissingTensor(format!(
            "{VISION_PREFIX}blocks.{index}.*"
        )));
    }

    // Bucket every name first, so an unknown one is refused before any bytes
    // move. On the real checkpoint that is 333 header lookups against a
    // multi-GB stream, which is the cheap half of Gotcha 8's rule applied
    // inside a single function.
    let mut block_names = Vec::new();
    block_names.try_reserve_exact(depth).map_err(|e| {
        Gemma4Error::Config(format!("cannot allocate {depth} vision block buckets: {e}"))
    })?;
    for _ in 0..depth {
        let mut roles = Vec::new();
        roles.try_reserve_exact(block_roles.len()).map_err(|e| {
            Gemma4Error::Config(format!("cannot allocate vision block role buckets: {e}"))
        })?;
        roles.resize(block_roles.len(), None);
        block_names.push(roles);
    }
    let mut resident_names: Vec<Option<&str>> = vec![None; resident_tensors.len()];

    // The deepstack mergers, when the config declares any. Bucketed with the
    // same all-slots-or-refuse discipline as the blocks, and the merger count
    // is the INDEX COUNT (`vision.deepstack_visual_indexes.len()`), so a
    // checkpoint shipping `deepstack_merger_list.3.*` against three declared
    // indexes is an unknown name, not a fourth merger.
    let deepstack_len = vision.deepstack_visual_indexes.len();
    let mut deepstack_names: Vec<Vec<Option<&str>>> = Vec::with_capacity(deepstack_len);
    for _ in 0..deepstack_len {
        let mut roles = Vec::new();
        roles
            .try_reserve_exact(DEEPSTACK_MERGER_SUFFIXES.len())
            .map_err(|e| {
                Gemma4Error::Config(format!(
                    "cannot allocate deepstack merger role buckets: {e}"
                ))
            })?;
        roles.resize(DEEPSTACK_MERGER_SUFFIXES.len(), None);
        deepstack_names.push(roles);
    }

    for &name in vision_bases {
        let tail = name.strip_prefix(VISION_PREFIX).ok_or_else(|| {
            Gemma4Error::UnknownTensor(format!("{name} was classified as a vision tensor but does not carry the {VISION_PREFIX} prefix"))
        })?;
        if let Some(rest) = tail.strip_prefix("blocks.") {
            let (index, suffix) = rest.split_once('.').ok_or_else(|| {
                Gemma4Error::UnknownTensor(format!("{name}: no block index and suffix"))
            })?;
            let index: usize = index.parse().map_err(|_| {
                Gemma4Error::UnknownTensor(format!("{name}: block index is not a number"))
            })?;
            if index >= depth {
                return Err(Gemma4Error::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: format!("block {index} is past the declared depth of {depth}"),
                });
            }
            let role = block_roles
                .iter()
                .position(|(_, s)| *s == suffix)
                .ok_or_else(|| {
                    Gemma4Error::UnknownTensor(format!(
                        "{name}: {suffix} is not one of this tower's twelve per-block tensors"
                    ))
                })?;
            if block_names[index][role].replace(name).is_some() {
                return Err(Gemma4Error::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: format!("two tensors for block {index} role {suffix}"),
                });
            }
        } else if let Some(rest) = tail.strip_prefix(DEEPSTACK_MERGER_PREFIX) {
            let (index, suffix) = rest.split_once('.').ok_or_else(|| {
                Gemma4Error::UnknownTensor(format!("{name}: no deepstack merger index and suffix"))
            })?;
            let index: usize = index.parse().map_err(|_| {
                Gemma4Error::UnknownTensor(format!(
                    "{name}: deepstack merger index is not a number"
                ))
            })?;
            // An undeclared merger is an UNKNOWN NAME, not an extra one: the
            // runtime injects exactly `deepstack_visual_indexes.len()`
            // mergers, so bytes beyond that would be written, hashed, and
            // never read.
            if index >= deepstack_len {
                return Err(Gemma4Error::UnknownTensor(format!(
                    "{name}: deepstack merger {index} is past the {} the config declares",
                    if deepstack_len == 0 {
                        "zero mergers".to_string()
                    } else {
                        format!("{deepstack_len} mergers")
                    }
                )));
            }
            let role = DEEPSTACK_MERGER_SUFFIXES
                .iter()
                .position(|s| *s == suffix)
                .ok_or_else(|| {
                    Gemma4Error::UnknownTensor(format!(
                        "{name}: {suffix} is not one of a deepstack merger's six tensors"
                    ))
                })?;
            if deepstack_names[index][role].replace(name).is_some() {
                return Err(Gemma4Error::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: format!("two tensors for deepstack merger {index} role {suffix}"),
                });
            }
        } else {
            let slot = resident_tensors
                .iter()
                .position(|t| *t == tail)
                .ok_or_else(|| {
                    Gemma4Error::UnknownTensor(format!(
                        "{name}: not a block tensor and not one of the tower's nine \
                         non-block tensors"
                    ))
                })?;
            if resident_names[slot].replace(name).is_some() {
                return Err(Gemma4Error::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: "duplicate non-block vision tensor".to_string(),
                });
            }
        }
    }

    // Every slot must be filled. A MISSING tensor is refused here rather than
    // at a dispatch, because a zero-filled blob decodes perfectly well: the
    // tower would run and produce an embedding computed with one sublayer
    // silently disabled.
    for (index, roles) in block_names.iter().enumerate() {
        for (role, name) in roles.iter().enumerate() {
            if name.is_none() {
                return Err(Gemma4Error::MissingTensor(format!(
                    "{VISION_PREFIX}blocks.{index}.{}",
                    block_roles[role].1
                )));
            }
        }
    }
    for (slot, name) in resident_names.iter().enumerate() {
        if name.is_none() {
            return Err(Gemma4Error::MissingTensor(format!(
                "{VISION_PREFIX}{}",
                resident_tensors[slot]
            )));
        }
    }
    for (index, roles) in deepstack_names.iter().enumerate() {
        for (role, name) in roles.iter().enumerate() {
            if name.is_none() {
                return Err(Gemma4Error::MissingTensor(format!(
                    "{VISION_PREFIX}{DEEPSTACK_MERGER_PREFIX}{index}.{}",
                    DEEPSTACK_MERGER_SUFFIXES[role]
                )));
            }
        }
    }

    let mut lossy_conversion = Vec::new();

    // The resident nine, renamed onto the install's own prefix.
    let mut entries = Vec::with_capacity(resident_tensors.len());
    // Prefetch resident + deepstack vision tensors in one coalesced batch.
    {
        let mut prefetch_names = Vec::new();
        for name in resident_names
            .iter()
            .flatten()
            .chain(deepstack_names.iter().flat_map(|r| r.iter().flatten()))
        {
            collect_vision_prefetch_names(shards, name, quant, &mut prefetch_names);
        }
        let prefetch_refs: Vec<&str> = prefetch_names.iter().map(String::as_str).collect();
        let _guard = shards.prefetch_guard(&prefetch_refs)?;
        for (slot, name) in resident_names.iter().enumerate() {
            let name = name.expect("checked above");
            let (converted, shape) = read_tower_tensor(shards, name, quant)?;
            if converted.lossy > 0 {
                lossy_conversion.push((name.to_string(), converted.lossy));
            }
            // The Qwen2-VL and Qwen2.5-VL towers keep their verbatim copy;
            // only the SigLIP-class tower has met a non-MLX patch layout.
            let (bytes, shape) =
                if !qwen25 && !qwen2 && resident_tensors[slot] == "patch_embed.proj.weight" {
                    channels_last_patch_embed(name, converted.bytes, &shape, vision)?
                } else {
                    (converted.bytes, shape)
                };
            entries.push(ResidentEntrySpec::Raw(RawTensorSpec {
                name: format!("{VISION_INSTALL_PREFIX}{}", resident_tensors[slot]),
                dtype: converted.dtype,
                bytes,
                shape: resident_shape(name, &shape)?,
            }));
        }

        // The deepstack mergers, resident behind their own prefix level. Written
        // AFTER the main nine so a hexdump of the resident region reads tower
        // order: the main merger, then the three injections in index order.
        for (index, roles) in deepstack_names.iter().enumerate() {
            for (role, name) in roles.iter().enumerate() {
                let name = name.expect("checked above");
                let (converted, shape) = read_tower_tensor(shards, name, quant)?;
                if converted.lossy > 0 {
                    lossy_conversion.push((name.to_string(), converted.lossy));
                }
                entries.push(ResidentEntrySpec::Raw(RawTensorSpec {
                    name: format!(
                        "{VISION_INSTALL_PREFIX}{DEEPSTACK_MERGER_PREFIX}{index}.{}",
                        DEEPSTACK_MERGER_SUFFIXES[role]
                    ),
                    dtype: converted.dtype,
                    bytes: converted.bytes,
                    shape: resident_shape(name, &shape)?,
                }));
            }
        }
    }

    // The blocks. One `ExpertBlob` each, sub-tensors in `BLOCK_ROLES` order.
    // Prefetch blocks in ~128 MiB waves so all 300+ small vision tensors
    // coalesce into concurrent HTTP range requests.
    let mut experts = Vec::with_capacity(depth);
    let mut widest = 0u64;
    let mut block_cursor = 0usize;
    while block_cursor < block_names.len() {
        let wave_start = block_cursor;
        let mut wave_bytes = 0u64;
        let mut prefetch_names = Vec::new();
        while block_cursor < block_names.len() {
            let mut block_names_vec = Vec::new();
            let mut block_bytes = 0u64;
            for name in block_names[block_cursor].iter().flatten() {
                block_bytes = block_bytes.saturating_add(collect_vision_prefetch_names(
                    shards,
                    name,
                    quant,
                    &mut block_names_vec,
                ));
            }
            if block_cursor > wave_start
                && wave_bytes.saturating_add(block_bytes) > super::shards::PREFETCH_WINDOW_BYTES
            {
                break;
            }
            wave_bytes = wave_bytes.saturating_add(block_bytes);
            prefetch_names.extend(block_names_vec);
            block_cursor += 1;
        }
        let prefetch_refs: Vec<&str> = prefetch_names.iter().map(String::as_str).collect();
        let _guard = shards.prefetch_guard(&prefetch_refs)?;
        for (offset, roles) in block_names[wave_start..block_cursor].iter().enumerate() {
            let index = wave_start + offset;
            let mut sub_tensors = Vec::with_capacity(block_roles.len());
            let mut used = 0u64;
            for (role, name) in roles.iter().enumerate() {
                let name = name.expect("checked above");
                let (converted, shape) = read_tower_tensor(shards, name, quant)?;
                if converted.lossy > 0 {
                    lossy_conversion.push((name.to_string(), converted.lossy));
                }
                used += converted.bytes.len() as u64;
                sub_tensors.push(SubTensor {
                    role: block_roles[role].0.to_string(),
                    bytes: converted.bytes,
                    dtype: "fp16".to_string(),
                    shape,
                });
            }
            widest = widest.max(used);
            experts.push(ExpertBlob {
                expert: index,
                sub_tensors,
            });
        }
    }

    Ok(VisionRead {
        entries,
        blocks: LayerBlobs { layer: 0, experts },
        block_stride: widest.div_ceil(GTURBO_PAGE_BYTES) * GTURBO_PAGE_BYTES,
        lossy_conversion,
    })
}

fn collect_vision_prefetch_names(
    shards: &Gemma4Shards<'_>,
    name: &str,
    quant: Option<&Gemma4Quant>,
    out: &mut Vec<String>,
) -> u64 {
    let mut bytes = 0u64;
    if let Ok((_, start, end)) = shards.location_of(name) {
        bytes = bytes.saturating_add(end.saturating_sub(start));
        out.push(name.to_string());
    }
    if quant.is_some() {
        if let Ok(info) = shards.info(name) {
            if info.dtype == "U32" {
                if let Some(base) = name.strip_suffix(".weight") {
                    for suffix in [".scales", ".biases"] {
                        let companion = format!("{base}{suffix}");
                        if let Ok((_, start, end)) = shards.location_of(&companion) {
                            bytes = bytes.saturating_add(end.saturating_sub(start));
                            out.push(companion);
                        }
                    }
                }
            }
        }
    }
    bytes
}

/// One tower tensor as FP16 bytes plus its LOGICAL shape.
///
/// A `U32` tensor with a `quant` is an MLX affine plane and is dequantized;
/// its stored shape is `[rows, words]`, so the logical `[rows, cols]` is
/// returned for the index and the block blob to record. Anything else goes
/// through `convert_raw_to_fp16` with its stored shape.
/// The patch embedding in this port's `(out, T, P_h, P_w, C)` layout, from
/// any of the three spellings publishers ship.
///
/// `crates/vision-io` emits patch rows in `(T, P_h, P_w, C)` order and nothing
/// downstream can check the column order: a weight in the reference's
/// `(C, T, P_h, P_w)` order runs and mixes channels into the wrong positions
/// (see [`RESIDENT_TENSORS`]). So the layout is decided here from the shape:
///
/// - MLX Conv3d `[out, T, P, P, C]`: verbatim, every conversion read so far.
/// - PyTorch Conv3d `[out, C, T, P, P]`: permuted.
/// - flattened `[out, C*T*P*P]`: permuted from `(C, T, P, P)`.
///   `mlx-community/Qwen4-35B-A3B-4bit` @ 8f55c017 ships this, byte-equal to
///   `Qwen/Qwen4-35B-A3B`'s PyTorch tensor reshaped (checked 2026-12-06).
///   The column order is the processor's patch-row order, which is why
///   mlx-vlm's matmul patch embed flattens the same way.
///
/// A shape that is none of these, or both of the rank-5 ones at once (only
/// when `T == P == C`) with orders that differ, is refused rather than guessed.
fn channels_last_patch_embed(
    name: &str,
    bytes: Vec<u8>,
    shape: &[u64],
    vision: &VisionConfig,
) -> Result<(Vec<u8>, Vec<u64>), Gemma4Error> {
    let dims = [
        vision.hidden_size,
        vision.temporal_patch_size,
        vision.patch_size,
        vision.in_channels,
    ];
    let [out, t, p, c] = dims.map(|d| u64::try_from(d).unwrap_or(0));
    let mlx = [out, t, p, p, c];
    let torch = [out, c, t, p, p];
    let flat = [out, c * t * p * p];
    // Every tower tensor is FP16 by this point (`read_tower_tensor`), so two
    // bytes per element; the helper refuses a length that disagrees.
    let permute = |bytes: &[u8]| {
        let rows = usize::try_from(out).unwrap_or(0);
        super::vision_lfm3::permute_patchifier_columns(name, bytes, rows, vision, 2)
    };
    // With one channel or one pixel per patch, `(C, T, P, P)` and
    // `(T, P, P, C)` are the same order, so a coinciding shape is no guess.
    let same_order = c == 1 || t * p * p == 1;
    if same_order && (shape == mlx || shape == torch || shape == flat) {
        Ok((bytes, mlx.to_vec()))
    } else if shape == mlx && shape != torch {
        Ok((bytes, shape.to_vec()))
    } else if (shape == torch && shape != mlx) || shape == flat {
        Ok((permute(&bytes)?, mlx.to_vec()))
    } else {
        Err(Gemma4Error::ShapeMismatch {
            tensor: name.to_string(),
            detail: format!(
                "patch embedding {shape:?} is not [out, T, P, P, C] {mlx:?}, \
                 [out, C, T, P, P] {torch:?} or [out, C*T*P*P] {flat:?}; \
                 refusing to guess its column order"
            ),
        })
    }
}

pub(super) fn read_tower_tensor(
    shards: &Gemma4Shards<'_>,
    name: &str,
    quant: Option<&Gemma4Quant>,
) -> Result<(ConvertedFp16, Vec<u64>), Gemma4Error> {
    let t = shards.info(name)?;
    if t.dtype == "U32" {
        if let Some(quant) = quant {
            return dequantize_affine_to_fp16(shards, name, &t.shape, quant);
        }
    }
    let converted = convert_raw_to_fp16(name, &t.dtype, shards.read(name)?)?;
    Ok((converted, t.shape.clone()))
}

/// Dequantizes one MLX affine plane to FP16: `w = q * scale + bias` per group,
/// with element `i` of a row at bit `bits * (i % (32 / bits))` of little-endian
/// word `i / (32 / bits)` (the layout `compute::dequantize_int4_affine` reads
/// at 4 bits).
///
/// Bits and group come from `quant`, never from the shapes: `[N, 144]` words
/// with 18 groups is 4 bits at group 64 AND 8 bits at group 32, and the two
/// read different widths from the same bytes.
fn dequantize_affine_to_fp16(
    shards: &Gemma4Shards<'_>,
    name: &str,
    shape: &[u64],
    quant: &Gemma4Quant,
) -> Result<(ConvertedFp16, Vec<u64>), Gemma4Error> {
    let mismatch = |detail: String| Gemma4Error::ShapeMismatch {
        tensor: name.to_string(),
        detail,
    };
    let base = name
        .strip_suffix(".weight")
        .ok_or_else(|| mismatch("a U32 vision tensor must be a .weight plane".to_string()))?;
    if quant.is_mxfp4(base) {
        return Err(Gemma4Error::UnsupportedDtype {
            tensor: name.to_string(),
            dtype: "mxfp4 in a vision tower tensor (only affine planes are dequantized)".into(),
        });
    }
    let bits = quant.bits_for(base) as usize;
    let group = quant.group_for(base) as usize;
    if !matches!(bits, 2 | 4 | 8) || group == 0 {
        return Err(mismatch(format!(
            "affine {bits} bits at group {group} is not a vision plane this reader dequantizes"
        )));
    }
    let [rows, words] = shape else {
        return Err(mismatch(format!(
            "expected a rank-2 U32 plane, got {shape:?}"
        )));
    };
    let (rows, words) = (*rows as usize, *words as usize);
    let per_word = 32 / bits;
    // The shape is checkpoint data: an unchecked product can wrap in release
    // to match a short byte range and then index past it. Every byte length
    // this reader compares against or allocates is derived checked, here.
    let overflow = || mismatch(format!("plane shape {shape:?} overflows usize"));
    let cols = words.checked_mul(per_word).ok_or_else(overflow)?;
    if cols % group != 0 {
        return Err(mismatch(format!(
            "{cols} columns is not a whole number of {group}-element groups"
        )));
    }
    let groups = cols / group;
    let packed_bytes = rows
        .checked_mul(words)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(overflow)?;
    let companion_bytes = rows
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(overflow)?;
    let out_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(overflow)?;
    let scales_name = format!("{base}.scales");
    let biases_name = format!("{base}.biases");
    // The companions are BF16 on every qwen conversion; the DeepSeek-VL2 MLX
    // conversion ships them F16. Either decodes exactly to f32, so the dtype is
    // read per tensor rather than assumed.
    let mut companion_f16 = [false; 2];
    for (slot, companion) in [&scales_name, &biases_name].into_iter().enumerate() {
        let info = shards.info(companion)?;
        if !matches!(info.dtype.as_str(), "BF16" | "F16")
            || info.shape != [rows as u64, groups as u64]
        {
            return Err(mismatch(format!(
                "{companion} is {} {:?}, expected BF16 or F16 [{rows}, {groups}] for {bits} bits \
                 at group {group}",
                info.dtype, info.shape
            )));
        }
        companion_f16[slot] = info.dtype == "F16";
    }
    let packed = shards.read(name)?;
    let scales = shards.read(&scales_name)?;
    let biases = shards.read(&biases_name)?;
    if packed.len() != packed_bytes
        || scales.len() != companion_bytes
        || biases.len() != companion_bytes
    {
        return Err(mismatch(
            "plane byte lengths disagree with their shapes".to_string(),
        ));
    }

    let mask = (1u32 << bits) - 1;
    let half = |bytes: &[u8], i: usize, is_f16: bool| {
        let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        if is_f16 {
            compute::f16_to_f32(bits)
        } else {
            compute::bf16_to_f32(bits)
        }
    };
    let mut out = Vec::with_capacity(out_bytes);
    let mut lossy = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            let word_at = 4 * (r * words + c / per_word);
            let word = u32::from_le_bytes([
                packed[word_at],
                packed[word_at + 1],
                packed[word_at + 2],
                packed[word_at + 3],
            ]);
            let q = (word >> (bits * (c % per_word))) & mask;
            let g = r * groups + c / group;
            let value =
                q as f32 * half(&scales, g, companion_f16[0]) + half(&biases, g, companion_f16[1]);
            let converted = compute::f32_to_f16(value);
            let back = compute::f16_to_f32(converted);
            // The same overflow refusal `convert_raw_to_fp16` applies: the
            // tower is FP16 end to end and an inf here would reach a kernel.
            if value.is_finite() && !back.is_finite() {
                return Err(mismatch(format!(
                    "dequantized value {value:e} exceeds FP16's 65504 maximum"
                )));
            }
            // Unlike a BF16 source, an affine value is generally NOT exact in
            // FP16, so this counts ordinary rounding, not only subnormals.
            if back != value {
                lossy += 1;
            }
            out.extend_from_slice(&converted.to_le_bytes());
        }
    }
    Ok((
        ConvertedFp16 {
            bytes: out,
            dtype: crate::resident_writer::DTYPE_FP16,
            lossy,
        },
        vec![rows as u64, cols as u64],
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::ranged_download::MemoryRangeSource;
    use crate::safetensors_header::SafetensorsHeader;

    use super::*;

    /// A crafted header can declare `[2^63, 8]` words with `[2^63, 1]`
    /// companions and empty byte ranges: every unchecked byte-length product
    /// wraps to 0 and matches the empty reads, and the row loop then indexes
    /// past the end. The plane must be refused by name instead.
    #[test]
    fn affine_plane_with_overflowing_shape_is_refused_without_panicking() {
        let base = "vision_tower.blocks.0.attn.qkv";
        let info = |dtype: &str, shape: Vec<u64>| crate::safetensors_header::TensorInfo {
            dtype: dtype.to_string(),
            shape,
            data_offsets: (0, 0),
        };
        let header = SafetensorsHeader {
            tensors: BTreeMap::from([
                (format!("{base}.weight"), info("U32", vec![1 << 63, 8])),
                (format!("{base}.scales"), info("BF16", vec![1 << 63, 1])),
                (format!("{base}.biases"), info("BF16", vec![1 << 63, 1])),
            ]),
            metadata: None,
            header_len: 0,
        };
        // Empty ranges sit just past the 8-byte length prefix.
        let source = MemoryRangeSource::new(&[0; 8]);
        let shards = Gemma4Shards::single(&header, &source);
        let err = read_tower_tensor(
            &shards,
            &format!("{base}.weight"),
            Some(&Gemma4Quant::default()),
        )
        .err()
        .expect("an overflowing plane shape must be refused");
        assert!(matches!(err, Gemma4Error::ShapeMismatch { .. }), "{err}");
    }

    /// The well-formed counterpart: one row of eight 4-bit words at group 64,
    /// every code 1, scale 1.0 and bias 0.5, must decode to 64 values of 1.5.
    #[test]
    fn affine_plane_with_a_valid_shape_dequantizes() {
        let base = "vision_tower.blocks.0.attn.qkv";
        let info =
            |dtype: &str, shape: Vec<u64>, data_offsets| crate::safetensors_header::TensorInfo {
                dtype: dtype.to_string(),
                shape,
                data_offsets,
            };
        let header = SafetensorsHeader {
            tensors: BTreeMap::from([
                (format!("{base}.weight"), info("U32", vec![1, 8], (0, 32))),
                (format!("{base}.scales"), info("BF16", vec![1, 1], (32, 34))),
                (format!("{base}.biases"), info("BF16", vec![1, 1], (34, 36))),
            ]),
            metadata: None,
            header_len: 0,
        };
        let mut file = vec![0u8; 8];
        file.extend_from_slice(&[0x11; 32]);
        file.extend_from_slice(&0x3F80u16.to_le_bytes());
        file.extend_from_slice(&0x3F00u16.to_le_bytes());
        let source = MemoryRangeSource::new(&file);
        let shards = Gemma4Shards::single(&header, &source);
        let (converted, shape) = read_tower_tensor(
            &shards,
            &format!("{base}.weight"),
            Some(&Gemma4Quant::default()),
        )
        .expect("a well-formed plane dequantizes");
        assert_eq!(shape, vec![1, 64]);
        assert_eq!(converted.bytes, 0x3E00u16.to_le_bytes().repeat(64));
        assert_eq!(converted.lossy, 0);
    }

    /// A raw tower tensor's shape is never checked against its bytes, so a
    /// dim or flattened product past u32::MAX must be refused, not truncated
    /// into a plausible index shape such as `(7, 4, 0, 0)`.
    #[test]
    fn resident_shape_refuses_dims_past_u32() {
        for shape in [
            vec![(1u64 << 32) + 7, 4],
            vec![4, 1u64 << 32],
            vec![1152, 1 << 16, 1 << 16, 1, 1],
            vec![(1u64 << 32) + 1, 3, 2, 16, 16],
        ] {
            let err = resident_shape("t", &shape)
                .err()
                .unwrap_or_else(|| panic!("{shape:?} must be refused"));
            assert!(matches!(err, Gemma4Error::ShapeMismatch { .. }), "{err}");
        }
    }

    #[test]
    fn resident_shape_keeps_real_tower_shapes() {
        // The patch embedding conv flattens to its GEMM shape.
        assert_eq!(
            resident_shape("t", &[1152, 3, 2, 16, 16]).unwrap(),
            (1152, 1536, 0, 0)
        );
        assert_eq!(
            resident_shape("t", &[1152, 4304]).unwrap(),
            (1152, 4304, 0, 0)
        );
        assert_eq!(
            resident_shape("t", &[u64::from(u32::MAX)]).unwrap(),
            (u32::MAX, 0, 0, 0)
        );
    }

    #[test]
    fn direct_reader_rejects_unbounded_depth_without_allocating() {
        let header = SafetensorsHeader {
            tensors: BTreeMap::new(),
            metadata: None,
            header_len: 0,
        };
        let source = MemoryRangeSource::new(&[]);
        let shards = Gemma4Shards::single(&header, &source);
        let mut vision = VisionConfig::NONE;
        vision.depth = i64::MAX;

        let error = read_vision_entries(&shards, &["vision_tower.blocks.0.norm1.weight"], &vision)
            .err()
            .expect("the public reader must defend against a manually built config");
        assert_eq!(
            error.to_string(),
            format!(
                "config.json invalid: vision depth {} is unsupported; expected one of [24, 27]",
                i64::MAX
            )
        );
    }

    /// The readers that take the depth from the config rather than from a list
    /// of supported ones. 1000 fits in memory, so without the bound it answers
    /// with some other refusal; `i64::MAX` overflows the allocation itself.
    #[test]
    fn a_depth_the_artifact_does_not_carry_is_refused_before_it_sizes_anything() {
        use model_io::VisionTowerKind as K;
        let header = SafetensorsHeader {
            tensors: BTreeMap::new(),
            metadata: None,
            header_len: 0,
        };
        let source = MemoryRangeSource::new(&[]);
        let shards = Gemma4Shards::single(&header, &source);
        for depth in [1000, i64::MAX] {
            let unbounded: Vec<String> = [
                K::Clip,
                K::ClipNext,
                K::Pixtral,
                K::SigLip,
                K::SigLipOv,
                K::InternViT,
                K::SigLipNaViT,
                K::MageVit,
            ]
            .into_iter()
            .filter_map(|tower| {
                let mut vision = VisionConfig::NONE;
                vision.tower = tower;
                vision.depth = depth;
                let error = read_vision_entries(&shards, &["vision_tower.x"], &vision)
                    .err()
                    .expect("one tensor is no tower");
                let bounded = error.to_string().contains("carries 1 tower tensor");
                (!bounded).then(|| format!("{tower:?}: {error}"))
            })
            .collect();
            assert!(unbounded.is_empty(), "depth {depth}: {unbounded:#?}");
        }
    }

    /// A tiny patch geometry (out 2, T 2, P 2, C 3) whose element at
    /// `(o, c, t, h, w)` holds a value naming that position, so a misplaced
    /// element fails the comparison by name.
    fn patch_case() -> (VisionConfig, impl Fn(u64, u64, u64, u64, u64) -> u16) {
        let mut vision = VisionConfig::NONE;
        vision.hidden_size = 2;
        vision.temporal_patch_size = 2;
        vision.patch_size = 2;
        vision.in_channels = 3;
        let value = |o: u64, c: u64, t: u64, h: u64, w: u64| {
            u16::try_from(o * 10_000 + c * 1000 + t * 100 + h * 10 + w).unwrap()
        };
        (vision, value)
    }

    fn le_bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The PyTorch `[out, C, T, P, P]` order, also the flattened
    /// `[out, C*T*P*P]` one's.
    fn torch_order(value: &impl Fn(u64, u64, u64, u64, u64) -> u16) -> Vec<u8> {
        let mut v = Vec::new();
        for o in 0..2 {
            for c in 0..3 {
                for t in 0..2 {
                    for h in 0..2 {
                        for w in 0..2 {
                            v.push(value(o, c, t, h, w));
                        }
                    }
                }
            }
        }
        le_bytes(&v)
    }

    /// This port's `[out, T, P, P, C]` order.
    fn mlx_order(value: &impl Fn(u64, u64, u64, u64, u64) -> u16) -> Vec<u8> {
        let mut v = Vec::new();
        for o in 0..2 {
            for t in 0..2 {
                for h in 0..2 {
                    for w in 0..2 {
                        for c in 0..3 {
                            v.push(value(o, c, t, h, w));
                        }
                    }
                }
            }
        }
        le_bytes(&v)
    }

    /// mlx-community's Qwen4-35B-A3B conversion ships the patch embedding
    /// flattened `[out, C*T*P*P]`; copied verbatim it would run with every
    /// channel at the wrong position.
    #[test]
    fn patch_embed_layouts_all_land_channels_last() {
        let (vision, value) = patch_case();
        let want = mlx_order(&value);

        let (flat, shape) =
            channels_last_patch_embed("t", torch_order(&value), &[2, 24], &vision).unwrap();
        assert_eq!(flat, want, "flattened [out, C*T*P*P] must be permuted");
        assert_eq!(shape, [2, 2, 2, 2, 3]);

        let (torch, shape) =
            channels_last_patch_embed("t", torch_order(&value), &[2, 3, 2, 2, 2], &vision).unwrap();
        assert_eq!(torch, want, "PyTorch [out, C, T, P, P] must be permuted");
        assert_eq!(shape, [2, 2, 2, 2, 3]);

        let (mlx, shape) =
            channels_last_patch_embed("t", want.clone(), &[2, 2, 2, 2, 3], &vision).unwrap();
        assert_eq!(
            mlx, want,
            "MLX [out, T, P, P, C] is already this port's order"
        );
        assert_eq!(shape, [2, 2, 2, 2, 3]);
    }

    #[test]
    fn patch_embed_of_an_unknown_or_ambiguous_shape_is_refused() {
        let (vision, value) = patch_case();
        for shape in [
            &[2u64, 2, 12][..],
            &[2, 24, 1],
            &[4, 12],
            &[2, 3, 2, 2, 2, 1],
        ] {
            let err = channels_last_patch_embed("t", torch_order(&value), shape, &vision)
                .expect_err("an unknown layout must not be copied");
            assert!(
                err.to_string().contains("refusing to guess"),
                "{shape:?}: {err}"
            );
        }
        // T == P == C: the MLX and PyTorch rank-5 shapes coincide.
        let mut cube = VisionConfig::NONE;
        cube.hidden_size = 1;
        cube.temporal_patch_size = 2;
        cube.patch_size = 2;
        cube.in_channels = 2;
        let err = channels_last_patch_embed("t", vec![0; 32], &[1, 2, 2, 2, 2], &cube)
            .expect_err("an ambiguous rank-5 shape must not be guessed");
        assert!(err.to_string().contains("refusing to guess"), "{err}");
    }
}
