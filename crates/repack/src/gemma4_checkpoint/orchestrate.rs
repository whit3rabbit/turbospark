//! Orchestration, classification planning, and resident reading.

use std::collections::BTreeMap;

use model_io::{ArchConfig, ModelFamily};

use super::classify::{classify_for_family, lm_order_key, Gemma4Bucket, NGRAM_CONTAINER};
use super::config::{Gemma4Error, Gemma4Quant};
use super::expert_blobs::{expert_stride_from_headers, plan_one_expert_layer};
use super::narrow::narrow_raw_to_bf16;
use super::shards::{shape4, Gemma4Shards, PREFETCH_WINDOW_BYTES};
use super::vision::VisionRead;
use crate::gturbo_writer::LayerBlobs;
use crate::ranged_download::RangeSource;
use crate::resident_writer::{RawTensorSpec, ResidentEntrySpec, DTYPE_BF16};
use crate::safetensors_header::SafetensorsHeader;

/// Everything the writer needs for a full Gemma 4 `.gturbo` install:
/// ordered resident entries (pass-through quantized + raw), per-layer
/// routed-expert blobs, and the one model-wide page-rounded expert stride
/// (0 when the checkpoint has no routed experts).
pub struct Gemma4RepackOutput {
    pub resident: Vec<ResidentEntrySpec>,
    pub layers: Vec<LayerBlobs>,
    pub expert_stride: u64,
    /// `mistral_large5`'s MTP head experts and their own stride, written after
    /// `layers` as the layout's `mtpLayers` entry. Its residents are already
    /// in `resident`.
    pub mtp_layer: Option<(LayerBlobs, u64)>,
    pub excluded_multimodal: Vec<String>,
    /// One `(tensor, values that lost bits)` row per source tensor this walk
    /// had to narrow to BF16, including Qwen2's F16 companion planes. See
    /// `narrow_raw_to_bf16`.
    pub lossy_narrowing: Vec<(String, usize)>,
    /// The vision tower's packed blocks, when this walk ingested one
    /// (ROADMAP M-V3). `None` on every text-only walk, which is every caller
    /// that passes `VisionConfig::NONE`.
    ///
    /// Its RESIDENT entries are not here: they are already in `resident`,
    /// appended where the MTP head's are. Carrying them twice would invite a
    /// writer to append them a second time, and a duplicated name in the
    /// resident index is not something the reader would notice.
    pub vision: Option<VisionRead>,
    /// `qwen4_exp`'s n-gram table, CLASSIFIED but not read -- unlike every
    /// other field here, which holds bytes this walk already fetched.
    ///
    /// The table is 32 GB and this struct is held in memory for the whole
    /// walk (every other field here is), so it cannot carry the table's bytes
    /// the way the MTP head's and the vision tower's do. What it carries
    /// instead is which tensors to read, and the actual ingest -- a shard
    /// read interleaved with a shard write, never holding more than one --
    /// happens in `write_gemma4_install`/`write_gemma4_install_streamed`,
    /// which have the install directory this struct does not. See
    /// `super::ngram`'s module header for why the writer cannot buffer the
    /// whole table.
    pub ngram: Option<super::ngram::NgramPlan>,
}

/// Walks a Gemma 4-family checkpoint's tensors: classifies every name, orders
/// and reads the resident LM set (pass-through for `U32` `.weight` tensors,
/// including Qwen2's F16-to-BF16 companion conversion, raw bytes for
/// everything else), and slices each layer's routed-expert `gate/up/down`
/// bundles into per-expert blobs.
pub fn orchestrate_gemma4_checkpoint(
    header: &SafetensorsHeader,
    source: &dyn RangeSource,
    arch: &ArchConfig,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Gemma4Error> {
    orchestrate_gemma4_checkpoint_sharded(&Gemma4Shards::single(header, source), arch, quant)
}

/// Multi-shard variant of [`orchestrate_gemma4_checkpoint`] -- what a real
/// (three-shard) checkpoint goes through.
pub fn orchestrate_gemma4_checkpoint_sharded(
    shards: &Gemma4Shards<'_>,
    arch: &ArchConfig,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Gemma4Error> {
    let plan = classify_all(shards, arch)?;
    let mut resident =
        read_resident_entries_from_shards(shards, &plan.resident_bases, quant, arch)?;
    // The head is APPENDED, after `lm_head` and after the trunk's own
    // ordering has been settled. Absent from the checkpoint means absent from
    // the install, with no flag and no manifest field to disagree with the
    // bytes: whether an install has a drafter is answered by whether
    // `mtp.fc.weight` is in the resident index.
    let mut mtp_layer = None;
    if let Some(head) = super::mistral5_mtp::read_head(shards, &plan, quant, arch)? {
        resident.entries.extend(head.resident.entries);
        resident
            .lossy_narrowing
            .extend(head.resident.lossy_narrowing);
        mtp_layer = Some((head.experts, head.stride));
    } else if !plan.mtp_bases.is_empty() {
        let head = super::mtp::read_mtp_entries(shards, &plan.mtp_bases)?;
        resident.entries.extend(head.entries);
        resident.lossy_narrowing.extend(head.lossy_narrowing);
    }
    // The DFlash2 drafter, APPENDED after the head for the same reason the
    // head is appended after the trunk: it is a separate model sharing one
    // resident region, and its names keep to their own `dflash.` group
    // rather than interleaving with any layer's.
    if !plan.dflash_bases.is_empty() {
        let drafter = super::dflash::read_dflash_entries(shards, &plan.dflash_bases)?;
        resident.entries.extend(drafter.entries);
        resident.lossy_narrowing.extend(drafter.lossy_narrowing);
    }
    // THE VISION TOWER (ROADMAP M-V3). This is the NON-streamed writer's arm
    // and `write_gemma4_install_streamed` carries its own; neither is a
    // fallback for the other. See that one's comment for why an arm in one
    // writer alone is a hole the fixtures cannot see.
    //
    // Appended after the drafters for their reason: it is a separate model
    // sharing one resident region, and its names keep to their own `vision.`
    // group rather than interleaving with any trunk layer's.
    let vision = if super::vision::vision_should_ingest(arch, &plan.vision_bases) {
        let mut tower = super::vision::read_vision_entries_quantized(
            shards,
            &plan.vision_bases,
            &arch.vision,
            Some(quant),
        )?;
        resident.entries.extend(std::mem::take(&mut tower.entries));
        Some(tower)
    } else {
        None
    };
    let expert_stride = expert_stride_from_headers(shards, arch, quant, &plan.routed)?;
    let mut layers = Vec::new();
    if !plan.routed.is_empty() {
        // The routed layers only: see `expert_stride_from_headers`.
        for layer in arch.routed_layers() {
            let (blobs, _used) = plan_one_expert_layer(shards, arch, quant, &plan.routed, layer)?;
            layers.push(blobs);
        }
    }
    let ngram = if plan.ngram_shards.is_empty() {
        None
    } else {
        Some(super::ngram::NgramPlan::from_classified(
            &plan.ngram_shards,
            &plan.ngram_meta,
        ))
    };
    // A tower that was classified but not ingested (a text-only request) is
    // still dropped tensors, and reported as such. Gemma 4's tower moved from
    // `ExcludedMultimodal` to `VisionTower` when it gained an ingest, and a
    // text-only Gemma install must keep saying what it left out.
    let mut excluded_multimodal = plan.excluded;
    if vision.is_none() {
        excluded_multimodal.extend(plan.vision_bases.iter().map(|n| n.to_string()));
    }
    Ok(Gemma4RepackOutput {
        resident: resident.entries,
        layers,
        expert_stride,
        mtp_layer,
        excluded_multimodal,
        lossy_narrowing: resident.lossy_narrowing,
        vision,
        ngram,
    })
}

/// Classified tensor names partitioned by structural role.
pub struct ClassifiedNames<'a> {
    /// Base names for resident language-model weights.
    pub resident_bases: Vec<&'a str>,
    /// Routed expert tensors grouped by layer index and role.
    pub routed: BTreeMap<usize, BTreeMap<&'static str, &'a str>>,
    /// Multimodal or non-LM tensor names excluded from the repack.
    pub excluded: Vec<String>,
    /// The multi-token-prediction head's tensors, kept OUT of
    /// `resident_bases` rather than merged into it.
    ///
    /// Two reasons, and the second is the one that bites. The head takes a
    /// quantizing arm no trunk tensor takes (`mtp::read_mtp_entries`), so
    /// merging would mean `read_resident_entries_from_shards` deciding per tensor which
    /// of three paths a name wants. And `lm_order_key` sorts on
    /// `layer_index`, which finds `.layers.` inside `mtp.layers.0.*` and
    /// would interleave the head's block with TRUNK LAYER 0's tensors --
    /// harmless for a name-keyed index, but it puts an unrelated model's
    /// weights in the middle of a layer group for every future reader.
    pub mtp_bases: Vec<&'a str>,
    /// The DFlash2 drafter's tensors, kept out of `resident_bases` for the
    /// head's two reasons plus a third of its own: the drafter also has
    /// rank-3 tensors (`base_kernel`), which no trunk arm accepts at all.
    pub dflash_bases: Vec<&'a str>,
    /// The prism Hadamard contract's sign vectors ([`super::classify::Gemma4Bucket::HadamardSign`]),
    /// kept out of `resident_bases` because their destination is the
    /// install's `hadamard.bin`, not the resident weight region -- and
    /// because the resident walk would narrow each F32 +/-1 vector to BF16
    /// on the way past.
    pub hadamard_signs: Vec<&'a str>,
    /// The vision tower's tensors (ROADMAP M-V3), kept out of
    /// `resident_bases` for the head's two reasons and a third that is
    /// sharper here than for either drafter.
    ///
    /// The head's first reason: the tower takes a dtype arm no trunk tensor
    /// takes. It stays FP16 verbatim where every unquantized trunk tensor is
    /// narrowed to BF16 (`narrow_raw_to_bf16`, AGENTS.md Gotcha 45), so
    /// merging would put a third path inside `read_resident_entries_from_shards`.
    ///
    /// The head's second reason, and the one that would actually corrupt the
    /// index: `lm_order_key` sorts on `layer_index`, which finds `.layers.`
    /// inside a name -- and `vision_tower.blocks.N.*` would sort into the
    /// TRUNK's layer groups. Twenty-seven blocks interleaved through sixty-four
    /// trunk layers is not a wrong byte anywhere, just an index no later reader
    /// can make sense of.
    ///
    /// The third is this bucket's own: most of these tensors do not become
    /// resident entries at all. The 27 blocks are packed into
    /// `packed_vision/blobs.bin` and streamed; only `patch_embed.*`,
    /// `pos_embed` and `merger.*` land in the index. So the split is not a
    /// tidiness preference here, it is two different destinations.
    pub vision_bases: Vec<&'a str>,
    /// One plane of one shard of `qwen4_exp`'s hashed n-gram PLE table,
    /// keyed shard then role (`weight`/`scales`/`biases`) -- the same shape
    /// `routed` uses for layer then role, and for the same reason: a
    /// duplicate name for one (shard, role) pair is a checkpoint this walk
    /// has never seen and is refused rather than silently overwritten.
    pub ngram_shards: BTreeMap<usize, BTreeMap<&'static str, &'a str>>,
    /// The n-gram table's three hashing buffers
    /// (`layer_multipliers`/`ngram_heads_offsets`/`ngram_heads_vocab_sizes`),
    /// keyed by field name.
    pub ngram_meta: BTreeMap<&'static str, &'a str>,
}

/// Classifies all tensor names in the shards into their respective roles.
pub fn classify_all<'a>(
    shards: &Gemma4Shards<'a>,
    arch: &ArchConfig,
) -> Result<ClassifiedNames<'a>, Gemma4Error> {
    let num_layers = arch.num_layers as usize;
    let mut resident_bases: Vec<&str> = Vec::new();
    let mut excluded: Vec<String> = Vec::new();
    let mut mtp_bases: Vec<&str> = Vec::new();
    let mut dflash_bases: Vec<&str> = Vec::new();
    let mut hadamard_signs: Vec<&str> = Vec::new();
    let mut vision_bases: Vec<&str> = Vec::new();
    let mut routed: BTreeMap<usize, BTreeMap<&'static str, &str>> = BTreeMap::new();
    let mut ngram_shards: BTreeMap<usize, BTreeMap<&'static str, &str>> = BTreeMap::new();
    let mut ngram_meta: BTreeMap<&'static str, &str> = BTreeMap::new();

    for name in shards.names() {
        // A trunk tensor's `.scales`/`.biases` COMPANIONS are read alongside
        // its `.weight` by `pass_through_packed`, never classified standalone
        // -- except the n-gram table's own shard planes, which are role-named
        // `weight`/`scales`/`biases` (`Gemma4Bucket::NgramShard`'s doc) and are
        // exactly what this skip would otherwise eat before `classify_for_family`
        // ever saw them. Caught by `both_writers_carry_the_ngram_table`: every
        // shard's scale and bias plane came back `MissingTensor` without this
        // exception, because the skip ran before the ngram check did.
        if (name.ends_with(".scales") || name.ends_with(".biases"))
            && !name.contains(NGRAM_CONTAINER)
        {
            continue;
        }
        match classify_for_family(name, num_layers, arch.family) {
            Gemma4Bucket::LmResident => resident_bases.push(name),
            Gemma4Bucket::RoutedExpert { role, layer } => {
                if routed
                    .entry(layer)
                    .or_default()
                    .insert(role, name.as_str())
                    .is_some()
                {
                    return Err(Gemma4Error::ShapeMismatch {
                        tensor: name.to_string(),
                        detail: format!("two routed-expert tensors for layer {layer} role {role}"),
                    });
                }
            }
            Gemma4Bucket::ExcludedMultimodal => excluded.push(name.clone()),
            Gemma4Bucket::MtpHead => mtp_bases.push(name),
            Gemma4Bucket::DflashDrafter => dflash_bases.push(name),
            Gemma4Bucket::HadamardSign => hadamard_signs.push(name),
            Gemma4Bucket::VisionTower => vision_bases.push(name),
            // The n-gram table's shards and hashing buffers, kept out of
            // `resident_bases` for the reason every other family-specific
            // bucket above is: a duplicate name for one (shard, role) pair,
            // or one field, is a checkpoint this walk has never seen and is
            // refused rather than silently overwritten -- the same
            // `two ... tensors for` shape `routed` uses two arms up.
            Gemma4Bucket::NgramShard { role, shard } => {
                if ngram_shards
                    .entry(shard)
                    .or_default()
                    .insert(role, name.as_str())
                    .is_some()
                {
                    return Err(Gemma4Error::ShapeMismatch {
                        tensor: name.to_string(),
                        detail: format!("two ngram tensors for shard {shard} role {role}"),
                    });
                }
            }
            Gemma4Bucket::NgramMeta { field } => {
                if ngram_meta.insert(field, name.as_str()).is_some() {
                    return Err(Gemma4Error::ShapeMismatch {
                        tensor: name.to_string(),
                        detail: format!("two ngram meta tensors for field {field}"),
                    });
                }
            }
            Gemma4Bucket::Unknown => return Err(Gemma4Error::UnknownTensor(name.clone())),
        }
    }
    resident_bases.sort_by(|a, b| lm_order_key(a).cmp(&lm_order_key(b)));
    excluded.sort();
    // Plain lexicographic, which puts `mtp.fc` and the three structural norms
    // ahead of `mtp.layers.0.*`. There is exactly one block, so no
    // layer-aware ordering is owed; `lm_order_key` is deliberately not reused
    // here (see `ClassifiedNames::mtp_bases`).
    mtp_bases.sort_unstable();
    // Plain lexicographic again: one name group, and the drafter's own
    // `layers.N` ordering inside it is lexicographic's natural order.
    dflash_bases.sort_unstable();
    // Plain lexicographic, deliberately. It is NOT the tower's block order --
    // `blocks.10.*` sorts before `blocks.2.*` -- and that is fine because
    // nothing downstream reads this order: `vision::read_vision_entries`
    // indexes blocks by parsing the number out of each name, so a block's
    // position in the packed file is a function of its INDEX rather than of
    // where it landed here. Reusing `lm_order_key` would be worse than
    // useless, since it is the function that would misfile these names in the
    // first place (see `ClassifiedNames::vision_bases`).
    vision_bases.sort_unstable();
    Ok(ClassifiedNames {
        resident_bases,
        routed,
        excluded,
        mtp_bases,
        dflash_bases,
        hadamard_signs,
        vision_bases,
        ngram_shards,
        ngram_meta,
    })
}

/// The resident set plus what narrowing it to BF16 cost.
pub struct ResidentRead {
    pub entries: Vec<ResidentEntrySpec>,
    /// One `(tensor, values that lost bits)` row per lossily-narrowed tensor,
    /// mirroring `GgufRepackOutput::lossy_narrowing`. Empty for every
    /// resident tensor already in the written BF16 format.
    pub lossy_narrowing: Vec<(String, usize)>,
}

/// Safetensors sibling of `gguf_checkpoint/transcode.rs`'s
/// `int8_transcode_targets`: canonical name suffixes this family's real
/// checkpoint ships raw rather than pre-packed, and which
/// `quantize_gating_matrix_int8` must force to INT8-affine regardless.
/// Verified against the real `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`
/// checkpoint, which fails at a DIFFERENT dispatch site for each of the two
/// ("no dispatched GEMV kernel" for the shared-expert gate, the family's own
/// dtype-5 refusal for the router) -- confirming both, not just the router
/// the bug was first found on, need this arm.
fn int8_force_targets(family: ModelFamily) -> &'static [&'static str] {
    match family {
        ModelFamily::Qwen4Exp => &[".mlp.gate.weight", ".mlp.shared_expert_gate.weight"],
        // The router only. The qwen flow's router kernel is INT8-only
        // (`encode_qwen_router` refuses any other dtype), while the shared
        // gate goes through the any-dtype GEMV. A U32-prepacked router never
        // reaches this arm (the branch above takes it), so the published
        // INT4 conversions are unchanged. A raw router (Fish Drama 3's
        // trunk ships BF16) used to be written raw and refused at open.
        ModelFamily::QwenGdnMoe => &[".mlp.gate.weight"],
        // `flint`'s router is an unquantized BF16 [256, 2048] gate, where
        // every published MLX conversion before it packed the router. The
        // runtime's router GEMV reads INT8 affine, so it is force-quantized
        // here exactly as the Qwen 3.6 raw router is. The ranking it
        // produces is a property to MEASURE against the BF16 original
        // before any quality claim (docs/FLINT_PHASE0.md).
        ModelFamily::Flint => &[".mlp.gate.weight"],
        // DeepSeek-VL2's router is an unquantized F16 `[64, 1280]` gate (the
        // MLX conversion leaves `mlp.gate.weight` raw while quantizing every
        // other linear), so it is force-quantized to the INT8-affine layout
        // the router GEMV reads, exactly as Flint's BF16 one is. The ranking
        // this produces is a property to measure against the F16 original.
        ModelFamily::Deepseek2 => &[".mlp.gate.weight"],
        // `mistral_large5`'s router is a raw BF16 [512, hidden] gate, forced
        // to the INT8 affine the router GEMV reads, as Flint's. Its top-10 of
        // 512 with a score-space bias is selection-sensitive, so the ranking
        // is a property to MEASURE against the BF16 original before any
        // quality claim.
        ModelFamily::MistralLarge5 => &[".mlp.gate.weight"],
        _ => &[],
    }
}

/// Reads resident weight and norm entries for the classified base names.
///
/// Entries are fetched in file-offset-ordered windows of up to
/// [`PREFETCH_WINDOW_BYTES`] so adjacent small tensors (weights, scales,
/// biases, norms) coalesce into concurrent HTTP range transfers, while the
/// returned `entries` and `lossy_narrowing` vectors preserve the exact input
/// order of `resident_bases`.
pub fn read_resident_entries_from_shards(
    shards: &Gemma4Shards<'_>,
    resident_bases: &[&str],
    quant: &Gemma4Quant,
    arch: &ArchConfig,
) -> Result<ResidentRead, Gemma4Error> {
    if resident_bases.is_empty() {
        return Ok(ResidentRead {
            entries: Vec::new(),
            lossy_narrowing: Vec::new(),
        });
    }

    struct PlannedResident<'a> {
        orig_idx: usize,
        name: &'a str,
        shard_idx: usize,
        start: u64,
        bytes: u64,
        prefetch_names: Vec<String>,
    }

    let mut planned: Vec<PlannedResident<'_>> = Vec::with_capacity(resident_bases.len());
    for (orig_idx, &name) in resident_bases.iter().enumerate() {
        let t = shards.info(name)?;
        let (shard_idx, start, end) = shards.location_of(name)?;
        let mut bytes = end.saturating_sub(start);
        let mut prefetch_names = vec![name.to_string()];
        let base = name.strip_suffix(".weight").unwrap_or(name);
        if t.dtype == "U32" && name.ends_with(".weight") {
            let companions: &[&str] = if quant.is_mxfp4(base) {
                &[".scales"]
            } else {
                &[".scales", ".biases"]
            };
            for suffix in companions {
                let comp = format!("{base}{suffix}");
                if let Ok((_, cs, ce)) = shards.location_of(&comp) {
                    bytes = bytes.saturating_add(ce.saturating_sub(cs));
                    prefetch_names.push(comp);
                }
            }
        }
        planned.push(PlannedResident {
            orig_idx,
            name,
            shard_idx,
            start,
            bytes,
            prefetch_names,
        });
    }

    planned.sort_by_key(|p| (p.shard_idx, p.start, p.orig_idx));

    let mut entry_slots: Vec<Option<ResidentEntrySpec>> =
        (0..resident_bases.len()).map(|_| None).collect();
    let mut lossy_slots: Vec<Vec<(String, usize)>> =
        (0..resident_bases.len()).map(|_| Vec::new()).collect();

    let mut cursor = 0usize;
    while cursor < planned.len() {
        let batch_start = cursor;
        let mut batch_bytes = 0u64;
        while cursor < planned.len() {
            let item_bytes = planned[cursor].bytes;
            if cursor > batch_start
                && batch_bytes.saturating_add(item_bytes) > PREFETCH_WINDOW_BYTES
            {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(item_bytes);
            cursor += 1;
        }
        let batch = &planned[batch_start..cursor];
        let prefetch_refs: Vec<&str> = batch
            .iter()
            .flat_map(|item| item.prefetch_names.iter().map(String::as_str))
            .collect();
        let _guard = shards.prefetch_guard(&prefetch_refs)?;
        for item in batch {
            let (entry, losses) = read_one_resident_entry(shards, item.name, quant, arch)?;
            entry_slots[item.orig_idx] = Some(entry);
            lossy_slots[item.orig_idx] = losses;
        }
    }

    let entries = entry_slots
        .into_iter()
        .map(|slot| slot.expect("every resident slot was populated"))
        .collect();
    let lossy_narrowing = lossy_slots.into_iter().flatten().collect();
    Ok(ResidentRead {
        entries,
        lossy_narrowing,
    })
}

fn read_one_resident_entry(
    shards: &Gemma4Shards<'_>,
    name: &str,
    quant: &Gemma4Quant,
    arch: &ArchConfig,
) -> Result<(ResidentEntrySpec, Vec<(String, usize)>), Gemma4Error> {
    let t = shards.info(name)?;
    let base = name.strip_suffix(".weight").unwrap_or(name);
    // `parse_mistral_large5_quantization` re-expresses an affine-default
    // block as mxfp4-default with affine overrides, which is exact only while
    // every quantized trunk tensor carries its own entry. One that does not
    // resolves to mxfp4 here; refuse it rather than decode affine codes as
    // E2M1.
    if t.dtype == "U32"
        && name.ends_with(".weight")
        && arch.family == ModelFamily::MistralLarge5
        && quant.is_mxfp4(base)
    {
        return Err(Gemma4Error::UnsupportedDtype {
            tensor: name.to_string(),
            dtype: "a quantized trunk tensor with no per-tensor quantization entry                     (mistral_large5 admits mxfp4 on routed experts only)"
                .to_string(),
        });
    }
    if t.dtype == "U32" && name.ends_with(".weight") && quant.is_mxfp4(base) {
        // No resident MXFP4 GEMV exists, so the matrix is written as the
        // BF16 it decodes to, which is exact (`mlx_mxfp4`'s header).
        Ok((
            read_mxfp4_as_bf16(shards, name, base, &t.shape)?,
            Vec::new(),
        ))
    } else if t.dtype == "U32" && name.ends_with(".weight") {
        // F16 companions are narrowed to BF16 (Qwen2's MLX planes and the
        // DeepSeek-VL2 conversion both ship them that way).
        let (mut entry, companion_loss) = if matches!(
            arch.family,
            ModelFamily::Qwen2Dense | ModelFamily::Deepseek2 | ModelFamily::Llama
        ) {
            super::narrow::pass_through_packed_qwen2_with_loss(shards, name, quant)?
        } else {
            (
                super::narrow::pass_through_packed(shards, name, quant)?,
                Vec::new(),
            )
        };
        // Flint's dense lead and shared expert get the same `up`/`down`
        // rebalance as its routed experts (`crate::flint_rebalance`).
        if arch.family == ModelFamily::Flint {
            if let Some(role) = crate::flint_rebalance::SwigluRole::of_resident(name) {
                let delta = role.delta(crate::flint_rebalance::FLINT_SWIGLU_SHIFT);
                if let ResidentEntrySpec::Int1(spec)
                | ResidentEntrySpec::Int2(spec)
                | ResidentEntrySpec::Int5(spec)
                | ResidentEntrySpec::Int6(spec)
                | ResidentEntrySpec::Int4(spec)
                | ResidentEntrySpec::Int8(spec) = &mut entry
                {
                    crate::flint_rebalance::shift_bf16_plane(&mut spec.scales, delta);
                    crate::flint_rebalance::shift_bf16_plane(&mut spec.biases, delta);
                }
            }
        }
        Ok((entry, companion_loss))
    } else if int8_force_targets(arch.family)
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        // The real checkpoint ships these small gating matrices raw (not
        // U32-prepacked, unlike every other safetensors MoE family this
        // walk has seen), so they are force-quantized here to match the
        // INT8-affine layout `crates/runtime`'s GEMV kernels require --
        // mirroring the GGUF walk's `transcode_f32` router target
        // (`crates/repack` CLAUDE.md Gotcha 6).
        let rows = if name.ends_with(".mlp.shared_expert_gate.weight") {
            1
        } else {
            usize::try_from(arch.num_experts).map_err(|_| Gemma4Error::ShapeMismatch {
                tensor: name.to_string(),
                detail: format!("invalid architecture expert count {}", arch.num_experts),
            })?
        };
        let cols = usize::try_from(arch.hidden_size).map_err(|_| Gemma4Error::ShapeMismatch {
            tensor: name.to_string(),
            detail: format!("invalid architecture hidden size {}", arch.hidden_size),
        })?;
        Ok((
            super::narrow::quantize_gating_matrix_int8(shards, name, &t.dtype, (rows, cols))?,
            Vec::new(),
        ))
    } else if (arch.family == ModelFamily::MistralLarge5 && is_mistral5_fp32_tensor(name))
        || (arch.family == ModelFamily::NemotronH
            && crate::nemotron_h_config::is_nemotron_h_fp32_tensor(name))
    {
        // Kept exact. `router_biases` is added to sigmoid scores before the
        // top-k, and on the published checkpoint every one of its values
        // loses bits in BF16, enough to flip a near tie. Its siblings
        // (wide-residual logits, `A_log`, `dt_bias`) are few and the kernels
        // take FP32, so one rule covers them all.
        let values = super::narrow::decode_raw_to_f32(name, &t.dtype, &shards.read(name)?)?;
        Ok((
            ResidentEntrySpec::Raw(RawTensorSpec {
                name: name.to_string(),
                dtype: crate::resident_writer::DTYPE_FP32,
                bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: shape4(&t.shape),
            }),
            Vec::new(),
        ))
    } else {
        // NARROWED, not tagged. The deleted `raw_dtype_tag` recorded F16
        // or F32 and nothing downstream reads either tag: every consumer
        // of an unquantized tensor decodes it as BF16 off its byte size,
        // so an F16 norm written verbatim is misread rather than
        // refused. See `narrow_raw_to_bf16` for the measurement behind
        // accepting the loss.
        let narrowed = narrow_raw_to_bf16(name, &t.dtype, shards.read(name)?)?;
        let losses = if narrowed.lossy > 0 {
            vec![(name.to_string(), narrowed.lossy)]
        } else {
            Vec::new()
        };
        Ok((
            ResidentEntrySpec::Raw(RawTensorSpec {
                name: name.to_string(),
                dtype: narrowed.dtype,
                bytes: narrowed.bytes,
                shape: shape4(&t.shape),
            }),
            losses,
        ))
    }
}

/// `mistral_large5`'s F32 tensors: the parameters with no `.weight` or `.bias`
/// suffix (wide-residual logits, `A_log`, `dt_bias`, `router_biases`).
fn is_mistral5_fp32_tensor(name: &str) -> bool {
    !name.ends_with(".weight") && !name.ends_with(".bias")
}

/// Reads one MLX mxfp4 `(weight, scales)` pair and returns it as a raw BF16
/// matrix entry of its logical `rows x cols` shape.
fn read_mxfp4_as_bf16(
    shards: &Gemma4Shards<'_>,
    name: &str,
    base: &str,
    packed_shape: &[u64],
) -> Result<ResidentEntrySpec, Gemma4Error> {
    let (rows, cols) = mxfp4_logical_shape(shards, name, base, packed_shape)?;
    let bytes = super::mlx_mxfp4::dequant_to_bf16(
        name,
        &shards.read(name)?,
        &shards.read(&format!("{base}.scales"))?,
        rows,
        cols,
    )?;
    Ok(ResidentEntrySpec::Raw(RawTensorSpec {
        name: name.to_string(),
        dtype: DTYPE_BF16,
        bytes,
        shape: shape4(&[rows as u64, cols as u64]),
    }))
}

/// The `(rows, cols)` an MLX mxfp4 weight of packed shape `[rows, cols / 8]`
/// stands for, after checking its companions are what mxfp4 writes: a U8
/// `.scales` of `[rows, cols / 32]` and no `.biases`. A `.biases` plane would
/// mean an affine tensor the quantization block mislabelled, and decoding it
/// as mxfp4 would be silent garbage, so it is refused.
pub(crate) fn mxfp4_logical_shape(
    shards: &Gemma4Shards<'_>,
    name: &str,
    base: &str,
    packed_shape: &[u64],
) -> Result<(usize, usize), Gemma4Error> {
    let mismatch = |detail: String| Gemma4Error::ShapeMismatch {
        tensor: name.to_string(),
        detail,
    };
    let [rows, words] = packed_shape else {
        return Err(mismatch(format!(
            "expected a rank-2 mxfp4 weight, got {packed_shape:?}"
        )));
    };
    let (rows, cols) = (*rows as usize, *words as usize * 8);
    let scales_name = format!("{base}.scales");
    if !shards.contains(&scales_name) {
        return Err(Gemma4Error::MissingCompanion(name.to_string()));
    }
    let scales = shards.info(&scales_name)?;
    if scales.dtype != "U8" {
        return Err(Gemma4Error::UnsupportedDtype {
            tensor: scales_name,
            dtype: format!(
                "{} scales on an mxfp4 tensor (expected U8 E8M0)",
                scales.dtype
            ),
        });
    }
    let expected = [rows as u64, (cols / super::mlx_mxfp4::MXFP4_GROUP) as u64];
    if scales.shape != expected {
        return Err(mismatch(format!(
            "mxfp4 scales shape {:?}, expected {expected:?}",
            scales.shape
        )));
    }
    if shards.contains(&format!("{base}.biases")) {
        return Err(mismatch(
            "carries a .biases plane, so it is affine, not the mxfp4 the \
             quantization block declares"
                .to_string(),
        ));
    }
    Ok((rows, cols))
}
