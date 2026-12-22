//! Real Gemma 4 / Qwen 3.6 safetensors checkpoint repack mapping: classifies the
//! `mlx-community/gemma-4-*-4bit` conversion's tensor names, orders the
//! resident LM tensors the way the Swift repacker does
//! (`RepackPlanner.swift`), passes the already-quantized u32 weights and
//! BF16 scales/biases through byte-for-byte (no re-quantization -- the MLX
//! affine int4 packing is exactly this port's packed layout when viewed as
//! little-endian bytes). Qwen2's MLX 4-bit source planes are F16 and are
//! narrowed to the resident format's BF16 planes during that pass-through.
//! It carries unquantized tensors (norms, `router.scale`,
//! `layer_scalar`) as raw BF16/FP16/FP32 entries, and slices the per-layer
//! `.experts.switch_glu.` routed-expert tensors into per-expert blobs with
//! ONE page-rounded (16 KiB) expert stride for the whole model.

mod classify;
mod config;
mod dflash;
mod expert_blobs;
mod hadamard;
mod manifest_quant;
mod mistral5_mtp;
mod mlx_mxfp4;
mod mtp;
mod narrow;
pub(crate) mod ngram;
mod orchestrate;
mod shards;
mod vision;
mod vision_clip;
mod vision_deepseek_ocr;
mod vision_gemma4;
mod vision_gemma4_unified;
mod vision_idefics3;
mod vision_inkling2;
mod vision_internvl;
mod vision_lfm3;
mod vision_mage;
mod vision_minicpm;
mod vision_muse;
mod vision_onevision;
mod vision_pixtral;
mod vision_siglip;

pub use classify::{
    canonicalize_deepseek_vl2_header, canonicalize_deepseek_vl2_quant, canonicalize_flint_header,
    canonicalize_idefics3_header, canonicalize_internvl_header, canonicalize_muse_headers,
    canonicalize_qwen2_header, canonicalize_qwen4_header, canonicalize_vision_header,
    classify_for_family, classify_gemma4, drop_gemma4_unified_audio, split_qwen4_fused_hc_down,
    Gemma4Bucket, DFLASH_PREFIX, MTP_PREFIX, VISION_INSTALL_PREFIX, VISION_PREFIX,
    VISION_SOURCE_PREFIXES,
};
pub use config::{
    is_supported_affine_shape, muse_glimmer_quant_block, muse_glimmer_quantized_tower_module,
    parse_gemma4_config, parse_gemma4_quantization, parse_muse_glimmer_quantization,
    parse_qwen4_quantization, parse_qwen_gdn_dense_quantization, qwen4_admits_affine_shape,
    qwen_gdn_dense_admits_affine_shape, reexpressed_affine_bits, Gemma4Error, Gemma4Quant,
    QuantMode, AFFINE_1BIT_GROUP_SIZE, AFFINE_2BIT_GROUP_SIZE, AFFINE_GROUP_SIZE,
};
pub(crate) use config::{parse_quantization_admitting, MXFP4_BITS, MXFP4_GROUP_SIZE};
pub use expert_blobs::{expert_stride_from_headers, plan_one_expert_layer};
pub use hadamard::{parse_prism_hadamard, PrismHadamard};
pub use manifest_quant::{gemma4_manifest_quant, manifest_quant, manifest_quant_for};
pub use mlx_mxfp4::{
    dequant_to_bf16 as mlx_mxfp4_dequant_to_bf16, gguf_mxfp4_row_bytes,
    reblock_to_gguf_mxfp4 as mlx_mxfp4_reblock_to_gguf,
};
pub use narrow::{
    convert_raw_to_fp16, narrow_raw_to_bf16, pass_through_packed, pass_through_packed_qwen2,
    ConvertedFp16, NarrowedRaw,
};
pub use ngram::{write_ngram_table, NgramPlan, NgramTableSpec, NgramTableWriter};
pub use orchestrate::{
    orchestrate_gemma4_checkpoint, orchestrate_gemma4_checkpoint_sharded, Gemma4RepackOutput,
};
pub use shards::{Gemma4Shards, GTURBO_PAGE_BYTES};
pub use vision::{
    read_vision_entries, read_vision_entries_quantized, vision_arch_for_manifest,
    vision_should_ingest, VisionRead, BLOCK_ROLES as VISION_BLOCK_ROLES,
    DEEPSTACK_MERGER_PREFIX as VISION_DEEPSTACK_MERGER_PREFIX,
    DEEPSTACK_MERGER_SUFFIXES as VISION_DEEPSTACK_MERGER_SUFFIXES,
    QWEN25_BLOCK_ROLES as VISION_QWEN25_BLOCK_ROLES,
    QWEN25_RESIDENT_TENSORS as VISION_QWEN25_RESIDENT_TENSORS,
    QWEN2_VL_BLOCK_ROLES as VISION_QWEN2_VL_BLOCK_ROLES,
    QWEN2_VL_RESIDENT_TENSORS as VISION_QWEN2_VL_RESIDENT_TENSORS,
    RESIDENT_TENSORS as VISION_RESIDENT_TENSORS,
};
pub use vision_clip::{
    parse_llava_next_vision_config, parse_llava_vision_config, read_clip_vision_entries,
    CLIP_MODEL_PREFIX, CLIP_NEXT_NEWLINE, CLIP_NEXT_NEWLINE_RESIDENT, CLIP_NEXT_SOURCE_PREFIXES,
    CLIP_PROJECTOR_PREFIX, CLIP_RESIDENT_TENSORS, CLIP_SOURCE_PREFIXES, LLAVA_MODEL_TYPE,
    LLAVA_NEXT_MODEL_TYPE,
};
pub use vision_deepseek_ocr::{
    parse_deepseek_ocr_vision_config, read_deepseek_ocr_vision_entries,
    DEEPSEEK_OCR_IMAGE_TOKEN_ID, DEEPSEEK_OCR_MODEL_TYPE, OCR_SAM_PREFIX, OCR_SOURCE_PREFIXES,
    UNLIMITED_OCR_MODEL_TYPE,
};
pub use vision_gemma4::{
    parse_gemma4_vision_config, EMBED_VISION_PREFIX, GEMMA4_BLOCK_ROLES,
    GEMMA4_PROJECTOR_INSTALL_NAME, GEMMA4_RESIDENT_TENSORS,
};
pub use vision_gemma4_unified::{
    parse_gemma4_unified_vision_config, GEMMA4_UNIFIED_EMBEDDER_PREFIX, GEMMA4_UNIFIED_MODEL_TYPE,
    GEMMA4_UNIFIED_ROLES,
};
pub use vision_idefics3::{
    parse_idefics3_vision_config, read_idefics3_vision_entries, IDEFICS3_BLOCK_ROLES,
    IDEFICS3_CONNECTOR_PREFIX, IDEFICS3_MODEL_TYPE, IDEFICS3_PROJECTOR_PREFIX,
    IDEFICS3_TOWER_PREFIX, SMOLVLM_MODEL_TYPE,
};
pub use vision_inkling2::{
    parse_inkling2_vision_config, read_inkling2_vision_entries, INKLING2_CONTENT_IMAGE_ID,
    INKLING2_IMAGE_TOKEN_ID, INKLING2_MODEL_TYPE, INKLING2_RESIDENT_TENSORS,
};
pub use vision_internvl::{
    parse_internvl_vision_config, read_internvl_vision_entries, INTERNVL_BLOCK_ROLES,
    INTERNVL_CHAT_MODEL_TYPE, INTERNVL_CHAT_PROJECTOR_PREFIX, INTERNVL_CHAT_TOWER_PREFIX,
    INTERNVL_MODEL_TYPE, INTERNVL_PROJECTOR_PREFIX, INTERNVL_TOWER_PREFIX,
};
pub use vision_lfm3::{parse_lfm3_vl_vision_config, refuse_lfm3_omni_d1};
pub use vision_mage::{parse_mage_vl_vision_config, MAGE_VL_MODEL_TYPE};
pub use vision_minicpm::{
    MERGER_PREFIX as MINICPM_MERGER_PREFIX, MINICPM_BLOCK_ROLES, MINICPM_MERGER,
    MINICPM_SOURCE_PREFIXES, MINICPM_TOWER_RESIDENT, MINICPM_VIT_MERGER,
    VIT_MERGER_PREFIX as MINICPM_VIT_MERGER_PREFIX,
};
pub use vision_muse::{MUSE_BLOCK_SOURCES, MUSE_RESIDENT_TENSORS, MUSE_SOURCE_PREFIXES};
pub use vision_onevision::{
    parse_llava_onevision_vision_config, read_onevision_vision_entries, ONEVISION_MODEL_TYPE,
    ONEVISION_NEWLINE, ONEVISION_RESIDENT_TENSORS, ONEVISION_SOURCE_PREFIXES,
};
pub use vision_pixtral::{
    parse_pixtral_vision_config, pixtral_special_token_ids, read_pixtral_vision_entries,
    PIXTRAL_BLOCK_ROLES, PIXTRAL_MODEL_TYPE, PIXTRAL_PROJECTOR_PREFIX, PIXTRAL_RESIDENT_TENSORS,
    PIXTRAL_SOURCE_PREFIXES, PIXTRAL_TOWER_PREFIX,
};
pub use vision_siglip::{
    parse_deepseek_vl2_vision_config, read_siglip_vision_entries, DEEPSEEK_VL2_IMAGE_TOKEN_ID,
    DEEPSEEK_VL2_MODEL_TYPE, SIGLIP_MODEL_PREFIX, SIGLIP_PROJECTOR_PREFIX, SIGLIP_RESIDENT_TENSORS,
    SIGLIP_SOURCE_PREFIXES,
};

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use model_io::{ArchConfig, ModelFamily};

use crate::ranged_download::RangeSource;
use crate::safetensors_header::SafetensorsHeader;

/// Streamed install write for real (multi-GB) checkpoints: the expert
/// stride comes from shard headers alone, the resident set is read and
/// written first, then each layer's expert blobs download, hit disk, and
/// drop before the next layer starts -- peak memory is one layer's blobs,
/// not thirty. `progress` gets one call per completed stage.
pub fn write_gemma4_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    mut progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let staging = sibling_work_dir(dir, "staging")?;
    let result = (|| {
        preserve_sidecars(dir, &staging)?;
        write_gemma4_install_streamed_in_place(
            &staging,
            arch,
            model_id,
            shards,
            quant,
            None,
            &mut progress,
        )
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(error);
    }
    publish_staged_install(&staging, dir)?;
    Ok(())
}

fn write_gemma4_install_streamed_in_place(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    hadamard: Option<&hadamard::PrismHadamard>,
    mut progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let plan = orchestrate::classify_all(shards, arch)?;
    let expert_stride = expert_stride_from_headers(shards, arch, quant, &plan.routed)?;
    progress(&format!(
        "classified {} resident tensors, {} routed layers, expert stride {expert_stride}",
        plan.resident_bases.len(),
        // The MTP head's experts are filed past the trunk's last layer.
        plan.routed.range(..arch.num_layers.max(0) as usize).count(),
    ));
    // THE AUDIO REFUSAL, made visible. An lfm3_omni checkpoint ships 241
    // LFM3-Audio tensors beside its tower (`vision_lfm3::
    // LFM3_OMNI_AUDIO_TENSOR_PREFIXES`); classification drops them by name,
    // and without this line the install would say nothing about it -- which
    // is the "silently ignored" failure the omni bring-up was told not to
    // ship. The count is over this checkpoint's own names, so a text-only
    // lfm3 install (no audio tensors, no tower) prints nothing.
    if arch.family == ModelFamily::Lfm3 {
        let audio = plan
            .excluded
            .iter()
            .filter(|name| {
                vision_lfm3::LFM3_OMNI_AUDIO_TENSOR_PREFIXES
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
            })
            .count();
        if audio > 0 {
            progress(&format!(
                "left out {audio} LFM3-Omni audio tensors (audio_tower., audio_projector., \
                 depth_decoder., codebook_embedding.): the LFM3-Audio half has no path on \
                 this port, so the install is image-only"
            ));
        }
    }

    let mut resident =
        orchestrate::read_resident_entries_from_shards(shards, &plan.resident_bases, quant, arch)?;
    // THE MTP HEAD, and this arm has to exist HERE as well as in
    // `orchestrate_gemma4_checkpoint_sharded` -- which is the whole reason it
    // is worth a comment. Every REAL install goes through this streamed
    // writer and every fixture went through the other one, so step 1's head
    // ingest was gated by a test that could not reach the code path any real
    // checkpoint takes: the first stream that asked for a head produced a
    // byte-identical HEADLESS install, 851 resident tensors and all, with no
    // error anywhere. `crates/repack` Gotcha 8 says to build the fixture
    // before the download; the lesson this adds is that the fixture has to
    // exercise the WRITER the download will use.
    let mut mtp_layer = None;
    if let Some(head) = mistral5_mtp::read_head(shards, &plan, quant, arch)? {
        progress(&format!(
            "ingested a {}-tensor multi-token-prediction head and its {} experts",
            head.resident.entries.len(),
            head.experts.experts.len()
        ));
        resident.entries.extend(head.resident.entries);
        resident
            .lossy_narrowing
            .extend(head.resident.lossy_narrowing);
        mtp_layer = Some((head.experts, head.stride));
    } else if !plan.mtp_bases.is_empty() {
        let head = mtp::read_mtp_entries(shards, &plan.mtp_bases)?;
        progress(&format!(
            "ingested a {}-tensor multi-token-prediction head",
            head.entries.len()
        ));
        resident.entries.extend(head.entries);
        resident.lossy_narrowing.extend(head.lossy_narrowing);
    }
    // THE DFLASH2 DRAFTER, and this arm exists HERE for the same reason the
    // head's does one block up: every real install takes this streamed
    // writer and every fixture used to take the other one, and the head's
    // first real stream wrote a headless install because this function
    // classified its names and never read them (`both_writers_carry_the_
    // mtp_head` is the test that caught it). The drafter gets its arm in
    // both writers from day one and the same shape of test.
    if !plan.dflash_bases.is_empty() {
        let drafter = dflash::read_dflash_entries(shards, &plan.dflash_bases)?;
        progress(&format!(
            "ingested a {}-tensor DFlash2 drafter",
            drafter.entries.len()
        ));
        resident.entries.extend(drafter.entries);
        resident.lossy_narrowing.extend(drafter.lossy_narrowing);
    }
    // THE VISION TOWER (ROADMAP M-V3), read HERE rather than beside the
    // `write_packed_vision` call further down, because it is the walk's one
    // arm with TWO destinations: its 27 blocks become packed blobs, but its
    // nine non-block tensors are RESIDENT entries and `resident.entries` is
    // consumed a few lines below. Reading it after that point would write a
    // tower whose merger and patch embedding are simply missing -- an install
    // that validates, opens, and has no way to turn an image into tokens.
    //
    // The same both-writers rule the two arms above carry applies to this one
    // and is stated at the `write_packed_vision` call site.
    let tower = if vision::vision_should_ingest(arch, &plan.vision_bases) {
        let mut tower = vision::read_vision_entries_quantized(
            shards,
            &plan.vision_bases,
            &arch.vision,
            Some(quant),
        )?;
        progress(&format!(
            "ingested a {}-block vision tower ({} resident tensors)",
            tower.blocks.experts.len(),
            tower.entries.len()
        ));
        // MOVED rather than cloned: the merger's two matrices are ~90 MiB
        // between them, and this walk's whole point is that peak memory is one
        // unit of work rather than the model.
        resident.entries.extend(std::mem::take(&mut tower.entries));
        Some(tower)
    } else {
        None
    };
    if let Some(tower) = &tower {
        let lossy: usize = tower.lossy_conversion.iter().map(|(_, n)| n).sum();
        if lossy > 0 {
            progress(&format!(
                "converted {} vision tensors to FP16 with {lossy} values losing bits \
                 (subnormals; the normal range is exact -- see `convert_raw_to_fp16`)",
                tower.lossy_conversion.len()
            ));
        }
    }

    // THE N-GRAM TABLE (`qwen4_exp`), read and written HERE rather than
    // carried through `Gemma4RepackOutput` the way the head's and the
    // tower's bytes are: at 32 GB it cannot be held in memory at all, so the
    // read and the write are one streamed loop rather than two separate
    // steps. See `ngram::write_ngram_table`'s doc for why this arm and
    // `write_gemma4_install`'s are the two places this table is ingested,
    // where every other component's non-streamed arm lives in
    // `orchestrate_gemma4_checkpoint_sharded` instead.
    if !plan.ngram_shards.is_empty() {
        let ngram_plan = NgramPlan::from_classified(&plan.ngram_shards, &plan.ngram_meta);
        write_ngram_table(shards, arch, &ngram_plan, dir, &mut progress)?;
    }

    // Reported rather than merely counted, on the streamed path especially:
    // this is the only place a long walk says out loud that it narrowed an
    // F16 checkpoint's norms or Qwen2 companion planes, and a silent lossy
    // step is how a quality question turns into a mystery three phases later.
    let lossy: usize = resident.lossy_narrowing.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "narrowed {} tensors to BF16, {lossy} values lost bits (worst offenders: {})",
            resident.lossy_narrowing.len(),
            resident
                .lossy_narrowing
                .iter()
                .take(3)
                .map(|(n, c)| format!("{n} x{c}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    // `resident` is kept alive (not built into a `Vec<u8>` and dropped here)
    // so `finish_streaming` below can write its specs' bytes straight to
    // `model_weights.bin`: building the whole resident region as a `Vec<u8>`
    // just to hand it to the writer would hold three copies at once on a
    // real MoE install (`resident.entries` itself, the concatenated region,
    // and the writer's own copy of it) -- see `resident_writer`'s module
    // doc.
    progress(&format!(
        "{} resident tensors ready to stream to disk",
        resident.entries.len()
    ));

    // THE VISION TOWER, and this arm has to exist HERE as well as in
    // `orchestrate_gemma4_checkpoint_sharded` for the reason the MTP head's
    // comment above spells out at length: every REAL install takes this
    // streamed writer and every fixture used to take the other one, so an arm
    // in one writer alone is gated by a test that cannot reach the path a
    // download takes. The head cost a 15-minute stream to discover that; the
    // tower gets its arm in both writers from day one and a
    // `both_writers_carry_the_vision_tower` test that fails if either is
    // removed.
    //
    // It writes BEFORE `writer.finish`, which is not a preference:
    // `build_manifest_json` HASHES every file it lists, so `packed_vision/`
    // has to be on disk by then. Getting the order wrong is an io error
    // naming the missing file, which is the good failure mode and is why the
    // manifest hashes the file rather than the bytes in hand.
    let ingest_vision = vision::vision_should_ingest(arch, &plan.vision_bases);
    if let Some(tower) = &tower {
        crate::gturbo_writer::write_packed_vision(
            dir,
            &tower.blocks,
            tower.block_stride,
            arch.vision.depth as usize,
        )?;
        progress(&format!(
            "vision tower packed ({} blocks, {} bytes/block)",
            tower.blocks.experts.len(),
            tower.block_stride
        ));
    } else if !plan.vision_bases.is_empty() {
        // Classified and deliberately dropped: the caller passed
        // `VisionConfig::NONE`, which is what every text-only walk does. Said
        // out loud rather than dropped in silence, because "this checkpoint
        // has a tower and this install will not have one" is exactly the kind
        // of fact a reader of a 25-minute log needs and cannot recover later.
        progress(&format!(
            "dropped {} vision-tower tensors (this walk was asked for a text-only install)",
            plan.vision_bases.len()
        ));
    }
    let arch = vision::vision_arch_for_manifest(arch, ingest_vision);
    let arch = arch.as_ref();

    // THE HADAMARD SIGNS (the Bonsai-2 line), read and written HERE, before
    // `finish_streaming` builds the manifest: `build_manifest_json` hashes
    // every file it lists, so `hadamard.bin` has to be on disk by then (the
    // vision tower's comment above, for the same reason). A checkpoint
    // carrying `.signs` tensors without a parsed contract is refused rather
    // than silently written sign-less -- an install like that would open,
    // generate fluent garbage, and never say why.
    let hadamard_section = match (hadamard, plan.hadamard_signs.is_empty()) {
        (None, true) => None,
        (Some(contract), _) => {
            let (blob, section) = hadamard::read_hadamard(shards, contract)?;
            progress(&format!(
                "read {} hadamard sign vectors ({} bytes) for {} folded + {} inverse modules",
                section["signs"].as_array().map(Vec::len).unwrap_or(0),
                blob.len(),
                contract.folded.len(),
                contract.inverse.len(),
            ));
            std::fs::write(dir.join("hadamard.bin"), &blob)
                .map_err(|e| Gemma4Error::Config(format!("hadamard.bin: {e}")))?;
            Some(section)
        }
        (None, false) => {
            return Err(Box::new(Gemma4Error::Config(format!(
                "the checkpoint carries {} `.signs` tensors but the walk was given no \
                 hadamard contract; parse one with parse_prism_hadamard",
                plan.hadamard_signs.len()
            ))))
        }
    };

    if plan.routed.is_empty() {
        // A DENSE INSTALL STILL NEEDS ITS QUANT BLOCK, which is why this
        // goes through the streaming writer at zero layers rather than
        // through `write_gturbo_install_with_resident_index` -- that one has
        // no way to carry one and writes `"quant": null`. The GGUF walk
        // learned this in ROADMAP M4 (`crates/repack` Gotcha 8); this side
        // kept the old shape only because no DENSE safetensors checkpoint
        // existed until `qwen3_5`.
        //
        // The two produce an identical `layout.json` (stride 0, no layers),
        // so nothing else changes. What changes is that the install now
        // DECLARES its quantization -- which for a 1-bit checkpoint is the
        // only thing that carries `(1, fp16, 128)` to `validate_quant` at
        // all, and without which the whole manifest gate never runs.
        let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(dir, 0, 0)?;
        writer.set_quant(manifest_quant_for(quant, arch.family, false));
        if let Some(section) = &hadamard_section {
            writer.set_hadamard(section.clone());
        }
        writer.finish_streaming(arch, model_id, |w| {
            crate::resident_writer::write_resident_weights_bin_mixed(&resident.entries, w)
        })?;
        progress("install written (no routed experts)");
        return Ok(());
    }

    let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(
        dir,
        expert_stride,
        arch.num_experts as usize,
    )?;
    writer.set_quant(manifest_quant(quant, arch.family));
    // The routed layers only: see `expert_stride_from_headers`.
    for layer in arch.routed_layers() {
        let (blobs, used) = plan_one_expert_layer(shards, arch, quant, &plan.routed, layer)?;
        writer.write_layer(&blobs)?;
        progress(&format!(
            "layer {layer} written ({} experts, {used} bytes/expert)",
            blobs.experts.len()
        ));
    }
    if let Some((experts, stride)) = &mtp_layer {
        writer.write_mtp_layer(experts, *stride)?;
    }
    writer.finish_streaming(arch, model_id, |w| {
        crate::resident_writer::write_resident_weights_bin_mixed(&resident.entries, w)
    })?;
    progress("manifest written");
    Ok(())
}

static WORK_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn preserve_sidecars(dir: &Path, staging: &Path) -> Result<(), crate::WriterError> {
    if !dir.exists() {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(|error| crate::WriterError::Io {
        path: dir.display().to_string(),
        detail: error.to_string(),
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| crate::WriterError::Io {
            path: dir.display().to_string(),
            detail: error.to_string(),
        })?;
        let file_type = entry.file_type().map_err(|error| crate::WriterError::Io {
            path: entry.path().display().to_string(),
            detail: error.to_string(),
        })?;
        if !file_type.is_file()
            || matches!(
                entry.file_name().to_str(),
                Some("manifest.json" | "model_weights.bin")
            )
        {
            continue;
        }
        let destination = staging.join(entry.file_name());
        std::fs::copy(entry.path(), &destination).map_err(|error| crate::WriterError::Io {
            path: destination.display().to_string(),
            detail: error.to_string(),
        })?;
    }
    Ok(())
}

fn sibling_work_dir(dir: &Path, kind: &str) -> Result<PathBuf, crate::WriterError> {
    let parent = dir.parent().unwrap_or_else(|| Path::new("."));
    let name = dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("install");
    loop {
        let n = WORK_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{name}.{kind}.{}.{n}", std::process::id()));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(crate::WriterError::Io {
                    path: candidate.display().to_string(),
                    detail: error.to_string(),
                })
            }
        }
    }
}

fn publish_staged_install(staging: &Path, dir: &Path) -> Result<(), crate::WriterError> {
    if !dir.exists() {
        return std::fs::rename(staging, dir).map_err(|error| crate::WriterError::Io {
            path: dir.display().to_string(),
            detail: error.to_string(),
        });
    }

    let backup = sibling_work_dir(dir, "backup")?;
    std::fs::remove_dir(&backup).map_err(|error| crate::WriterError::Io {
        path: backup.display().to_string(),
        detail: error.to_string(),
    })?;
    std::fs::rename(dir, &backup).map_err(|error| crate::WriterError::Io {
        path: dir.display().to_string(),
        detail: error.to_string(),
    })?;
    if let Err(error) = std::fs::rename(staging, dir) {
        let _ = std::fs::rename(&backup, dir);
        return Err(crate::WriterError::Io {
            path: dir.display().to_string(),
            detail: error.to_string(),
        });
    }
    let _ = std::fs::remove_dir_all(backup);
    Ok(())
}

/// Convenience: orchestrate + build the resident index + write the full
/// install directory in one call.
pub fn write_gemma4_install(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    header: &SafetensorsHeader,
    source: &dyn RangeSource,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Box<dyn std::error::Error>> {
    let out = orchestrate_gemma4_checkpoint(header, source, arch, quant)?;
    // THE VISION TOWER, before either `finish_streaming` below, because
    // `build_manifest_json` hashes every file it lists. The streamed writer
    // has the same two lines and the same ordering constraint; see its
    // comment for why both writers carry this rather than one.
    if let Some(tower) = &out.vision {
        crate::gturbo_writer::write_packed_vision(
            dir,
            &tower.blocks,
            tower.block_stride,
            arch.vision.depth as usize,
        )?;
    }
    // THE N-GRAM TABLE, and this arm exists HERE as well as in
    // `write_gemma4_install_streamed` for that function's reason: the table
    // is 32 GB and cannot be carried in `out.ngram` as bytes, only as names,
    // so the streamed read-and-write happens at each writer entry point
    // rather than once in `orchestrate_gemma4_checkpoint_sharded`.
    // `Gemma4Shards::single` costs nothing beyond this call -- it is a name
    // index over `header`/`source`, not a read.
    if let Some(plan) = &out.ngram {
        let shards = Gemma4Shards::single(header, source);
        write_ngram_table(&shards, arch, plan, dir, |_| {})?;
    }
    let arch = vision::vision_arch_for_manifest(arch, out.vision.is_some());
    let arch = arch.as_ref();
    if out.layers.is_empty() {
        // The streamed walk's reason, verbatim: a dense install still needs
        // its quant block, and `write_gturbo_install_with_resident_index`
        // cannot carry one.
        let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(dir, 0, 0)?;
        writer.set_quant(manifest_quant_for(quant, arch.family, false));
        writer.finish_streaming(arch, model_id, |w| {
            crate::resident_writer::write_resident_weights_bin_mixed(&out.resident, w)
        })?;
    } else {
        let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(
            dir,
            out.expert_stride,
            arch.num_experts as usize,
        )?;
        writer.set_quant(manifest_quant(quant, arch.family));
        for layer in &out.layers {
            writer.write_layer(layer)?;
        }
        if let Some((experts, stride)) = &out.mtp_layer {
            writer.write_mtp_layer(experts, *stride)?;
        }
        writer.finish_streaming(arch, model_id, |w| {
            crate::resident_writer::write_resident_weights_bin_mixed(&out.resident, w)
        })?;
    }
    Ok(out)
}

/// Qwen 3.6 install write. The walk itself is family-agnostic (see
/// [`classify_for_family`] and [`manifest_quant()`]), so this is
/// [`write_gemma4_install`] plus the guard that `arch.family` actually says
/// Qwen -- passing a Gemma arch here would silently classify
/// `.mlp.switch_mlp.` tensors as resident.
pub fn write_qwen_gdn_moe_install(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    header: &SafetensorsHeader,
    source: &dyn RangeSource,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnMoe {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen_gdn_moe_install needs arch.family = qwen36, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install(dir, arch, model_id, header, source, quant)
}

/// [`write_gemma4_install`] behind a `qwen3_5` family guard (ROADMAP's
/// 1-bit entry).
///
/// The same walk again, and the guard is the whole wrapper for the reason
/// [`write_qwen_gdn_moe_install`]'s is: `write_gemma4_install` reads the routed
/// marker and the quant probe names off `arch.family`, so an install written
/// under the wrong tag is well-formed and wrong. That matters more here than
/// for any other pair, because `qwen3_5` and `qwen3_5_moe` are one suffix
/// apart -- a Bonsai checkpoint written as Qwen 3.6 would look for
/// `.mlp.switch_mlp.` experts that do not exist and quietly make every dense
/// FFN tensor resident.
pub fn write_qwen_gdn_dense_install(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    header: &SafetensorsHeader,
    source: &dyn RangeSource,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnDense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen_gdn_dense_install needs arch.family = qwen35, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install(dir, arch, model_id, header, source, quant)
}

/// [`write_qwen_gdn_dense_install`] for the real 4.78 GiB checkpoint.
///
/// The streamed body has nothing to stream on a dense model -- there are no
/// expert layers -- so what this buys over the one-shot writer is the
/// `progress` callback, and on this family that is not cosmetic: it is where
/// the F16-to-BF16 narrowing report comes out (`narrow_raw_to_bf16`), and
/// Bonsai-27B is the first checkpoint whose unquantized tensors are lossy to
/// narrow. A 25-minute walk that does something lossy in silence is how a
/// quality question becomes a mystery three phases later.
pub fn write_qwen_gdn_dense_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnDense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen_gdn_dense_install_streamed needs arch.family = qwen35, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed_in_place(dir, arch, model_id, shards, quant, None, progress)
}

/// [`write_qwen_gdn_dense_install_streamed`] for a HADAMARD-FOLDED
/// checkpoint (the Bonsai-2 line): `hadamard` carries the contract parsed
/// off the same `config.json` the caller parsed the arch and quantization
/// out of, and the walk reads the checkpoint's `.signs` tensors into the
/// install's `hadamard.bin` plus the manifest section the runtime plan is
/// built from. A checkpoint carrying `.signs` tensors and a `None` contract
/// is refused by the walk itself, so the two entry points cannot be confused
/// silently.
pub fn write_qwen_gdn_dense_install_streamed_with_hadamard(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    hadamard: &PrismHadamard,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnDense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen_gdn_dense_install_streamed_with_hadamard needs arch.family = qwen35, \
             got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed_in_place(
        dir,
        arch,
        model_id,
        shards,
        quant,
        Some(hadamard),
        progress,
    )
}

/// Dense Qwen2/Qwen2.5 install write through the shared MLX checkpoint walk.
pub fn write_qwen2_dense_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Qwen2Dense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen2_dense_install_streamed needs arch.family = qwen2, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// Dense Llama / Mistral install write through the shared MLX checkpoint
/// walk. Dense only: routed experts have no safetensors writer on the llama
/// flow, and `parse_llama_config` refuses them, so this guards both.
pub fn write_llama_dense_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Llama || arch.num_experts != 0 {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_llama_dense_install_streamed needs a dense llama arch, got {} with {} experts",
            arch.family.as_str(),
            arch.num_experts
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// DeepSeek-VL2 (`deepseek2` family, plain-attention trunk) install write
/// through the shared MLX checkpoint walk. The caller must have run
/// `canonicalize_deepseek_vl2_header` on every shard header first (the
/// shared-expert rename).
pub fn write_deepseek_vl2_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Deepseek2 || arch.mla.is_active() {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_deepseek_vl2_install_streamed needs arch.family = deepseek2 with no MLA, got \
             {} (mla active: {})",
            arch.family.as_str(),
            arch.mla.is_active()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// Flint install write through the shared MLX checkpoint walk.
///
/// The caller must have run `canonicalize_flint_header` on every shard
/// header first (namespace and U8-to-U32 re-labelling), and parsed the quant
/// with `parse_flint_quantization` so the INT8 embedding is declared.
pub fn write_flint_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Flint {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_flint_install_streamed needs arch.family = flint, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)?;
    // The walk applied `crate::flint_rebalance`'s shift to this install; say so.
    crate::flint_rebalance::record_shift(dir, crate::flint_rebalance::FLINT_SWIGLU_SHIFT)?;
    Ok(())
}

/// Unlimited-OCR-2 install write through the shared MLX checkpoint walk.
///
/// The caller must have run `canonicalize_unlimited_ocr2_header` on every
/// shard header first, and passes those headers here: the tower goes to its own
/// file (`unlimited_ocr2_tower`). `sparse` is recorded beside the manifest
/// (`model_io::DashConfig`) because the routing constants are in no tensor.
#[allow(clippy::too_many_arguments)]
pub fn write_unlimited_ocr2_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    headers: &[crate::safetensors_header::SafetensorsHeader],
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    sparse: &serde_json::Value,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::UnlimitedOcr2 {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_unlimited_ocr2_install_streamed needs arch.family = unlimited_ocr2, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)?;
    crate::unlimited_ocr2_tower::write_unlimited_ocr2_tower(dir, headers, shards)?;
    model_io::DashConfig::write_sidecar(dir, sparse).map_err(Gemma4Error::Config)?;
    Ok(())
}

/// Plain dense `qwen3` install write through the shared MLX checkpoint walk.
/// The caller must have run `canonicalize_qwen2_header` on every shard header
/// (text-only MLX Qwen3 spells the trunk `model.*`, exactly as Qwen2 does).
/// The per-head `q_norm`/`k_norm` tensors ride the walk as ordinary resident
/// norms, the same way `qwen3_vl`'s do.
pub fn write_qwen3_dense_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Qwen3Dense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen3_dense_install_streamed needs arch.family = qwen3, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// Dense `qwen3_vl` install write through the shared MLX checkpoint walk.
/// The walk's classification already excludes every `vision_tower.*` tensor
/// for this family (the deepstack mergers included), so the same guard-shape
/// wrapper the `qwen2` writer uses is all the family needs.
pub fn write_qwen3_vl_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Qwen3Vl {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen3_vl_install_streamed needs arch.family = qwen3_vl, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// Dense `lfm3` install write through the shared MLX checkpoint walk.
///
/// The MLX conversion already names every tensor under the canonical
/// `language_model.model.` prefix, so no header canonicalization runs
/// first. The BF16 `conv.conv.weight` `[hidden, taps, 1]` lands resident
/// unquantized, which is the layout the short-conv kernel reads
/// (channel-major, taps contiguous).
pub fn write_lfm3_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Lfm3 {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_lfm3_install_streamed needs arch.family = lfm3, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// Grafts a multi-token-prediction head onto an EXISTING `qwen3_5` DENSE
/// install's resident entries -- read back byte for byte off its own
/// `model_weights.bin` (`crate::resident_reader::read_resident_entries`) --
/// rather than re-streaming its ~15 GB trunk over the network a second time.
/// `docs/MTP_SPECULATIVE.md`'s graft step: only the head's ~239 MB crosses
/// the network here. `existing_dir`'s bytes are read once and never
/// mutated; `out_dir` is always a FRESH directory, exactly like every other
/// writer in this module.
///
/// Scoped to the dense half for the same reason `write_qwen_gdn_dense_install_streamed`
/// guards on family: the MoE half's routed experts live in `packed_experts/`,
/// entirely outside `model_weights.bin`, and this function touches only the
/// resident index -- grafting onto an MoE install would silently produce a
/// directory with no routed experts in it at all.
#[allow(clippy::too_many_arguments)]
pub fn graft_qwen_gdn_dense_mtp_head(
    existing_dir: &Path,
    out_dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    head_shards: &Gemma4Shards<'_>,
    mtp_bases: &[&str],
    quant: &Gemma4Quant,
    mut progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnDense {
        return Err(Box::new(Gemma4Error::Config(format!(
            "graft_qwen_gdn_dense_mtp_head needs arch.family = qwen35, got {}",
            arch.family.as_str()
        ))));
    }
    let mut entries =
        crate::resident_reader::read_resident_entries(existing_dir).map_err(Gemma4Error::Config)?;
    progress(&format!(
        "reused {} resident tensors from {}",
        entries.len(),
        existing_dir.display()
    ));
    if entries
        .iter()
        .any(|e| resident_entry_name(e).starts_with(MTP_PREFIX))
    {
        return Err(Box::new(Gemma4Error::Config(format!(
            "{} already carries an MTP head; nothing to graft",
            existing_dir.display()
        ))));
    }

    let head = mtp::read_mtp_entries(head_shards, mtp_bases)?;
    progress(&format!(
        "ingested a {}-tensor multi-token-prediction head",
        head.entries.len()
    ));
    entries.extend(head.entries);
    progress(&format!(
        "{} resident tensors ready to stream to disk",
        entries.len()
    ));

    // Same shape as the `plan.routed.is_empty()` arm above: a dense install
    // still needs its quant block declared, which is why this goes through
    // the streaming writer at zero layers rather than through
    // `write_gturbo_install_with_resident_index`.
    let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(out_dir, 0, 0)?;
    writer.set_quant(manifest_quant_for(quant, arch.family, false));
    writer.finish_streaming(arch, model_id, |w| {
        crate::resident_writer::write_resident_weights_bin_mixed(&entries, w)
    })?;
    progress("install written (reused trunk, no routed experts)");
    Ok(())
}

/// Writes a vision-tower SIDECAR install (vision memory sidecar, part A1):
/// `<alias>.gturbo-vision/`, carrying only the tower's bytes -- no text
/// trunk, no routed experts, `numLayers: 0`. `read` is a tower already
/// ingested by [`vision::read_vision_entries`] (the sidecar's tensor names
/// are the SAME `vision_tower.*`-prefixed ones a combined install reads, so
/// nothing about that function changes for this caller); this is the disk
/// SEQUENCE alone, in the order `build_manifest_json` requires: the packed
/// blocks first, because it hashes `packed_vision/` by reading the file back
/// off disk, then the resident nine, then the manifest itself.
///
/// `record` is the caller's [`model_io::SidecarRecord`] (provenance and the
/// declared trunk pairing) -- built by the caller, because this function has
/// no way to know which repository, revision or source prefix the tower came
/// from. It is written LAST, once every file the manifest's hashes depend on
/// is already on disk, though nothing here reads it back.
///
/// Fetching `preprocessor_config.json` into `out_dir` is NOT this function's
/// job (that is catalog ingest, a later part of this feature): a caller that
/// wants a directory [`model_io::load_vision_sidecar`] can open has to drop
/// that file in alongside these before anything reads the sidecar back.
pub fn write_vision_sidecar(
    out_dir: &Path,
    family: ModelFamily,
    vision: &model_io::VisionConfig,
    model_id: &str,
    read: &VisionRead,
    record: model_io::SidecarRecord,
) -> Result<(), Box<dyn std::error::Error>> {
    if !vision.is_active() {
        return Err(Box::new(Gemma4Error::Config(
            "write_vision_sidecar needs an active VisionConfig; VisionConfig::NONE is not a \
             tower to write a sidecar for"
                .to_string(),
        )));
    }
    crate::gturbo_writer::write_packed_vision(
        out_dir,
        &read.blocks,
        read.block_stride,
        vision.depth as usize,
    )?;

    let arch = model_io::sidecar_arch(family, vision.out_hidden_size, vision);
    let writer = crate::gturbo_writer::StreamingGturboWriter::new(out_dir, 0, 0)?;
    writer.finish_streaming(&arch, model_id, |w| {
        crate::resident_writer::write_resident_weights_bin_mixed(&read.entries, w)
    })?;

    record.write(out_dir)?;
    Ok(())
}

fn resident_entry_name(spec: &crate::resident_writer::ResidentEntrySpec) -> &str {
    use crate::resident_writer::ResidentEntrySpec::*;
    match spec {
        Int4(t) | Int8(t) | Int1(t) | Int2(t) | Lamq(t) => &t.name,
        Raw(r) => &r.name,
    }
}

/// The `muse_glimmer` install writer: the same family guard in front of
/// [`write_gemma4_install`].
///
/// Nothing about this walk is family-specific beyond the guard and the
/// routed marker, which is the point -- `muse_glimmer`'s TEN differences
/// from the other families are all in the DECODE FLOW, and none of them is
/// in how its tensors are named, classified or packed. It is dense, so
/// `classify_for_family`'s marker never fires and the install carries zero
/// packed-expert files.
///
/// The multimodal tensors (`vision_tower.`, `vision_adapter.`,
/// `vision_projection.`) are dropped by `classify_for_family`; this port
/// ingests the text tower only.
pub fn write_muse_glimmer_install(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    header: &SafetensorsHeader,
    source: &dyn RangeSource,
    quant: &Gemma4Quant,
) -> Result<Gemma4RepackOutput, Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::MuseGlimmer {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_muse_glimmer_install needs arch.family = museGlimmer, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install(dir, arch, model_id, header, source, quant)
}

/// [`write_muse_glimmer_install`] for the real 19.4 GB checkpoint.
///
/// As with the dense `qwen3_5` sibling there are no expert layers to stream,
/// so what this buys is the `progress` callback. Unlike that one, the
/// narrowing report it carries is expected to be EMPTY: every unquantized
/// tensor in this checkpoint is already BF16 (read off the shard headers,
/// not assumed), so `narrow_raw_to_bf16` has nothing lossy to do. A nonzero
/// count here means the publisher changed the companion dtype, which is
/// worth noticing rather than absorbing.
pub fn write_muse_glimmer_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::MuseGlimmer {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_muse_glimmer_install_streamed needs arch.family = museGlimmer, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// [`write_qwen_gdn_moe_install`] for a real multi-GB checkpoint: the same family
/// guard in front of [`write_gemma4_install_streamed`].
pub fn write_qwen_gdn_moe_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::QwenGdnMoe {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen_gdn_moe_install_streamed needs arch.family = qwen36, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}

/// `qwen4_exp` for a real multi-GB checkpoint: the same family guard in
/// front of [`write_gemma4_install_streamed`], which already carries the
/// n-gram table's own streamed read-then-write arm internally
/// (`ngram.rs`'s `write_ngram_table`, called from both writers) -- so this
/// wrapper needs nothing beyond the guard every other family's has.
pub fn write_qwen4_exp_install_streamed(
    dir: &Path,
    arch: &ArchConfig,
    model_id: &str,
    shards: &Gemma4Shards<'_>,
    quant: &Gemma4Quant,
    progress: impl FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if arch.family != ModelFamily::Qwen4Exp {
        return Err(Box::new(Gemma4Error::Config(format!(
            "write_qwen4_exp_install_streamed needs arch.family = qwen4exp, got {}",
            arch.family.as_str()
        ))));
    }
    write_gemma4_install_streamed(dir, arch, model_id, shards, quant, progress)
}
