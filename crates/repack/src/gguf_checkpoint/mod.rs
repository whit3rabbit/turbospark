//! The GGUF repack walk: a GGUF file in, a `.gturbo` install out.

mod conventions;
mod defuse;
mod manifest;
mod mtp_graft;
mod muse_qk_norms;
mod ngram;
mod plan;
mod resume;
mod rope_freqs;
mod sizing;
mod speculation;
mod transcode;
pub use sizing::{minimax_gguf_sizing, MiniMaxSizing};
mod types;

pub use conventions::gguf_v_head_block_split;
pub use manifest::gguf_manifest_quant;
pub use mtp_graft::{
    graft_qwen4exp_mtp_head, graft_qwen4exp_mtp_head_from, qwen4exp_mtp_head_stride,
    FileRangeSource, GraftedTensor, MtpGraftReport,
};
pub use muse_qk_norms::constant_vector as muse_qk_norm_is_constant;
pub use resume::ResumeProvenance;
pub use rope_freqs::zero_tail_pattern as lfm3_rope_freqs_are_zero_tail;
pub use speculation::{gguf_speculation, GgufSpeculation};
pub use transcode::{
    gdn_out_proj_needs_q8_0_requant, gemma3_tensor_is_transcoded, qwen4exp_tensor_is_transcoded,
};
pub use types::{dtype_tag_for_ggml_type, GgufRepackError, GgufRepackOutput, FUSED_GATE_FIRST};

use std::path::Path;

use model_io::{ArchConfig, ModelFamily};

use crate::gguf_config::arch_from_gguf;
use crate::gguf_header::GgufHeader;
use crate::ranged_download::RangeSource;

/// The install walk's header-only refusals: the merged-weight split, the
/// arch derivation, the per-tensor name pass and the loader's check of the
/// manifest this file would get, run exactly as the streamed install runs
/// them, with no tensor bytes read. The catalog probe calls this so it cannot
/// print RUNNABLE for a file the install refuses. Value checks (`rope_freqs`,
/// the Muse q/k norms) need bytes and stay with the walk.
pub fn gguf_plan_refusal(header: &GgufHeader) -> Result<(), GgufRepackError> {
    let header = &*defuse::split_merged_weights(header)?;
    let arch = arch_from_gguf(header)?;
    let plan = plan::classify(header, arch.family, arch.num_layers as usize)?;
    check_manifest_quant(header, &plan)
}

/// The written install is refused at load when a quant slot has no kernel,
/// and the slots come from the header alone.
fn check_manifest_quant(header: &GgufHeader, plan: &plan::Plan<'_>) -> Result<(), GgufRepackError> {
    model_io::check_manifest_quant(manifest::gguf_manifest_quant(header, plan))
        .map_err(GgufRepackError::Manifest)
}

/// Plan a whole GGUF repack in memory. Fine for a fixture; use
/// [`write_gguf_install_streamed`] for a real multi-GB checkpoint.
pub fn orchestrate_gguf_checkpoint(
    header: &GgufHeader,
    source: &dyn RangeSource,
) -> Result<GgufRepackOutput, GgufRepackError> {
    let header = &*defuse::split_merged_weights(header)?;
    let mut arch = arch_from_gguf(header)?;
    if arch.family == ModelFamily::DeepseekV4Flash {
        return Err(GgufRepackError::UnsupportedFamily {
            family: arch.family.as_str(),
        });
    }
    let plan = plan::classify(header, arch.family, arch.num_layers as usize)?;
    rope_freqs::verify_plan(header, source, &arch, &plan)?;
    arch.rope_freq_factors = rope_freqs::llama_factors(header, source, &arch, &plan)?;
    muse_qk_norms::verify_plan(header, source, &arch, &plan)?;
    let stride = plan::expert_stride(header, &arch, &plan)?;
    let (resident, lossy_narrowing) =
        transcode::resident_entries(header, source, &arch, &plan.resident)?;

    let mut layers = Vec::with_capacity(plan.routed.len());
    for layer in plan.routed.keys().copied() {
        layers.push(plan::plan_one_layer(header, source, &arch, &plan, layer)?.0);
    }
    let mtp_layer = plan::plan_mtp_layer(header, source, &arch, &plan, arch.num_layers as usize)?;

    Ok(GgufRepackOutput {
        arch,
        resident,
        layers,
        expert_stride: stride,
        ignored: plan.ignored,
        lossy_narrowing,
        mtp_layer,
    })
}

/// Streamed install write: the stride comes from the header alone, the
/// resident set is read and written first, then one layer at a time, so a
/// 27 GB checkpoint never has to be materialized locally.
///
/// This form carries no source identity, so it never adopts leftover expert
/// layers; use [`write_gguf_install_streamed_resumable`] to resume.
pub fn write_gguf_install_streamed(
    dir: &Path,
    header: &GgufHeader,
    source: &dyn RangeSource,
    model_id: &str,
    progress: impl FnMut(&str),
) -> Result<ArchConfig, GgufRepackError> {
    write_gguf_install_streamed_resumable(dir, header, source, model_id, None, progress)
}

/// [`write_gguf_install_streamed`] with resume provenance. Leftover expert
/// layers are adopted only when `provenance` is `Some` and equals the record
/// stored by the walk that wrote them; otherwise they are deleted.
pub fn write_gguf_install_streamed_resumable(
    dir: &Path,
    header: &GgufHeader,
    source: &dyn RangeSource,
    model_id: &str,
    provenance: Option<&ResumeProvenance>,
    mut progress: impl FnMut(&str),
) -> Result<ArchConfig, GgufRepackError> {
    // Before anything reads tensor names: `qwen4exp` files converted after
    // llama.cpp #32102 carry merged weights (`defuse.rs`).
    let header = &*defuse::split_merged_weights(header)?;
    let mut arch = arch_from_gguf(header)?;
    if arch.family == ModelFamily::DeepseekV4Flash {
        return Err(GgufRepackError::UnsupportedFamily {
            family: arch.family.as_str(),
        });
    }
    let plan = plan::classify(header, arch.family, arch.num_layers as usize)?;
    check_manifest_quant(header, &plan)?;
    // Before the first byte reaches disk: a vector that is not the exact
    // zero-tail pattern refuses the whole install.
    rope_freqs::verify_plan(header, source, &arch, &plan)?;
    arch.rope_freq_factors = rope_freqs::llama_factors(header, source, &arch, &plan)?;
    muse_qk_norms::verify_plan(header, source, &arch, &plan)?;
    let stride = plan::expert_stride(header, &arch, &plan)?;
    progress(&format!(
        "classified {} resident tensors, {} routed layers, expert stride {stride}",
        plan.resident.len(),
        plan.routed.len()
    ));
    for note in &plan.ignored {
        progress(&format!("ignored {note}"));
    }

    let (resident, lossy) = transcode::resident_entries(header, source, &arch, &plan.resident)?;
    for (name, count) in &lossy {
        progress(&format!(
            "WARNING {name}: {count} values lost precision converting to BF16"
        ));
    }
    // `resident` is kept alive (not built into a `Vec<u8>` here) so
    // `finish_streaming` below can write its specs' bytes straight to
    // `model_weights.bin` rather than through a second, then a third, full
    // copy of the resident region -- see `resident_writer`'s module doc.
    progress(&format!(
        "{} resident tensors ready to stream to disk",
        resident.len()
    ));

    if let Some(tensor) = plan.ngram {
        ngram::write_gguf_ngram_table(dir, header, source, &arch, tensor, &mut progress)?;
    } else if arch.family == ModelFamily::Qwen4Exp && arch.ple.ngram_size > 0 {
        return Err(GgufRepackError::MissingTensor {
            name: "per_layer_token_embd.weight".to_string(),
        });
    }

    if plan.routed.is_empty() {
        // A DENSE INSTALL STILL NEEDS ITS QUANT BLOCK (ROADMAP M4), which is
        // why this goes through the streaming writer at zero layers rather
        // than through `write_gturbo_install_with_resident_index` -- that one
        // has no way to carry one, and writes `"quant": null`.
        //
        // The two produce an identical `layout.json` (stride 0, no layers),
        // so nothing else changes. What changes is that a dense checkpoint
        // whose (num_layers, hidden_size) happens to match a shipped baseline
        // is held to `is_production_arch`'s rule and needs the block to load
        // at all: Mistral 7B is 32 layers of 4096, which is Mixtral 8x7B's,
        // and it failed at `load_manifest` with `manifest.quant is required`.
        let mut writer = crate::gturbo_writer::StreamingGturboWriter::new(dir, 0, 0)?;
        writer.set_quant(manifest::gguf_manifest_quant(header, &plan));
        writer.finish_streaming(&arch, model_id, |w| {
            crate::resident_writer::write_resident_weights_bin_mixed(&resident, w)
        })?;
        progress("install written (no routed experts)");
        return Ok(arch);
    }

    let mut writer =
        crate::gturbo_writer::StreamingGturboWriter::new(dir, stride, arch.num_experts as usize)?;
    writer.set_quant(manifest::gguf_manifest_quant(header, &plan));
    // RESUME (ROADMAP Phase M2). A 26 GB walk that restarts from layer 0
    // after any transport failure is a real fragility rather than a
    // theoretical one: it cost three 35-minute runs on one checkpoint. A
    // layer file already on disk AT THE SIZE THIS WALK WOULD WRITE is
    // adopted, which needs no network read -- the layout entry is a function
    // of the header, not of the bytes.
    //
    // Deliberately keyed on the expected size and not on mere existence: a
    // truncated leftover, or one from a walk with a different stride, is
    // refused by `adopt_layer` rather than silently believed.
    // THE BLOB FILES ARE NUMBERED BY POSITION, NOT BY CHECKPOINT LAYER.
    // `packed_experts/layout.json`'s entries must appear in order 0..N with
    // no gaps (`PackedExpertsLayout` indexes `layers[layer]` BY POSITION),
    // so the i-th routed layer writes `layer_{i:02}.bin` and carries layout
    // entry `layer: i`. Every family before `deepseek2` routed ALL of its
    // layers, so position and checkpoint index coincided and the
    // distinction was invisible; a dense lead breaks it, because
    // `deepseek2`'s routed layers are `lead..num_layers` and its blob
    // position 0 IS checkpoint layer 1, and `nemotron_h`'s are spread through
    // the trunk. The runtime maps back with the same `routed_layers`.
    let routed_layers = arch.routed_layers();
    if routed_layers.len() != plan.routed.len() {
        return Err(GgufRepackError::ShapeMismatch {
            tensor: "routed experts".to_string(),
            detail: format!(
                "{} layers carry them, the layer graph has {}",
                plan.routed.len(),
                routed_layers.len()
            ),
        });
    }
    // Size alone cannot tell two sources apart (a re-upload or another
    // fine-tune at the same quant has identical shapes), so adoption also
    // needs a matching provenance record. See `resume`.
    let had_leftovers = dir.join("packed_experts").join("layer_00.bin").exists();
    let may_adopt =
        resume::prepare(dir, provenance).map_err(|e| GgufRepackError::ShapeMismatch {
            tensor: "packed_experts".to_string(),
            detail: format!("preparing resume state: {e}"),
        })?;
    if !may_adopt && had_leftovers {
        progress("no matching resume record; any leftover expert layers were discarded");
    }
    for (seq, layer) in plan.routed.keys().copied().enumerate() {
        if layer != routed_layers[seq] {
            return Err(GgufRepackError::ShapeMismatch {
                tensor: format!("blk.{layer}"),
                detail: format!(
                    "carries routed experts where the layer graph has them on layer {}",
                    routed_layers[seq]
                ),
            });
        }
        let expected = plan::layer_file_bytes(header, &arch, &plan, layer, stride)?;
        let layer_path = dir
            .join("packed_experts")
            .join(format!("layer_{seq:02}.bin"));
        let on_disk = std::fs::metadata(&layer_path).map(|m| m.len()).ok();
        if may_adopt && on_disk == Some(expected) {
            let (mut blobs, _) = plan::plan_one_layer_shape(header, &arch, &plan, layer)?;
            blobs.layer = seq;
            writer.adopt_layer(&blobs)?;
            progress(&format!(
                "layer {layer} adopted ({expected} bytes already on disk)"
            ));
            continue;
        }
        let (mut blobs, used) = plan::plan_one_layer(header, source, &arch, &plan, layer)?;
        blobs.layer = seq;
        writer.write_layer(&blobs)?;
        progress(&format!(
            "layer {layer} written ({} experts, {used} bytes/expert)",
            blobs.experts.len()
        ));
    }
    // The `qwen4exp` head's experts go to `layer_<num_layers>.bin` under
    // `layout.json`'s `mtpLayers`, at their own stride, so the trunk's
    // `layers`, stride and slot sizing are byte-for-byte a headless
    // install's. Never adopted on resume: it is one layer, rewritten.
    if let Some((blobs, stride)) =
        plan::plan_mtp_layer(header, source, &arch, &plan, arch.num_layers as usize)?
    {
        writer.write_mtp_layer(&blobs, stride)?;
        progress(&format!(
            "multi-token-prediction head layer {} written ({} experts, stride {stride})",
            blobs.layer,
            blobs.experts.len()
        ));
    }
    writer.finish_streaming(&arch, model_id, |w| {
        crate::resident_writer::write_resident_weights_bin_mixed(&resident, w)
    })?;
    resume::finish(dir);
    progress("manifest written");
    Ok(arch)
}
