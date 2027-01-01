use std::path::Path;
use std::{fs::File, io::Read};

use model_io::{ArchConfig, ExpertCacheSlots, KvQuant, ResidentBuffer};

use crate::real_forward::{RealForwardRunner, MAX_PREFILL_CHUNK_TOKENS, PACKED_LAYOUT_MAX_BYTES};
use crate::real_forward_layout::{
    moe_offsets_from_layout, readable_resident_dtype, routed_layouts_from_layout,
    validate_routed_layouts_for_top_k, EXECUTABLE_GGUF_DTYPES, GGUF_BLOCK_DTYPES,
};
use crate::real_forward_types::{DecodeScratch, PhaseCounters, RealForwardError, ROUTED_BANKS};

/// What an open is for. Every public entry point opens [`OpenRole::Chat`];
/// only `HiddenTrunk::open` opens a [`OpenRole::HeadlessTrunk`] and only
/// `AceFlashLm::open` a [`OpenRole::MusicLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenRole {
    /// An install with its own head, producing logits.
    Chat,
    /// A trunk marked headless (`model_io::trunk_role`), producing hidden
    /// states for the model that owns it.
    HeadlessTrunk,
    /// The looped music language model (`ace_flash_loop`), its core layers
    /// running this many times per token. It writes music tokens for another
    /// model, so a chat open of its family is refused.
    MusicLoop { depth: u32 },
}

impl RealForwardRunner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_inner(
        dir: &Path,
        expecting: ArchConfig,
        max_context: usize,
        expert_cache_slots: ExpertCacheSlots,
        fp16_ring_capacity_override: Option<usize>,
        speculation: crate::families::qwen::DraftPolicies,
        steering: crate::steering::SteeringPolicy,
        session_slots: usize,
        kv_quant: KvQuant,
        residency: model_io::ExpertResidency,
    ) -> Result<Self, RealForwardError> {
        Self::open_inner_with_role(
            dir,
            expecting,
            max_context,
            expert_cache_slots,
            fp16_ring_capacity_override,
            speculation,
            steering,
            session_slots,
            kv_quant,
            residency,
            OpenRole::Chat,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_inner_with_role(
        dir: &Path,
        mut expecting: ArchConfig,
        max_context: usize,
        expert_cache_slots: ExpertCacheSlots,
        fp16_ring_capacity_override: Option<usize>,
        speculation: crate::families::qwen::DraftPolicies,
        steering: crate::steering::SteeringPolicy,
        session_slots: usize,
        kv_quant: KvQuant,
        residency: model_io::ExpertResidency,
        role: OpenRole,
    ) -> Result<Self, RealForwardError> {
        let open_started = std::time::Instant::now();
        let phase_started = open_started;
        let mut startup_stats = crate::startup::StartupStats::default();
        // A vision sidecar directory (vision memory sidecar, Part A2) is not
        // a model install -- it declares `numLayers: 0` and has no trunk
        // tensors at all, so letting it fall through to the checks below
        // would fail deep inside family-state construction with a
        // `MissingTensor` error naming some trunk tensor, which reads as a
        // corrupted install rather than as "wrong kind of directory". Caught
        // first, before anything else here even looks at `dir`.
        if model_io::is_sidecar_dir(dir) {
            return Err(RealForwardError::Unsupported(format!(
                "{} is a vision sidecar directory, not a model install; open the trunk install \
                 and call RealForwardRunner::attach_vision_sidecar instead",
                dir.display()
            )));
        }
        // A headless trunk has no LM head: a chat open would fail late on a
        // missing tensor, or, on a build that ignored the marker and met a
        // tied manifest, decode with the embedding table as its head. Refused
        // here, by name, on the marker's presence alone (a corrupt marker
        // still refuses).
        let headless = role == OpenRole::HeadlessTrunk;
        if !headless && model_io::trunk_role::has_marker(dir) {
            return Err(RealForwardError::Unsupported(format!(
                "{} is a headless trunk ({}): it has no LM head and is driven by the model \
                 that owns it, so it cannot be opened as a chat model",
                dir.display(),
                model_io::trunk_role::TRUNK_ROLE_FILE
            )));
        }
        if headless {
            model_io::trunk_role::read(dir).map_err(RealForwardError::Model)?;
            if expecting.family != model_io::ModelFamily::QwenGdnMoe
                || expecting.tie_word_embeddings
            {
                return Err(RealForwardError::Unsupported(format!(
                    "a headless trunk must be an untied {} trunk, got {} (tied {})",
                    model_io::ModelFamily::QwenGdnMoe.as_str(),
                    expecting.family.as_str(),
                    expecting.tie_word_embeddings
                )));
            }
        }
        let loop_depth = match role {
            OpenRole::MusicLoop { depth } => Some(depth),
            OpenRole::Chat | OpenRole::HeadlessTrunk => None,
        };
        if loop_depth.is_some() != (expecting.family == model_io::ModelFamily::AceFlashLoop) {
            return Err(RealForwardError::Unsupported(format!(
                "{} holds a {} model: an ace_flash_loop install writes music tokens for ACE \
                 Music V1 Flash and opens through runtime::ace_flash_lm alone",
                dir.display(),
                expecting.family.as_str()
            )));
        }
        if expert_cache_slots == ExpertCacheSlots::Fixed(0) {
            return Err(RealForwardError::Unsupported(
                "expert_cache_slots must be positive".to_string(),
            ));
        }
        crate::real_forward_init::validate_arch_config(&expecting)?;
        if let Some(reason) =
            crate::real_forward_init::kv_quant_unsupported_reason(&expecting, kv_quant)
        {
            return Err(RealForwardError::Unsupported(reason));
        }

        let manifest = model_io::load_manifest(dir, &expecting, model_io::DEFAULT_MAX_BYTES)
            .map_err(RealForwardError::Model)?;
        // Bound the read by the validated manifest entry. `take` keeps a file
        // replacement or a lying local artifact from turning this into an
        // unbounded allocation between metadata validation and the read.
        let hadamard_signs = match &manifest.hadamard {
            Some(_) => {
                let expected_bytes = manifest.files["hadamard.bin"].size;
                let mut bytes = Vec::new();
                File::open(dir.join("hadamard.bin"))
                    .and_then(|file| {
                        file.take(expected_bytes.saturating_add(1)).read_to_end(&mut bytes)
                    })
                    .map_err(|e| {
                        RealForwardError::Unsupported(format!(
                            "{} declares a hadamard section but its hadamard.bin could not be read: {e}",
                            dir.display()
                        ))
                    })?;
                if bytes.len() as u64 != expected_bytes {
                    return Err(RealForwardError::Unsupported(format!(
                        "{} declares hadamard.bin as {expected_bytes} bytes but the file is {} bytes",
                        dir.display(),
                        bytes.len()
                    )));
                }
                Some(bytes)
            }
            None => None,
        };
        // The section is consumed by the qwen flow's state build alone. A
        // folded checkpoint of any OTHER family would open here with its
        // transforms silently skipped -- fluent wrong output, the failure
        // mode this port refuses wherever a family boundary is crossed.
        if manifest.hadamard.is_some()
            && !matches!(
                expecting.family,
                model_io::ModelFamily::QwenGdnMoe | model_io::ModelFamily::QwenGdnDense
            )
        {
            return Err(RealForwardError::Unsupported(format!(
                "install {} carries a hadamard section for the {:?} family, whose flow has \
                 no folded-weight support",
                dir.display(),
                expecting.family
            )));
        }
        let mut index = model_io::load_resident_index(&dir.join("model_weights.bin"))
            .map_err(RealForwardError::Model)?;

        if let Some(entry) = index
            .entries
            .values()
            .filter(|e| {
                GGUF_BLOCK_DTYPES.contains(&e.dtype) && !EXECUTABLE_GGUF_DTYPES.contains(&e.dtype)
            })
            .min_by_key(|e| &e.name)
        {
            // The message names the RESIDENT question, not a global one: a
            // type can have routed kernels and no GEMV (MXFP4 does), so
            // "has no kernel in this port" was about to become false while
            // the refusal stayed correct.
            return Err(RealForwardError::Unsupported(format!(
                "tensor {} carries GGUF block dtype {}, which has no RESIDENT kernel in this \
                 port (ROADMAP Phase G Stage 2; resident-executable tags: {:?})",
                entry.name, entry.dtype, EXECUTABLE_GGUF_DTYPES
            )));
        }
        // The same question for every OTHER tag, and the one that catches the
        // quiet half. The check above only looks at tags the writer calls
        // GGUF blocks; an unquantized tensor written FP16 (tag 2) or FP32
        // (tag 3) passes it and is then decoded as BF16 off its byte size,
        // because that is what every unquantized reader here does. FP16 is
        // the same width, so nothing fails and the values are wrong by up to
        // 2^112 -- fluent garbage from an install that opened cleanly.
        //
        // It takes the NAME as well as the tag since ROADMAP M-V3: the vision
        // tower is FP16 by design and its tensors are read by nothing on the
        // text path, so tag 2 is honoured under `vision.` and refused
        // everywhere else. `readable_resident_dtype`'s own doc has the
        // argument for why the exception is scoped rather than granted.
        if let Some(entry) = index
            .entries
            .values()
            .filter(|e| {
                !readable_resident_dtype(&e.name, e.dtype)
                    && !(expecting.family == model_io::ModelFamily::MiniMaxM2
                        && e.dtype == 3
                        && crate::families::llama::router::fp32_tensor(&e.name))
                    // Inkling's F32 tensors (router, its bias, every depth-mix
                    // query, the expert-free scalars) are read as F32 by name,
                    // each checked by dtype and size at build
                    // (`families/inkling2/state.rs`).
                    && !(expecting.family == model_io::ModelFamily::Inkling2Loop && e.dtype == 3)
                    // `mistral_large5`'s FP32 parameters (`router_biases`, the
                    // wide-residual logits, `A_log`, `dt_bias`), each read by
                    // name and checked at build (`families/mistral5/state.rs`).
                    && !(expecting.family == model_io::ModelFamily::MistralLarge5 && e.dtype == 3)
                    // `nemotron_h`'s FP32 router, selection bias and Mamba-2
                    // scalars, each read by name and checked at build
                    // (`families/nemotron_h/state.rs`).
                    && !(expecting.family == model_io::ModelFamily::NemotronH && e.dtype == 3)
                    // A LookAtMyQuant Inkling install: tag 36 entries and the
                    // FP16 trellis LUTs under `lamq.lut.`, each read by name
                    // and checked at build (`families/inkling2/lamq.rs`).
                    && !(expecting.family == model_io::ModelFamily::Inkling2Loop
                        && (e.dtype == 36 || (e.dtype == 2 && e.name.starts_with("lamq.lut."))))
                    // `phi3`'s LongRoPE factors are exact FP32 by design (a
                    // BF16 round would move every rotation angle), read only
                    // by `RealLlamaState::build` through `read_f32_host`.
                    && !(expecting.family == model_io::ModelFamily::Llama
                        && e.dtype == 3
                        && (e.name == "language_model.model.rope_factors_short"
                            || e.name == "language_model.model.rope_factors_long"))
            })
            .min_by_key(|e| &e.name)
        {
            return Err(RealForwardError::Unsupported(format!(
                "tensor {} carries resident dtype {}, which no reader in this crate honours; \
                 unquantized tensors must be narrowed to BF16 (tag 1) at repack time",
                entry.name, entry.dtype
            )));
        }

        // From here on the looped model is a longer plain one: a layer per
        // visit, so every buffer below is sized per visit.
        let looped = match loop_depth {
            Some(depth) => {
                let config =
                    model_io::ace_flash_loop_config::AceFlashLoopConfig::load(dir, &expecting)
                        .map_err(|e| RealForwardError::Unsupported(e.to_string()))?;
                if max_context > config.max_positions as usize {
                    return Err(RealForwardError::Unsupported(format!(
                        "a context of {max_context} is past the loop's {} starting states",
                        config.max_positions
                    )));
                }
                crate::families::qwen::expand_loop(&mut expecting, &mut index, &config, depth)?;
                Some((config, depth))
            }
            None => None,
        };

        startup_stats.manifest_index_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let mut buffer = ResidentBuffer::map(
            &dir.join("model_weights.bin"),
            index.header.index_size,
            index.header.resident_size,
        )
        .map_err(RealForwardError::Model)?;
        let int4_strips = crate::int4_strips::decide(
            &expecting,
            &index,
            &speculation,
            manifest.hadamard.is_some(),
        );
        if int4_strips.active {
            (index, buffer) = crate::int4_strips::rearrange(&index, &buffer)?;
        }
        let mut context = gpu::MetalContext::new().map_err(RealForwardError::Gpu)?;
        context.set_int4_mma8(crate::real_forward_dispatch::int4_mma8_setting().plain());
        let weights = gpu::ResidentGpuWeights::wrap(context.device(), buffer)
            .map_err(RealForwardError::Gpu)?;
        startup_stats.resident_mapping_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();

        let kv = gpu::KvCacheManager::new_with_kv_quant(
            context.device(),
            &expecting,
            max_context,
            true,
            None,
            kv_ring_chunk_tokens(&expecting),
            fp16_ring_capacity_override,
            kv_quant,
        )
        .map_err(RealForwardError::Gpu)?;
        let scratch = DecodeScratch::new(&context, &expecting, kv_quant);
        startup_stats.kv_scratch_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();

        // A DFlash2 drafter on a Qwen MoE trunk verifies through the batched
        // routed pass, which binds at most `MAX_PREFILL_EXPERT_BINDINGS`
        // cache slots and needs a slot cache at all (no mapped residency).
        // Both used to surface only at the FIRST verify, with the generation
        // already under way; they are decided here instead, before any
        // allocation: an explicit slot count above the bound is refused by
        // name, and `Auto` is capped to it.
        let dflash_verify_slots = dflash_batched_verify_opens(&expecting, &index, &speculation)
            .then_some(gpu::MAX_PREFILL_EXPERT_BINDINGS);
        if let (Some(cap), ExpertCacheSlots::Fixed(n)) = (dflash_verify_slots, expert_cache_slots) {
            if n > cap {
                return Err(RealForwardError::Unsupported(format!(
                    "the DFlash2 drafter on this MoE install verifies through the batched \
                     routed pass, which binds at most {cap} expert cache slots; {n} were \
                     asked for. Pass --expert-cache-slots {cap} or fewer, or `auto`"
                )));
            }
        }
        let dflash_residency_refusal = |residency: &str| {
            RealForwardError::Unsupported(format!(
                "the DFlash2 drafter on this MoE install verifies through the batched routed \
                 pass, which needs a slot cache, and this open resolved {residency} expert \
                 residency (it has none). Pass --expert-residency streamed, or turn the \
                 drafter off"
            ))
        };
        // Mapped asked for by name is refused here, before the streamers
        // open: otherwise a host whose working set is too small for mapped
        // gets the generic mapped-memory refusal instead of the conflict.
        if dflash_verify_slots.is_some() && crate::real_forward_init::mapped_explicitly(residency) {
            return Err(dflash_residency_refusal("mapped"));
        }
        let (
            streamers,
            slot_buffers,
            experts_layout,
            resolved_slots,
            resolved_residency,
            mapped,
            expert_slot_wiring,
        ) = crate::real_forward_init::open_expert_streamers(
            dir,
            &expecting,
            expert_cache_slots,
            residency,
            index.header.resident_size,
            PACKED_LAYOUT_MAX_BYTES,
            dflash_verify_slots,
            &mut context,
        )?;
        // Resident experts on this family are the mapped buffers plus GPU
        // routing, so they have no slot cache either. A resident verify needs
        // routes that carry the expert id (`docs/EXPERT_RESIDENCY.md`).
        if dflash_verify_slots.is_some()
            && resolved_residency != model_io::ResolvedExpertResidency::Streamed
        {
            return Err(dflash_residency_refusal(resolved_residency.as_str()));
        }

        let use_silu = expecting.hidden_activation.contains("silu");
        let (moe_offsets, routed_layouts, routed_blobs, routed_blobs_banks) = match &experts_layout
        {
            // Inkling's blobs (an outer-scale record, then NVFP4 or MXFP8
            // rows) are read by `gpu::moe_inkling2`, not the GGUF or affine
            // pairs, so its state builds its own offsets and blob buffer. So
            // does `nemotron_h`'s, for gateless blobs whose block type differs
            // by layer.
            Some(_)
                if matches!(
                    expecting.family,
                    model_io::ModelFamily::Inkling2Loop | model_io::ModelFamily::NemotronH
                ) =>
            {
                (Vec::new(), Vec::new(), None, Vec::new())
            }
            // Gateless blobs (`up`, `down`), which the generic layout reader
            // refuses for the missing `gate` plane.
            Some(layout) if expecting.family == model_io::ModelFamily::MistralLarge5 => (
                crate::families::mistral5::expert_offsets(layout, &expecting)?,
                Vec::new(),
                Some(crate::families::mistral5::routed_blobs(&mut context)?),
                Vec::new(),
            ),
            Some(layout) => {
                let offsets = moe_offsets_from_layout(layout)?;
                let layouts = routed_layouts_from_layout(layout, expecting.family)?;
                if layouts.is_empty() {
                    return Err(RealForwardError::Unsupported(
                        "packed expert layout has no routed layers".to_string(),
                    ));
                }
                validate_routed_layouts_for_top_k(&layouts, expecting.top_k_experts)?;
                let mut blob_encoders: Vec<(&'static str, &'static str)> = Vec::new();
                for layer in &layouts {
                    let encoder = layer.phase1.source_function();
                    if !blob_encoders.iter().any(|&(source, function)| {
                        (std::ptr::eq(source, encoder.0) || source == encoder.0)
                            && function == encoder.1
                    }) {
                        blob_encoders.push(encoder);
                    }
                }
                let new_routed = |context: &mut gpu::MetalContext| {
                    gpu::RoutedBlobsBuffer::new_for_encoders(context, &blob_encoders, use_silu)
                        .map_err(RealForwardError::Gpu)
                };
                let routed = new_routed(&mut context)?;
                let mut banks = Vec::with_capacity(ROUTED_BANKS - 1);
                for _ in 1..ROUTED_BANKS {
                    banks.push(new_routed(&mut context)?);
                }
                (offsets, layouts, Some(routed), banks)
            }
            None => (Vec::new(), Vec::new(), None, Vec::new()),
        };
        drop(experts_layout);
        startup_stats.expert_setup_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();

        let router_hist = crate::router_hist::RouterHistogram::from_env(
            expecting.num_layers as usize,
            expecting.num_experts.max(0) as usize,
            expecting.top_k_experts.max(0) as usize,
        );
        let ffn_hist = crate::ffn_hist::FfnActHist::from_env(&context, &expecting);
        let resid_capture = crate::resid_capture::ResidCapture::from_env(&context, &expecting);
        let mut runner = Self {
            kv_prefix: crate::kv_prefix::KvPrefix::default(),
            prefix_reuse_enabled: false,
            // Built for real AFTER the family-state block below, once it is
            // known whether this install carries GDN recurrent state: a
            // parked slot needs its own `GdnStateManager` only on that
            // family, and building it here would mean re-deriving that
            // question a second time.
            session_pool: crate::session_pool::SessionPool::empty(),
            session_slot_evicted: false,
            context,
            startup_stats,
            weights,
            index,
            arch: expecting,
            kv,
            scratch,
            slot_buffers,
            expert_cache_slots: resolved_slots,
            resolved_residency,
            expert_slot_wiring,
            int4_strips,
            streamers,
            mapped,
            moe_offsets,
            routed_blobs,
            routed_blobs_banks,
            real: None,
            real_qwen: None,
            real_mtp: None,
            real_dflash: None,
            batched_tape: None,
            // Fresh open: zeroed state, the committed boundary of position 0.
            gdn_state_clean: true,
            unsnapshotted_checkpoint_alive: false,
            unsnapshotted_checkpoint_tainted: false,
            deferred_gdn_snapshot: None,
            turn_snapshot: None,
            batched_tape_row0: None,
            pending_gdn_fold: None,
            real_llama: None,
            real_deepseek2: None,
            real_unlimited_ocr2: None,
            real_flint: None,
            real_inkling2: None,
            real_mistral5: None,
            real_nemotron_h: None,
            real_gpt_oss: None,
            real_muse: None,
            real_qwen4: None,
            phases: PhaseCounters::default(),
            shared_cb_overlap: std::env::var("TURBOSPARK_SHARED_CB").as_deref() != Ok("0"),
            routed_pipeline: std::env::var("TURBOSPARK_ROUTED_PIPELINE").as_deref() != Ok("0"),
            routed_batch_prefill: std::env::var("TURBOSPARK_ROUTED_BATCH").as_deref() == Ok("1"),
            routed_batch_prefill_auto: std::env::var_os("TURBOSPARK_ROUTED_BATCH").is_none(),
            routed_batch_overlap: std::env::var("TURBOSPARK_ROUTED_BATCH_OVERLAP").as_deref()
                == Ok("1"),
            qwen4_grouped_moe: std::env::var("TURBOSPARK_QWEN4_GROUPED_MOE").as_deref() == Ok("1"),
            qwen4_grouped_moe_auto: std::env::var_os("TURBOSPARK_QWEN4_GROUPED_MOE").is_none(),
            qwen4_prefill_mma: std::env::var("TURBOSPARK_QWEN4_PREFILL_MMA").as_deref() == Ok("1"),
            qwen4_prefill_mma_auto: std::env::var_os("TURBOSPARK_QWEN4_PREFILL_MMA").is_none(),
            qwen4_prefill_q8_mma: std::env::var("TURBOSPARK_QWEN4_PREFILL_Q8_MMA").as_deref()
                == Ok("1"),
            batched_gemv_prefill: std::env::var("TURBOSPARK_BATCHED_GEMV").as_deref() == Ok("1"),
            batched_gemv_prefill_auto: std::env::var_os("TURBOSPARK_BATCHED_GEMV").is_none(),
            prefill_steel: std::env::var("TURBOSPARK_PREFILL_STEEL").as_deref() != Ok("0"),
            mtp_batched_prime: std::env::var("TURBOSPARK_MTP_BATCHED_PRIME").as_deref() != Ok("0"),
            prefill_rows_attention: std::env::var("TURBOSPARK_PREFILL_ROWS_ATTN").as_deref()
                != Ok("0"),
            #[cfg(feature = "ane-prefill")]
            ane_prefill: crate::families::qwen::AnePrefill::from_env(),
            routed_layouts,
            router_hist,
            ffn_hist,
            resid_capture,
            prefill_chunk_is_final: true,
            trunk_readers: Default::default(),
            steering: None,
            install_dir: dir.to_path_buf(),
            vision: None,
            gemma4_vision: None,
            gemma4_unified_vision: None,
            qwen25_vision: None,
            qwen2_vision: None,
            minicpm_vision: None,
            lfm3_vision: None,
            clip_vision: None,
            muse_vision: None,
            inkling2_vision: None,
            pixtral_vision: None,
            siglip_vision: None,
            deepseek_ocr_vision: None,
            onevision_vision: None,
            internvl_vision: None,
            idefics3_vision: None,
            vision_sidecar_dir: None,
            prompt_vision: None,
            skip_head: false,
            host_embed: None,
            hidden_out: false,
            headless,
            real_spark: None,
            real_lfm3: None,
        };
        match runner.arch.family {
            // `gemma3` runs the Gemma 4 flow's dense arm, with the family-keyed
            // switches in `families/gemma4/` (no V norm, no layer scalar,
            // centered norms).
            model_io::ModelFamily::Gemma4
            | model_io::ModelFamily::Gemma3
            | model_io::ModelFamily::Gemma2 => {
                if runner
                    .index
                    .entries
                    .contains_key("language_model.model.embed_tokens.weight")
                {
                    runner.real = Some(crate::families::gemma4::RealGemmaState::build(
                        &mut runner.context,
                        &runner.weights,
                        &runner.index,
                        &runner.arch,
                    )?);
                }
            }
            // One flow for both, on the same footing `llama` and `qwen3moe`
            // share `families/llama/`'s: every BEHAVIOURAL field of
            // `qwen_gdn_dense_27b()` equals `qwen_gdn_moe_35b_a3b()`'s and every SHAPE field
            // differs, so `qwen3_5` is the DENSE half of this flow and not a
            // sixth one. `RealQwenState` carries the split, off `num_experts`.
            // `ace_flash_loop` is the dense half again, with its visits laid
            // out as layers above and a state update between them.
            model_io::ModelFamily::QwenGdnMoe
            | model_io::ModelFamily::QwenGdnDense
            | model_io::ModelFamily::AceFlashLoop => {
                let hadamard = match (&manifest.hadamard, hadamard_signs.as_deref()) {
                    (Some(section), Some(bytes)) => Some((section, bytes)),
                    (Some(_), None) | (None, Some(_)) => unreachable!(
                        "hadamard.bin is read exactly when the manifest declares the section"
                    ),
                    (None, None) => None,
                };
                runner.real_qwen = Some(crate::families::qwen::RealQwenState::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                    hadamard,
                    headless,
                )?);
                if let Some((config, depth)) = looped.as_ref() {
                    let state = crate::families::qwen::LoopState::build(
                        &mut runner.context,
                        &runner.weights,
                        &runner.index,
                        &runner.arch,
                        config,
                        *depth,
                    )?;
                    runner
                        .real_qwen
                        .as_mut()
                        .expect("real Qwen state built above")
                        .looped = Some(state);
                }
                // Resident experts on this family: the mapped layer buffers
                // the residency open made, plus decode routing on the GPU.
                if runner.resolved_residency == model_io::ResolvedExpertResidency::Resident {
                    let routing = crate::families::qwen::QwenGpuRouting::build(
                        &runner.context,
                        &runner.mapped,
                        &runner.routed_layouts,
                        runner.routed_blobs.as_ref(),
                        runner.arch.num_layers as usize,
                        runner.arch.num_experts as usize,
                        runner.arch.top_k_experts as usize,
                    )?;
                    runner
                        .real_qwen
                        .as_mut()
                        .expect("real Qwen state built above")
                        .gpu_routing = Some(routing);
                }
                // The speculative drafter, and it builds NOTHING unless a
                // depth was asked for -- so an install that has a head is
                // byte-identical and footprint-identical to one that does
                // not until someone turns drafting on
                // (`docs/MTP_SPECULATIVE.md`, step 2).
                // The GDN shape comes from the state built immediately above:
                // step 4's batched scratch needs the recurrent widths, and
                // deriving them a second time here would be a second place
                // for them to be wrong.
                let gdn_shape = runner
                    .real_qwen
                    .as_ref()
                    .expect("real Qwen state built above")
                    .shape;
                // AT MOST ONE DRAFTER IS EVER OPEN, and this is where that
                // is decided rather than assumed. A round drafts with one
                // model: `drafts_block_passes` and the priming/rewind pair
                // answer for the DFlash2 drafter while `produce_batched`
                // takes the MTP head's scratch, so a runner holding both
                // verifies a block of 9 against a scratch sized 3 and dies
                // mid-generation. Two explicit asks is a CALLER error and
                // is named as one; one explicit ask beats a bare `Auto`,
                // which is what the walk's ability to ingest both drafters
                // into a single install makes reachable with no env var
                // set at all (`open_with_slot_policy`, hence the server
                // and the FFI).
                use crate::families::qwen::{DflashDraftPolicy, MtpDraftPolicy};
                let (mtp_policy, dflash_policy) = match (speculation.mtp, speculation.dflash) {
                    (
                        MtpDraftPolicy::Fixed(_),
                        DflashDraftPolicy::Fixed(_) | DflashDraftPolicy::Dflash2(_),
                    ) => {
                        return Err(RealForwardError::Unsupported(
                            "both the multi-token-prediction head and the DFlash2 drafter \
                                 were asked for by name; a speculative round drafts with ONE \
                                 model, so name exactly one (TURBOSPARK_MTP_DRAFT or \
                                 TURBOSPARK_DFLASH_DRAFT; --speculative-drafter on the CLI)"
                                .to_string(),
                        ))
                    }
                    (mtp @ MtpDraftPolicy::Fixed(_), _) => (mtp, DflashDraftPolicy::Off),
                    (mtp, dflash) => (mtp, dflash),
                };
                // Under `--kv-bits` no round can verify, so `Auto` builds
                // nothing. A depth asked for by name still opens, and
                // `speculation_blocker` refuses it with the reason.
                let blocked = runner.qwen_kv_bits_speculation_blocker().is_some();
                let mtp_policy = match mtp_policy {
                    MtpDraftPolicy::Auto if blocked => MtpDraftPolicy::Off,
                    policy => policy,
                };
                let dflash_policy = match dflash_policy {
                    DflashDraftPolicy::Auto if blocked => DflashDraftPolicy::Off,
                    policy => policy,
                };
                // The SECOND drafter, same doctrine: builds nothing unless
                // asked for at open, so an install that carries one is
                // byte- and footprint-identical to one that does not until
                // a caller turns it on (`docs/DFLASH2.md`). Built FIRST so
                // the head can yield to it when neither was named.
                runner.real_dflash = crate::families::qwen::DflashState::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                    &runner.install_dir,
                    max_context,
                    dflash_policy,
                    Some(gdn_shape),
                )?;
                let mtp_policy = if runner.real_dflash.is_some() {
                    MtpDraftPolicy::Off
                } else {
                    mtp_policy
                };
                runner.real_mtp = crate::families::qwen::MtpState::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                    max_context,
                    mtp_policy,
                    gdn_shape,
                )?;
                // A folded trunk's drafter would need its OWN transforms at
                // every drafter weight input, and no folded drafter artifact
                // exists to wire against (every prism conversion drops
                // `mtp.*`, so the real checkpoints this contract covers have
                // no head at all). Refusing the combination names the gap
                // instead of verifying against untransformed drafter weights.
                if runner
                    .real_qwen
                    .as_ref()
                    .expect("built above")
                    .hadamard
                    .is_some()
                    && (runner.real_mtp.is_some() || runner.real_dflash.is_some())
                {
                    return Err(RealForwardError::Unsupported(
                        "a hadamard-folded install cannot serve a speculative drafter: the \
                         drafter's own weight inputs would need the same transforms, and no \
                         folded drafter artifact exists (every prism conversion drops mtp.*)"
                            .to_string(),
                    ));
                }
            }
            // One flow for all three: `qwen3moe` is the same layer graph
            // with per-head q/k norms, and dense `qwen3` is that SAME
            // attention switch combined with `Llama`'s own dense-FFN switch
            // (`num_experts == 0`). `RealLlamaState` carries both switches
            // already; `qwen3` is simply the first checkpoint to exercise
            // them together (`docs/QWEN3_PHASE0.md`).
            //
            // `qwen3_vl` joins as the THIRD on this flow: it is `qwen3`'s
            // exact switch combination (per-head q/k norms, dense FFN) plus
            // TIED embeddings and a 128 head dim independent of the hidden
            // width -- shapes, not behaviour. Facts:
            // `docs/QWEN3VL_PHASE0.md`.
            model_io::ModelFamily::Llama
            | model_io::ModelFamily::Qwen3Moe
            | model_io::ModelFamily::Qwen3Dense
            | model_io::ModelFamily::Qwen2Dense
            | model_io::ModelFamily::MiniMaxM2
            | model_io::ModelFamily::Qwen3Vl => {
                runner.real_llama = Some(crate::families::llama::RealLlamaState::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                    max_context,
                )?);
            }
            model_io::ModelFamily::DeepseekV4Flash => {
                return Err(RealForwardError::Unsupported(
                    "the DeepSeek-V4-Flash family has no decode flow yet".to_string(),
                ));
            }
            // Its own flow (`families/mistral5/`): three residual streams,
            // gated DeltaProduct, NoPE attention with a key indexer, and
            // latent experts are each inside the layer.
            model_io::ModelFamily::MistralLarge5 => {
                runner.real_mistral5 = Some(crate::families::mistral5::RealMistral5State::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                    max_context,
                )?);
                runner.mistral5_open_mtp_head(
                    dir,
                    max_context,
                    speculation.mtp,
                    PACKED_LAYOUT_MAX_BYTES,
                )?;
            }
            // Its own flow (`families/nemotron_h/`): one mixer a layer, which
            // is Mamba-2, NoPE attention, or a gateless MoE.
            model_io::ModelFamily::NemotronH => {
                runner.real_nemotron_h =
                    Some(crate::families::nemotron_h::RealNemotronHState::build(
                        &mut runner.context,
                        &runner.weights,
                        &runner.index,
                        &runner.arch,
                        &runner.install_dir,
                        runner.expert_cache_slots,
                    )?);
            }
            // Its own flow (`families/inkling2/`): 48 layer applications per
            // token over 24 physical layers, so it owns its KV and conv state
            // per cache slot and uses the shared manager for the position.
            model_io::ModelFamily::Inkling2Loop => {
                let full_layer = runner
                    .arch
                    .full_attention_layer_mask
                    .iter()
                    .position(|&m| m == 1)
                    .unwrap_or(0);
                let max_ctx = runner.kv.capacity(full_layer);
                runner.real_inkling2 = Some(crate::families::inkling2::RealInkling2State::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                    &runner.install_dir,
                    max_ctx,
                    runner.resolved_residency == model_io::ResolvedExpertResidency::Resident,
                )?);
                // A block drafter builds only when a caller NAMED it (a
                // fixed block); `Auto` never opens it, so a plain open is
                // byte- and footprint-identical with or without a drafter
                // directory beside the install.
                use crate::families::qwen::DflashDraftPolicy::{Dflash2, Fixed};
                match speculation.dflash {
                    Fixed(block) => runner.inkling2_open_dspark(block, false)?,
                    Dflash2(block) => runner.inkling2_open_dspark(block, true)?,
                    _ => {}
                }
                // Map the resident buffers in the background (no wait): the
                // first pass otherwise stalls 1 to 3 s on it.
                runner.inkling2_prewarm()?;
                // Opt-in: keep them mapped while idle (KERN-05 Step 3).
                runner.inkling2_start_keep_warm()?;
            }
            // Its own flow: short-conv layers, zero-tail per-class rope and
            // sandwich norms are each inside the layer, and a neighbour's flow
            // would decode fluently and wrongly (`docs/LFM3_PHASE0.md`).
            model_io::ModelFamily::Lfm3 => {
                runner.real_lfm3 = Some(crate::families::lfm3::RealLfm3State::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                )?);
            }
            // Its own flow: sinks, NoPE by layer mask, per-head QK norm, a
            // sigmoid router, an ungated shared expert and a dense lead are
            // each inside the layer, so a neighbour's flow would decode
            // fluently and wrongly. `docs/FLINT_PHASE0.md`.
            model_io::ModelFamily::Flint => {
                runner.real_flint = Some(crate::families::flint::RealFlintState::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                )?);
            }
            // Its own flow: DASH routing and page2d angles are host state read
            // inside the attention half, which no neighbour's flow has.
            model_io::ModelFamily::UnlimitedOcr2 => {
                runner.real_unlimited_ocr2 = Some(
                    crate::families::unlimited_ocr2::RealUnlimitedOcr2State::build(
                        &mut runner.context,
                        &runner.weights,
                        &runner.index,
                        &runner.arch,
                        dir,
                    )?,
                );
            }
            model_io::ModelFamily::Deepseek2 => {
                runner.real_deepseek2 =
                    Some(crate::families::deepseek2::RealDeepseek2State::build(
                        &mut runner.context,
                        &runner.index,
                        &runner.arch,
                    )?);
            }
            // Refused BY NAME even though `validate_arch_config` already
            // stops it a few lines up (its mask-2 layers are not on the
            // qwen36/qwen35 allowlist), because that check's message names
            // the layer kind and this one names the FAMILY. When the flow
            // lands, exactly one of the two has to change and a reader
            // should not have to guess which.
            //
            // Its residual stream is `hc_count * hidden_size` wide and its
            // residual adds are gated-residual injects, so no line of
            // `families/qwen/` serves it unchanged. See `ModelFamily::Qwen4Exp`.
            model_io::ModelFamily::Qwen4Exp => {
                runner.real_qwen4 = Some(crate::families::qwen4::RealQwen4State::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                    dir,
                    max_context,
                    runner.expert_cache_slots,
                    // GGUF intake stores llama.cpp's unit-folded norm
                    // scales; the MLX intake keeps Hugging Face's offsets
                    // from unity.
                    !qwen4_quant_is_gguf_intake(manifest.quant.as_ref()),
                )?);
                // The MTP head: at a named depth, or under `Auto` (the
                // default) at depth 2 when the install carries one, by user
                // decision (docs/QWEN4_EXP.md, 2026-12-09). `Off` (every
                // measuring harness) builds nothing. `Auto` declines rather
                // than failing the open (`families/qwen4/mtp.rs`).
                runner.qwen4_open_mtp_head(
                    dir,
                    max_context,
                    speculation.mtp,
                    PACKED_LAYOUT_MAX_BYTES,
                )?;
            }
            // A FIFTH FLOW, not a sixth family on an existing one: all four
            // of `gpt-oss`'s differences (per-projection biases, attention
            // sinks, YaRN rope scaling, a clamped SwiGLU) are INSIDE the
            // layer, and each produces fluent wrong output rather than an
            // error if a neighbour's flow is used instead.
            model_io::ModelFamily::GptOss => {
                runner.real_gpt_oss = Some(crate::families::gptoss::RealGptOssState::build(
                    &mut runner.context,
                    &runner.weights,
                    &runner.index,
                    &runner.arch,
                )?);
            }
            // A SIXTH FLOW, on the same reasoning `gpt-oss` got the fifth:
            // ten differences, every one inside the layer. See
            // `ModelFamily::MuseGlimmer` for the list.
            model_io::ModelFamily::MuseGlimmer => {
                runner.real_muse = Some(crate::families::museglimmer::RealMuseState::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                )?);
                // Builds nothing unless asked for, as on the Qwen flow.
                runner.real_dflash = crate::families::qwen::DflashState::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                    &runner.install_dir,
                    max_context,
                    speculation.dflash,
                    None,
                )?;
                runner.open_muse_verify();
            }
            // A NINTH FLOW, on the same reasoning: fused QKV, per-class rope
            // with a per-class partial factor, a headwise scalar output gate
            // and an exact-erf GELU are each inside the layer, and each is
            // fluent rather than fatal on a neighbour's flow. See
            // `ModelFamily::Spark25` and `docs/SPARK_PHASE0.md`.
            model_io::ModelFamily::Spark25 => {
                runner.real_spark = Some(crate::families::spark::RealSparkState::build(
                    &mut runner.context,
                    &runner.index,
                    &runner.arch,
                )?);
            }
        }
        runner.startup_stats.family_state_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        // Pre-allocated once, here rather than lazily on first use: a slot
        // that failed to allocate mid-conversation would be a Metal
        // allocation error with nothing pointing back at `--session-slots`,
        // exactly the failure `docs/LOAD_GUARD.md`'s refusal-before-open
        // discipline exists to avoid (the caller is expected to have
        // already refused an over-committed slot count via
        // `model_io::context_policy::session_pool_bytes`). `session_slots <= 1`
        // allocates nothing at all, which is the whole byte-identity
        // guarantee for the default case.
        if session_slots > 1 && runner.real_qwen4.is_some() {
            return Err(RealForwardError::Unsupported(
                "--session-slots > 1 is not supported for qwen4_exp: recurrent states \
                 (gdn, qsa, ngram_context, ple_conv_tail) are not swapped between slots \
                 (families/qwen4/state.rs)"
                    .to_string(),
            ));
        }
        if session_slots > 1 && runner.real_mistral5.is_some() {
            return Err(RealForwardError::Unsupported(
                "--session-slots > 1 is not supported for mistral_large5: the gated \
                 DeltaProduct states and indexer keys are not swapped between slots \
                 (families/mistral5/state.rs)"
                    .to_string(),
            ));
        }
        if session_slots > 1 && runner.real_nemotron_h.is_some() {
            return Err(RealForwardError::Unsupported(
                "--session-slots > 1 is not supported for nemotron_h: the Mamba-2 states are \
                 not swapped between slots (families/nemotron_h/state.rs)"
                    .to_string(),
            ));
        }
        if session_slots > 1 && runner.real_lfm3.is_some() {
            return Err(RealForwardError::Unsupported(
                "--session-slots > 1 is not supported for lfm3: the short-conv tails are \
                 not swapped between slots (families/lfm3/state.rs)"
                    .to_string(),
            ));
        }
        if runner.resid_capture.is_some() {
            if let Some(msg) = crate::resid_capture::capture_blocker(
                runner.real_mtp.is_some(),
                runner.real_dflash.is_some(),
            ) {
                return Err(RealForwardError::Unsupported(msg));
            }
        }
        let parked_slots = session_slots.saturating_sub(1);
        let mut pool_slots = Vec::with_capacity(parked_slots);
        for _ in 0..parked_slots {
            let kv = gpu::KvCacheManager::new_with_kv_quant(
                runner.context.device(),
                &runner.arch,
                max_context,
                true,
                None,
                kv_ring_chunk_tokens(&runner.arch),
                fp16_ring_capacity_override,
                kv_quant,
            )
            .map_err(RealForwardError::Gpu)?;
            let gdn = runner
                .real_qwen
                .is_some()
                .then(|| gpu::GdnStateManager::new(runner.context.device(), &runner.arch));
            pool_slots.push(crate::session_pool::SessionSlot {
                kv,
                gdn,
                kv_prefix: crate::kv_prefix::KvPrefix::default(),
                last_used: 0,
            });
        }
        runner.session_pool = crate::session_pool::SessionPool::new(pool_slots);
        // LAST, after the family state, because it validates against the
        // resolved `ArchConfig` and because a steering failure should be the
        // last thing an otherwise-good open reports rather than masking one.
        // `SteeringPolicy::off()` returns before touching anything, so this
        // allocates and encodes nothing on every existing caller.
        runner.steering =
            crate::steering::SteeringState::build(&runner.context, &runner.arch, &steering)?;
        if runner.steering.is_some() {
            // Refused BY NAME rather than ignored. A family whose flow does
            // not dispatch the edit would load a direction set, report it on
            // the startup line, and change nothing -- the caller would
            // measure the unsteered engine and report it as the steered one
            // (`MtpState::build`'s argument for an explicitly-requested
            // drafter).
            //
            // The wording comes from `steering_unsupported_reason` rather
            // than from a `format!` here, because `crates/ffi` reports the
            // same sentence as a CAPABILITY before anyone opens anything: a
            // GUI that says a family steers while this refuses it reads as a
            // broken engine rather than as an unsupported family.
            if let Some(reason) = crate::steering::steering_unsupported_reason(runner.arch.family) {
                return Err(RealForwardError::Unsupported(reason));
            }
        }
        // STEERING AND SPECULATION USED TO BE MUTUALLY EXCLUSIVE HERE, and
        // the refusal was not conservatism: the speculative verify runs
        // `produce_batched`, which had no steering hook, so the
        // drafted-and-verified tokens -- the ones COMMITTED -- came from the
        // UNSTEERED model while the sequential fallback tokens came from the
        // steered one. A silent mixture of two models, coherent and wrong.
        //
        // `families/qwen/batched.rs` carries the edit now, at the same
        // boundary and through the same `encode_steering` the per-token path
        // calls, so the two cannot disagree about what the edit IS. What
        // makes lifting the refusal safe is measured rather than argued:
        // `the_batched_forward_steers_every_row_exactly_as_m_produce_calls_do`
        // requires an M-row steered verify to be BIT-IDENTICAL to M steered
        // `produce` calls, which is the same standard the unsteered batched
        // path is already held to.
        //
        // WHAT IS NOT FIXED BY THIS, and is a quality question rather than a
        // correctness one: the DRAFTER is not steered. A direction set covers
        // trunk layers, and neither the MTP head nor the DFlash2 drafter is a
        // trunk layer, so a steered run drafts from the unsteered model and
        // verifies against the steered one. Speculation stays LOSSLESS -- a
        // verify rejects what it does not agree with -- so the cost lands on
        // ACCEPTANCE alone, which is exactly the shape that reads as a verdict
        // about the drafter rather than as a consequence of the edit. It is
        // measured in `docs/OBLITERATION.md` rather than left to be guessed.
        runner.startup_stats.session_state_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        if std::env::var("TURBOSPARK_METAL_KERNEL_WARMUP").as_deref() == Ok("1") {
            foundation::engaged!("metal_kernel_warmup");
            runner.startup_stats.kernel_warmup =
                runner.prepare_kernel_warmup(max_context as u32)?;
        }
        runner.startup_stats.total_open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
        Ok(runner)
    }
}

/// Tokens of look-ahead the sliding-window KV ring holds beyond the window.
///
/// The prefill chunk budget for every install, except one that declares a
/// Gemma 4 vision tower: an image span writes all its rows' keys before any
/// row attends (`families/gemma4/vision_prefill.rs`), so the ring must hold
/// `window + span - 1`. Sized for the default soft-token budget, so a
/// default image fits; a larger budget is refused at
/// `set_prompt_vision_gemma4` rather than wrapping the ring. A text-only
/// install keeps the old ring byte for byte.
fn kv_ring_chunk_tokens(arch: &model_io::ArchConfig) -> usize {
    if arch.vision.is_active() && arch.vision.tower.is_gemma4_trunk() {
        MAX_PREFILL_CHUNK_TOKENS.max(turbospark_vision_io::GEMMA4_DEFAULT_SOFT_TOKENS)
    } else {
        MAX_PREFILL_CHUNK_TOKENS
    }
}

/// Whether a Qwen4Exp install came through the GGUF intake, which decides
/// its norm convention (unit-folded scales against MLX's offsets from unity).
///
/// The manifest records no source format, so this reads the quant slots.
/// Attention alone is not enough: unsloth's UD-Q8_K_XL keeps attention BF16,
/// its slot is declared raw BF16, and keying on attention read that GGUF
/// install as MLX, offset every norm twice and produced noise (perplexity
/// about 1e6). Every GGUF intake declares its routed experts as GGUF block
/// types and no MLX intake does, so either slot being `gguf` decides it.
fn qwen4_quant_is_gguf_intake(quant: Option<&model_io::ManifestQuant>) -> bool {
    quant.is_some_and(|quant| {
        quant.attention.scheme == "gguf" || quant.routed_expert.scheme == "gguf"
    })
}

/// Whether this open will build a DFlash2 drafter that verifies through the
/// batched ROUTED pass: a Qwen MoE trunk, a drafter in the install, and a
/// policy that names it or leaves it to `Auto`, while the MTP head is not
/// named (a named head wins and turns the drafter off, see the policy match
/// in the open). Over-reporting only caps the slot cache; under-reporting
/// fails the first verify.
fn dflash_batched_verify_opens(
    arch: &ArchConfig,
    index: &model_io::ResidentIndex,
    speculation: &crate::families::qwen::DraftPolicies,
) -> bool {
    use crate::families::qwen::{DflashDraftPolicy, MtpDraftPolicy};
    // `Auto` counts: `DflashState::build` opens the drafter for it whenever
    // the install carries one, which is what `--speculative-drafter dflash`
    // at `--speculative auto` asks for. Leaving it out let that open size the
    // cache above the bound and fail at the first verify.
    arch.family == model_io::ModelFamily::QwenGdnMoe
        && matches!(
            speculation.dflash,
            DflashDraftPolicy::Fixed(_) | DflashDraftPolicy::Dflash2(_) | DflashDraftPolicy::Auto
        )
        && !matches!(speculation.mtp, MtpDraftPolicy::Fixed(_))
        && crate::families::qwen::install_has_dflash(index)
}

#[cfg(test)]
mod qwen4_intake_tests {
    use super::qwen4_quant_is_gguf_intake;

    fn quant(attention: &str, routed: &str) -> model_io::ManifestQuant {
        let slot = |scheme: &str| match scheme {
            "gguf" => serde_json::json!({"weightBits": 0, "scheme": "gguf", "ggmlType": "Q8_0",
                "scaleType": "inline", "biasType": "inline", "groupSize": 0}),
            "raw" => serde_json::json!({"weightBits": 16, "scheme": "raw",
                "scaleType": "none", "biasType": "none", "groupSize": 0}),
            _ => serde_json::json!({"weightBits": 4, "scheme": "affine",
                "scaleType": "bf16", "biasType": "bf16", "groupSize": 64}),
        };
        serde_json::from_value(serde_json::json!({
            "embedding": slot(attention), "attention": slot(attention),
            "router": slot("affine"), "sharedExpert": slot(attention),
            "routedExpert": slot(routed),
        }))
        .expect("quant")
    }

    #[test]
    fn bf16_attention_gguf_install_is_still_gguf_intake() {
        assert!(qwen4_quant_is_gguf_intake(Some(&quant("raw", "gguf"))));
        assert!(qwen4_quant_is_gguf_intake(Some(&quant("gguf", "gguf"))));
    }

    #[test]
    fn mlx_installs_are_not_gguf_intake() {
        assert!(!qwen4_quant_is_gguf_intake(Some(&quant(
            "affine", "affine"
        ))));
        assert!(!qwen4_quant_is_gguf_intake(None));
    }
}
