//! `turbospark_server::ChatModel` over this crate's own `SessionCore`, so
//! `ts_server_start` can serve one already-open model over HTTP without
//! opening a second `RealForwardRunner` for it (`session.rs`'s module doc).
//!
//! **THIS IS A SECOND COPY OF `RealChatModel::run_completion`'s DISPATCH,
//! AND THAT IS A DELIBERATE, SCOPED-DOWN CHOICE, NOT AN OVERSIGHT.** The
//! server's `RealChatModel` (`crates/server/src/real_model.rs`) is the
//! reference for every arm here.
//!
//! **VISION IS SERVED SINCE `ts_generate` GREW IMAGE CONTENT PARTS.** This
//! paragraph used to say the opposite, and it was true when written: images
//! were a server-only feature and the FFI surface took none, so an
//! in-process server over an FFI session would have been claiming a
//! capability nothing behind it could reach. `crate::vision` is that wiring
//! now, `run_with_images` mirrors `RealChatModel`'s one-lock encode, and
//! `vision()` reports what the install would accept. The refusals that
//! remain are honest ones: a SCRIPTED session has no tower to run, and off
//! macOS there is no runner at all.
//!
//! **GUARDRAILS ARE RESOLVED AT `ts_server_start` AND CARRIED PER MODEL.**
//! This paragraph used to say "nothing here overrides" the
//! `ChatModel::guardrails()` trait default, which was true and was the reason
//! a host with its own guardrails setting could not make the SERVED path
//! agree with it: the setting looked global and reached only whatever the
//! host did with a reply itself. `ts_server_start`'s `guardrails` option is
//! the override, taking the same `on` | `off` grammar and the same
//! process-level scope `turbospark-server --guardrails` has, and absent it
//! the trait default (on) still applies.
//!
//! Speculation and chunked prefill ARE replicated, because both are already
//! live on this crate's own `generate` dispatch (`Engine::Real` there) and
//! skipping either here would make the in-process server slower than the
//! same session's direct `ts_generate` calls for no reason a caller could
//! see.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use runtime::{
    run_raw_completion_cancellable, CancelFlag, GenerationConfig, LogitProducer, RawDecodeProgress,
    RawDecodeResult, RuntimeError,
};
#[cfg(target_os = "macos")]
use runtime::{run_raw_completion_chunked_cancellable, run_raw_completion_speculative_cancellable};
use tokenizer::MfTokenizer;
use turbospark_server::ChatModel;

use crate::session::{Engine, SessionCore};

pub(crate) struct FfiChatModel {
    core: Arc<SessionCore>,
    /// The server's blocking generation gate is also the idle sweep's signal
    /// that detached work still owns this session after its response waiter
    /// is cancelled.
    generation_queue: Arc<turbospark_server::GenerationQueue>,
    model_id: String,
    model_aliases: Vec<String>,
    guardrails: turbospark_server::GuardrailConfig,
    default_system: Option<String>,
    default_reasoning: tokenizer::ReasoningEffort,
    /// Set by `Server::stop` before it blocks on the background thread's
    /// join. Composed into every cancel predicate this model passes down, so
    /// a `ts_server_stop` called mid-decode actually ends the request rather
    /// than the join waiting on it for the request's whole `max_tokens`
    /// (`server.rs`'s `stop` doc).
    stopping: Arc<AtomicBool>,
}

impl FfiChatModel {
    #[cfg(test)]
    pub(crate) fn new(
        core: Arc<SessionCore>,
        model_id: String,
        guardrails: turbospark_server::GuardrailConfig,
        default_system: Option<String>,
        default_reasoning: tokenizer::ReasoningEffort,
        stopping: Arc<AtomicBool>,
    ) -> Self {
        Self::new_with_aliases(
            core,
            model_id,
            Vec::new(),
            guardrails,
            default_system,
            default_reasoning,
            stopping,
        )
    }

    pub(crate) fn new_with_aliases(
        core: Arc<SessionCore>,
        model_id: String,
        model_aliases: Vec<String>,
        guardrails: turbospark_server::GuardrailConfig,
        default_system: Option<String>,
        default_reasoning: tokenizer::ReasoningEffort,
        stopping: Arc<AtomicBool>,
    ) -> Self {
        Self {
            core,
            generation_queue: turbospark_server::GenerationQueue::shared(),
            model_id,
            model_aliases,
            guardrails,
            default_system,
            default_reasoning,
            stopping,
        }
    }

    /// The cancel predicate a downstream `run_raw_completion*` call actually
    /// sees: the request's own `cancel` OR this server having been stopped.
    /// Neither check is a substitute for the other -- a request-level cancel
    /// says nothing about the server, and `stopping` says nothing about a
    /// caller who wants only THIS request to stop.
    fn cancel_or_stopped<'a>(&'a self, cancel: CancelFlag<'a>) -> impl Fn() -> bool + 'a {
        move || cancel() || self.stopping.load(Ordering::Acquire)
    }

    /// The MODEL's padded head width, never the tokenizer dialect's
    /// constant (AGENTS.md Gotcha 37): two checkpoints can share a dialect
    /// and pad differently. Matches `generate`'s own read of this.
    ///
    /// Falls back to the width resolved at open on a poisoned lock, matching
    /// `lock_engine`'s refuse-rather-than-read-through rule for the
    /// `Result`-returning paths: a panic left the runner's own state
    /// unknown, so the reported width is the one thing about it that a
    /// caught panic cannot have changed.
    fn vocab_size(&self) -> usize {
        match self.core.engine.lock() {
            Ok(engine) => match &*engine {
                #[cfg(target_os = "macos")]
                Engine::Real(runner) => runner.vocab_size(),
                Engine::Scripted(_) => self.core.info.vocab_size,
            },
            Err(_) => self.core.info.vocab_size,
        }
    }

    /// The one place this file locks the engine, and the ONLY policy for a
    /// poisoned lock: refuse, matching `generate`'s and `telemetry`'s own
    /// rule (`abi.rs`'s module doc) rather than reading through a runner
    /// whose state a caught panic left unknown. Every mutating or
    /// `Result`-returning call below goes through this rather than its own
    /// `lock()`, so the HTTP path cannot come to disagree with the direct
    /// `ts_generate` path about what a poisoned session means.
    fn lock_engine(&self) -> Result<std::sync::MutexGuard<'_, Engine>, RuntimeError> {
        self.core.engine.lock().map_err(|_| {
            RuntimeError::Producer("the session is poisoned by an earlier panic".to_string())
        })
    }
}

#[cfg(target_os = "macos")]
impl FfiChatModel {
    /// Encode the images, inject them, and generate -- all under ONE lock.
    ///
    /// **The single lock is the whole point**, and it is `RealChatModel`'s
    /// reasoning rather than a copy of its code: `set_prompt_vision` and the
    /// generation are two mutations of one runner, so a concurrent request
    /// landing between them overwrites the map and the first generation
    /// prefills the second's picture. Both answer fluently, and no test of
    /// either request alone can see it.
    ///
    /// The map is CLEARED at the END whether the generation succeeded or not,
    /// which is the contract M-V7 established the hard way: `reset()` at the
    /// loop's entry would land on the map for the prompt about to be
    /// prefilled (`crates/cli` Gotcha 13).
    ///
    /// Speculation is skipped here, matching the standalone server: no
    /// published conversion of a vision family carries an ingestible
    /// drafter, so composing the two would be untested code on an
    /// unreachable path. Chunked prefill is NOT skipped, also matching the
    /// standalone server: an image prompt takes the same
    /// `supports_chunked_prefill` check and the same default chunk
    /// the text arm in `run_completion` uses.
    fn run_with_images(
        &self,
        prompt_ids: &[foundation::TokenId],
        config: &GenerationConfig,
        images: &turbospark_server::vision::RequestImages,
        cancel: CancelFlag<'_>,
        on_progress: &mut dyn FnMut(RawDecodeProgress),
    ) -> Result<RawDecodeResult, RuntimeError> {
        let vocab_size = self.vocab_size();
        let mut engine = self.lock_engine()?;
        let Engine::Real(runner) = &mut *engine else {
            return Err(RuntimeError::Producer(
                crate::generate::SCRIPTED_HAS_NO_TOWER.to_string(),
            ));
        };
        match images {
            turbospark_server::vision::RequestImages::Qwen { images, positions } => {
                let params = crate::vision::preprocess_params(
                    runner,
                    self.core.load_policy.guard,
                    runtime::physical_memory(),
                    self.core.committed_bytes,
                    self.core.kv_bytes,
                )
                .map_err(RuntimeError::Producer)?;
                let mut embeddings = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    embeddings.push(
                        runner
                            .encode_image(image, &params)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision(&embeddings, positions, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::MiniCpm { images, positions } => {
                let json =
                    std::fs::read_to_string(runner.vision_dir().join("preprocessor_config.json"))
                        .map_err(|e| {
                        RuntimeError::Producer(format!("preprocessor_config.json: {e}"))
                    })?;
                let params =
                    turbospark_vision_io::MiniCpmParams::from_preprocessor_config_json(&json)
                        .map_err(|e| RuntimeError::Producer(e.to_string()))?
                        .as_preprocess_params();
                let mut embeddings = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    embeddings.push(
                        runner
                            .encode_image(image, &params)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision(&embeddings, positions, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::UnlimitedOcr2 { pages } => {
                runner
                    .attach_unlimited_ocr2_pages(pages, prompt_ids)
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::Gemma4 { images, spans } => {
                // Gemma 4 image spans need the chunked driver: one token at
                // a time cannot give an image row its look-ahead.
                if !runner.supports_chunked_prefill() {
                    return Err(RuntimeError::Producer(
                        "this runner has no chunked prefill, which Gemma 4 image prompts need"
                            .to_string(),
                    ));
                }
                let mut rows = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    rows.push(
                        runner
                            .encode_image_gemma4(image)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision_gemma4(&rows, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::Inkling2 { images, spans } => {
                let mut rows = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    rows.push(
                        runner
                            .encode_image_inkling2(image)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?
                            .rows,
                    );
                }
                runner
                    .set_prompt_vision_flat(&rows, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::Clip { images, spans } => {
                let mut rows = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    rows.push(
                        runner
                            .encode_image_clip(image)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision_flat(&rows, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::SigLip { images, spans } => {
                let mut rows = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    rows.push(
                        runner
                            .encode_image_siglip(image)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision_flat(&rows, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::InternVl { images, spans } => {
                runner
                    .set_prompt_internvl(images, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
            turbospark_server::vision::RequestImages::DeepseekOcr { images, spans } => {
                let mut rows = Vec::with_capacity(images.len());
                for (i, image) in images.iter().enumerate() {
                    rows.push(
                        runner
                            .encode_image_deepseek_ocr(image)
                            .map_err(|e| RuntimeError::Producer(format!("image {i}: {e}")))?,
                    );
                }
                runner
                    .set_prompt_vision_flat(&rows, spans, prompt_ids.len())
                    .map_err(|e| RuntimeError::Producer(e.to_string()))?;
            }
        }

        let combined = self.cancel_or_stopped(cancel);
        let chunk_tokens = runner.default_prefill_chunk();
        let result = if runner.supports_chunked_prefill() {
            run_raw_completion_chunked_cancellable(
                runner.as_mut(),
                &self.core.tokenizer,
                prompt_ids,
                config,
                self.core.max_context,
                vocab_size,
                chunk_tokens,
                &combined,
                on_progress,
            )
        } else {
            run_raw_completion_cancellable(
                runner.as_mut(),
                &self.core.tokenizer,
                prompt_ids,
                config,
                self.core.max_context,
                vocab_size,
                &combined,
                on_progress,
            )
        };
        runner.clear_prompt_vision();
        result
    }
}

/// What the HTTP server would accept as an image on this install, or `None`
/// when it would accept nothing. Called once, at session open, for
/// [`SessionCore::server_vision`].
///
/// **THE ANSWER CANNOT GO STALE.** A tower attaches only during open, before
/// this runs (`open.rs` is the one caller of `attach_vision_sidecar`), and
/// everything read here is fixed from then on. Releasing the tower's memory
/// closes it without changing what the install would serve.
///
/// Gated on `active` (`info.vision.active`), which already means "an image
/// would be SERVED" rather than "a tower exists", so this and
/// `run_with_images` cannot disagree about whether the preprocessing config
/// is readable.
#[cfg(target_os = "macos")]
pub(crate) fn resolve_vision(
    runner: &runtime::RealForwardRunner,
    tokenizer: &MfTokenizer,
    active: bool,
    guard: model_io::LoadGuard,
    committed_bytes: u64,
    kv_bytes: u64,
) -> Option<turbospark_server::vision::VisionInfo> {
    if !active {
        return None;
    }
    // No server splice for the Idefics3 / SmolVLM prompt layout yet.
    // `ts_generate` serves their images; this server refuses them.
    if runner.idefics3_image_ids().is_some() {
        return None;
    }
    if let Some(ids) = runner.unlimited_ocr2_image_ids() {
        return Some(turbospark_server::vision::VisionInfo::UnlimitedOcr2 { ids });
    }
    if let Some(ids) = runner.gemma4_image_ids() {
        // The KV ring of a Gemma 4 vision install is sized for the
        // default soft-token budget, so that is the budget served.
        return Some(turbospark_server::vision::VisionInfo::Gemma4 {
            max_soft_tokens: turbospark_vision_io::GEMMA4_DEFAULT_SOFT_TOKENS,
            ids,
        });
    }
    if let Some((marker, fill)) = runner.clip_image_ids() {
        return Some(turbospark_server::vision::VisionInfo::Clip {
            params: crate::vision::clip_params(runner).ok()?,
            marker,
            fill,
            break_end: runner.pixtral_break_end_ids(),
        });
    }
    if runner.is_minicpm_vision() {
        // The tokenizer must agree with the kind's constant marker
        // ids; a disagreement reports "no vision" rather than serving
        // a prompt layout that names other tokens.
        for (id, want) in turbospark_vision_io::MINICPM_MARKER_TOKENS {
            if tokenizer.id_to_token(id).as_deref() != Some(want) {
                return None;
            }
        }
        let json =
            std::fs::read_to_string(runner.vision_dir().join("preprocessor_config.json")).ok()?;
        let params =
            turbospark_vision_io::MiniCpmParams::from_preprocessor_config_json(&json).ok()?;
        return Some(turbospark_server::vision::VisionInfo::MiniCpm {
            params,
            ids: runner.minicpm_ids(),
        });
    }
    if let Some((marker, fill)) = runner.siglip_image_ids() {
        return Some(turbospark_server::vision::VisionInfo::SigLip {
            params: crate::vision::siglip_params(runner).ok()?,
            marker,
            fill,
        });
    }
    if runner.inkling2_image_ids().is_some() {
        return Some(turbospark_server::vision::VisionInfo::Inkling2 {
            max_tokens: turbospark_vision_io::INKLING2_MAX_TOKENS,
        });
    }
    if runner.internvl_image_ids().is_some() {
        return Some(turbospark_server::vision::VisionInfo::InternVl {
            layout: crate::vision::internvl_layout(runner, tokenizer).ok()?,
        });
    }
    if let Some((marker, fill)) = runner.deepseek_ocr_image_ids() {
        return Some(turbospark_server::vision::VisionInfo::DeepseekOcr {
            params: crate::vision::deepseek_ocr_params(runner).ok()?,
            marker,
            fill,
        });
    }
    let params = crate::vision::preprocess_params(
        runner,
        guard,
        runtime::physical_memory(),
        committed_bytes,
        kv_bytes,
    )
    .ok()?;
    Some(turbospark_server::vision::VisionInfo::Qwen {
        params,
        specials: crate::vision::special_ids(runner),
        wrap_end: runner.image_wrap_ids().map(|(_, end)| end),
    })
}

impl ChatModel for FfiChatModel {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.core.tokenizer
    }

    /// What this install would accept, or `None` when it would accept
    /// nothing. Resolved once at open ([`resolve_vision`]), never here:
    /// `plan` calls this on the async executor for every image request, and
    /// the engine lock is held for a whole turn, so taking it here parked one
    /// tokio worker per waiting request until `/health` stopped answering.
    fn vision(&self) -> Option<turbospark_server::vision::VisionInfo> {
        self.core.server_vision.clone()
    }

    fn vocab_size(&self) -> usize {
        FfiChatModel::vocab_size(self)
    }

    fn max_context(&self) -> u32 {
        self.core.max_context
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generation_queue(&self) -> Option<Arc<turbospark_server::GenerationQueue>> {
        Some(Arc::clone(&self.generation_queue))
    }

    fn model_aliases(&self) -> Vec<String> {
        let mut aliases = vec![format!("claude-turbospark-{}", self.model_id)];
        for alias in &self.model_aliases {
            if alias != &self.model_id && !aliases.contains(alias) {
                aliases.push(alias.clone());
            }
        }
        aliases
    }

    fn rate_control(&self) -> runtime::RateControl {
        self.core.rate
    }

    /// What `ts_server_start` resolved, not the trait default.
    fn guardrails(&self) -> turbospark_server::GuardrailConfig {
        self.guardrails
    }

    fn default_reasoning(&self) -> tokenizer::ReasoningEffort {
        self.default_reasoning
    }

    fn default_system(&self) -> Option<&str> {
        self.default_system.as_deref()
    }

    fn with_producer(
        &self,
        f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        let mut engine = self.lock_engine()?;
        match &mut *engine {
            #[cfg(target_os = "macos")]
            Engine::Real(runner) => f(runner.as_mut()),
            Engine::Scripted(producer) => f(producer.as_mut()),
        }
    }

    /// The speculative loop when this session resolved a block AND the
    /// drafter can serve the request's shaping (greedy on any drafter,
    /// sampled on the step drafter only, as `generate::turn_block` and
    /// `crates/server` decide); chunked prefill when the install's family
    /// supports it and neither of the above applies; the sequential loop
    /// otherwise.
    fn run_completion(
        &self,
        prompt_ids: &[foundation::TokenId],
        config: &GenerationConfig,
        images: Option<&turbospark_server::vision::RequestImages>,
        cancel: CancelFlag<'_>,
        on_progress: &mut dyn FnMut(RawDecodeProgress),
    ) -> Result<RawDecodeResult, RuntimeError> {
        // The server shares the process with direct FFI text/image calls.
        // Hold the same heavyweight gate for the complete request, including
        // vision preprocessing and the final decode, so a server request
        // cannot overlap an app image job on the same Metal device. A request
        // whose client left, or a stopping server, does not wait for it.
        let combined = self.cancel_or_stopped(cancel);
        let Some(_heavy_work) = crate::heavy::HeavyWorkGuard::acquire_cancellable(&combined) else {
            return Ok(RawDecodeResult {
                prompt_tokens: prompt_ids.len(),
                new_tokens: 0,
                prefill_seconds: 0.0,
                decode_seconds: 0.0,
                reason: runtime::StopReason::Cancelled,
                kv_position: 0,
                kv_backed_token_ids: Vec::new(),
                reused_prefix_tokens: 0,
                session_slot_evicted: false,
                peak_memory_pressure: runtime::MemoryPressure::Normal,
            });
        };
        #[cfg(target_os = "macos")]
        if let Some(images) = images {
            return self.run_with_images(prompt_ids, config, images, cancel, on_progress);
        }
        #[cfg(not(target_os = "macos"))]
        if images.is_some() {
            return Err(RuntimeError::Producer(
                "the engine is macOS-only, so no vision tower can run here".to_string(),
            ));
        }
        let vocab_size = self.vocab_size();
        // The same rule as a direct `ts_generate` turn: the speculative loop
        // has no pacer, so a capped session decodes sequentially here too.
        let block = crate::generate::turn_block(
            self.core.speculation_block,
            config.shaping.is_deterministic(),
            config.rate.is_active(),
            self.core.speculation_step_drafter,
        );
        let mut engine = self.lock_engine()?;
        match (&mut *engine, block) {
            #[cfg(target_os = "macos")]
            (Engine::Real(runner), Some(cap)) if self.core.speculation_adaptive => {
                runtime::run_raw_completion_speculative_adaptive_cancellable(
                    runner.as_mut(),
                    &self.core.tokenizer,
                    prompt_ids,
                    config,
                    self.core.max_context,
                    vocab_size,
                    cap,
                    runtime::AdaptiveDepth::DEFAULT_FLOOR,
                    &combined,
                    on_progress,
                )
            }
            #[cfg(target_os = "macos")]
            (Engine::Real(runner), Some(block)) => run_raw_completion_speculative_cancellable(
                runner.as_mut(),
                &self.core.tokenizer,
                prompt_ids,
                config,
                self.core.max_context,
                vocab_size,
                block,
                &combined,
                on_progress,
            ),
            #[cfg(target_os = "macos")]
            (Engine::Real(runner), None) => {
                if runner.supports_chunked_prefill() {
                    let chunk_tokens = runner.default_prefill_chunk();
                    run_raw_completion_chunked_cancellable(
                        runner.as_mut(),
                        &self.core.tokenizer,
                        prompt_ids,
                        config,
                        self.core.max_context,
                        vocab_size,
                        chunk_tokens,
                        &combined,
                        on_progress,
                    )
                } else {
                    run_raw_completion_cancellable(
                        runner.as_mut(),
                        &self.core.tokenizer,
                        prompt_ids,
                        config,
                        self.core.max_context,
                        vocab_size,
                        &combined,
                        on_progress,
                    )
                }
            }
            // A scripted producer implements no drafter and no chunked
            // prefill, so `block` is always `None` and this is a plain
            // wildcard rather than a case this could get wrong.
            (Engine::Scripted(producer), _) => run_raw_completion_cancellable(
                producer.as_mut(),
                &self.core.tokenizer,
                prompt_ids,
                config,
                self.core.max_context,
                vocab_size,
                &combined,
                on_progress,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use foundation::LogitValue;
    use runtime::{GenerationConfig, RawDecodeProgress, StopReason};
    use selection::ShapingConfig;
    use tokenizer::MfTokenizer;
    use turbospark_server::ChatModel;

    use super::FfiChatModel;

    fn fixture() -> MfTokenizer {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tokenizer/tests/fixtures/ChatMLTokenizer");
        MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load")
    }

    fn one_hot(vocab: usize, index: usize) -> Vec<LogitValue> {
        let mut v = vec![LogitValue::from_f32(0.0); vocab];
        v[index] = LogitValue::from_f32(1.0);
        v
    }

    /// `Server::stop` sets `stopping` before it blocks on the background
    /// thread's join (`server.rs`'s doc). This sets that flag from the run's
    /// own first progress event, past the heavy-work gate and so in flight,
    /// and passes a `cancel` closure that never fires on its own, so the ONLY
    /// thing that can end the run is `stopping`.
    ///
    /// A wall-clock test against the real `ts_server_stop` is not reliable
    /// here: a scripted producer decodes in microseconds, so there is no
    /// window in which a stop-mid-decode is even observable. This is the
    /// portable substitute the plan settles for.
    #[test]
    fn the_server_stopping_flag_cancels_a_request_within_one_token() {
        let _serial = crate::heavy::serial_test_lock();
        let tokenizer = fixture();
        let vocab = tokenizer.vocab_size;
        let id = tokenizer.token_to_id("h").unwrap() as usize;
        // Enough steps that an uncancelled run would decode for a while;
        // the assertion below is that this is never approached.
        let session = crate::testing::session_for_testing(
            tokenizer,
            vec![one_hot(vocab, id); 64],
            vocab,
            4096,
        );
        let core = session.core();

        let stopping = Arc::new(AtomicBool::new(false));
        let model = FfiChatModel::new(
            core,
            "test".to_string(),
            turbospark_server::GuardrailConfig::default(),
            None,
            tokenizer::ReasoningEffort::Off,
            Arc::clone(&stopping),
        );

        let prompt_ids = vec![0i32, 1, 2];
        let config = GenerationConfig {
            shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
            max_new_tokens: 64,
            stop_strings: Vec::new(),
            extra_stop_tokens: Vec::new(),
            rate: runtime::RateControl::default(),
        };
        let never_cancel = || false;
        let mut on_progress = |_event: RawDecodeProgress| stopping.store(true, Ordering::Release);

        let result = model
            .run_completion(&prompt_ids, &config, None, &never_cancel, &mut on_progress)
            .expect("a stopped run still returns Ok, not Err");
        assert_eq!(result.reason, StopReason::Cancelled);
        assert!(stopping.load(Ordering::Acquire), "the run never started");
        assert!(
            result.new_tokens <= 1,
            "expected the stop flag to be observed within one token, got {} new tokens",
            result.new_tokens
        );
    }

    /// A client that hung up, or a stopping server, must not leave its request
    /// queued until the job in front of it is done.
    #[test]
    fn a_request_queued_behind_other_heavy_work_can_be_cancelled() {
        let _serial = crate::heavy::serial_test_lock();
        let tokenizer = fixture();
        let vocab = tokenizer.vocab_size;
        let session =
            crate::testing::session_for_testing(tokenizer, vec![one_hot(vocab, 0); 4], vocab, 4096);
        let model = FfiChatModel::new(
            session.core(),
            "queued".to_string(),
            turbospark_server::GuardrailConfig::default(),
            None,
            tokenizer::ReasoningEffort::Off,
            Arc::new(AtomicBool::new(false)),
        );
        let config = GenerationConfig {
            shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
            max_new_tokens: 2,
            stop_strings: Vec::new(),
            extra_stop_tokens: Vec::new(),
            rate: runtime::RateControl::default(),
        };

        let gate = crate::heavy::HeavyWorkGuard::acquire();
        let (answer_tx, answer) = std::sync::mpsc::channel();
        let request = std::thread::spawn(move || {
            let result = model.run_completion(&[0, 1, 2], &config, None, &|| true, &mut |_| {});
            answer_tx.send(result.map(|r| (r.reason, r.new_tokens)))
        });
        let answered = answer.recv_timeout(std::time::Duration::from_secs(5));
        drop(gate);
        request.join().unwrap().unwrap();
        assert_eq!(
            answered
                .expect("the cancel waited for the other job")
                .unwrap(),
            (StopReason::Cancelled, 0)
        );
    }

    /// The server asks for the vision answer on its async executor for every
    /// image request, and a turn holds the engine lock from start to end. So
    /// the answer must be there while the lock is held.
    #[cfg(target_os = "macos")]
    #[test]
    fn vision_answers_while_a_generation_holds_the_engine() {
        let dir =
            std::env::temp_dir().join(format!("turbospark-ffi-vision-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer =
            include_str!("../../tokenizer/tests/fixtures/ChatMLTokenizer/tokenizer.json");
        repack::build_synthetic_internvl_install(&dir, tokenizer, 2, "tiny-internvl")
            .expect("the synthetic install builds");
        let session = crate::open::open_with_failure(
            dir.to_str().unwrap(),
            &serde_json::from_str(r#"{"maxContext":512}"#).unwrap(),
        )
        .unwrap_or_else(|_| panic!("the synthetic install opens"));
        let core = session.core();
        let model = Arc::new(FfiChatModel::new(
            Arc::clone(&core),
            "vision".to_string(),
            turbospark_server::GuardrailConfig::default(),
            None,
            tokenizer::ReasoningEffort::Off,
            Arc::new(AtomicBool::new(false)),
        ));

        let turn = core.engine.lock().unwrap();
        let (answer_tx, answer) = std::sync::mpsc::channel();
        let asked = Arc::clone(&model);
        let asker = std::thread::spawn(move || answer_tx.send(asked.vision()));
        let answered = answer.recv_timeout(std::time::Duration::from_secs(5));
        drop(turn);
        asker.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            matches!(
                answered.expect("vision() waited for the generation"),
                Some(turbospark_server::vision::VisionInfo::InternVl { .. })
            ),
            "the cached answer is this install's own"
        );
    }

    #[test]
    fn model_aliases_prefix_the_id_and_drop_id_collisions_and_duplicates() {
        let tokenizer = fixture();
        let vocab = tokenizer.vocab_size;
        let session =
            crate::testing::session_for_testing(tokenizer, vec![one_hot(vocab, 0); 1], vocab, 4096);

        let model = FfiChatModel::new_with_aliases(
            session.core(),
            "qwen-local".to_string(),
            vec![
                "qwen-local".to_string(),
                "alias-a".to_string(),
                "claude-turbospark-qwen-local".to_string(),
                "alias-a".to_string(),
            ],
            turbospark_server::GuardrailConfig::default(),
            None,
            tokenizer::ReasoningEffort::Off,
            Arc::new(AtomicBool::new(false)),
        );

        assert_eq!(
            model.model_aliases(),
            vec![
                "claude-turbospark-qwen-local".to_string(),
                "alias-a".to_string(),
            ],
            "the claude- prefix comes first, the id itself is dropped, and repeats collapse"
        );
    }
}
