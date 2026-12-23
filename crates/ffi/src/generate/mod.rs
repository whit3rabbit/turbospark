//! One turn: render, decode, stream, and report.

mod humanize;
mod prompt;
#[cfg(test)]
mod tests;
mod vectorize;
mod vision;

/// Prefill progress event kind.
pub const TS_EVENT_PREFILL: i32 = 0;
/// Content text delta event kind.
pub const TS_EVENT_CONTENT: i32 = 1;
/// Reasoning / thought text delta event kind.
pub const TS_EVENT_REASONING: i32 = 2;
/// Parsed tool call event kind. `text` is the call as a JSON object
/// (`{"id", "name", "arguments"}`), `a` is the call's zero-based index
/// within the turn. Fires only when the caller offered the tool by name,
/// which no `GenerateOptions` field does yet -- the kind is wired so the
/// pipeline does not need a second pass when the binding grows a way to
/// offer tools.
pub const TS_EVENT_TOOL: i32 = 3;
/// Terminal event kind, fired once per successful `ts_generate` just
/// before it returns. `text` is the stop reason spelled as it appears in
/// `result_json`'s `stopReason` (`endOfTurn`, `toolCalls`, `eos`,
/// `stopString`, `maxTokens`, `cancelled`), `a` is the new token count and
/// `b` the prompt token count. Not fired when the run FAILS: a non-zero
/// return plus `ts_last_error` remains the only error signal.
pub const TS_EVENT_FINISH: i32 = 4;

pub(crate) use humanize::{humanize, HumanizeOptions};
pub(crate) use prompt::{
    count_text_tokens, count_tokens, detokenize, fit_window, render_prompt, tokenize, tool_offer,
    ToolOffer,
};
pub(crate) use vectorize::{vectorize, VectorizeOptions};
pub(crate) use vision::{release_vision, SCRIPTED_HAS_NO_TOWER};

use std::sync::atomic::Ordering;

use runtime::{
    GenerationConfig, RawDecodeProgress, RawDecodeResult, StopReason, TurnEvent, TurnSplitter,
};
use tokenizer::{ParsedToolCall, ReasoningEffort};

use crate::session::{Engine, Session};
use crate::wire::{GenerateOptions, GenerateResult, WireMessage};

use prompt::{collect_image_parts, render};
use vision::attach_images;

fn stop_reason_name(reason: StopReason) -> &'static str {
    match reason {
        StopReason::EndOfTurn => "endOfTurn",
        StopReason::ToolCalls => "toolCalls",
        StopReason::Eos => "eos",
        StopReason::StopString => "stopString",
        StopReason::MaxTokens => "maxTokens",
        StopReason::Cancelled => "cancelled",
    }
}

/// The stop reason a host sees: `toolCalls` for any turn that produced a
/// parsed call, whichever token closed it.
///
/// This is the rule `crates/server` applies (`finish_reason_for`). ChatML,
/// DeepSeek and every guardrails-rescued call end the turn in `EndOfTurn` with
/// the call sitting beside the text, so the raw reason alone cannot say that a
/// tool needs running, and a host's tool loop keys on this value. `cancelled`
/// stays authoritative: a Stop press must never read as "run the tool".
pub(crate) fn reported_stop_reason(reason: StopReason, has_calls: bool) -> &'static str {
    if has_calls && !matches!(reason, StopReason::Cancelled) {
        "toolCalls"
    } else {
        stop_reason_name(reason)
    }
}

/// The wire JSON of one parsed tool call, matching `result_json`'s
/// `toolCalls` rows exactly.
///
/// **`arguments` IS AN OBJECT AND NEVER A STRING**, so a host reads
/// `call.arguments.city` rather than parsing a second time. It is converted
/// through the tokenizer's own [`tokenizer::JsonValue::to_serde_json`], which
/// is where `arguments_json` was rendered FROM one frame earlier
/// (`ParsedToolCall` carries both). Re-parsing that string instead would be
/// the same value by a longer route, and would put a `.expect` on
/// model-generated data inside the one crate where a panic escaping into C is
/// a named hazard (AGENTS.md Gotcha 9): unreachable today, and unreachable
/// only for as long as every producer of that string keeps rendering
/// something `serde_json` will take back.
fn tool_call_json(call: &ParsedToolCall) -> serde_json::Value {
    serde_json::json!({
        "id": call.id,
        "name": call.name,
        "arguments": call.arguments.to_serde_json(),
    })
}

/// The per-turn generation budget: never more than asked, never more than
/// the context leaves room for.
///
/// Clamped rather than refused, so a long conversation generates into
/// whatever room is left instead of failing outright. The window comes from
/// the SESSION, because under `auto` the caller named no number and the KV
/// cache was allocated at the resolved one.
fn clamp_max_new(session: &Session, asked: u32, prompt_len: usize) -> Result<u32, String> {
    if asked == 0 {
        return Err("max_new_tokens must be greater than 0".to_string());
    }
    if prompt_len >= session.max_context as usize {
        return Err(format!(
            "context overflow: the rendered prompt is {prompt_len} tokens and the \
             resolved window is {}",
            session.max_context
        ));
    }
    Ok(asked.min(session.max_context - prompt_len as u32))
}

/// The block THIS TURN drafts by: the session's, kept when the drafter can
/// serve the turn's shaping and no rate cap is active.
///
/// **THE SECOND HALF OF THE SPECULATION DECISION IS PER TURN, and it is the
/// one thing this binding cannot settle at open.** Whether the speculative
/// loop serves a turn exactly depends on the turn's temperature AND on the
/// drafter, the server's rule (`crates/server/src/real_model.rs`
/// `run_completion`). The STEP drafter (an MTP head) serves any
/// temperature: a sampled round is Leviathan/Chen rejection sampling against
/// the head's shaped distribution (`crates/runtime/src/speculative.rs`), exact
/// in distribution. A BLOCK drafter (DFlash2, DSpark) selects by a greedy
/// structured search with no distribution to ratio against, so it serves
/// temperature 0 only and a sampled turn takes the sequential loop. The CLI
/// has one shaping per process and settles both halves at open; here, as on
/// the server, the temperature belongs to the request.
///
/// This binding's own sampling default is T=0.2, so sampled is the NORMAL
/// turn: on a block drafter it falls back SILENTLY rather than failing (a GUI
/// would be told off once per turn for a setting it never sent, and refusing
/// would turn a valid request into an error); the session-level answer is in
/// `sessionInfo.speculation`, said once.
///
/// Active rate control takes the sequential path whatever the drafter. The
/// speculative loop does not pace commits or poll pressure, so routing a
/// capped turn through it would silently bypass the session's resource
/// policy.
///
/// A free function taking all inputs rather than a method, so the decision
/// is pinnable without a session and without a 14 GB install.
pub(crate) fn turn_block(
    session_block: Option<usize>,
    deterministic: bool,
    rate_controlled: bool,
    step_drafter: bool,
) -> Option<usize> {
    session_block.filter(|_| !rate_controlled && (deterministic || step_drafter))
}

/// `block` for a turn that may carry images. The open settled whether the
/// drafter can serve text, but some families refuse a drafted turn over image
/// rows (Inkling 2), and only once the image is attached. That turn decodes
/// sequentially, as a sampled one does; `blocker` is asked only then.
pub(crate) fn image_turn_block(
    block: Option<usize>,
    has_images: bool,
    blocker: impl FnOnce() -> Option<String>,
) -> Option<usize> {
    block.filter(|_| !has_images || blocker().is_none())
}

/// Runs one turn, calling `emit(kind, text, a, b)` per event.
pub(crate) fn generate(
    session: &Session,
    messages: &[WireMessage],
    options: &GenerateOptions,
    emit: impl FnMut(i32, &str, u32, u32),
) -> Result<GenerateResult, String> {
    let reasoning = ReasoningEffort::parse(&options.reasoning)
        .ok_or_else(|| format!("unknown reasoning level {:?}", options.reasoning))?;
    // Validated before the render and the lock, like a misspelled reasoning
    // level: a bad tool list should cost a message, not an engine turn.
    let offer = tool_offer(&options.tools)?;
    let (rendered_ids, _note) =
        render(&session.tokenizer, messages, reasoning, &offer.definitions)?;
    // Shape-checked before the lock, decoded inside it (see `attach_images`).
    let image_parts = collect_image_parts(messages)?;
    // Depends on `options` alone, so it is checked before the lock and before
    // any image is touched: a bad sampling option should fail as cheaply as a
    // misspelled reasoning level, not after an image has been encoded.
    let shaping = session.shaping(options)?;
    run_turn(
        session,
        &rendered_ids,
        &image_parts,
        &offer,
        reasoning,
        shaping,
        options,
        emit,
    )
}

/// The result of a turn stopped before it reached the engine, with its one
/// finish event.
fn cancelled_while_queued(
    prompt_tokens: usize,
    mut emit: impl FnMut(i32, &str, u32, u32),
) -> GenerateResult {
    let stop_reason = stop_reason_name(StopReason::Cancelled);
    emit(TS_EVENT_FINISH, stop_reason, 0, prompt_tokens as u32);
    GenerateResult {
        prompt_tokens,
        new_tokens: 0,
        reused_prefix_tokens: 0,
        prefill_seconds: 0.0,
        decode_seconds: 0.0,
        stop_reason: stop_reason.to_string(),
        tokens_per_second: None,
        content: String::new(),
        reasoning: String::new(),
        tool_calls: Vec::new(),
        peak_memory_pressure: "normal".to_string(),
    }
}

/// Decodes one already-rendered prompt. Shared by the template-driven
/// [`generate`] and the raw-completion `humanize` flow, which differ only in
/// how the prompt ids were produced and where the sampling config came from.
/// `options` supplies the budget and stop sets only; its sampling fields are
/// NOT read here, because `shaping` is the resolved config.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_turn(
    session: &Session,
    rendered_ids: &[i32],
    image_parts: &[&crate::wire::WirePart],
    offer: &ToolOffer,
    reasoning: ReasoningEffort,
    shaping: selection::ShapingConfig,
    options: &GenerateOptions,
    mut emit: impl FnMut(i32, &str, u32, u32),
) -> Result<GenerateResult, String> {
    // The caller armed the flag at its entry, before it queued on the
    // heavy-work gate. Clearing it again here would drop a Stop pressed
    // while this turn waited.
    let cancel = session.cancel_flag();
    // Held to the end of the turn. Waiting for it answers a Stop, because the
    // job in front can be a long audio or image run.
    let Some(_heavy_work) =
        crate::heavy::HeavyWorkGuard::acquire_cancellable(|| cancel.load(Ordering::Acquire))
    else {
        return Ok(cancelled_while_queued(rendered_ids.len(), emit));
    };
    let mut engine = session
        .engine
        .lock()
        .map_err(|_| "the session is poisoned by an earlier panic".to_string())?;

    // **THE PROMPT IS NOT FINAL UNTIL THE SPLICE HAS RUN.** The template
    // renders ONE `<|image_pad|>` per image whatever its size, and
    // `splice_and_walk` expands each marker to that image's merged-token
    // count -- so the budget clamp and every length below have to be taken
    // AFTER this, or a page's worth of positions is missing from both.
    //
    // `vision_scope` clears the injection map on drop -- success, an early
    // `?` below, or a panic unwinding through -- so a failure between here
    // and the decode cannot leave it installed for the next turn (see
    // `VisionScope`'s doc). It also holds the only mutable borrow of `engine`
    // the rest of this function is allowed to use: everything below reaches
    // the engine through `vision_scope.engine_mut()` rather than re-borrowing
    // `engine` directly, which the borrow checker would refuse.
    let (prompt_ids, mut vision_scope) =
        attach_images(&mut engine, session, rendered_ids, image_parts)?;
    let max_new = clamp_max_new(session, options.max_new_tokens, prompt_ids.len())?;

    let config = GenerationConfig {
        shaping,
        max_new_tokens: max_new,
        stop_strings: options.stop.clone(),
        extra_stop_tokens: options
            .stop_tokens
            .iter()
            .map(|&t| t as foundation::TokenId)
            .collect(),
        rate: session.rate,
    };

    let mut content = String::new();
    let mut reasoning_text = String::new();
    let mut tool_calls: Vec<serde_json::Value> = Vec::new();
    // Ids are `toolu_<n>` in emission order, the scheme `crates/server`
    // uses, so a replayed call and the `tool` message answering it can be
    // matched by id (the Gemma template resolves a tool turn's function name
    // that way). Only reached when tools were offered.
    let mut next_call_id = 0usize;
    let mut split = TurnSplitter::new(
        &session.tokenizer,
        &offer.names,
        reasoning,
        move || {
            next_call_id += 1;
            format!("toolu_{}", next_call_id - 1)
        },
        &prompt_ids,
    )
    // Qwen XML parameters are typed by the offered schemas, not by how their
    // text reads (a string parameter holding `true` stays a string).
    .with_tool_schemas(
        offer
            .definitions
            .iter()
            .filter(|d| matches!(d.parameters, tokenizer::JsonValue::Object(_)))
            .map(|d| (d.name.clone(), d.parameters.clone()))
            .collect(),
    );

    let mut emit_turn = |turn: TurnEvent| match turn {
        TurnEvent::Prefill { done, total } => emit(TS_EVENT_PREFILL, "", done as u32, total as u32),
        // Fires only when the caller offered the tool by name
        // (`GenerateOptions.tools`); see `TS_EVENT_TOOL`.
        TurnEvent::ToolCall(call) => {
            let value = tool_call_json(&call);
            let text = value.to_string();
            tool_calls.push(value);
            emit(TS_EVENT_TOOL, &text, tool_calls.len() as u32 - 1, 0);
        }
        TurnEvent::Reasoning(reason) => {
            reasoning_text.push_str(&reason);
            emit(TS_EVENT_REASONING, &reason, 0, 0);
        }
        TurnEvent::Content(answer) | TurnEvent::ReleasedToolSpan(answer) => {
            content.push_str(&answer);
            emit(TS_EVENT_CONTENT, &answer, 0, 0);
        }
    };

    let mut on_progress = |event: RawDecodeProgress| {
        split.feed(event, &mut emit_turn);
    };

    let predicate = || cancel.load(Ordering::Acquire);
    // Resolved BEFORE the mutable borrow below. Reading it inside the call's
    // argument list is E0502: `runner.as_mut()` is already a mutable borrow
    // by the time the width argument is evaluated. Same shape as the
    // re-binding rule the family flows carry.
    //
    // The width is the MODEL's, never the tokenizer's:
    // `MfTokenizer::vocab_size` is a per-DIALECT constant standing in for a
    // padded head width, which is right only while one model uses each
    // dialect (ChatML's row is Qwen 3.6's 248,320 and Qwen3-30B-A3B is also
    // ChatML at 151,936).
    let vocab_size = match vision_scope.engine_mut() {
        #[cfg(target_os = "macos")]
        Engine::Real(runner) => runner.vocab_size(),
        Engine::Scripted(_) => session.info.vocab_size,
    };
    let block = turn_block(
        session.speculation_block,
        config.shaping.is_deterministic(),
        config.rate.is_active(),
        session.speculation_step_drafter,
    );
    let block = image_turn_block(block, !image_parts.is_empty(), || {
        match vision_scope.engine_mut() {
            // The step drafter primes on image rows like any other.
            #[cfg(target_os = "macos")]
            Engine::Real(runner) if !session.speculation_step_drafter => {
                runner.dflash_speculation_blocker()
            }
            _ => None,
        }
    });
    let decoded: Result<RawDecodeResult, _> = match (vision_scope.engine_mut(), block) {
        // The CONCRETE runner, which is why this sits inside the match:
        // `SpeculativeProducer` has an associated type and cannot be
        // reached through a `&mut dyn LogitProducer`.
        #[cfg(target_os = "macos")]
        (Engine::Real(runner), Some(cap)) if session.speculation_adaptive => {
            runtime::run_raw_completion_speculative_adaptive_cancellable(
                runner.as_mut(),
                &session.tokenizer,
                &prompt_ids,
                &config,
                session.max_context,
                vocab_size,
                cap,
                runtime::AdaptiveDepth::DEFAULT_FLOOR,
                &predicate,
                &mut on_progress,
            )
        }
        #[cfg(target_os = "macos")]
        (Engine::Real(runner), Some(block)) => runtime::run_raw_completion_speculative_cancellable(
            runner.as_mut(),
            &session.tokenizer,
            &prompt_ids,
            &config,
            session.max_context,
            vocab_size,
            block,
            &predicate,
            &mut on_progress,
        ),
        // Chunked prefill wins over the sequential loop whenever this
        // install's family can serve it -- the SAME predicate
        // `crates/cli`'s default `--prefill-chunk` wiring and
        // `crates/server`'s `RealChatModel::run_completion` both check
        // (`crates/server/CLAUDE.md` Gotcha 19), so a caller who never
        // touched a chunk-size knob still gets it.
        //
        // **AN IMAGE PROMPT COMPOSES WITH IT SINCE 2026-09-06.** This arm
        // carried an `image_parts.is_empty()` conjunct until then, for one
        // reason that has since gone away: the qwen dense driver refused an
        // open image prompt by name, so composing would have turned an image
        // turn that used to succeed into one that failed. That driver mirrors
        // both halves of the sequential flow's vision handling now (the
        // tower-row blit and the mRoPE angle), `supports_chunked_prefill` no
        // longer excludes a live map, and an image prompt is exactly the
        // shape chunking pays on -- a real page is over a thousand merged
        // tokens. Keeping the conjunct would deny the optimization to the
        // prompts that need it most.
        //
        // Decode's per-token progress callback is unaffected either way,
        // since only the PREFILL portion routes differently.
        #[cfg(target_os = "macos")]
        (Engine::Real(runner), None) if runner.supports_chunked_prefill() => {
            let chunk_tokens = runner.default_prefill_chunk();
            runtime::run_raw_completion_chunked_cancellable(
                runner.as_mut(),
                &session.tokenizer,
                &prompt_ids,
                &config,
                session.max_context,
                vocab_size,
                chunk_tokens,
                &predicate,
                &mut on_progress,
            )
        }
        #[cfg(target_os = "macos")]
        (Engine::Real(runner), None) => runtime::run_raw_completion_cancellable(
            runner.as_mut(),
            &session.tokenizer,
            &prompt_ids,
            &config,
            session.max_context,
            vocab_size,
            &predicate,
            &mut on_progress,
        ),
        // A scripted producer implements no drafter, so `block` is always
        // `None` here and the arm is a plain wildcard rather than a case
        // this could get wrong.
        (Engine::Scripted(producer), _) => runtime::run_raw_completion_cancellable(
            producer.as_mut(),
            &session.tokenizer,
            &prompt_ids,
            &config,
            session.max_context,
            vocab_size,
            &predicate,
            &mut on_progress,
        ),
    };

    // **THE CALLER CONSUMES THE INJECTION MAP, and `vision_scope`'s `Drop`
    // clears it on the FAILURE path too**, same as it does on every other
    // exit from this function (`reset()` deliberately does not clear it:
    // `crates/runtime/CLAUDE.md` Gotcha 13, clearing at the generation loop's
    // entry landed on the map for the very prompt about to be prefilled, so
    // every image run prefilled placeholder embeddings and read perfectly
    // fluently off a picture the model had not been shown). Nothing to do
    // here by hand; the guard is why.
    let result: RawDecodeResult = decoded.map_err(|e| e.to_string())?;

    // Flushes a stop-token-terminated tool call or DeepSeek's withheld tail,
    // same as crates/server/src/handler/exec.rs. A no-op today: the empty
    // tool set above means no dialect ever enters a state finish() would
    // need to close (DEVIATIONS.md).
    let _ = split.finish(&mut emit_turn);

    // THE TERMINAL EVENT, after every content/reasoning/tool event and just
    // before the call that ran the turn returns, so a callback-driven host
    // sees the turn end on the same channel that carried it. A FAILED run
    // emits nothing here: the error contract stays non-zero return plus
    // `ts_last_error`.
    emit(
        TS_EVENT_FINISH,
        reported_stop_reason(result.reason, !tool_calls.is_empty()),
        result.new_tokens as u32,
        result.prompt_tokens as u32,
    );

    Ok(GenerateResult {
        prompt_tokens: result.prompt_tokens,
        new_tokens: result.new_tokens,
        reused_prefix_tokens: result.reused_prefix_tokens,
        prefill_seconds: result.prefill_seconds,
        decode_seconds: result.decode_seconds,
        stop_reason: reported_stop_reason(result.reason, !tool_calls.is_empty()).to_string(),
        // Null rather than zero when nothing was decoded, so a caller cannot
        // plot a rate that was never measured.
        tokens_per_second: (result.decode_seconds > 0.0 && result.new_tokens > 0)
            .then(|| result.new_tokens as f64 / result.decode_seconds),
        content,
        reasoning: reasoning_text,
        tool_calls,
        peak_memory_pressure: format!("{:?}", result.peak_memory_pressure).to_lowercase(),
    })
}
