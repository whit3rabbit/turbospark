//! Request parsing and prompt planning for `/v1/chat/completions` and `/v1/messages`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyllm_translate::openai::{
    ChatCompletionRequest, ChatMessage, ChatRole, ChatTool, ChatToolChoice, Stop, ToolCall,
};
use runtime::GenerationConfig;
use selection::ShapingConfig;
use tokenizer::{
    ContentPart, FunctionDefinition, HistoricalToolCall, JsonValue, Message, ReasoningEffort, Role,
};

use crate::model::ChatModel;

pub type AppState = Arc<dyn ChatModel>;

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A process-wide counter appended to every response id this crate mints,
/// because `now_unix()` alone is not: two requests finishing in the same
/// wall-clock SECOND -- which real traffic does constantly, and which a
/// fast scripted or real backend makes easy to hit even in a test -- would
/// otherwise mint the identical id, and a client that keys anything on the
/// id (idempotency, log correlation, a UI list) silently collides them.
static REQUEST_ID_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `prefix` carries its own trailing separator (`"chatcmpl-"`, `"resp_"`,
/// `"cmpl-"`), matching each call site's existing spelling; this only adds a
/// counter suffix after the timestamp, so an id still starts exactly as it
/// did before.
pub(crate) fn request_id(prefix: &str) -> String {
    let n = REQUEST_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}{}-{n}", now_unix())
}

fn role_from(role: &ChatRole) -> Role {
    match role {
        ChatRole::System => Role::System,
        ChatRole::Assistant => Role::Assistant,
        // `function` is OpenAI's deprecated spelling of a tool result.
        ChatRole::Tool | ChatRole::Function => Role::Tool,
        ChatRole::Developer => Role::Developer,
        ChatRole::User => Role::User,
    }
}

/// `stop` is untagged on the wire: a bare string or an array. `pub(crate)`
/// because `/v1/completions` (`completions.rs`) reads the same shape off its
/// own hand-rolled request type -- one OpenAI-compatible `stop` field, one
/// parser.
pub(crate) fn stop_strings(stop: Option<&Stop>) -> Vec<String> {
    match stop {
        Some(Stop::Single(s)) => vec![s.clone()],
        Some(Stop::Multiple(v)) => v.clone(),
        None => Vec::new(),
    }
}

/// `temperature` / `top_p` / `top_k` / `repetition_penalty` / `seed` / min-p
/// resolution, shared between `/v1/chat/completions` (whose `extra` flatten
/// map is `anyllm_translate`'s) and `/v1/completions` (whose `extra` is its
/// own hand-rolled type's, same shape). `top_k`, `repetition_penalty`, and
/// `min_p` have no field on either wire type, only a place in `extra`;
/// `pub(crate)` for the same reason as `stop_strings`.
///
/// `presence_penalty` / `frequency_penalty` are EXPLICIT parameters rather
/// than read out of `extra` here, because `ChatCompletionRequest` has real
/// fields for them -- `anyllm_translate`'s `#[serde(flatten)]` only ever
/// catches keys the struct does NOT already recognize, so a chat
/// completions request's `extra` map never contains either name whatever
/// the client sent. `/v1/completions`'s hand-rolled `CompletionRequest` has
/// no such fields (out of scope for this commit; see `DEVIATIONS.md`), so
/// it passes `None` for both.
pub(crate) fn build_shaping(
    temperature: Option<f32>,
    top_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    extra: &serde_json::Map<String, serde_json::Value>,
) -> Result<ShapingConfig, String> {
    // top_k defaults to 64 if unspecified, but can be overridden via `top_k`
    // in extra. A PRESENT value that is not a non-negative integer fitting
    // in a u32 is refused rather than silently falling back to the default
    // -- `.as_u64()` alone cannot tell "absent" from "present but negative
    // or fractional", and treating a caller's malformed value as though
    // they had sent nothing hides a client-side bug rather than reporting
    // it.
    // An explicit null is how some clients spell "absent".
    let top_k = match extra.get("top_k").filter(|v| !v.is_null()) {
        None => 64,
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("top_k must be a non-negative integer, got {v}"))?,
    };

    let repetition_penalty = extra
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);

    let mut shaping = ShapingConfig::new(
        temperature.map(f64::from).unwrap_or(1.0),
        top_k,
        top_p.map(f64::from),
        repetition_penalty,
        // `seed` has no field on the OpenAI request type: it lands in the `extra` flatten map.
        extra.get("seed").and_then(|v| v.as_u64()),
    )
    .map_err(|e| e.to_string())?;

    if let Some(p) = presence_penalty {
        shaping = shaping
            .with_presence_penalty(p as f64)
            .map_err(|e| e.to_string())?;
    }
    if let Some(f) = frequency_penalty {
        shaping = shaping
            .with_frequency_penalty(f as f64)
            .map_err(|e| e.to_string())?;
    }
    if let Some(m) = extra.get("min_p").and_then(|v| v.as_f64()) {
        shaping = shaping.with_min_p(m).map_err(|e| e.to_string())?;
    }

    Ok(shaping)
}

fn build_config(request: &ChatCompletionRequest) -> Result<GenerationConfig, String> {
    let shaping = build_shaping(
        request.temperature,
        request.top_p,
        request.presence_penalty,
        request.frequency_penalty,
        &request.extra,
    )?;
    if request.max_tokens == Some(0) || request.max_completion_tokens == Some(0) {
        return Err("max_tokens must be greater than 0".to_string());
    }

    // A budget of 0 admits no generated token at all -- a request that
    // cannot succeed at anything, and one that used to pass straight
    // through to a wasted prefill-only round trip rather than being refused
    // up front.
    if request.max_tokens == Some(0) || request.max_completion_tokens == Some(0) {
        return Err("max_tokens must be greater than 0".to_string());
    }

    Ok(GenerationConfig {
        shaping,
        max_new_tokens: request
            .max_tokens
            .or(request.max_completion_tokens)
            .unwrap_or(256),
        stop_strings: stop_strings(request.stop.as_ref()),
        extra_stop_tokens: Vec::new(),
        // Left at the default here and filled in by `plan` from the
        // backend: rate control is process-level on purpose, so there is
        // deliberately no per-request field to read off the wire.
        rate: Default::default(),
    })
}

/// The text `content` carries, with no fallback to `reasoning_content`.
///
/// `ChatMessage::effective_text` falls back to it, which is wrong here: a
/// replayed Anthropic `thinking` block would be rendered as ordinary
/// assistant prose, showing the model its own scratchpad as if it had said
/// it out loud. Everything else that method does (join the text parts of a
/// multipart content, skip images) is what this server wants.
fn visible_text(message: &ChatMessage) -> Option<String> {
    let mut stripped = message.clone();
    stripped.reasoning_content = None;
    stripped.effective_text()
}

/// A historical tool call, with its arguments parsed back out of the JSON
/// string OpenAI carries them in. A blob that will not parse is passed
/// through as a string rather than rejected: the Gemma template renders
/// `arguments` as a mapping OR as a bare string, so this still renders.
fn historical_call(call: &ToolCall) -> HistoricalToolCall {
    HistoricalToolCall {
        id: call.id.clone(),
        name: call.function.name.clone(),
        arguments: JsonValue::parse(&call.function.arguments)
            .unwrap_or_else(|_| JsonValue::String(call.function.arguments.clone())),
    }
}

/// One request message as a `tokenizer::Message`, or `None` if it carries
/// nothing to render (an image-only turn, say).
///
/// Every tool field is copied across. `tool_call_id` in particular is load
/// bearing: the Gemma template resolves a `tool` turn's function name by
/// matching that id against the preceding assistant message's `tool_calls`,
/// and renders `unknown` when it cannot.
fn to_message(message: &ChatMessage) -> Option<Message> {
    let role = role_from(&message.role);
    let mut content = visible_text(message);
    // A tool that returned nothing still answered its call. Without this turn
    // the history would show the call unanswered.
    if role == Role::Tool {
        content.get_or_insert_default();
    }
    let tool_calls: Vec<HistoricalToolCall> = message
        .tool_calls
        .iter()
        .flatten()
        .map(historical_call)
        .collect();
    // An assistant turn that is ONLY a tool call has no content at all.
    // Dropping it would delete a turn from the middle of the history and
    // break user/model alternation.
    if content.is_none() && tool_calls.is_empty() {
        return None;
    }
    Some(Message {
        role,
        content,
        // Filled by `plan` when the backend HAS a tower and the request
        // carries images; empty otherwise, which keeps every text request on
        // the branch it has always taken. It is not filled here because
        // whether images can be served is the BACKEND's answer, and this
        // function does not see one.
        content_parts: Vec::new(),
        tool_calls,
        tool_call_id: message.tool_call_id.clone(),
        name: message.name.clone(),
    })
}

/// Rebuild one message's content as ordered parts, with `count` images before
/// its text.
///
/// **PREPENDED, matching the reference processor** (`[image, text]`), which
/// is what the CLI does and what `vision_logit_dump.rs` asserts against
/// mlx-vlm. Appending moves every mRoPE position past the image and produces
/// a different prompt for the same request.
///
/// In place, so a tool turn keeps the call id its template names it by.
fn with_images(mut message: Message, count: usize) -> Message {
    let mut parts: Vec<ContentPart> = (0..count).map(|_| ContentPart::Image).collect();
    if let Some(text) = message.content.clone() {
        if !text.is_empty() {
            parts.push(ContentPart::Text(text));
        }
    }
    message.content_parts = parts;
    message
}

fn tool_definition(tool: &ChatTool) -> FunctionDefinition {
    FunctionDefinition {
        name: tool.function.name.clone(),
        description: tool.function.description.clone().unwrap_or_default(),
        parameters: tool
            .function
            .parameters
            .as_ref()
            .and_then(|p| JsonValue::parse(&p.to_string()).ok())
            .unwrap_or(JsonValue::Null),
    }
}

/// What the structured decoder is told about a request's tools: the names it
/// will accept and each offered tool's `parameters` schema.
///
/// A wrapper that derefs to the name set, rather than a second parameter on
/// `run_full` / `stream_blocking` and every handler above them: those take and
/// forward the names already, so every existing `is_empty`, `contains` and
/// `&HashSet<String>` use keeps compiling and the schemas ride along to the one
/// place that needs them (the `TurnSplitter` in `stream_blocking`).
#[derive(Debug, Clone, Default)]
pub(crate) struct ToolSet {
    names: HashSet<String>,
    schemas: BTreeMap<String, JsonValue>,
}

impl ToolSet {
    /// Each offered tool's `parameters` schema, by name. A tool with no
    /// usable schema is absent, which keeps the schema-less decoding for it.
    pub(crate) fn schemas(&self) -> &BTreeMap<String, JsonValue> {
        &self.schemas
    }
}

impl std::ops::Deref for ToolSet {
    type Target = HashSet<String>;

    fn deref(&self) -> &HashSet<String> {
        &self.names
    }
}

/// The tool names the structured decoder will accept in generated output,
/// with their schemas (see [`ToolSet`]).
/// Respects `tool_choice`: "none" suppresses tools, named tool_choice restricts to that function.
pub(crate) fn tool_names(request: &ChatCompletionRequest) -> ToolSet {
    ToolSet {
        names: offered_names(request),
        schemas: tool_schemas(request),
    }
}

fn offered_names(request: &ChatCompletionRequest) -> HashSet<String> {
    match &request.tool_choice {
        Some(ChatToolChoice::Simple(s)) if s == "none" => HashSet::new(),
        Some(ChatToolChoice::Named(n)) => {
            let mut set = HashSet::new();
            set.insert(n.function.name.clone());
            set
        }
        _ => request
            .tools
            .iter()
            .flatten()
            .map(|t| t.function.name.clone())
            .collect(),
    }
}

/// The `parameters` schema of every tool the decoder will accept, by name.
///
/// Filtered by the same `tool_choice` rule as [`tool_names`], so a request
/// pinning one function never types arguments against a schema it
/// suppressed. A tool whose `parameters` are absent or not an object is
/// skipped (not refused): the decoder then keeps its schema-less coercion.
pub(crate) fn tool_schemas(request: &ChatCompletionRequest) -> BTreeMap<String, JsonValue> {
    let offered = offered_names(request);
    request
        .tools
        .iter()
        .flatten()
        .filter(|t| offered.contains(&t.function.name))
        .filter_map(|t| {
            let parameters = tool_definition(t).parameters;
            matches!(parameters, JsonValue::Object(_))
                .then(|| (t.function.name.clone(), parameters))
        })
        .collect()
}

/// The reasoning level this request asked for.
///
/// **`reasoning_effort` HAS NO FIELD ON THE OpenAI REQUEST TYPE; it lands in
/// the `extra` flatten map**, the same place `seed` does (Gotcha 5), because
/// `anyllm_translate` gives explicit fields only to what needs translating.
/// So it arrives as a string here and a misspelling has to be REFUSED rather
/// than ignored: a request asking to think harder that quietly does not is a
/// wrong answer no client can see.
///
/// Per-REQUEST, unlike the rate control resolved once per process beside it
/// (Gotcha 10), and the contrast is the point: a power setting is a property
/// of the machine, while how hard to think is a property of the caller's
/// task. It is also what OpenAI's own API does with this field.
pub(crate) fn reasoning_effort(
    request: &ChatCompletionRequest,
    default: ReasoningEffort,
) -> Result<ReasoningEffort, String> {
    // Null is an unset option, not a misspelled one.
    let Some(value) = request
        .extra
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
    else {
        return Ok(default);
    };
    let Some(text) = value.as_str() else {
        return Err(format!("reasoning_effort must be a string, got {value}"));
    };
    ReasoningEffort::parse(text).ok_or_else(|| {
        format!("unknown reasoning_effort {text:?}: expected off, low, medium, high or xhigh")
    })
}

/// The request fields whose silent drop would hand the client a wrong answer
/// it cannot detect, so they are refused with a 400 rather than reported.
/// `strict: true` promises schema-valid output and this server has no
/// constrained decoding; `n > 1` promises that many choices and one is
/// generated. Neutral values (`n: 1`, `strict: false`, `json_object`) stay
/// accepted, and [`openai_request_warnings`] reports what it drops of them.
pub(crate) fn unsupported_request_field(request: &ChatCompletionRequest) -> Option<String> {
    let strict_schema = request.response_format.as_ref().is_some_and(|f| {
        f.format_type == "json_schema"
            && f.json_schema.as_ref().and_then(|s| s.get("strict")) == Some(&true.into())
    });
    if strict_schema {
        return Some(
            "response_format json_schema with strict=true is not supported: output is not \
             constrained to the schema"
                .to_string(),
        );
    }
    if request.extra.get("n").and_then(|v| v.as_u64()).unwrap_or(1) > 1 {
        return Some("n greater than 1 is not supported: one choice is generated".to_string());
    }
    None
}

/// The OpenAI request fields this server accepts on the wire but does not
/// act on, as a comma-separated note for [`crate::DEGRADATION_HEADER`] --
/// the OpenAI-side counterpart to `anyllm_translate::compute_request_warnings`,
/// which only ever sees the Anthropic-shaped request `/v1/messages`
/// translates from.
///
/// `response_format` warns only past `"text"` (the default the server
/// already produces). `n` and strict schemas are refused instead
/// ([`unsupported_request_field`]).
/// `presence_penalty` and `frequency_penalty` used to warn unconditionally
/// here, since neither reached `selection::shaping`; they do now (commit
/// B), so both arms are gone rather than left as permanent no-ops.
pub(crate) fn openai_request_warnings(request: &ChatCompletionRequest) -> Option<String> {
    let mut warnings = anyllm_translate::TranslationWarnings::default();
    if request
        .response_format
        .as_ref()
        .is_some_and(|f| f.format_type != "text")
    {
        warnings.add("response_format");
    }
    for field in ["logprobs", "top_logprobs", "logit_bias"] {
        if request.extra.get(field).is_some_and(|v| !v.is_null()) {
            warnings.add(field);
        }
    }
    warnings.as_header_value()
}

/// Combines two independently-computed degradation notes into one header
/// value, `"; "`-joined so a reader can tell the vendored (comma-joined)
/// half from the locally-appended half.
pub(crate) fn merge_degradation(warnings: Option<String>, note: Option<String>) -> Option<String> {
    match (&warnings, &note) {
        (_, None) => warnings,
        (None, Some(n)) => Some(n.clone()),
        (Some(existing), Some(n)) => Some(format!("{existing}; {n}")),
    }
}

/// Renders the chat template, encodes it, and resolves the shaping config.
/// What `plan` produces: the ids to prefill, the sampling config, and any
/// images the backend must encode before it does.
pub(crate) struct Planned {
    pub(crate) prompt_ids: Vec<foundation::TokenId>,
    pub(crate) config: GenerationConfig,
    pub(crate) images: Option<crate::vision::RequestImages>,
    /// Set when the request carried images this backend cannot serve.
    ///
    /// REPORTED rather than silent: a caller who sent a picture and got a
    /// text answer reads it as the model ignoring the image. The handler
    /// turns this into a degradation header.
    pub(crate) dropped_images: Option<String>,
}

pub(crate) fn plan(model: &AppState, request: &ChatCompletionRequest) -> Result<Planned, String> {
    plan_within(model, request, 1)
}

/// Runs planning work off the async workers, which also serve `/health`, new
/// connections and the active stream. No more run at once than there are
/// cores: rendering and encoding hold many times the prompt's size, and the
/// blocking pool alone would allow hundreds.
pub(crate) async fn off_worker<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    static SLOTS: std::sync::LazyLock<tokio::sync::Semaphore> = std::sync::LazyLock::new(|| {
        tokio::sync::Semaphore::new(std::thread::available_parallelism().map_or(4, |n| n.get()))
    });
    let slot = SLOTS.acquire().await.expect("never closed");
    let done = tokio::task::spawn_blocking(move || {
        // Held by the work itself: a client that leaves does not stop it.
        let _slot = slot;
        work()
    });
    match done.await {
        Ok(value) => value,
        Err(e) => match e.try_into_panic() {
            // As if the work had run inline.
            Ok(panic) => std::panic::resume_unwind(panic),
            // Only a runtime that is shutting down cancels it, and that drops
            // this request too.
            Err(_) => std::future::pending().await,
        },
    }
}

/// [`plan`] through [`off_worker`]. The request goes along and comes back,
/// because a prompt can be megabytes and is not worth a copy.
pub(crate) async fn plan_off_worker(
    model: &AppState,
    request: ChatCompletionRequest,
) -> (ChatCompletionRequest, Result<Planned, String>) {
    let model = model.clone();
    off_worker(move || {
        let planned = plan(&model, &request);
        (request, planned)
    })
    .await
}

/// How many context windows `count_tokens` will tokenize. A client asks for a
/// count to learn how far over the context it is, so a prompt that is merely
/// too long still gets one; far past this the encode only costs memory.
const COUNTED_CONTEXTS: usize = 16;

/// [`plan`] for a request that is only counted, never generated.
pub(crate) fn plan_for_count(
    model: &AppState,
    request: &ChatCompletionRequest,
) -> Result<Planned, String> {
    plan_within(model, request, COUNTED_CONTEXTS)
}

/// Refuses a prompt that cannot fit in `contexts` context windows, before it
/// is tokenized. Encoding costs hundreds of bytes per byte of text, so four
/// 23 MB prompts to a 4,096-token model peaked at 12 GB and were then all
/// refused. The bound is a floor on the token count, so this never refuses a
/// prompt that would have fit; the exact check still follows the encode.
pub(crate) fn check_prompt_size(
    model: &dyn ChatModel,
    prompt: &str,
    contexts: usize,
) -> Result<(), String> {
    let at_least = model.tokenizer().min_token_count(prompt);
    let max_context = model.max_context();
    if at_least > contexts.saturating_mul(max_context as usize) {
        return Err(format!(
            "prompt needs at least {at_least} tokens, exceeding the {max_context}-token context"
        ));
    }
    Ok(())
}

fn plan_within(
    model: &AppState,
    request: &ChatCompletionRequest,
    contexts: usize,
) -> Result<Planned, String> {
    let mut messages: Vec<Message> = request.messages.iter().filter_map(to_message).collect();

    // IMAGES, before anything is rendered: the splice needs each one's
    // merged-token count, and the template renders one marker whatever the
    // size (`docs/VISION_PHASE0.md` item 6).
    //
    // Decoding and preprocessing are PURE, so a malformed image costs a 400
    // rather than the one runner this process has.
    let carries_images = request.messages.iter().any(crate::vision::has_images);
    let vision_info = if carries_images { model.vision() } else { None };
    let mut dropped_images = None;
    let mut per_message: Vec<usize> = Vec::new();
    let mut encoded: Vec<Vec<u8>> = Vec::new();
    if carries_images {
        // SHAPE FIRST, whatever this backend can serve. A remote URL is a
        // malformed request for this server however it is configured, so
        // refusing it on a vision install and accepting it on a text-only one
        // would leave a client unable to tell which problem it had. No
        // payload is decoded here.
        let mut total_images = 0usize;
        for message in &request.messages {
            crate::vision::validate_urls(message)?;
            total_images += crate::vision::image_count(message);
        }
        if total_images > crate::vision::MAX_IMAGES_PER_REQUEST {
            return Err(format!(
                "too many images: {total_images} exceeds the {}-image limit per request",
                crate::vision::MAX_IMAGES_PER_REQUEST
            ));
        }
        match &vision_info {
            Some(_) => {
                for message in &request.messages {
                    let bytes = crate::vision::image_bytes(message)?;
                    per_message.push(bytes.len());
                    encoded.extend(bytes);
                }
            }
            None => {
                dropped_images = Some(
                    "this server's model has no vision tower, so image content parts were \
                     ignored; run it against an install whose checkpoint carries one"
                        .to_string(),
                );
            }
        }
    }

    let is_none_choice =
        matches!(&request.tool_choice, Some(ChatToolChoice::Simple(s)) if s == "none");
    let tools: Vec<FunctionDefinition> = if is_none_choice {
        Vec::new()
    } else if let Some(ChatToolChoice::Named(n)) = &request.tool_choice {
        request
            .tools
            .iter()
            .flatten()
            .filter(|t| t.function.name == n.function.name)
            .map(tool_definition)
            .collect()
    } else {
        request
            .tools
            .iter()
            .flatten()
            .map(tool_definition)
            .collect()
    };

    // With tools, the checkpoint's own `chat_template.jinja` is the only
    // renderer that can express them (it already speaks OpenAI's shape:
    // `tool_calls` on an assistant turn, a forward scan of `tool` turns).
    // Without them, the text-only path stays exactly as it was.
    // Attach the parts to the messages that carried them, IN ORDER. Only
    // reached when the backend can serve images; a text-only backend leaves
    // every message on the branch it has always taken.
    if vision_info.is_some() && !per_message.is_empty() {
        // `to_message` drops a message with no renderable content, so the
        // request's messages and `messages` are not index-aligned. Walk them
        // together the same way, which is what keeps an image-only turn's
        // parts on the turn that sent them.
        let mut counts = per_message.iter().copied();
        let mut rebuilt = Vec::with_capacity(messages.len());
        let mut planned = messages.into_iter();
        for source in &request.messages {
            let count = counts.next().unwrap_or(0);
            match to_message(source) {
                Some(_) => {
                    let message = planned.next().expect("one planned message per kept source");
                    rebuilt.push(if count > 0 {
                        with_images(message, count)
                    } else {
                        message
                    });
                }
                // An image-only turn: `to_message` drops it for having no
                // text, and dropping it here would lose the picture too. It
                // is rebuilt as a parts-only message.
                None if count > 0 => rebuilt.push(Message::with_parts(
                    role_from(&source.role),
                    (0..count).map(|_| ContentPart::Image).collect(),
                )),
                None => {}
            }
        }
        // EVERY PLANNED MESSAGE MUST HAVE BEEN CONSUMED, and this checks the
        // direction the `expect` above cannot. That one fires when `planned`
        // runs SHORT. The opposite -- a message inserted into `messages`
        // before this block, leaving one unconsumed at the end -- shifts every
        // image onto the wrong turn and drops the last real one, silently.
        // The default-system-prompt injection below sits after this block for
        // exactly that reason, and a future insertion in the wrong place now
        // gets an error rather than wrong pictures.
        if planned.next().is_some() {
            return Err(
                "internal: a message was inserted before the image splice, so images \
                 would attach to the wrong turn"
                    .to_string(),
            );
        }
        messages = rebuilt;
    }

    // THE DEPLOYMENT'S DEFAULT SYSTEM PROMPT (`--system` / `--system-file`).
    //
    // **HERE, AND NOT WHERE `messages` IS BUILT.** The vision rebuild above
    // walks `request.messages` and `messages` in LOCKSTEP and calls
    // `planned.next().expect("one planned message per kept source")`. An extra
    // element at the front of `messages` shifts every image onto the wrong
    // turn and drops the last one, with no panic and no error -- just wrong
    // pictures. Injecting after the rebuild is what keeps the two walks
    // aligned.
    //
    // **AND THE CALLER WINS.** A request carrying its own system or developer
    // turn is left exactly as it arrived. That is not politeness: three of the
    // five fallback renderers refuse a system message at any index but 0
    // (`chat_template/{chatml,gemma,deepseek}.rs`), so a second system turn
    // beside the caller's would fail the render rather than read oddly. It
    // also means a deployment default cannot silently override a client that
    // believes it set the instructions.
    //
    // One insertion covers every wire format this server speaks: `/v1/messages`,
    // `/v1/responses` and `/api/chat` all convert to `ChatCompletionRequest`
    // before they reach here. It covers `count_tokens` too, which is correct --
    // the count then matches what a real call prefills.
    if let Some(system) = model.default_system() {
        let caller_sent_one = request
            .messages
            .iter()
            .any(|m| matches!(m.role, ChatRole::System | ChatRole::Developer));
        if !caller_sent_one {
            messages.insert(0, Message::new(Role::System, system));
        }
    }

    let reasoning = reasoning_effort(request, model.default_reasoning())?;
    let prompt = if tools.is_empty() {
        model
            .tokenizer()
            .apply_chat_template_with_reasoning(&messages, reasoning)
    } else {
        model
            .tokenizer()
            .render_generic_tool_chat(&messages, &tools, reasoning)
    }
    .map_err(|e| e.to_string())?;
    check_prompt_size(model.as_ref(), &prompt, contexts)?;
    // `add_bos` is false on purpose: the Gemma template emits the literal
    // `<bos>` mark itself, so encoding with a BOS prefix would double it
    // (the CLI's proven path does the same).
    let mut prompt_ids = model.tokenizer().encode(&prompt, false);
    drop(prompt);

    let mut config = build_config(request)?;
    config.rate = model.rate_control();

    // The SPLICE, once the template has rendered one marker per image.
    // Everything above produced `prompt_ids` for a prompt whose placeholders
    // are single tokens; the model sees `merged_tokens` copies of each.
    let images = match (&vision_info, encoded.is_empty()) {
        (
            Some(crate::vision::VisionInfo::Qwen {
                params,
                specials,
                wrap_end,
            }),
            false,
        ) => {
            // Header-only preflight computes the exact grid and expanded
            // allocation budget before decoding any attacker-controlled image.
            let grids = crate::vision::preflight_all(&encoded, params)?;
            // A template that renders a bare placeholder gets the start and
            // end markers added here, as its processor does.
            if let Some(end) = wrap_end {
                prompt_ids = turbospark_vision_io::wrap_bare_image_placeholders(
                    &prompt_ids,
                    specials.image_pad,
                    specials.vision_start,
                    *end,
                );
            }
            let spliced = turbospark_vision_io::splice_and_walk(
                &prompt_ids,
                &grids,
                *specials,
                params.merge_size,
            )
            .map_err(|e| format!("cannot place {} image(s): {e}", grids.len()))?;
            prompt_ids = spliced.ids;
            check_context(&prompt_ids, &config, model.max_context())?;
            let preprocessed = crate::vision::preprocess_all(&encoded, params)?;
            Some(crate::vision::RequestImages::Qwen {
                images: preprocessed,
                positions: spliced.positions,
            })
        }
        // MiniCPM-V: the best-fit resize bounds every image to about 448
        // squared, so decoding is bounded without a pixel budget; each
        // rendered `<|image_pad|>` becomes `<image_id>N</image_id><image>`,
        // the fill run, `</image>`, with canvas positions.
        (Some(crate::vision::VisionInfo::MiniCpm { params, ids }), false) => {
            let mut preprocessed = Vec::with_capacity(encoded.len());
            for (i, bytes) in encoded.iter().enumerate() {
                let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                    .map_err(|e| format!("image {}: {e}", i + 1))?;
                preprocessed.push(
                    turbospark_vision_io::minicpm_preprocess(&decoded, params)
                        .map_err(|e| format!("image {}: {e}", i + 1))?,
                );
            }
            let grids: Vec<_> = preprocessed.iter().map(|p| p.grid).collect();
            let tokenizer = model.tokenizer();
            let index_ids = |k: usize| tokenizer.encode(&k.to_string(), false);
            let spliced = turbospark_vision_io::minicpm_splice_and_positions(
                &prompt_ids,
                &grids,
                ids,
                &index_ids,
            )
            .map_err(|e| format!("cannot place {} image(s): {e}", grids.len()))?;
            prompt_ids = spliced.ids;
            check_context(&prompt_ids, &config, model.max_context())?;
            Some(crate::vision::RequestImages::MiniCpm {
                images: preprocessed,
                positions: spliced.positions,
            })
        }
        // Gemma 4: each rendered `<|image|>` becomes `boi`, one placeholder
        // per soft token, `eoi`; the soft-token counts come from the headers
        // before any pixel is decoded, as above.
        (
            Some(crate::vision::VisionInfo::Gemma4 {
                max_soft_tokens,
                ids,
            }),
            false,
        ) => {
            let soft = crate::vision::gemma4_preflight_all(&encoded, *max_soft_tokens)?;
            let (expanded, spans) =
                turbospark_vision_io::gemma4_expand_image_placeholders(&prompt_ids, *ids, &soft)
                    .map_err(|e| format!("cannot place {} image(s): {e}", soft.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::gemma4_preprocess_all(&encoded, *max_soft_tokens)?;
            Some(crate::vision::RequestImages::Gemma4 { images, spans })
        }
        (Some(crate::vision::VisionInfo::UnlimitedOcr2 { ids }), false) => {
            let pages = crate::vision::uocr2_pages_all(&encoded)?;
            prompt_ids = turbospark_vision_io::uocr2_expand_prompt(&prompt_ids, &pages, *ids)
                .map_err(|e| format!("cannot place {} image(s): {e}", pages.len()))?;
            check_context(&prompt_ids, &config, model.max_context())?;
            Some(crate::vision::RequestImages::UnlimitedOcr2 { pages })
        }
        // CLIP (LLaVA): each rendered `<image>` becomes one placeholder per
        // patch of the fixed crop, no start or end token. The count is a
        // property of the processor config, so only the byte budget needs a
        // header pass before any pixel is decoded.
        (
            Some(crate::vision::VisionInfo::Clip {
                params,
                marker,
                fill,
                break_end,
            }),
            false,
        ) => {
            crate::vision::clip_preflight_all(&encoded, params)?;
            let grids = crate::vision::clip_grids(&encoded, params)?;
            // The llava-hf template emits no `<s>`; the reference's
            // processor adds it, and the `add_bos = false` encode above
            // follows the convention that the template carries it.
            let with_bos = turbospark_vision_io::clip_prepend_bos(
                &prompt_ids,
                model.tokenizer().encode("", true).first().copied(),
            );
            let (expanded, spans) = turbospark_vision_io::flat_expand_image_placeholders(
                &with_bos, *marker, *fill, *break_end, &grids,
            )
            .map_err(|e| format!("cannot place {} image(s): {e}", grids.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::clip_preprocess_all(&encoded, params)?;
            Some(crate::vision::RequestImages::Clip { images, spans })
        }
        // SigLIP (DeepSeek-VL2): the run length is per image, set by the tile
        // grid the image's size picks, so the preflight reads headers first.
        (
            Some(crate::vision::VisionInfo::SigLip {
                params,
                marker,
                fill,
            }),
            false,
        ) => {
            let counts = crate::vision::siglip_preflight_all(&encoded, params)?;
            // The V2 template is rendered with the BOS literal at the front
            // (`MfTokenizer::apply_chat_template`), so no prefix is added.
            let (expanded, spans) = turbospark_vision_io::clip_expand_image_placeholders(
                &prompt_ids,
                *marker,
                *fill,
                &counts,
            )
            .map_err(|e| format!("cannot place {} image(s): {e}", counts.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::siglip_preprocess_all(&encoded, params)?;
            Some(crate::vision::RequestImages::SigLip { images, spans })
        }
        // Inkling 2: one placeholder per 40 px tile, counted from the headers
        // (and the cap) before any pixel is decoded.
        (Some(crate::vision::VisionInfo::Inkling2 { max_tokens }), false) => {
            let counts = crate::vision::inkling2_preflight_all(&encoded, *max_tokens)?;
            let (expanded, spans) =
                turbospark_vision_io::inkling2_expand_image_placeholders(&prompt_ids, &counts)
                    .map_err(|e| format!("cannot place {} image(s): {e}", counts.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::inkling2_preprocess_all(&encoded, *max_tokens)?;
            Some(crate::vision::RequestImages::Inkling2 { images, spans })
        }
        // InternVL: the run length is per image, set by the tile grid the
        // image's size picks, so the preflight reads headers first. The
        // template rendered `<img>` text for each part (`set_image_part_marker`).
        (Some(crate::vision::VisionInfo::InternVl { layout }), false) => {
            let counts = crate::vision::internvl_preflight_all(&encoded, layout)?;
            let (expanded, spans) = layout
                .expand(&prompt_ids, &counts)
                .map_err(|e| format!("cannot place {} image(s): {e}", counts.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::internvl_preprocess_all(&encoded, layout)?;
            Some(crate::vision::RequestImages::InternVl { images, spans })
        }
        // DeepSeek-OCR: every image is one padded base view and a fixed-length
        // run for that view size, so the counts need only the headers.
        (
            Some(crate::vision::VisionInfo::DeepseekOcr {
                params,
                marker,
                fill,
            }),
            false,
        ) => {
            let counts = crate::vision::deepseek_ocr_preflight_all(&encoded, params)?;
            // The OCR template is rendered with the BOS literal at the front
            // (`MfTokenizer::apply_chat_template`, the V2 dialect), so no
            // prefix is added.
            let (expanded, spans) = turbospark_vision_io::clip_expand_image_placeholders(
                &prompt_ids,
                *marker,
                *fill,
                &counts,
            )
            .map_err(|e| format!("cannot place {} image(s): {e}", counts.len()))?;
            prompt_ids = expanded;
            check_context(&prompt_ids, &config, model.max_context())?;
            let images = crate::vision::deepseek_ocr_preprocess_all(&encoded, params)?;
            Some(crate::vision::RequestImages::DeepseekOcr { images, spans })
        }
        _ => None,
    };

    Ok(Planned {
        prompt_ids,
        config,
        images,
        dropped_images,
    })
}

/// The expanded prompt plus the requested new tokens must fit the context.
fn check_context(
    prompt_ids: &[foundation::TokenId],
    config: &GenerationConfig,
    max_context: u32,
) -> Result<(), String> {
    let required = prompt_ids.len() as u64 + config.max_new_tokens as u64;
    if required > max_context as u64 {
        return Err(format!(
            "prompt needs {} tokens plus {} new tokens, exceeding the {}-token context",
            prompt_ids.len(),
            config.max_new_tokens,
            max_context
        ));
    }
    Ok(())
}
