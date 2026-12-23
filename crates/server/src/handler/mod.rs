//! The `/v1/chat/completions` and `/v1/models` handlers, plus the generation
//! core both this endpoint and `/v1/messages` are built on: [`plan()`] turns a
//! request into prompt tokens and a generation config, [`run_full`] runs it to
//! a `String`, and [`stream_blocking`] runs it emitting deltas as they arrive.
//!
//! Generation runs on a blocking task (it is synchronous CPU/GPU work, not
//! I/O). The request envelope is `anyllm_translate`'s OpenAI type rather than
//! a local struct; see `response.rs` for why.

mod exec;
mod plan;
mod queued_turn;

#[cfg(test)]
mod tests;

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use anyllm_translate::openai::ChatCompletionRequest;
use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::stream::{Stream, StreamExt};
use runtime::RuntimeError;
use tokenizer::ReasoningEffort;

/// How often an idle SSE stream sends a comment line to keep loopback
/// proxies and clients from timing out a connection that has nothing to
/// say yet -- most visibly the gap between the request landing and the
/// first token, which at this engine's decode rates can run several
/// seconds on a long prompt.
pub(crate) const SSE_KEEP_ALIVE: Duration = Duration::from_secs(15);

pub(crate) use exec::*;
pub use plan::AppState;
pub(crate) use plan::*;
pub(crate) use queued_turn::*;

use crate::guardrails::run_guarded;
use crate::response::{
    completion_chunk, completion_response, reasoning_delta, role_delta, text_delta, tool_call_delta,
};
use crate::timings::{prompt_tokens_details, Timings, WithTimings};

/// Per-request storage that carries a registry lease from resolution to the
/// outer response-body layer without changing each handler's return type.
#[derive(Clone, Default)]
pub(crate) struct RequestLeaseSlot(Arc<Mutex<Option<Box<dyn crate::registry::RequestUseLease>>>>);

impl RequestLeaseSlot {
    fn store(&self, lease: Box<dyn crate::registry::RequestUseLease>) {
        let mut slot = self.0.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert!(
            slot.is_none(),
            "one model-use lease is expected per request"
        );
        *slot = Some(lease);
    }

    fn take(&self) -> Option<Box<dyn crate::registry::RequestUseLease>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

struct LeasedBodyStream<S> {
    inner: Pin<Box<S>>,
    lease: Option<Box<dyn crate::registry::RequestUseLease>>,
}

impl<S> LeasedBodyStream<S> {
    fn new(inner: S, lease: Box<dyn crate::registry::RequestUseLease>) -> Self {
        Self {
            inner: Box::pin(inner),
            lease: Some(lease),
        }
    }
}

impl<S: Stream> Stream for LeasedBodyStream<S> {
    type Item = S::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(None) => {
                this.lease.take();
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

/// Installs the request lease before dispatch and attaches it to the final
/// body, so cancellation and body completion both release the model-use guard.
pub(crate) async fn request_lease_layer(
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let slot = RequestLeaseSlot::default();
    request.extensions_mut().insert(slot.clone());
    let response = next.run(request).await;
    with_request_lease(response, slot.take())
}

fn with_request_lease(
    response: Response,
    lease: Option<Box<dyn crate::registry::RequestUseLease>>,
) -> Response {
    let Some(lease) = lease else {
        return response;
    };
    let (parts, body) = response.into_parts();
    let body = axum::body::Body::from_stream(LeasedBodyStream::new(body.into_data_stream(), lease));
    Response::from_parts(parts, body)
}

/// Turns the router's [`crate::ServerState`] into the one backend that will
/// serve this request, and records which one it picked.
///
/// **EVERY AXUM ENTRY POINT'S FIRST ACT, AND NOTHING FURTHER IN.** Past this
/// line the crate is single-model again: `plan`, `run_full`,
/// `stream_blocking`, `needs_decoder` and `run_guarded` all still take an
/// [`AppState`] and never learn that a registry exists. That is what keeps
/// routing by model id a change to eight function heads rather than a sweep
/// through the generation core.
///
/// `requested` is the request's own `model` field. `tag` is the id the
/// observing layer minted, absent when no observer is configured.
///
/// The `Err` variant is an `axum::Response`, which `result_large_err` reads
/// as too big to return by value. Boxing it would allocate on the refusal
/// path only to deref at the caller's `return`, and every handler in this
/// crate already returns exactly this type by value -- the lint is aimed at
/// an error type that is large by accident, and this one is the crate's own
/// return type by design.
#[allow(clippy::result_large_err)]
pub(crate) async fn resolve_backend(
    state: &crate::ServerState,
    request_lease_slot: &RequestLeaseSlot,
    tag: Option<crate::observe::RequestTag>,
    requested: Option<&str>,
    stream: bool,
) -> Result<AppState, Response> {
    finish_resolution(
        state,
        request_lease_slot,
        resolve_off_worker(
            state,
            requested,
            crate::bounded_resolve::ResolutionKind::Chat,
        )
        .await?,
        tag,
        requested,
        stream,
    )
}

/// [`resolve_backend`]'s embedding-request counterpart, resolving through
/// [`crate::registry::ModelRegistry::resolve_embedding`] instead of
/// `resolve` -- the capability-aware path (`crates/server/CLAUDE.md`'s
/// registry Gotcha), so an embedding request naming a CHAT model's exact id
/// is refused rather than routed to a backend whose `encode` is the
/// trait-default error.
///
/// **Not merely a style match with `resolve_backend`.** Before this
/// existed, `embeddings.rs` called `state.registry.resolve_embedding`
/// directly, which meant an embedding request never passed through the
/// observer: no `RequestRouted` event, and any observed server (the FFI
/// host) got a BARE model with no `ReportingModel` wrapper -- harmless only
/// because `ReportingModel` did not forward `supports_embeddings`/`encode`
/// either (fixed alongside this), so the wrapper would have refused
/// embeddings outright had it ever been reached.
#[allow(clippy::result_large_err)]
pub(crate) async fn resolve_embedding_backend(
    state: &crate::ServerState,
    request_lease_slot: &RequestLeaseSlot,
    tag: Option<crate::observe::RequestTag>,
    requested: Option<&str>,
) -> Result<AppState, Response> {
    finish_resolution(
        state,
        request_lease_slot,
        resolve_off_worker(
            state,
            requested,
            crate::bounded_resolve::ResolutionKind::Embedding,
        )
        .await?,
        tag,
        requested,
        false,
    )
}

/// Runs synchronous registry resolution outside the request worker.
#[allow(clippy::result_large_err)]
async fn resolve_off_worker(
    state: &crate::ServerState,
    requested: Option<&str>,
    kind: crate::bounded_resolve::ResolutionKind,
) -> Result<crate::registry::Resolution, Response> {
    use crate::bounded_resolve::ResolveError;

    let requested = requested.map(str::to_owned);
    match state
        .resolve_executor
        .resolve(Arc::clone(&state.registry), requested, kind)
        .await
    {
        Ok(resolution) => Ok(resolution),
        Err(ResolveError::Saturated) => Err((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "Model resolution is at capacity. Retry the request shortly.",
                    "type": "server_error",
                    "param": "model",
                    "code": "model_resolution_busy",
                    "retryable": true
                }
            })),
        )
            .into_response()),
        Err(ResolveError::WorkerFailed) => Err((
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "error": {
                    "message": "The model resolution task failed.",
                    "type": "server_error",
                    "code": "model_resolution_failed",
                    "retryable": false
                }
            })),
        )
            .into_response()),
    }
}

/// The metrics/observer wrapping and error-mapping tail both resolvers share.
#[allow(clippy::result_large_err)]
fn finish_resolution(
    state: &crate::ServerState,
    request_lease_slot: &RequestLeaseSlot,
    resolution: crate::registry::Resolution,
    tag: Option<crate::observe::RequestTag>,
    requested: Option<&str>,
    stream: bool,
) -> Result<AppState, Response> {
    use crate::registry::Resolution;
    match resolution {
        Resolution::Model(resolved) => {
            if let Some(lease) = resolved.request_lease {
                request_lease_slot.store(lease);
            }
            let model = resolved.model;
            if let Some(queue) = model.generation_queue() {
                state.text_metrics.watch(&queue);
            }
            // Events need both an observer and the id its layer minted; the
            // metrics counting below needs neither.
            let report = match (tag, &state.observer) {
                (Some(crate::observe::RequestTag(id)), Some(observer)) => {
                    observer.record(crate::observe::ServerEvent::RequestRouted {
                        id,
                        requested: requested.map(str::to_string),
                        served: model.model_id().to_string(),
                        stream,
                    });
                    Some((Arc::clone(observer), id))
                }
                _ => None,
            };
            Ok(Arc::new(crate::observe::ReportingModel::new(
                model,
                Arc::clone(&state.text_metrics),
                report,
            )))
        }
        // 404 with `model_not_found`, matching what `model_detail` already
        // returns for the same question and what an OpenAI client's error
        // handling keys on. The available ids are in the message because a
        // caller who guessed wrong has no other way to find the right one.
        Resolution::Unknown {
            requested,
            available,
            suggestions,
        } => Err((
            axum::http::StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": {
                    "message": format!(
                        "The model '{requested}' does not exist. This server has {} models \
                         attached: {}",
                        available.len(),
                        available.join(", ")
                    ),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                    "available": available,
                    "suggestions": suggestions
                }
            })),
        )
            .into_response()),
        Resolution::LoadRefused(refusal) => Err((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "The requested installed model could not be loaded.",
                    "type": "server_error",
                    "code": "model_load_refused",
                    "retryable": true,
                    "refusal": refusal
                }
            })),
        )
            .into_response()),
        // A server can run with nothing CAPABLE of this request attached --
        // either nothing at all, or only models of the wrong kind (a chat
        // request against an embedding-only server, or vice versa). 503
        // rather than 404 or 400: the request itself is fine and this
        // deployment cannot serve it, which is a different thing for a
        // client's retry logic to see than a bad request or an unknown name.
        Resolution::Empty => Err(error_response(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "no model capable of this request is loaded; attach one before sending requests"
                .to_string(),
        )),
    }
}

pub(crate) fn error_response(status: axum::http::StatusCode, message: String) -> Response {
    (
        status,
        Json(serde_json::json!({"error": {"message": message, "type": "invalid_request_error"}})),
    )
        .into_response()
}

pub(crate) fn status_for(e: &RuntimeError) -> axum::http::StatusCode {
    match e {
        RuntimeError::EmptyPrompt
        | RuntimeError::ZeroBudget
        | RuntimeError::ContextOverflow { .. }
        | RuntimeError::Selection(_) => axum::http::StatusCode::BAD_REQUEST,
        // 500 rather than 400: nothing in the REQUEST asks for speculation
        // (it is a process-level setting, like the rate cap in Gotcha 10), so
        // a caller cannot have sent anything to avoid this and must not be
        // told they did.
        RuntimeError::Producer(_) | RuntimeError::SpeculationUnavailable(_) => {
            axum::http::StatusCode::INTERNAL_SERVER_ERROR
        }
    }
}

/// 429 in the OpenAI error shape for a full generation queue.
pub(crate) fn queue_full_response() -> Response {
    crate::queue::with_retry_after(error_response(
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        crate::queue::QUEUE_FULL_MESSAGE.to_string(),
    ))
}

pub(crate) fn gen_error_response(e: GenError) -> Response {
    match e {
        GenError::Runtime(e) => error_response(status_for(&e), e.to_string()),
        GenError::Join(m) => error_response(axum::http::StatusCode::INTERNAL_SERVER_ERROR, m),
    }
}

/// `GET /health`. Reads only the registry's in-memory row count, so it answers
/// even while a generation holds the runner's lock. It deliberately omits
/// model identities and build metadata because this route is exempt from
/// authentication and exists only as a liveness/readiness probe.
pub async fn health(State(state): State<crate::ServerState>) -> Response {
    let rows = state.registry.rows();
    let images_ready = state
        .image_provider
        .as_ref()
        .is_some_and(|provider| !provider.models().is_empty());
    let audio_ready = state
        .audio
        .as_ref()
        .is_some_and(|audio| !audio.provider.models().is_empty());
    Json(serde_json::json!({
        "status": "ok",
        "state": if rows.is_empty() && !images_ready && !audio_ready { "empty" } else { "ready" },
    }))
    .into_response()
}

/// `GET /v1/models`. One entry per public model identity. This is what an
/// OpenAI client's model picker (and Claude Code's gateway model discovery)
/// reads.
pub async fn models(State(state): State<crate::ServerState>) -> Response {
    let created = now_unix();
    let mut data = state
        .registry
        .rows()
        .into_iter()
        .flat_map(|row| {
            let max_context = row.max_context;
            row.ids()
                .map(|id| {
                    serde_json::json!({
                        "id": id,
                        "display_name": id,
                        "object": "model",
                        "created": created,
                        "owned_by": "mference",
                        "context_window": max_context,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if let Some(provider) = &state.image_provider {
        data.extend(provider.models().into_iter().map(|id| {
            serde_json::json!({
                "display_name": id,
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": "turbospark",
                "capabilities": ["image_generation"],
            })
        }));
    }
    if let Some(audio) = &state.audio {
        data.extend(audio.provider.models().into_iter().map(|m| {
            serde_json::json!({
                "display_name": m.id,
                "id": m.id,
                "object": "model",
                "created": created,
                "owned_by": "turbospark",
                "capabilities": [m.task.as_str()],
            })
        }));
    }
    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

/// `GET /v1/models/:model`. Returns model details if `:model` names an
/// attached model.
pub async fn model_detail(
    State(state): State<crate::ServerState>,
    Path(model_id): Path<String>,
) -> Response {
    // Matched against the ROWS rather than through `registry.resolve`, which
    // would hand back the only model for any name at all under the
    // single-model fallback (`registry.rs`) -- correct for serving a
    // generation and wrong for a lookup, where the whole question is whether
    // this exact id exists.
    if let Some((id, max_context)) = state.registry.rows().into_iter().find_map(|row| {
        let max_context = row.max_context;
        row.ids()
            .find(|id| *id == model_id)
            .map(|id| (id.to_string(), max_context))
    }) {
        Json(serde_json::json!({
            "id": id,
            "object": "model",
            "created": now_unix(),
            "owned_by": "mference",
            "context_window": max_context,
        }))
        .into_response()
    } else if state
        .image_provider
        .as_ref()
        .is_some_and(|provider| provider.models().contains(&model_id))
    {
        Json(serde_json::json!({
            "id": model_id,
            "object": "model",
            "created": now_unix(),
            "owned_by": "turbospark",
            "capabilities": ["image_generation"],
        }))
        .into_response()
    } else if let Some(audio) = state.audio.as_ref().and_then(|audio| {
        audio
            .provider
            .models()
            .into_iter()
            .find(|m| m.id == model_id)
    }) {
        Json(serde_json::json!({
            "id": audio.id,
            "object": "model",
            "created": now_unix(),
            "owned_by": "turbospark",
            "capabilities": [audio.task.as_str()],
        }))
        .into_response()
    } else {
        (
            axum::http::StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "error": {
                    "message": format!("The model '{model_id}' does not exist"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            })),
        )
            .into_response()
    }
}

/// `POST /v1/chat/completions`. OpenAI-compatible chat completions endpoint,
/// supporting both non-streaming responses and SSE token streaming.
pub async fn chat_completions(
    State(state): State<crate::ServerState>,
    tag: Option<axum::Extension<crate::observe::RequestTag>>,
    lease_slot: axum::Extension<RequestLeaseSlot>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    let model = match resolve_backend(
        &state,
        &lease_slot.0,
        tag.map(|t| t.0),
        Some(request.model.as_str()),
        request.stream.unwrap_or(false),
    )
    .await
    {
        Ok(m) => m,
        Err(response) => return response,
    };
    if let Some(message) = unsupported_request_field(&request) {
        return error_response(axum::http::StatusCode::BAD_REQUEST, message);
    }
    // Reserved before the plan, so a refused request costs no tokenizing, and
    // before either branch: a streaming 200 cannot turn into a 429.
    let ticket = match crate::queue::reserve(model.as_ref()) {
        Ok(ticket) => ticket,
        Err(crate::queue::QueueFull) => return queue_full_response(),
    };
    // Planned here as well as inside `run_guarded` so an unparseable request
    // is still refused with a 400 before any generation starts. The guarded
    // path re-plans because a retry turn changes the messages.
    let (request, planned) = plan_off_worker(&model, request).await;
    let mut planned = match planned {
        Ok(p) => p,
        Err(e) => return error_response(axum::http::StatusCode::BAD_REQUEST, e),
    };

    let tools = tool_names(&request);
    // Re-read rather than threaded out of `plan`: `plan` already REFUSED an
    // unparseable value, so this cannot fail by the time it is reached, and
    // the pairing with `tool_names` above keeps both request-derived inputs
    // to the decoder in one place.
    let effort = reasoning_effort(&request, model.default_reasoning())
        .unwrap_or_else(|_| model.default_reasoning());
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    // **AN IMAGE THIS SERVER COULD NOT SERVE, OR AN OpenAI FIELD THIS
    // SERVER DOES NOT HONOUR, IS REPORTED** (ROADMAP M-V8, then widened
    // here) -- on the same header `/v1/messages` uses. Neither has a place
    // in OpenAI's own response shape, so this is an extension rather than a
    // translation, and the alternative is what shipped before: a plausible
    // answer with nothing anywhere saying part of the request was ignored.
    // Computed once, before either branch, so it applies identically to the
    // streaming and non-streaming responses below.
    let degraded = merge_degradation(
        openai_request_warnings(&request),
        planned.dropped_images.take(),
    );
    let cancel = crate::cancel::new_cancel();

    let mut response = if request.stream.unwrap_or(false) {
        stream_response(
            model,
            planned,
            tools,
            effort,
            &request,
            include_usage,
            cancel,
            ticket,
        )
    } else {
        // `run_guarded` plans again once admitted. Kept, this copy (pixels
        // included) would sit through the whole wait and the generation.
        drop(planned);
        // Set if THIS async fn's own future is dropped (client gone) before
        // `run_guarded` resolves -- the generation it `.await`s keeps
        // running on a detached blocking task otherwise. Defused right
        // after the await, whatever it returned: there is nothing left a
        // later drop of this function could usefully cancel.
        let mut guard = crate::cancel::CancelGuard::new(cancel.clone());
        let result = run_guarded(model, &request, effort, cancel, ticket).await;
        guard.defuse();
        let generated = match result {
            Ok(r) => r,
            Err(e) => return gen_error_response(e),
        };
        let mut body = completion_response(
            request_id("chatcmpl-"),
            now_unix(),
            request.model,
            generated.text,
            generated.reasoning,
            generated.calls,
            generated.decode.reason,
            generated.decode.prompt_tokens as u32,
            generated.decode.new_tokens as u32,
        );
        // Set here, not in `completion_response`: `/v1/messages` translates
        // that object and its usage fields mean something else.
        if let Some(usage) = &mut body.usage {
            usage.prompt_tokens_details = Some(prompt_tokens_details(&generated.decode));
        }
        Json(WithTimings {
            body,
            timings: Some(Timings::from(&generated.decode)),
        })
        .into_response()
    };
    if let Some(note) = degraded.and_then(|v| v.parse().ok()) {
        response
            .headers_mut()
            .insert(crate::DEGRADATION_HEADER, note);
    }
    response
}

/// **A TOOL-CARRYING REQUEST IS BUFFERED WHEN GUARDRAILS ARE ON, and every
/// other request streams exactly as it always did.**
///
/// The guardrails need the whole generation before they can reach a verdict: a
/// call to rescue is one the decoder did not parse, so it is indistinguishable
/// from prose until the turn ends, and a retry re-generates from scratch. Emit
/// deltas live and both repairs become unavailable -- the markup is already on
/// the wire.
///
/// So a request carrying tools generates to completion, is inspected, and is
/// then re-framed as the SSE sequence it would have produced. The cost is
/// real and is taken knowingly: time-to-first-token becomes time-to-last-token
/// for that turn, roughly 5-10 s at this engine's 20-45 tok/s. The alternative
/// is guardrails that do nothing for the client that motivated them -- Claude
/// Code sends `stream: true` WITH tools -- and a `forge-guardrails-proxy` in
/// front would buffer identically.
///
/// The condition is keyed on the request carrying tools, which is what keeps
/// ordinary chat traffic on the live path byte for byte (the same shape as
/// Gotcha 12's third condition and Gotcha 7's prompt split).
#[allow(clippy::too_many_arguments)]
fn stream_response(
    model: AppState,
    planned: Planned,
    tools: ToolSet,
    effort: ReasoningEffort,
    request: &ChatCompletionRequest,
    include_usage: bool,
    cancel: crate::cancel::Cancel,
    ticket: Option<crate::queue::QueueTicket>,
) -> Response {
    if !tools.is_empty() && model.guardrails().active() {
        return buffered_stream_response(
            model,
            request.clone(),
            effort,
            include_usage,
            cancel,
            ticket,
        );
    }
    let model_name = request.model.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(crate::cancel::STREAM_BACKLOG);
    let id = request_id("chatcmpl-");
    let created = now_unix();
    let cancel_for_task = cancel.clone();

    // The FIFO gate's acquisition point for this endpoint's live-stream
    // path (the non-streaming and buffered arms acquire inside
    // `run_guarded`). The ticket was reserved by the handler. See `queue.rs`.
    let turn = QueuedTurn::new(planned, request, ticket.as_ref());
    let gate = ticket;
    let cancel_for_gate = cancel.clone();
    tokio::spawn(async move {
        let _ = crate::queue::run_gated(gate, &cancel_for_gate, move || {
            let send_last = |chunk: anyllm_translate::openai::streaming::ChatCompletionChunk,
                             timings: Option<Timings>| {
                // The second, faster disconnect signal: a chunk send failing
                // means the receiver -- and so the `CancelOnDrop`-wrapped
                // stream around it -- is already gone. `CancelOnDrop` catches
                // the same event independent of whether a send was ever
                // attempted (a long prefill sends none), so this is a speed-up
                // for the common case rather than the only detector. A full
                // backlog (client connected but not reading) cancels too.
                let wire = WithTimings {
                    body: chunk,
                    timings,
                };
                crate::cancel::send_or_cancel(
                    &tx,
                    Event::default().data(serde_json::to_string(&wire).unwrap_or_default()),
                    &cancel_for_task,
                );
            };
            let send = |chunk| send_last(chunk, None);
            send(completion_chunk(
                id.clone(),
                created,
                model_name.clone(),
                role_delta(),
                None,
            ));

            let mut call_index = 0u32;
            let flag = crate::cancel::as_cancel_flag(&cancel_for_task);
            let result = stream_turn(&model, turn, &tools, effort, &flag, &mut |piece| {
                let delta = match piece {
                    Piece::Text(text) => text_delta(text),
                    Piece::Reasoning(text) => reasoning_delta(text),
                    Piece::Tool(call) => {
                        call_index += 1;
                        tool_call_delta(call_index - 1, call)
                    }
                };
                send(completion_chunk(
                    id.clone(),
                    created,
                    model_name.clone(),
                    delta,
                    None,
                ));
            });

            match result {
                // A cancelled generation is discarded silently: the client that
                // would read a finish chunk or an error event is the one
                // already gone, and sending either into a dropped receiver is
                // both pointless and (per `send`, above) itself an error.
                Ok((r, _)) if r.reason == runtime::StopReason::Cancelled => return,
                Ok((r, _)) => {
                    // `timings` goes on whichever chunk is last.
                    let finish = completion_chunk(
                        id.clone(),
                        created,
                        model_name.clone(),
                        Default::default(),
                        Some(crate::response::finish_reason_for(r.reason, call_index > 0)),
                    );
                    let timings = Some(Timings::from(&r));
                    if include_usage {
                        send(finish);
                        send_last(
                            crate::response::usage_chunk(
                                id.clone(),
                                created,
                                model_name.clone(),
                                &r,
                            ),
                            timings,
                        );
                    } else {
                        send_last(finish, timings);
                    }
                }
                // A failed run is not a completed one: report it as a FRAMED
                // `error` event -- a client dispatches on the `event:` line, and
                // a bare `data:` line is indistinguishable from a chunk it does
                // not recognise. `[DONE]` follows it below, which is worse than
                // silence: it is the sentinel that says the stream finished
                // NORMALLY, so a client reading past the error would see success.
                Err(e) => {
                    let body = serde_json::json!({
                        "error": {"message": e.to_string(), "type": "server_error"}
                    });
                    let _ = tx.try_send(Event::default().event("error").data(body.to_string()));
                    return;
                }
            }
            let _ = tx.try_send(Event::default().data("[DONE]"));
        })
        .await;
    });

    let stream: std::pin::Pin<
        Box<dyn Stream<Item = Result<Event, std::convert::Infallible>> + Send>,
    > = Box::pin(
        crate::cancel::CancelOnDrop::new(tokio_stream::wrappers::ReceiverStream::new(rx), cancel)
            .map(Ok),
    );
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(SSE_KEEP_ALIVE))
        .into_response()
}

/// The guarded generation, re-framed as the SSE sequence the live path would
/// have produced.
///
/// **THE CHUNK ORDER IS LOAD BEARING and is not cosmetic.** Anthropic's
/// `StreamingTranslator` is a state machine over this exact sequence (crate
/// Gotcha 6): it opens the message on the first chunk carrying a role, opens a
/// thinking block on the first reasoning delta and closes it on the first
/// content delta without reopening. Reordering these -- content before
/// reasoning, or a finish chunk before the tool calls -- produces malformed
/// Anthropic events rather than an error, so `/v1/messages` inherits its
/// correctness from this function keeping role, reasoning, content, tool
/// calls, finish.
fn buffered_stream_response(
    model: AppState,
    request: ChatCompletionRequest,
    effort: ReasoningEffort,
    include_usage: bool,
    cancel: crate::cancel::Cancel,
    ticket: Option<crate::queue::QueueTicket>,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
    let id = request_id("chatcmpl-");
    let created = now_unix();
    let model_name = request.model.clone();
    let cancel_for_stream = cancel.clone();

    tokio::spawn(async move {
        let send_last = |chunk: anyllm_translate::openai::streaming::ChatCompletionChunk,
                         timings: Option<Timings>| {
            let wire = WithTimings {
                body: chunk,
                timings,
            };
            let _ =
                tx.send(Event::default().data(serde_json::to_string(&wire).unwrap_or_default()));
        };
        let send = |chunk| send_last(chunk, None);
        let chunk = |delta, finish| {
            completion_chunk(id.clone(), created, model_name.clone(), delta, finish)
        };

        // Nothing is sent until the whole generation is done, so `send`'s
        // own failure detection cannot fire during it -- `CancelOnDrop`
        // below is the ONLY signal this path has that the client is gone,
        // which is exactly why the plan calls this path out separately.
        match run_guarded(model, &request, effort, cancel, ticket).await {
            // Discarded silently, same contract as the live path: the
            // client that would read this turn is the one already gone.
            Ok(generated) if generated.decode.reason == runtime::StopReason::Cancelled => return,
            Ok(generated) => {
                send(chunk(role_delta(), None));
                if !generated.reasoning.is_empty() {
                    send(chunk(reasoning_delta(generated.reasoning), None));
                }
                if !generated.text.is_empty() {
                    send(chunk(text_delta(generated.text), None));
                }
                let has_calls = !generated.calls.is_empty();
                for (index, call) in generated.calls.into_iter().enumerate() {
                    send(chunk(tool_call_delta(index as u32, call), None));
                }
                let finish = chunk(
                    Default::default(),
                    Some(crate::response::finish_reason_for(
                        generated.decode.reason,
                        has_calls,
                    )),
                );
                let timings = Some(Timings::from(&generated.decode));
                if include_usage {
                    send(finish);
                    send_last(
                        crate::response::usage_chunk(
                            id.clone(),
                            created,
                            model_name.clone(),
                            &generated.decode,
                        ),
                        timings,
                    );
                } else {
                    send_last(finish, timings);
                }
            }
            // Same contract as the live path: a failed run is not a
            // completed one, so it is a FRAMED `error` event -- never a bare
            // `data:` line followed by the "finished normally" sentinel.
            Err(e) => {
                let message = match e {
                    GenError::Runtime(e) => e.to_string(),
                    GenError::Join(m) => m,
                };
                let body = serde_json::json!({
                    "error": {"message": message, "type": "server_error"}
                });
                let _ = tx.send(Event::default().event("error").data(body.to_string()));
                return;
            }
        }
        let _ = tx.send(Event::default().data("[DONE]"));
    });

    let stream: std::pin::Pin<
        Box<dyn Stream<Item = Result<Event, std::convert::Infallible>> + Send>,
    > = Box::pin(
        crate::cancel::CancelOnDrop::new(
            tokio_stream::wrappers::UnboundedReceiverStream::new(rx),
            cancel_for_stream,
        )
        .map(Ok),
    );
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(SSE_KEEP_ALIVE))
        .into_response()
}
