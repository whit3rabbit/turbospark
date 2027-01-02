//! OpenAI- and Anthropic-compatible generation server on loopback:
//! request/response envelopes, SSE streaming framing, and the axum router,
//! wired to `turbospark-runtime`'s raw-completion loop. Ported from the intent
//! of `Sources/MferenceServer` (an OpenAI-compatible
//! `/v1/chat/completions` endpoint), plus an Anthropic `/v1/messages`
//! endpoint that renders the same generation through `anyllm_translate` so
//! Anthropic-native clients need no proxy in between. The same core also
//! serves OpenAI's legacy `/v1/completions` and `/v1/responses`, an
//! OpenAI-shaped `/v1/embeddings`, and Ollama-compatible `/api/*` routes
//! (NDJSON rather than SSE); `build_router`'s own route list is the
//! authoritative one. Two backends implement
//! [`ChatModel`]: [`ScriptedChatModel`] (portable, fixed logit sequence, what
//! the tests drive) and [`RealChatModel`] (macOS only, a real
//! `RealForwardRunner` forward pass against a `.gturbo` install). Model
//! dialect auto-selection is the tokenizer's job here, not the server's.

pub mod audio;
#[cfg(target_os = "macos")]
pub mod audio_real;
mod auth;

// Resolution may open installed models synchronously. Keep that complete path off
// request workers and cap how many requests can submit it to Tokio's blocking pool.
mod bounded_resolve {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use tokio::sync::Semaphore;

    use crate::registry::{ModelRegistry, Resolution};

    const DEFAULT_MAX_CONCURRENT_RESOLUTIONS: usize = 4;

    #[derive(Clone, Copy)]
    pub(crate) enum ResolutionKind {
        Chat,
        Embedding,
    }

    pub(crate) enum ResolveError {
        Saturated,
        WorkerFailed,
    }

    #[derive(Clone)]
    pub(crate) struct BoundedResolveExecutor {
        slots: Arc<Semaphore>,
    }

    impl Default for BoundedResolveExecutor {
        fn default() -> Self {
            Self::new(
                NonZeroUsize::new(DEFAULT_MAX_CONCURRENT_RESOLUTIONS)
                    .expect("default resolution limit is nonzero"),
            )
        }
    }

    impl BoundedResolveExecutor {
        pub(crate) fn new(max_concurrent: NonZeroUsize) -> Self {
            Self {
                slots: Arc::new(Semaphore::new(max_concurrent.get())),
            }
        }

        pub(crate) async fn resolve(
            &self,
            registry: Arc<dyn ModelRegistry>,
            requested: Option<String>,
            kind: ResolutionKind,
        ) -> Result<Resolution, ResolveError> {
            // Reserve before submitting work. Saturated requests return here,
            // without adding another closure to Tokio's blocking pool queue.
            let permit = Arc::clone(&self.slots)
                .try_acquire_owned()
                .map_err(|_| ResolveError::Saturated)?;

            tokio::task::spawn_blocking(move || {
                // Keep the slot until resolution/load ends, even if the HTTP
                // future is cancelled while the blocking closure is running.
                let _permit = permit;
                match kind {
                    ResolutionKind::Chat => registry.resolve(requested.as_deref()),
                    ResolutionKind::Embedding => registry.resolve_embedding(requested.as_deref()),
                }
            })
            .await
            .map_err(|_| ResolveError::WorkerFailed)
        }
    }
}
mod cancel;
mod completions;
#[cfg(target_os = "macos")]
mod coreml_embedding_model;
pub mod cua;
mod embeddings;
#[cfg(target_os = "macos")]
mod encoder_model;
mod guardrails;
mod handler;
mod host_check;
mod images;
pub mod lumine;
mod messages;
mod metrics;
mod model;
pub mod observe;
mod ollama;
mod queue;
#[cfg(target_os = "macos")]
mod real_model;
#[cfg(target_os = "macos")]
#[cfg(test)]
#[path = "real_model_tests.rs"]
mod real_model_tests;
pub mod registry;
mod response;
mod responses;
mod timings;
pub mod vision;

/// The header both routes report a degraded request on.
///
/// `anyllm_translate`'s own spelling, kept for `/v1/messages` where it
/// originated, and reused on `/v1/chat/completions` since ROADMAP M-V8 --
/// one client-visible mechanism rather than two names for the same signal.
pub(crate) const DEGRADATION_HEADER: &str = "x-anyllm-degradation";

/// axum 0.7's own default (2 MiB) is smaller than a single base64-encoded
/// photo: every image this server accepts arrives as JSON body text, so a
/// realistic multi-image chat request routinely exceeds it and gets a bare
/// plain-text 413 from the framework -- neither this crate's own JSON error
/// shape nor the `x-anyllm-degradation` header a too-large-to-serve image
/// gets everywhere else. 25 MiB is generous for several photos in one
/// request while still bounding the worst case; `vision::MAX_IMAGES_PER_REQUEST`
/// bounds image COUNT separately, since a body limit alone does not stop a
/// request from splitting its budget across an unreasonable number of tiny
/// images.
const MAX_REQUEST_BODY_BYTES: usize = 25 * 1024 * 1024;

/// All paths registered on a full server (including audio routes).
/// Used by contract tests to keep OpenAPI specs in step with the router.
pub const SERVER_ROUTE_PATHS: &[&str] = &[
    "/health",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/models",
    "/v1/models/{model}",
    "/v1/embeddings",
    "/api/tags",
    "/api/version",
    "/api/show",
    "/api/chat",
    "/api/generate",
    "/api/embeddings",
    "/api/embed",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/audio/transcriptions/realtime",
    "/v1/audio/speech",
    "/v1/audio/generate",
    "/v1/audio/jobs/{id}",
    "/v1/audio/jobs/{id}/result",
    "/v1/audio/models",
    "/v1/audio/models/{id}",
    "/v1/metrics",
];

pub use audio::{
    AudioError, AudioModelInfo, AudioProvider, AudioTask, GenerateRequest, GeneratedAudio,
    SpeechRequest, SpeechStream, TranscribeRequest, TranscribedSegment, Transcription,
};
#[cfg(target_os = "macos")]
/// EmbeddingGemma 2 on Core ML as an embedding backend.
pub use coreml_embedding_model::{open_embedding_model, CoreMlEmbeddingModel};
#[cfg(target_os = "macos")]
/// Embedding model running encoder forward passes for embeddings.
pub use encoder_model::RealEncoderModel;
/// Tool-call guardrail configuration: rescue parsing, argument validation,
/// and the retry budget.
pub use guardrails::GuardrailConfig;
/// Shared application state for request handling.
pub use handler::AppState;
pub use images::{
    ImageError, ImageGenerateRequest, ImageLora, ImageProvider, MAX_IMAGE_PROMPT_BYTES,
};
/// Trait and canned test backend for chat generation.
pub use model::{ChatModel, ScriptedChatModel};
pub use queue::{GenerationPermit, GenerationQueue, QueueFull, QueueTicket, DEFAULT_MAX_QUEUED};
#[cfg(target_os = "macos")]
/// GPU-backed chat model running real forward passes against `.gturbo` installs.
pub use real_model::RealChatModel;

// The wire envelopes are `anyllm_translate`'s types, re-exported under the
// names this crate has always used so callers see one surface.
pub use anyllm_translate::anthropic::{MessageCreateRequest, MessageResponse};
pub use anyllm_translate::openai::streaming::ChatCompletionChunk;
pub use anyllm_translate::openai::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ChatUsage, Choice,
};

use std::num::NonZeroUsize;
use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;

/// Options [`build_router_with_options`] takes beyond the shared
/// [`ServerState`]. A struct rather than a bare `Option<String>` parameter so
/// a future option (a CORS policy, say) has somewhere to land without another
/// signature change; `Default` gives `build_router` its zero-option case for
/// free.
#[derive(Default, Clone)]
pub struct RouterOptions {
    /// Require this key on every request except `GET /health`. `None`
    /// (the default) leaves the router unauthenticated, but then every route
    /// except `/health` refuses a `Host` that does not name loopback
    /// (`host_check`), since a keyless server only binds loopback.
    pub api_key: Option<String>,
    /// Where request and generation events go. `None` (the default) means
    /// nothing is recorded and no event is even BUILT
    /// (`observe::record`), which is what keeps every pre-observer caller
    /// -- the whole integration suite among them -- on the exact path it had.
    pub observer: Option<Arc<dyn observe::ServerObserver>>,
}

/// What axum's `State` carries: which models are attached, and who is
/// watching.
///
/// **[`handler::AppState`] KEEPS ITS NAME AND ITS MEANING**, which is what
/// makes routing by model id a small change rather than a sweep. It is still
/// `Arc<dyn ChatModel>` -- one resolved backend -- and every internal
/// function that takes one (`plan`, `run_full`, `stream_blocking`,
/// `needs_decoder`, `run_guarded`, ...) is untouched. Only the axum entry
/// points take a `ServerState`, and each one's first act is to resolve it
/// down to an `AppState`.
#[derive(Clone)]
pub struct ServerState {
    pub(crate) registry: Arc<dyn registry::ModelRegistry>,
    pub(crate) resolve_executor: bounded_resolve::BoundedResolveExecutor,
    pub(crate) observer: Option<Arc<dyn observe::ServerObserver>>,
    pub(crate) ids: Arc<observe::RequestIds>,
    pub(crate) image_provider: Option<Arc<dyn ImageProvider>>,
    pub(crate) audio: Option<audio::AudioState>,
    pub(crate) text_metrics: Arc<metrics::TextMetrics>,
    /// The Lumine2 agent session, when `--lumine-window` enabled it.
    pub(crate) lumine: Option<Arc<lumine::LumineSession>>,
    /// The model behind `/v1/cua/*`, when `--cua` enabled it.
    pub(crate) cua: Option<Arc<cua::CuaService>>,
}

impl ServerState {
    pub fn new(registry: Arc<dyn registry::ModelRegistry>) -> Self {
        Self {
            registry,
            resolve_executor: bounded_resolve::BoundedResolveExecutor::default(),
            observer: None,
            ids: Arc::new(observe::RequestIds::default()),
            image_provider: None,
            audio: None,
            text_metrics: Arc::default(),
            lumine: None,
            cua: None,
        }
    }

    /// Serves the Lumine2 agent API under `/lumine` ([`lumine`]).
    pub fn with_lumine(mut self, session: lumine::LumineSession) -> Self {
        self.lumine = Some(Arc::new(session));
        self
    }

    /// Serves computer-use steps from `model` ([`cua`]).
    pub fn with_cua(mut self, model: Arc<dyn cua::CuaModel>) -> Self {
        self.cua = Some(Arc::new(cua::CuaService::new(model)));
        self
    }

    pub fn with_image_provider(mut self, provider: Arc<dyn ImageProvider>) -> Self {
        self.image_provider = Some(provider);
        self
    }

    /// Attaches speech-to-text, text-to-speech and music generation. The
    /// `/v1/audio/*` routes exist only on a state that has one, so an
    /// embedding host that sets none keeps them off its route surface.
    pub fn with_audio_provider(mut self, provider: Arc<dyn AudioProvider>) -> Self {
        self.audio = Some(audio::AudioState::new(provider));
        self
    }
}

impl ServerState {
    /// Sets the maximum number of blocking model resolutions this server can
    /// run at once. Additional inference requests receive a retryable 503.
    pub fn with_max_concurrent_resolutions(mut self, max_concurrent: NonZeroUsize) -> Self {
        self.resolve_executor = bounded_resolve::BoundedResolveExecutor::new(max_concurrent);
        self
    }
}
/// So `build_router(model)` keeps compiling for every caller that predates
/// the registry, this crate's integration tests included.
impl From<Arc<dyn ChatModel>> for ServerState {
    fn from(model: Arc<dyn ChatModel>) -> Self {
        Self::new(Arc::new(registry::SingleModel::new(model)))
    }
}

impl From<Arc<dyn registry::ModelRegistry>> for ServerState {
    fn from(registry: Arc<dyn registry::ModelRegistry>) -> Self {
        Self::new(registry)
    }
}

/// [`build_router`] with no options: no auth. Every existing caller of this
/// function -- the integration tests in `tests/`, and the FFI's future
/// in-process server -- keeps the exact behavior it had before
/// [`RouterOptions`] existed.
///
/// See [`build_router_with_options`] for the route list.
pub fn build_router(state: impl Into<ServerState>) -> Router {
    build_router_with_options(state, RouterOptions::default())
}

/// Builds the Axum router bound to `state` with the following routes:
///
/// - `GET /health`: liveness/readiness probe, no generation lock taken,
///   and NEVER behind `options.api_key` -- an auth check answers "who are
///   you", and a liveness probe answering "no" to an unauthenticated caller
///   would be indistinguishable from the process being down.
/// - `POST /v1/chat/completions`: OpenAI-compatible chat completion endpoint
/// - `POST /v1/completions`: OpenAI's legacy raw-prompt completion endpoint
/// - `POST /v1/responses`: OpenAI's Responses API endpoint
/// - `POST /v1/messages`: Anthropic-compatible messages endpoint
/// - `POST /v1/messages/count_tokens`: Anthropic's count-only endpoint (no generation)
/// - `GET /v1/models`: OpenAI-compatible list of available models
/// - `GET /v1/models/:model`: OpenAI-compatible model detail endpoint
///
/// With `options.api_key` set, every route above `/health` requires
/// `x-api-key: <key>` or `Authorization: Bearer <key>` (`crates/server/src/
/// auth.rs`, `crates/server/CLAUDE.md` Gotcha 26); the layer is applied to a
/// sub-router BEFORE it merges with the unauthenticated `/health` route, so
/// merging cannot leak it onto that one.
pub fn build_router_with_options(state: impl Into<ServerState>, options: RouterOptions) -> Router {
    let mut state = state.into();
    state.observer = options.observer.clone();

    let protected = Router::new()
        .route("/v1/chat/completions", post(handler::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/responses", post(responses::responses))
        // Image prompts are short text, so this route gets a far smaller body
        // cap than the shared one below. A handler-level layer runs inside the
        // router-wide layer and overrides it for this route only.
        .route(
            "/v1/images/generations",
            post(images::generations).layer(axum::extract::DefaultBodyLimit::max(
                images::MAX_IMAGE_REQUEST_BODY_BYTES,
            )),
        )
        .route("/v1/images/edits", post(images::edits_unsupported))
        .route("/v1/messages", post(messages::messages))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1/models", get(handler::models))
        .route("/v1/models/{model}", get(handler::model_detail))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/api/tags", get(ollama::tags))
        .route("/api/version", get(ollama::version))
        .route("/api/show", post(ollama::show))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .route("/api/embeddings", post(embeddings::ollama_embeddings))
        .route("/api/embed", post(embeddings::ollama_embed))
        // Text series always; the audio series join them when attached.
        .route("/v1/metrics", get(metrics::metrics_endpoint));
    // Only with `--lumine-window`: its routes hold one agent session's state.
    // Inside `protected`, so the key or loopback check covers them.
    let protected = if state.lumine.is_some() {
        protected.merge(lumine::router())
    } else {
        protected
    };
    // Only with `--cua`, and inside `protected` for the same reason.
    let protected = if state.cua.is_some() {
        protected.merge(cua::router())
    } else {
        protected
    };
    let protected = protected
        // Explicit rather than left at axum's 2 MiB default -- see
        // `MAX_REQUEST_BODY_BYTES`'s own doc. `/health` is unaffected: it
        // carries no body and is never a member of this router.
        .layer(axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES));
    // Audio routes get their own, larger body limit and are merged AFTER the
    // chat router's 25 MiB layer so that layer does not wrap them. They still
    // join `protected` before the auth layer below.
    let protected = if state.audio.is_some() {
        protected.merge(audio_router())
    } else {
        protected
    };
    let protected = match options.api_key {
        Some(key) => protected.layer(axum::middleware::from_fn_with_state(
            auth::ApiKey(key.into()),
            auth::require_api_key,
        )),
        // No key means a loopback bind, where a DNS-rebinding page would
        // otherwise be same-origin. See `host_check`. Inside `protected` so
        // `/health` stays exempt, and inside the observer so a refusal is
        // recorded like a 401.
        None => protected.layer(axum::middleware::from_fn(host_check::require_loopback_host)),
    };

    let router = Router::new()
        .route("/health", get(handler::health))
        .merge(protected);

    // **APPLIED TO THE MERGED ROUTER, AFTER THE AUTH LAYER, AND THOSE ARE
    // TWO SEPARATE PROPERTIES WITH TWO SEPARATE TESTS.** A console that
    // cannot show a REJECTED request is missing the rows somebody opened it
    // to find, and neither half alone gets there.
    //
    // WHICH ROUTER decides `/health` coverage. Moving this onto `protected`
    // (which reads as tidier, since that is where the other layer goes)
    // leaves `/health` unobserved: it was never a member of that router.
    // Mutation-checked -- that change reddens
    // `health_is_observed_even_though_it_is_exempt_from_auth` and NOTHING
    // else, the 401 case included.
    //
    // WHEN, relative to `auth`, decides the 401 coverage, and it survives
    // the move above because a later `.layer()` still wraps an earlier one.
    // Applying this one BEFORE the auth layer puts it inside: the rejection
    // returns from the outer layer and never reaches this code. That
    // mutation reddens `a_request_rejected_by_auth_is_still_recorded`.
    //
    // With no observer configured the layer is not added at all, so every
    // pre-observer caller pays nothing.
    let router = match options.observer {
        Some(_) => router.layer(axum::middleware::from_fn_with_state(
            state.clone(),
            observe_layer,
        )),
        None => router,
    };

    router
        .layer(axum::middleware::from_fn(handler::request_lease_layer))
        .with_state(state)
}

fn audio_router() -> Router<ServerState> {
    use axum::routing::delete;
    Router::new()
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route(
            "/v1/audio/translations",
            post(audio::translations_unsupported),
        )
        .route("/v1/audio/transcriptions/realtime", get(audio::realtime))
        .route("/v1/audio/speech", post(audio::speech))
        .route("/v1/audio/generate", post(audio::generate))
        .route(
            "/v1/audio/jobs/{id}",
            get(audio::get_job).delete(audio::delete_job),
        )
        .route("/v1/audio/jobs/{id}/result", get(audio::get_job_result))
        .route(
            "/v1/audio/models",
            get(audio::list_models).post(audio::load_model),
        )
        .route("/v1/audio/models/{id}", delete(audio::delete_model))
        .layer(axum::extract::DefaultBodyLimit::max(
            audio::MAX_AUDIO_UPLOAD_BYTES,
        ))
}

/// Mints a request id, records the HTTP-level facts around a request, and
/// puts the id where a handler can find it.
///
/// It cannot see anything about generation -- see [`observe`]'s header for
/// why the counters come from the handlers instead.
async fn observe_layer(
    axum::extract::State(state): axum::extract::State<ServerState>,
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let id = state.ids.next();
    let method = request.method().to_string();
    let path = request.uri().path().to_string();
    request.extensions_mut().insert(observe::RequestTag(id));

    observe::record(&state.observer, || observe::ServerEvent::RequestStarted {
        id,
        at_ms: observe::now_ms(),
        method,
        path,
    });

    let started = std::time::Instant::now();
    let mut response = next.run(request).await;
    let status = response.status().as_u16();
    let duration_ms = started.elapsed().as_millis() as u32;

    let error = if status >= 400 {
        let (parts, body) = response.into_parts();
        match axum::body::to_bytes(body, 64 * 1024).await {
            Ok(bytes) => {
                let err = extract_error_message(&bytes);
                response =
                    axum::response::Response::from_parts(parts, axum::body::Body::from(bytes));
                err
            }
            Err(_) => {
                response = axum::response::Response::from_parts(parts, axum::body::Body::empty());
                None
            }
        }
    } else {
        None
    };

    observe::record(&state.observer, || observe::ServerEvent::RequestFinished {
        id,
        status,
        duration_ms,
        error,
    });
    response
}

fn extract_error_message(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(bytes) {
        if let Some(err_obj) = val.get("error") {
            if let Some(msg) = err_obj.get("message").and_then(|m| m.as_str()) {
                return Some(msg.to_string());
            }
            if let Some(msg) = err_obj.as_str() {
                return Some(msg.to_string());
            }
        }
        if let Some(msg) = val.get("message").and_then(|m| m.as_str()) {
            return Some(msg.to_string());
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            let capped: String = trimmed.chars().take(1024).collect();
            return Some(capped);
        }
    }
    None
}

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type this crate uses throughout.
pub use foundation::TokenId;
