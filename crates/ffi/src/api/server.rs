//! In-process HTTP server C ABI entry points.

use std::os::raw::{c_char, c_int};
use turbospark_server::ImageError;

use crate::abi::{self, guard_result, parse_json_or_default};
use crate::server::{self, Server};
use crate::server_registry::DetachOutcome;
use crate::session;
use crate::strings;
use crate::wire;
use crate::{TsServer, TsSession};

/// The install directory's own file name, which is the canonical id a client
/// puts in a request's `model` field.
///
/// Matches `RealChatModel::open`'s convention rather than using the full
/// `model_path`: a path is not something a `GET /v1/models` row should echo,
/// and it is not something anyone would type into a client's model field.
/// The server additionally advertises a derived Claude Code discovery alias
/// for this id through its model list.
fn model_id_of(session: &session::Session) -> String {
    std::path::Path::new(&session.info.model_path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| session.info.model_path.clone())
}

/// Starts an in-process HTTP server and writes a handle to `out`.
///
/// `session` MAY BE NULL, meaning start with no model attached: the server
/// binds and answers `GET /health` (reporting `"state": "empty"`), and every
/// generation route returns 503 until `ts_server_attach_session` adds one.
/// That is the state a GUI starts a server in before the user has chosen
/// what to load. A non-null `session` is exactly equivalent to starting with
/// null and calling `ts_server_attach_session` immediately.
///
/// `options_json` may be null or `{}`. Recognised keys: `port` (0, the
/// default, asks the OS for one), `apiKey`, `allowRequestModelLoad` (the
/// default, `false`, refuses requests that name a model nobody attached),
/// `maxAttachedModels`, `maxAttachedModelBytes`, and `idleUnloadSeconds`.
///
/// The server keeps EVERY ATTACHED SESSION'S ENGINE ALIVE independently of
/// the `TsSession *` it came from: `ts_session_close` drops only the
/// caller's own reference, not the model the server is still serving. Stop
/// the server, or detach that one model, to release it.
/// `"on"` | `"off"` | absent, with the grammar and the meanings taken from
/// `turbospark-server --guardrails` rather than restated.
///
/// An unrecognized spelling is an ERROR and never a silent fallback: a host
/// sending `"disabled"` and getting guardrails anyway would have no way to
/// tell, and the whole point of the option is that the served path agrees
/// with what the host thinks it configured.
fn guardrails_config(raw: Option<&str>) -> Result<turbospark_server::GuardrailConfig, String> {
    match raw {
        None => Ok(turbospark_server::GuardrailConfig::default()),
        Some("on") => Ok(turbospark_server::GuardrailConfig::default()),
        Some("off") => Ok(turbospark_server::GuardrailConfig::OFF),
        Some(other) => Err(format!(
            "guardrails must be \"on\" or \"off\", got \"{other}\""
        )),
    }
}

fn reasoning_effort(raw: Option<&str>) -> Result<tokenizer::ReasoningEffort, String> {
    match raw {
        None => Ok(tokenizer::ReasoningEffort::Off),
        Some(s) => match s.trim().to_lowercase().as_str() {
            "off" => Ok(tokenizer::ReasoningEffort::Off),
            "low" => Ok(tokenizer::ReasoningEffort::Low),
            "medium" => Ok(tokenizer::ReasoningEffort::Medium),
            "high" => Ok(tokenizer::ReasoningEffort::High),
            "xhigh" | "extra_high" | "extrahigh" => Ok(tokenizer::ReasoningEffort::XHigh),
            other => Err(format!(
                "reasoning must be off, low, medium, high or xhigh, got \"{other}\""
            )),
        },
    }
}

#[no_mangle]
pub unsafe extern "C" fn ts_server_start(
    session: *const TsSession,
    options_json: *const c_char,
    out: *mut *mut TsServer,
) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err((abi::TS_ERR_INVALID_ARGUMENT, "out must not be null".into()));
        }
        let options = parse_json_or_default::<wire::ServerOptions>(options_json, "options")?;
        let guardrails = guardrails_config(options.guardrails.as_deref())
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let default_reasoning = reasoning_effort(options.default_reasoning.as_deref())
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let default_system = options.default_system.filter(|s| !s.trim().is_empty());
        // A byte ceiling is opt-in: the default bounds are the model-count
        // cap plus each model's own open-time load guard. `physical_memory`
        // answers 0 off macOS, where there is no probe and no real open
        // path either.
        let load_policy = crate::server::ServerLoadPolicy {
            allow_request_loads: options.allow_request_model_load.unwrap_or(false),
            residency: crate::server_registry::ResidencyPolicy {
                max_models: options
                    .max_attached_models
                    .unwrap_or(crate::server_registry::DEFAULT_MAX_ATTACHED_MODELS),
                max_bytes: options.max_attached_model_bytes.unwrap_or(u64::MAX),
            },
        };
        let server = Server::start(
            options.port,
            options.host,
            options.capture_text,
            options.api_key,
            guardrails,
            options.prefix_reuse,
            default_system,
            default_reasoning,
            load_policy,
        )
        .map_err(|e| (abi::TS_ERR_OPEN, e))?;
        if let Some(seconds) = options.idle_unload_seconds {
            server
                .set_idle_policy(crate::server_idle::IdlePolicy::from_seconds(seconds))
                .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        }
        if let Some(endpoint) = &options.hf_endpoint {
            if !endpoint.trim().is_empty() {
                catalog::set_hf_endpoint_override(Some(endpoint.trim().to_string()));
            }
        }
        // Attached AFTER the bind, through the same call a later attach
        // takes, so there is one code path rather than two. A failure here
        // drops `server`, which stops the thread it just started.
        if !session.is_null() {
            let session =
                session::borrow(session).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
            // BEFORE the attach, so the model's first served turn already
            // runs under the posture this server resolved. Attaching first
            // and applying after would leave a window where a request that
            // arrives immediately sees the session's own default instead.
            if let Some(enabled) = options.prefix_reuse {
                session.core().set_prefix_reuse_for_server(enabled);
            }
            server
                .attach(session.core(), model_id_of(session))
                .map_err(|e| (abi::TS_ERR_OPEN, e))?;
        }
        if let Some(emb) = &options.embedding_model {
            server
                .attach_embedding_model(emb)
                .map_err(|e| (abi::TS_ERR_OPEN, e))?;
        }
        #[cfg(target_os = "macos")]
        {
            for spec in &options.stt_models {
                server
                    .attach_audio_model(spec, turbospark_server::AudioTask::SpeechToText)
                    .map_err(|e| (abi::TS_ERR_OPEN, e))?;
            }
            for spec in &options.tts_models {
                server
                    .attach_audio_model(spec, turbospark_server::AudioTask::TextToSpeech)
                    .map_err(|e| (abi::TS_ERR_OPEN, e))?;
            }
            for spec in &options.music_models {
                server
                    .attach_audio_model(spec, turbospark_server::AudioTask::Music)
                    .map_err(|e| (abi::TS_ERR_OPEN, e))?;
            }
        }
        *out = Box::into_raw(Box::new(server));
        Ok(())
    })
}

/// Adds an open session's model to a running server, and writes the id
/// clients address it by to `out` (the install directory's own name).
///
/// **REFUSES A DUPLICATE ID RATHER THAN RENAMING IT.** The id is what a
/// request's `model` field names and what `ts_server_detach_model` keys on,
/// so a silently-suffixed second copy would be addressable under a name the
/// caller never learned, and a detach under the name they DO know would
/// remove the wrong one. Two sessions on one install directory is a caller
/// mistake and is reported as one.
///
/// The server holds its own reference to the session's engine from here on
/// (see `ts_server_start`).
#[no_mangle]
pub unsafe extern "C" fn ts_server_attach_session(
    server: *const TsServer,
    session: *const TsSession,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let session = session::borrow(session).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = server
            .attach(session.core(), model_id_of(session))
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&id, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Adds an embedding model to a running server, enabling `/v1/embeddings`,
/// `/api/embeddings`, and `/api/embed`.
///
/// Writes the attached model id to `out`.
#[no_mangle]
pub unsafe extern "C" fn ts_server_attach_embedding_model(
    server: *const TsServer,
    model_path: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let path = strings::required(model_path, "modelPath")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = server
            .attach_embedding_model(path)
            .map_err(|e| (abi::TS_ERR_OPEN, e))?;
        strings::emit(&id, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Removes a model from a running server by id, releasing the server's
/// reference to its engine.
///
/// Returns `TS_OK` when one was attached under `model_id` and
/// `TS_ERR_INVALID_ARGUMENT` when none was -- a detach of something that is
/// not there is reported rather than silently succeeding, because the
/// caller's own model list and this one have gone out of step and the whole
/// point of the call is to keep them together. `TS_ERR_BUSY` means a request is
/// still using the model, which stays attached.
#[no_mangle]
pub unsafe extern "C" fn ts_server_detach_model(
    server: *const TsServer,
    model_id: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = strings::required(model_id, "modelId")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        match server.detach(id) {
            DetachOutcome::Detached => Ok(()),
            DetachOutcome::Busy => Err((
                abi::TS_ERR_BUSY,
                format!(
                    "model '{id}' is still answering a request and stays attached; \
                     detach it again when the request has ended"
                ),
            )),
            DetachOutcome::NotAttached => Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                format!("no model with id '{id}' is attached to this server"),
            )),
        }
    })
}

/// Sets how long an attached model may sit unused before the server detaches
/// it and releases its weights. `seconds` of 0 turns the sweep off for
/// HOST-attached models, which is the default; a model an HTTP request
/// opened (`allowRequestModelLoad`) is still released after 30 idle minutes
/// by the same sweep. Takes effect on the next 30 s sweep, applies to every
/// model including ones attached later, and never detaches a model with a
/// request in flight.
#[no_mangle]
pub unsafe extern "C" fn ts_server_set_idle_unload(server: *const TsServer, seconds: u64) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .set_idle_policy(crate::server_idle::IdlePolicy::from_seconds(seconds))
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Signals the server to stop, blocks until its background thread has
/// actually exited, and frees the handle. Null is a no-op.
///
/// This is also what releases every attached model.
#[no_mangle]
pub unsafe extern "C" fn ts_server_stop(ptr: *mut TsServer) {
    // Guarded: stopping joins the server thread and drops every attached
    // model, any of whose Drop impls could panic.
    abi::guard_value((), || {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    })
}

/// `{ "port", "host", "modelId", "models", "authEnabled", "uptimeSeconds" }`.
///
/// `port` and `host` are the ACTUALLY bound pair, never the requested one --
/// `port: 0` in `ts_server_start`'s options asks the OS to choose. `modelId`
/// is the FIRST attached model and is there for a one-model reader; `models`
/// is the list that stays correct.
#[no_mangle]
pub unsafe extern "C" fn ts_server_info_json(ptr: *const TsServer, out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json =
            serde_json::to_string(&server.info()).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Takes up to `max` buffered request events and writes
/// `{ "events": [...], "dropped": N }` to `out`.
///
/// **DRAINING, NOT PEEKING: an event is returned exactly once.** A host polls
/// this on a timer and appends what it gets to its own log.
///
/// `max` bounds ONE call rather than the buffer. Anything over it stays
/// queued for the next poll, so a burst arrives late rather than being lost.
/// `max == 0` is read as "no bound", which is what a host draining before it
/// shuts down wants.
///
/// `dropped` counts events the ring discarded since the PREVIOUS poll,
/// oldest first, and is nonzero only for a host that stopped draining long
/// enough to overrun ~2,000 events. It is reported rather than swallowed
/// because a silently lossy log is indistinguishable from an idle server.
#[no_mangle]
pub unsafe extern "C" fn ts_server_poll_events_json(
    ptr: *const TsServer,
    max: u32,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let limit = if max == 0 { usize::MAX } else { max as usize };
        let json = serde_json::to_string(&server.drain_events(limit))
            .map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Registers one Swift-owned image model on the running HTTP listener.
#[no_mangle]
pub unsafe extern "C" fn ts_server_attach_image_model(
    ptr: *const TsServer,
    model_id: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = strings::required(model_id, "modelId")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .image_bridge()
            .attach(id.to_string())
            .map_err(|e| (abi::TS_ERR_OPEN, e))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ts_server_detach_image_model(ptr: *const TsServer) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .image_bridge()
            .detach()
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Drains start and cancellation events for the Swift image worker.
#[no_mangle]
pub unsafe extern "C" fn ts_server_poll_image_events_json(
    ptr: *const TsServer,
    max: u32,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let events = server.image_bridge().drain(max as usize);
        let json = serde_json::to_string(&events).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Copies one PNG into the waiting HTTP response, or completes with an error.
#[no_mangle]
pub unsafe extern "C" fn ts_server_complete_image_request(
    ptr: *const TsServer,
    request_id: u64,
    png: *const u8,
    png_len: usize,
    error_message: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let result = if !error_message.is_null() {
            let message = strings::required(error_message, "errorMessage")
                .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
            Err(ImageError::Failed(message.to_string()))
        } else if png.is_null() || png_len == 0 {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "PNG bytes are required".into(),
            ));
        } else {
            Ok(std::slice::from_raw_parts(png, png_len).to_vec())
        };
        server
            .image_bridge()
            .complete(request_id, result)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Registers one Swift-owned audio speech model on the running HTTP listener.
#[no_mangle]
pub unsafe extern "C" fn ts_server_attach_audio_speech_model(
    ptr: *const TsServer,
    model_id: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = strings::required(model_id, "modelId")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .speech_bridge()
            .attach(id.to_string())
            .map_err(|e| (abi::TS_ERR_OPEN, e))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ts_server_detach_audio_speech_model(ptr: *const TsServer) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .speech_bridge()
            .detach()
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Drains start and cancellation events for the Swift audio speech worker.
#[no_mangle]
pub unsafe extern "C" fn ts_server_poll_audio_speech_events_json(
    ptr: *const TsServer,
    max: u32,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let events = server.speech_bridge().drain(max as usize);
        let json = serde_json::to_string(&events).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Same value as `runtime::native_audio::MAX_OUTPUT_SAMPLES`, the in-process
/// speech cap, which is macOS-only while this module is portable.
const MAX_SPEECH_SAMPLES: usize = 44_100 * 2 * 360;
#[cfg(target_os = "macos")]
const _: () = assert!(MAX_SPEECH_SAMPLES == runtime::native_audio::MAX_OUTPUT_SAMPLES);

/// Completes one speech/voice cloning request with PCM samples, or with an error.
#[no_mangle]
pub unsafe extern "C" fn ts_server_complete_audio_speech_request(
    ptr: *const TsServer,
    request_id: u64,
    pcm: *const f32,
    sample_count: usize,
    sample_rate: u32,
    error_message: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(ptr).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let result = if !error_message.is_null() {
            let message = strings::required(error_message, "errorMessage")
                .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
            Err(turbospark_server::AudioError::Failed(message.to_string()))
        } else if pcm.is_null() || sample_count == 0 {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "PCM samples are required".into(),
            ));
        } else if sample_count > MAX_SPEECH_SAMPLES {
            // Before the slice exists: a count past what Swift allocated makes
            // the copy below read host memory. The bound also keeps the byte
            // length far inside `isize`.
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                format!("PCM sample count exceeds the {MAX_SPEECH_SAMPLES} sample output limit"),
            ));
        } else {
            let samples = std::slice::from_raw_parts(pcm, sample_count).to_vec();
            Ok((samples, if sample_rate == 0 { 24000 } else { sample_rate }))
        };
        server
            .speech_bridge()
            .complete(request_id, result)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

fn parse_audio_task(raw: &str) -> Result<turbospark_server::AudioTask, String> {
    match raw.trim().to_lowercase().as_str() {
        "stt" | "speech_to_text" | "speech-to-text" | "transcribe" | "transcription" => {
            Ok(turbospark_server::AudioTask::SpeechToText)
        }
        "tts" | "text_to_speech" | "text-to-speech" | "speech" | "speak" => {
            Ok(turbospark_server::AudioTask::TextToSpeech)
        }
        "music" | "generate" => Ok(turbospark_server::AudioTask::Music),
        other => Err(format!(
            "task must be 'stt', 'tts', or 'music', got \"{other}\""
        )),
    }
}

/// Registers one audio model (STT, TTS, or music) on the running HTTP server.
#[no_mangle]
pub unsafe extern "C" fn ts_server_attach_audio_model(
    server: *const TsServer,
    model_path: *const c_char,
    task: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let path = strings::required(model_path, "modelPath")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let task_opt =
            strings::optional(task, "task").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let task = match task_opt {
            Some(t) => parse_audio_task(t).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?,
            None => catalog::audio_catalog::AudioCatalog::embedded()
                .ok()
                .and_then(|c| c.get(path).cloned())
                .and_then(|profile| match profile.identity.task {
                    catalog::audio_catalog::AudioTask::SpeechToText => Some(turbospark_server::AudioTask::SpeechToText),
                    catalog::audio_catalog::AudioTask::TextToSpeech => Some(turbospark_server::AudioTask::TextToSpeech),
                    catalog::audio_catalog::AudioTask::Music => Some(turbospark_server::AudioTask::Music),
                    _ => None,
                })
                .or_else(|| {
                    if catalog::speech::embedded_entry(path).is_ok() {
                        Some(turbospark_server::AudioTask::SpeechToText)
                    } else if catalog::music::embedded_music_entry(path).is_ok() {
                        Some(turbospark_server::AudioTask::Music)
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    (
                        abi::TS_ERR_INVALID_ARGUMENT,
                        format!("could not determine audio task for {path:?}; specify 'stt', 'tts', or 'music'"),
                    )
                })?,
        };
        let id = server
            .attach_audio_model(path, task)
            .map_err(|e| (abi::TS_ERR_OPEN, e))?;
        strings::emit(&id, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Unregisters an audio model by id.
#[no_mangle]
pub unsafe extern "C" fn ts_server_detach_audio_model(
    server: *const TsServer,
    model_id: *const c_char,
) -> c_int {
    guard_result(|| {
        let server = server::borrow(server).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let id = strings::required(model_id, "modelId")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        server
            .detach_audio_model(id)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

#[cfg(test)]
mod guardrails_option_tests {
    use super::guardrails_config;

    /// Absent is the ENGINE default, not `OFF`. A host that sends `{}` -- the
    /// documented "everything automatic" options bag, and what every caller
    /// predating this option sends -- must keep the guardrails it has always
    /// had.
    #[test]
    fn absent_is_the_engine_default_and_not_off() {
        let resolved = guardrails_config(None).expect("absent is legal");
        assert_eq!(resolved, turbospark_server::GuardrailConfig::default());
        assert!(resolved.active(), "the engine default is on");
    }

    #[test]
    fn on_and_off_take_the_servers_own_spellings() {
        assert_eq!(
            guardrails_config(Some("on")).expect("on is legal"),
            turbospark_server::GuardrailConfig::default()
        );
        let off = guardrails_config(Some("off")).expect("off is legal");
        assert_eq!(off, turbospark_server::GuardrailConfig::OFF);
        assert!(!off.active());
    }

    /// **AN UNRECOGNIZED SPELLING IS AN ERROR, NOT A FALLBACK.** A host
    /// sending "disabled" and getting guardrails anyway has no way to tell,
    /// and the whole point of the option is that the served path agrees with
    /// what the host thinks it configured. The message names the value back.
    #[test]
    fn an_unrecognized_spelling_is_refused_by_name() {
        let err = guardrails_config(Some("disabled")).expect_err("must refuse");
        assert!(err.contains("disabled"), "{err}");
        assert!(err.contains("\"on\""), "{err}");
        // Case matters, deliberately: `crates/server/src/args.rs` matches
        // these two literals and nothing else, so accepting "OFF" here would
        // make the ABI more permissive than the flag it mirrors.
        assert!(guardrails_config(Some("OFF")).is_err());
        assert!(guardrails_config(Some("")).is_err());
    }
}
