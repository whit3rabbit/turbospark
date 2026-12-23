//! The Lumine2 agent API (`--lumine-window N`), served under `/lumine` so the
//! upstream client (`LumineResearch/Lumine2`, `client/lumine2_client/model/
//! client.py`) runs against this server unchanged:
//!
//! ```text
//! MODEL_API_URL=http://127.0.0.1:8080/lumine/v1/chat/completions
//! ```
//!
//! The client derives `/lumine/health` and `/lumine/reset` from that URL by
//! stripping `/v1/chat/completions`, which is why the prefix works and why
//! this does not touch this server's own `/health`.
//!
//! **The server owns the history.** Each request carries the system prompt
//! and ONE user turn (the current frame); earlier turns in `messages` are
//! ignored, as upstream's server does. A step's prompt is the system prompt,
//! up to `window` stored frame/action pairs, and the new frame.
//!
//! **Instant mode only.** `/lumine/health` reports `reasoning: false`, so the
//! client uses its instant prompt and sends `action_only: true`. The upstream
//! reasoning mode (episodic thought history, forced thinking every 120
//! frames) is not implemented.
//!
//! **The window is at most 7 frames, and that bound is the cost, not
//! taste.** Upstream keeps the KV cache across steps and feeds only the new
//! frame. This server cannot: prefix reuse is refused for any image prompt
//! (`real_forward_traits.rs`, `try_reuse_prefix`: placeholder ids do not
//! identify pixels), so every step re-encodes and re-prefills every stored
//! frame. The cap also keeps the internal request inside
//! `crate::vision::MAX_IMAGES_PER_REQUEST` rather than widening that
//! per-request security bound. An append-only vision session in the runtime
//! is what would lift both.
//!
//! One request runs at a time: a concurrent one gets 409, as upstream. A
//! changed system prompt, `POST /lumine/reset`, or [`IDLE_RESET`] without a
//! request starts a new session.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyllm_translate::openai::ChatCompletionRequest;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::handler::{error_response, gen_error_response, queue_full_response, RequestLeaseSlot};

/// The stored frames the vision cap leaves room for beside the new one.
pub const MAX_WINDOW: usize = crate::vision::MAX_IMAGES_PER_REQUEST - 1;

/// Upstream's default idle timeout.
pub const IDLE_RESET: Duration = Duration::from_secs(10);

/// Upstream's default output budget.
const DEFAULT_MAX_TOKENS: u32 = 512;

/// Paths this module adds, for docs and tests.
pub const LUMINE_ROUTE_PATHS: [&str; 3] = [
    "/lumine/health",
    "/lumine/reset",
    "/lumine/v1/chat/completions",
];

const ACTION_START: &str = "<|action_start|>";
const ACTION_END: &str = "<|action_end|>";
const ACTION_SEP: &str = "<|action_sep|>";
const THOUGHT_START: &str = "<|thought_start|>";

/// One agent session's history, behind the lock that also serializes steps.
#[derive(Default)]
struct History {
    system: Option<String>,
    /// `(user turn, assistant reply)`, oldest first.
    frames: VecDeque<(Value, String)>,
    last_step: Option<Instant>,
}

/// The single Lumine session this process serves.
pub struct LumineSession {
    window: usize,
    idle_reset: Duration,
    history: tokio::sync::Mutex<History>,
}

impl LumineSession {
    /// `window` stored frames, at most [`MAX_WINDOW`].
    pub fn new(window: usize) -> Result<Self, String> {
        Self::with_idle_reset(window, IDLE_RESET)
    }

    pub(crate) fn with_idle_reset(window: usize, idle_reset: Duration) -> Result<Self, String> {
        if window > MAX_WINDOW {
            return Err(format!(
                "--lumine-window {window} exceeds {MAX_WINDOW}: every stored frame is \
                 re-encoded and re-prefilled each step (image prompts get no prefix \
                 reuse), and the step's request must stay within the \
                 {}-image limit",
                crate::vision::MAX_IMAGES_PER_REQUEST
            ));
        }
        Ok(Self {
            window,
            idle_reset,
            history: tokio::sync::Mutex::new(History::default()),
        })
    }
}

pub(crate) fn router() -> Router<crate::ServerState> {
    Router::new()
        .route("/lumine/health", get(health))
        .route("/lumine/reset", post(reset))
        .route("/lumine/v1/chat/completions", post(chat))
}

// A `Response` error, as `handler::resolve_backend` returns, for the same reason.
#[allow(clippy::result_large_err)]
fn session(state: &crate::ServerState) -> Result<&Arc<LumineSession>, Response> {
    state.lumine.as_ref().ok_or_else(|| {
        error_response(
            StatusCode::NOT_FOUND,
            "the Lumine API is not enabled (--lumine-window)".to_string(),
        )
    })
}

async fn health(State(state): State<crate::ServerState>) -> Response {
    let session = match session(&state) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let max_len = state
        .registry
        .rows()
        .first()
        .map(|row| row.max_context)
        .unwrap_or(0);
    // `try_lock`: a step holds the lock for its whole generation, and a
    // health probe must not wait behind it.
    let frames = session.history.try_lock().map(|h| h.frames.len()).ok();
    Json(json!({
        "status": "ok",
        "engine": "turbospark",
        "reasoning": false,
        "force_thinking_steps": 0,
        "action_window_frames": session.window,
        "max_len": max_len,
        "idle_reset_seconds": session.idle_reset.as_secs(),
        "history_frames": frames,
        "busy": frames.is_none(),
    }))
    .into_response()
}

async fn reset(State(state): State<crate::ServerState>) -> Response {
    let session = match session(&state) {
        Ok(s) => s,
        Err(r) => return r,
    };
    match session.history.try_lock() {
        Ok(mut h) => {
            *h = History::default();
            Json(json!({"status": "ok"})).into_response()
        }
        Err(_) => error_response(
            StatusCode::CONFLICT,
            "a step is running; reset after it returns".to_string(),
        ),
    }
}

/// The parts of a request this API reads.
struct Step {
    system: Option<String>,
    user: Value,
    max_tokens: u32,
    temperature: Option<f64>,
    action_only: bool,
}

fn parse_step(body: &Value) -> Result<Step, String> {
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err("stream: true is not supported on the Lumine API".to_string());
    }
    if body
        .get("include_reasoning_context")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Err(
            "include_reasoning_context needs reasoning mode, which this server does not \
             serve (/lumine/health reports reasoning: false)"
                .to_string(),
        );
    }
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or("messages must be a non-empty array")?;
    let system = match messages.first() {
        Some(m) if m.get("role").and_then(Value::as_str) == Some("system") => Some(
            m.get("content")
                .and_then(Value::as_str)
                .ok_or("the system message's content must be a string")?
                .to_string(),
        ),
        _ => None,
    };
    let last = messages.last().expect("non-empty");
    if last.get("role").and_then(Value::as_str) != Some("user") {
        return Err("the last message must be the current user turn".to_string());
    }
    let content = last
        .get("content")
        .cloned()
        .ok_or("the user turn has no content")?;
    let images = content.as_array().map_or(0, |parts| {
        parts
            .iter()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
            .count()
    });
    if images > 1 {
        return Err(format!(
            "the user turn carries {images} images; send one frame per step"
        ));
    }
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map_or(DEFAULT_MAX_TOKENS, |n| n as u32);
    Ok(Step {
        system,
        // Role and content only: the client adds `observation_index`, which
        // means nothing here.
        user: json!({"role": "user", "content": content}),
        max_tokens,
        temperature: body.get("temperature").and_then(Value::as_f64),
        action_only: body.get("action_only").and_then(Value::as_bool) == Some(true),
    })
}

/// The OpenAI request one step runs: system, stored pairs, new frame.
fn step_request(history: &History, step: &Step) -> Value {
    let mut messages = Vec::with_capacity(2 * history.frames.len() + 2);
    if let Some(system) = &history.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    for (user, reply) in &history.frames {
        messages.push(user.clone());
        messages.push(json!({"role": "assistant", "content": reply}));
    }
    messages.push(step.user.clone());
    json!({
        "model": "",
        "messages": messages,
        "max_tokens": step.max_tokens,
        // Greedy unless the caller asks otherwise. Upstream samples on the
        // server with its own phase-aware top-p; nothing here reproduces
        // that, and greedy is the reproducible choice.
        "temperature": step.temperature.unwrap_or(0.0),
        "stream": false,
    })
}

async fn chat(
    State(state): State<crate::ServerState>,
    tag: Option<axum::Extension<crate::observe::RequestTag>>,
    lease_slot: axum::Extension<RequestLeaseSlot>,
    Json(body): Json<Value>,
) -> Response {
    let session = match session(&state) {
        Ok(s) => Arc::clone(s),
        Err(r) => return r,
    };
    let step = match parse_step(&body) {
        Ok(s) => s,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    };
    let Ok(mut history) = session.history.try_lock() else {
        return error_response(
            StatusCode::CONFLICT,
            "another step is running; the Lumine API serves one request at a time".to_string(),
        );
    };
    let idle = history
        .last_step
        .is_some_and(|t| t.elapsed() > session.idle_reset);
    if idle || history.system != step.system {
        *history = History {
            system: step.system.clone(),
            ..History::default()
        };
    }

    // The server's default model: the client sends its own display name
    // (`MODEL_NAME`, default `Lumine2`), which names nothing here.
    let model =
        match crate::handler::resolve_backend(&state, &lease_slot.0, tag.map(|t| t.0), None, false)
            .await
        {
            Ok(m) => m,
            Err(r) => return r,
        };
    let request: ChatCompletionRequest = match serde_json::from_value(step_request(&history, &step))
    {
        Ok(r) => r,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, format!("bad message: {e}")),
    };
    let ticket = match crate::queue::reserve(model.as_ref()) {
        Ok(t) => t,
        Err(crate::queue::QueueFull) => return queue_full_response(),
    };
    // Refuses a malformed frame with a 400 before the runner is taken, and a
    // frame this model cannot see: an action chosen without it plays blind.
    let (request, planned) = crate::handler::plan_off_worker(&model, request).await;
    match planned.map(|p| p.dropped_images) {
        Ok(None) => {}
        Ok(Some(e)) | Err(e) => return error_response(StatusCode::BAD_REQUEST, e),
    }
    let effort = crate::handler::reasoning_effort(&request, model.default_reasoning())
        .unwrap_or_else(|_| model.default_reasoning());
    let cancel = crate::cancel::new_cancel();
    let mut guard = crate::cancel::CancelGuard::new(cancel.clone());
    let result = crate::guardrails::run_guarded(model, &request, effort, cancel, ticket).await;
    guard.defuse();
    let generated = match result {
        Ok(g) => g,
        Err(e) => return gen_error_response(e),
    };
    let reply = generated.text;

    let verdict = validate_action_reply(&reply).and_then(|()| {
        if step.action_only && reply.contains(THOUGHT_START) {
            Err("action_only was requested but the reply opens a thought".to_string())
        } else {
            Ok(())
        }
    });
    if let Err(e) = verdict {
        // Upstream resets on an invalid decode rather than keep a history
        // the model would continue from. The reply is returned in the error
        // so the client log shows what the model wrote.
        *history = History::default();
        return error_response(
            StatusCode::BAD_GATEWAY,
            format!("invalid action reply ({e}); session reset. Reply: {reply:?}"),
        );
    }

    history.frames.push_back((step.user, reply.clone()));
    while history.frames.len() > session.window {
        history.frames.pop_front();
    }
    history.last_step = Some(Instant::now());

    let finish = match generated.decode.reason {
        runtime::StopReason::MaxTokens => "length",
        _ => "stop",
    };
    Json(json!({
        "id": crate::handler::request_id("chatcmpl-"),
        "object": "chat.completion",
        "created": crate::handler::now_unix(),
        "model": body.get("model").cloned().unwrap_or(Value::Null),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": generated.decode.prompt_tokens,
            "completion_tokens": generated.decode.new_tokens,
            "total_tokens": generated.decode.prompt_tokens + generated.decode.new_tokens,
        },
    }))
    .into_response()
}

/// Bounds from upstream's `action_validation.py`.
const NUM_CHUNK: usize = 6;
const MAX_MOUSE_DELTA: i64 = 10_000;
const MAX_WHEEL_DELTA: i64 = 120;

/// Key names upstream's `FORMAT_MAPPING` accepts, both spellings, matched
/// case-insensitively.
const KEY_NAMES: &[&str] = &[
    "lb",
    "lmb",
    "rb",
    "rmb",
    "mb",
    "mmb",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "caps",
    "capslock",
    "esc",
    "escape",
    "alt",
    "ctrl",
    "shift",
    "lalt",
    "lctrl",
    "lshift",
    "ralt",
    "altright",
    "rctrl",
    "ctrlright",
    "rshift",
    "shiftright",
    "space",
    "tab",
    "backspace",
    "enter",
    "printscreen",
    "insert",
    "delete",
    "pageup",
    "pagedown",
    "end",
    "home",
    "left",
    "up",
    "right",
    "down",
    ";",
    "=",
    ",",
    "-",
    ".",
    "/",
    "`",
    "[",
    "\\",
    "]",
    "'",
];

/// Upstream's `parse_output` contract, without building the slices: exactly
/// one action block, nothing after it, one to six keyboard slices, three
/// bounded integers, and only known key names. A reply that fails is never
/// repaired.
pub(crate) fn validate_action_reply(reply: &str) -> Result<(), String> {
    if reply.matches(ACTION_START).count() != 1 || reply.matches(ACTION_END).count() != 1 {
        return Err("expected exactly one complete action block".to_string());
    }
    let (_, rest) = reply.split_once(ACTION_START).expect("counted");
    let (body, trailing) = rest
        .split_once(ACTION_END)
        .ok_or("the action block does not end with <|action_end|>")?;
    if !trailing.trim().is_empty() {
        return Err("text after <|action_end|>".to_string());
    }
    let mut parts = body.split(ACTION_SEP);
    let mouse = parts.next().unwrap_or_default();
    let slices: Vec<&str> = parts.collect();
    if !(1..=NUM_CHUNK).contains(&slices.len()) {
        return Err(format!(
            "{} keyboard slices; expected 1 to {NUM_CHUNK}",
            slices.len()
        ));
    }
    let values: Vec<&str> = mouse.split_whitespace().collect();
    if values.len() != 3 {
        return Err("the mouse part must be three integers: dx dy wheel".to_string());
    }
    for (name, value, limit) in [
        ("dx", values[0], MAX_MOUSE_DELTA),
        ("dy", values[1], MAX_MOUSE_DELTA),
        ("wheel", values[2], MAX_WHEEL_DELTA),
    ] {
        let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("mouse {name} {value:?} is not an integer"));
        }
        let n: i64 = value
            .parse()
            .map_err(|_| format!("mouse {name} {value:?} is out of range"))?;
        if n.abs() > limit {
            return Err(format!("mouse {name} {n} exceeds {limit}"));
        }
    }
    for key in slices.iter().flat_map(|s| s.split_whitespace()) {
        let lower = key.to_lowercase();
        if !KEY_NAMES.contains(&lower.as_str()) {
            return Err(format!("unsupported key {key:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORRIDOR: &str = "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|>\
        <|action_sep|><|action_sep|><|action_sep|> W<|action_end|>";

    #[test]
    fn the_reference_corridor_reply_validates() {
        validate_action_reply(CORRIDOR).unwrap();
        validate_action_reply(&format!(
            "<|thought_start|>walk on<|thought_end|>{CORRIDOR}"
        ))
        .unwrap();
    }

    #[test]
    fn malformed_replies_are_refused() {
        let bad = [
            "0 0 0 W",
            "<|action_start|>0 0 0<|action_sep|> W",
            "<|action_start|>0 0<|action_sep|> W<|action_end|>",
            "<|action_start|>0 0 x<|action_sep|> W<|action_end|>",
            "<|action_start|>0 0 121<|action_sep|> W<|action_end|>",
            "<|action_start|>0 0 0<|action_end|>",
            "<|action_start|>0 0 0<|action_sep|> Jump<|action_end|>",
            "<|action_start|>0 0 0<|action_sep|> W<|action_end|> more",
            &format!("{CORRIDOR}{CORRIDOR}"),
            &CORRIDOR.replace("<|action_sep|> W", "<|action_sep|><|action_sep|> W"),
        ];
        for reply in bad {
            assert!(validate_action_reply(reply).is_err(), "{reply}");
        }
    }

    fn frame(n: u32) -> Value {
        json!({"role": "user", "content": [{"type": "text", "text": format!("frame {n}")}]})
    }

    #[test]
    fn a_step_prompt_is_system_then_pairs_then_the_new_frame() {
        let history = History {
            system: Some("sys".to_string()),
            frames: [(frame(1), "a1".to_string()), (frame(2), "a2".to_string())].into(),
            last_step: None,
        };
        let step = parse_step(&json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "ignored earlier turn"},
                {"role": "user", "content": [{"type": "text", "text": "frame 3"}],
                 "observation_index": 7}
            ],
            "action_only": true
        }))
        .unwrap();
        assert!(step.action_only);
        assert_eq!(step.max_tokens, DEFAULT_MAX_TOKENS);
        let request = step_request(&history, &step);
        let roles: Vec<&str> = request["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            ["system", "user", "assistant", "user", "assistant", "user"]
        );
        assert_eq!(request["messages"][5]["content"][0]["text"], "frame 3");
        assert!(request["messages"][5].get("observation_index").is_none());
        assert_eq!(request["temperature"], 0.0);
    }

    #[test]
    fn requests_this_api_cannot_serve_are_refused() {
        let two_images = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:,"}},
            {"type": "image_url", "image_url": {"url": "data:,"}}
        ]}]});
        assert!(parse_step(&two_images).is_err());
        let streaming = json!({"stream": true, "messages": [{"role": "user", "content": "x"}]});
        assert!(parse_step(&streaming).is_err());
        let reasoning = json!({"include_reasoning_context": true,
            "messages": [{"role": "user", "content": "x"}]});
        assert!(parse_step(&reasoning).is_err());
        let assistant_last = json!({"messages": [{"role": "assistant", "content": "x"}]});
        assert!(parse_step(&assistant_last).is_err());
    }

    #[test]
    fn the_window_is_bounded_by_the_image_cap() {
        assert!(LumineSession::new(MAX_WINDOW).is_ok());
        assert!(LumineSession::new(MAX_WINDOW + 1).is_err());
    }
}
