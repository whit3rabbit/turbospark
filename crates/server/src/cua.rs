//! The SkyCUA computer-use API (`--cua`): `POST /v1/cua/act` takes a task and
//! a screenshot and returns one action. Upstream's `HttpPolicy` client works
//! with it unchanged when it is opened with `transport="json"`.
//!
//! **Actions are returned, never carried out.** A bad answer from the model
//! is a 200 whose `status` is `error` and which has no actions. Only a request
//! this server cannot run at all gets a 4xx.
//!
//! One step runs at a time and a second one gets 409, as on the Lumine API.
//! A step and the chat routes share one runner, so a step waits its turn in
//! the same queue.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::handler::{error_response, queue_full_response};
use crate::model::ChatModel;

/// Paths this module adds, for docs and tests. `/readyz` is where upstream's
/// client looks before its first step.
pub const CUA_ROUTE_PATHS: [&str; 3] = ["/v1/cua/info", "/v1/cua/act", "/readyz"];

/// Why a step has no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuaError {
    /// The request cannot be run. Nothing was.
    Invalid(String),
    Cancelled,
    Engine(String),
}

/// A chat model that also serves computer-use steps.
pub trait CuaModel: ChatModel {
    /// What `GET /v1/cua/info` answers.
    fn cua_info(&self) -> Value;

    /// Runs one step. Blocks until it is done, or until `cancel` says stop.
    fn act(&self, request: Value, cancel: &dyn Fn() -> bool) -> Result<Value, CuaError>;
}

/// The one model that serves steps, behind the lock that admits one.
pub(crate) struct CuaService {
    model: Arc<dyn CuaModel>,
    step: tokio::sync::Mutex<()>,
}

impl CuaService {
    pub(crate) fn new(model: Arc<dyn CuaModel>) -> Self {
        Self {
            model,
            step: tokio::sync::Mutex::new(()),
        }
    }
}

pub(crate) fn router() -> Router<crate::ServerState> {
    Router::new()
        .route("/v1/cua/info", get(info))
        .route("/readyz", get(info))
        .route("/v1/cua/act", post(act))
}

fn service(state: &crate::ServerState) -> Arc<CuaService> {
    Arc::clone(state.cua.as_ref().expect("the routes exist only with it"))
}

async fn info(State(state): State<crate::ServerState>) -> Response {
    let mut info = service(&state).model.cua_info();
    info["max_body_bytes"] = json!(crate::MAX_REQUEST_BODY_BYTES);
    Json(info).into_response()
}

async fn act(
    State(state): State<crate::ServerState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(body) = match body {
        Ok(body) => body,
        Err(e) => return error_response(e.status(), e.body_text()),
    };
    let service = service(&state);
    let Ok(_step) = service.step.try_lock() else {
        return error_response(
            StatusCode::CONFLICT,
            "another step is running; the computer-use API serves one at a time".to_string(),
        );
    };
    let ticket = match crate::queue::reserve(service.model.as_ref()) {
        Ok(ticket) => ticket,
        Err(crate::queue::QueueFull) => return queue_full_response(),
    };
    // Dropped with this future when the client goes away, which stops the
    // blocking body below.
    let cancel = crate::cancel::new_cancel();
    let mut guard = crate::cancel::CancelGuard::new(cancel.clone());
    let (model, stop) = (Arc::clone(&service.model), cancel.clone());
    let result = crate::queue::run_gated(ticket, &cancel, move || {
        model.act(body, &|| stop.load(Ordering::Acquire))
    })
    .await;
    guard.defuse();
    let failed = |why: String| error_response(StatusCode::INTERNAL_SERVER_ERROR, why);
    match result {
        Some(Ok(Ok(result))) => Json(result).into_response(),
        Some(Ok(Err(CuaError::Invalid(why)))) => {
            error_response(StatusCode::UNPROCESSABLE_ENTITY, why)
        }
        Some(Ok(Err(CuaError::Engine(why)))) => failed(why),
        Some(Err(e)) => failed(format!("the step panicked: {e}")),
        // Only a client that left cancels, so nobody reads this.
        Some(Ok(Err(CuaError::Cancelled))) | None => failed("cancelled".to_string()),
    }
}
