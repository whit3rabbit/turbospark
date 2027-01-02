//! The computer-use routes over a scripted model (`src/cua.rs`). What a
//! request may say and what an answer becomes is tested in the runtime crate.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use reqwest::{Client, StatusCode};
use runtime::{LogitProducer, RawDecodeResult, RuntimeError};
use serde_json::{json, Value};
use tokenizer::MfTokenizer;
use turbospark_server::cua::{CuaError, CuaModel, CUA_ROUTE_PATHS};
use turbospark_server::registry::SingleModel;
use turbospark_server::{build_router_with_options, ChatModel, RouterOptions, ServerState};

/// Does what the request's `script` says.
struct Scripted {
    tokenizer: MfTokenizer,
    started: AtomicBool,
    stopped: AtomicBool,
}

impl ChatModel for Scripted {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.tokenizer
    }
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size
    }
    fn max_context(&self) -> u32 {
        4096
    }
    fn model_id(&self) -> &str {
        "skycua"
    }
    fn with_producer(
        &self,
        _: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        unreachable!("no chat in these tests")
    }
}

impl CuaModel for Scripted {
    fn cua_info(&self) -> Value {
        json!({"ready": true, "supported_modes": ["skycua_fast"]})
    }

    fn act(&self, request: Value, cancel: &dyn Fn() -> bool) -> Result<Value, CuaError> {
        match request["script"].as_str() {
            Some("invalid") => Err(CuaError::Invalid("no such mode".into())),
            Some("broken") => Err(CuaError::Engine("the GPU said no".into())),
            Some("panic") => panic!("scripted"),
            Some("wait") => {
                self.started.store(true, Ordering::SeqCst);
                while !cancel() {
                    std::thread::sleep(Duration::from_millis(2));
                }
                self.stopped.store(true, Ordering::SeqCst);
                Err(CuaError::Cancelled)
            }
            _ => Ok(json!({"status": "ok", "request_id": request["request_id"]})),
        }
    }
}

async fn serve(api_key: Option<&str>) -> (Arc<Scripted>, String) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let model = Arc::new(Scripted {
        tokenizer: MfTokenizer::load_from_dir(&dir).unwrap(),
        started: AtomicBool::new(false),
        stopped: AtomicBool::new(false),
    });
    let state = ServerState::new(Arc::new(SingleModel::new(model.clone()))).with_cua(model.clone());
    let options = RouterOptions {
        api_key: api_key.map(str::to_string),
        ..RouterOptions::default()
    };
    let router = build_router_with_options(state, options);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (model, base)
}

async fn until(flag: &AtomicBool) {
    for _ in 0..2000 {
        if flag.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the step never got there");
}

#[tokio::test]
async fn a_step_answers_and_each_failure_has_its_status() {
    let (_, base) = serve(None).await;
    let act = |body: Value| {
        let request = Client::new().post(format!("{base}/v1/cua/act")).json(&body);
        async move {
            let response = request.send().await.unwrap();
            let status = response.status();
            (status, response.json::<Value>().await.unwrap())
        }
    };
    let (status, body) = act(json!({"request_id": "r1"})).await;
    assert_eq!(
        (status, &body["request_id"]),
        (StatusCode::OK, &json!("r1"))
    );
    for (script, status, why) in [
        ("invalid", StatusCode::UNPROCESSABLE_ENTITY, "no such mode"),
        (
            "broken",
            StatusCode::INTERNAL_SERVER_ERROR,
            "the GPU said no",
        ),
        ("panic", StatusCode::INTERNAL_SERVER_ERROR, "panicked"),
    ] {
        let (got, body) = act(json!({"script": script})).await;
        assert_eq!(got, status);
        let text = body["error"]["message"].as_str().unwrap();
        assert!(text.contains(why), "{text}");
    }
    // The next step runs, whatever the last one did.
    assert_eq!(act(json!({})).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_body_it_cannot_read_is_refused_in_the_servers_own_form() {
    let (_, base) = serve(None).await;
    let post = |body: Vec<u8>| {
        let request = Client::new().post(format!("{base}/v1/cua/act"));
        let request = request.header("content-type", "application/json");
        request.body(body).send()
    };
    let broken = post(b"{\"task\":".to_vec()).await.unwrap();
    assert_eq!(broken.status(), StatusCode::BAD_REQUEST);
    assert!(broken.json::<Value>().await.unwrap()["error"]["message"].is_string());
    let info: Value = reqwest::get(format!("{base}/v1/cua/info"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let limit = info["max_body_bytes"].as_u64().unwrap() as usize;
    let huge = format!("\"{}\"", "x".repeat(limit));
    let huge = post(huge.into_bytes()).await.unwrap();
    assert_eq!(huge.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn a_second_step_is_refused_until_the_first_one_ends() {
    let (model, base) = serve(None).await;
    let url = format!("{base}/v1/cua/act");
    let first = Client::new()
        .post(&url)
        .json(&json!({"script": "wait"}))
        .send();
    let first = tokio::spawn(first);
    until(&model.started).await;
    let second = Client::new().post(&url).json(&json!({})).send();
    assert_eq!(second.await.unwrap().status(), StatusCode::CONFLICT);
    // The client that left takes its step with it.
    first.abort();
    until(&model.stopped).await;
    for _ in 0..200 {
        let next = Client::new().post(&url).json(&json!({})).send();
        if next.await.unwrap().status() == StatusCode::OK {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("no step runs after an abandoned one");
}

#[tokio::test]
async fn the_routes_need_the_key_and_the_flag() {
    let (model, base) = serve(Some("secret")).await;
    for path in CUA_ROUTE_PATHS {
        let call = |key: Option<&str>| {
            let client = Client::new();
            let request = match path.ends_with("act") {
                true => client.post(format!("{base}{path}")).json(&json!({})),
                false => client.get(format!("{base}{path}")),
            };
            match key {
                Some(key) => request.bearer_auth(key).send(),
                None => request.send(),
            }
        };
        let (without, with) = (
            call(None).await.unwrap(),
            call(Some("secret")).await.unwrap(),
        );
        assert_eq!(without.status(), StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(with.status(), StatusCode::OK, "{path}");
    }

    let plain = ServerState::new(Arc::new(SingleModel::new(model)));
    let router = build_router_with_options(plain, RouterOptions::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    for path in CUA_ROUTE_PATHS {
        let response = reqwest::get(format!("{base}{path}")).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
    }
}
