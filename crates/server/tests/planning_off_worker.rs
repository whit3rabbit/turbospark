//! Planning (render, tokenize, decode images) is synchronous CPU work, so it
//! must not hold an async worker: `/health`, new connections and the active
//! stream would all stop with it.
//!
//! Every test runs server and client on ONE worker thread, so a plan that
//! holds the worker holds the probe too.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use runtime::{LogitProducer, RawDecodeResult, RuntimeError};
use serde_json::json;
use tokenizer::MfTokenizer;
use turbospark_server::{build_router, ChatModel};

/// Where a plan stops. `plan` reads the default system prompt once;
/// `/v1/completions` and `/v1/embeddings` render nothing, so there the
/// tokenizer is the seam.
#[derive(Clone, Copy, PartialEq)]
enum Seam {
    System,
    Tokenizer,
}

#[derive(Default)]
struct Stop {
    /// Calls to let through first.
    after: usize,
    entered: bool,
    released: bool,
    timed_out: bool,
}

struct SlowPlan {
    tokenizer: MfTokenizer,
    seam: Seam,
    stop: Mutex<Stop>,
    changed: Condvar,
}

impl SlowPlan {
    fn reach(&self, seam: Seam) {
        if seam != self.seam {
            return;
        }
        let mut stop = self.stop.lock().unwrap();
        if stop.entered {
            return;
        }
        if stop.after > 0 {
            stop.after -= 1;
            return;
        }
        stop.entered = true;
        // Bounded: held on the only worker, this would otherwise never end.
        let (mut stop, wait) = self
            .changed
            .wait_timeout_while(stop, Duration::from_secs(5), |s| !s.released)
            .unwrap();
        stop.timed_out = wait.timed_out();
    }
}

impl ChatModel for SlowPlan {
    fn tokenizer(&self) -> &MfTokenizer {
        self.reach(Seam::Tokenizer);
        &self.tokenizer
    }
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size
    }
    fn max_context(&self) -> u32 {
        4096
    }
    fn model_id(&self) -> &str {
        "slow"
    }
    fn default_system(&self) -> Option<&str> {
        self.reach(Seam::System);
        None
    }
    fn supports_embeddings(&self) -> bool {
        true
    }
    fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        Ok(vec![vec![1.0]; texts.len()])
    }
    fn with_producer(
        &self,
        f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        f(&mut Constant(
            self.tokenizer.token_to_id("h").unwrap() as usize
        ))
    }
}

struct Constant(usize);

impl LogitProducer for Constant {
    fn reset(&mut self) {}

    fn produce(
        &mut self,
        _token: i32,
        _position: usize,
        logits: &mut [foundation::LogitValue],
    ) -> Result<(), String> {
        logits.fill(foundation::LogitValue::from_f32(0.0));
        logits[self.0] = foundation::LogitValue::from_f32(1.0);
        Ok(())
    }
}

#[tokio::test]
async fn health_answers_while_a_request_is_planned() {
    let user = json!([{"role": "user", "content": "hi"}]);
    let chat = |stream: bool| json!({"model": "slow", "max_tokens": 2, "stream": stream, "messages": user});
    use Seam::{System, Tokenizer};
    // Every route, not the first: they each call the planner themselves.
    let mut held = Vec::new();
    for (path, body, seam, after) in [
        ("/v1/chat/completions", chat(true), System, 0),
        ("/v1/chat/completions", chat(false), System, 0),
        // The guarded path plans again once it is admitted.
        ("/v1/chat/completions", chat(false), System, 1),
        ("/v1/messages", chat(true), System, 0),
        ("/v1/messages/count_tokens", chat(false), System, 0),
        (
            "/v1/responses",
            json!({"model": "slow", "input": "hi", "max_output_tokens": 2}),
            System,
            0,
        ),
        (
            "/api/chat",
            json!({"model": "slow", "messages": user, "stream": false,
                "options": {"num_predict": 2}}),
            System,
            0,
        ),
        (
            "/v1/completions",
            json!({"model": "slow", "prompt": "hi", "max_tokens": 2}),
            Tokenizer,
            0,
        ),
        // Only the token count: the encode is already on a blocking thread.
        (
            "/v1/embeddings",
            json!({"model": "slow", "input": "hi"}),
            Tokenizer,
            0,
        ),
    ] {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
        let model = Arc::new(SlowPlan {
            tokenizer: MfTokenizer::load_from_dir(&dir).unwrap(),
            seam,
            stop: Mutex::new(Stop {
                after,
                ..Default::default()
            }),
            changed: Condvar::new(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = build_router(Arc::clone(&model) as Arc<dyn ChatModel>);
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

        let request = reqwest::Client::new()
            .post(format!("{base}{path}"))
            .json(&body)
            .send();
        let request = tokio::spawn(async move {
            let response = request.await.unwrap();
            (response.status(), response.text().await.unwrap())
        });
        for _ in 0..1000 {
            if model.stop.lock().unwrap().entered {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let health = reqwest::get(format!("{base}/health")).await.unwrap();
        assert_eq!(health.status(), 200);
        {
            let mut stop = model.stop.lock().unwrap();
            assert!(stop.entered, "{path} (after {after}) reached its plan");
            if stop.timed_out {
                held.push(format!("{path} stream={} after={after}", body["stream"]));
            }
            stop.released = true;
        }
        model.changed.notify_all();
        let (status, text) = request.await.unwrap();
        assert_eq!(status, 200, "{path}: {text}");
    }
    assert!(
        held.is_empty(),
        "planned on the async worker, so /health waited: {held:#?}"
    );
}
