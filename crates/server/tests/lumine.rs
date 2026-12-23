//! The Lumine agent route over a scripted model (`src/lumine.rs`).

use std::path::PathBuf;
use std::sync::Arc;

use runtime::{LogitProducer, RawDecodeResult, RuntimeError};
use serde_json::{json, Value};
use tokenizer::MfTokenizer;
use turbospark_server::lumine::LumineSession;
use turbospark_server::registry::SingleModel;
use turbospark_server::{build_router_with_options, ChatModel, RouterOptions, ServerState};

const ACTION: &str = "<|action_start|>0 0 0<|action_sep|> W<|action_end|>";
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// Always answers with one valid action, and has no vision tower.
struct Player(MfTokenizer);

struct Script(Vec<i32>, usize);

impl LogitProducer for Script {
    fn reset(&mut self) {
        self.1 = 0;
    }
    fn produce(
        &mut self,
        _token: i32,
        _position: usize,
        logits: &mut [foundation::LogitValue],
    ) -> Result<(), String> {
        logits.fill(foundation::LogitValue::from_f32(0.0));
        logits[self.0[self.1] as usize] = foundation::LogitValue::from_f32(1.0);
        self.1 += 1;
        Ok(())
    }
    fn produce_prefill(
        &mut self,
        _token: i32,
        _position: usize,
        _scratch: &mut [foundation::LogitValue],
    ) -> Result<(), String> {
        Ok(())
    }
}

impl ChatModel for Player {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.0
    }
    fn vocab_size(&self) -> usize {
        self.0.vocab_size
    }
    fn max_context(&self) -> u32 {
        4096
    }
    fn model_id(&self) -> &str {
        "player"
    }
    fn with_producer(
        &self,
        f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        let mut ids = self.0.encode(ACTION, false);
        ids.push(self.0.end_of_turn_id);
        f(&mut Script(ids, 0))
    }
}

/// An action chosen without seeing the frame plays blind, so it is refused.
#[tokio::test]
async fn a_frame_a_text_only_model_cannot_see_is_refused() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let player = Player(MfTokenizer::load_from_dir(&dir).unwrap());
    let state = ServerState::new(Arc::new(SingleModel::new(Arc::new(player))))
        .with_lumine(LumineSession::new(2).unwrap());
    let router = build_router_with_options(state, RouterOptions::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let step = |content: Value| {
        let request = reqwest::Client::new()
            .post(format!("{base}/lumine/v1/chat/completions"))
            .json(&json!({"messages": [{"role": "user", "content": content}],
                "action_only": true}));
        async move {
            let response = request.send().await.unwrap();
            (response.status().as_u16(), response.text().await.unwrap())
        }
    };

    let (status, body) = step(json!("no frame")).await;
    assert_eq!(status, 200, "a text-only step is still served: {body}");
    let (status, body) = step(json!([
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{PNG}")}},
        {"type": "text", "text": "frame"}
    ]))
    .await;
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("no vision tower"), "{body}");
    // The refused step left the session as it was.
    let health: Value = reqwest::get(format!("{base}/lumine/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["history_frames"], 1, "{health}");
}
