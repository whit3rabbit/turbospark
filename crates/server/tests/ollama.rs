//! The Ollama-compatible routes, and specifically their FRAMING.
//!
//! `/api/chat` and `/api/generate` stream NDJSON -- one bare JSON object per
//! line, no `event:` lines, no `[DONE]` sentinel, and the last object
//! carrying `"done": true`. That is the one non-SSE stream in this crate, so
//! a shape-only assertion (200, plausible JSON somewhere in the body) would
//! pass against an SSE response and prove nothing.

use std::path::PathBuf;
use std::sync::Arc;

use tokenizer::MfTokenizer;
use turbospark_server::{build_router, ChatModel, ScriptedChatModel};

fn load_tokenizer() -> MfTokenizer {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load")
}

fn one_hot(vocab_size: usize, index: usize) -> Vec<foundation::LogitValue> {
    let mut v = vec![foundation::LogitValue::from_f32(0.0); vocab_size];
    v[index] = foundation::LogitValue::from_f32(1.0);
    v
}

async fn serve() -> String {
    let tok = load_tokenizer();
    let vocab = tok.vocab_size;
    let steps = (0..64).map(|_| one_hot(vocab, 5)).collect();
    serve_model(ScriptedChatModel::new(tok, 4096, steps)).await
}

/// A model that writes `h` for longer than any budget these tests give it. The
/// logit is large enough that the default temperature still always picks it.
async fn serve_h(max_context: u32) -> String {
    let tok = load_tokenizer();
    let h = tok.token_to_id("h").unwrap() as usize;
    let mut step = one_hot(tok.vocab_size, h);
    step[h] = foundation::LogitValue::from_f32(1000.0);
    let steps = vec![step; 1200];
    serve_model(ScriptedChatModel::new(tok, max_context, steps)).await
}

async fn serve_model(model: ScriptedChatModel) -> String {
    let model: Arc<dyn ChatModel> = Arc::new(model);
    let router = build_router(model);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn tags_lists_every_attached_model() {
    let base = serve().await;
    let body: serde_json::Value = reqwest::get(format!("{base}/api/tags"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let models = body["models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    // Ollama clients read `name`; some read `model`. Both are the id.
    assert_eq!(models[0]["name"], "scripted");
    assert_eq!(models[0]["model"], "scripted");
    // Reported as zero rather than estimated: this server downloaded
    // nothing, and an install's on-disk bytes are not what it committed.
    assert_eq!(models[0]["size"], 0);
}

#[tokio::test]
async fn version_reports_this_crates_version_not_an_ollama_one() {
    let base = serve().await;
    let body: serde_json::Value = reqwest::get(format!("{base}/api/version"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
}

#[tokio::test]
async fn show_answers_for_an_attached_model_and_404s_otherwise() {
    let base = serve().await;
    let client = reqwest::Client::new();

    let found = client
        .post(format!("{base}/api/show"))
        .json(&serde_json::json!({"model": "scripted"}))
        .send()
        .await
        .unwrap();
    assert_eq!(found.status().as_u16(), 200);

    let missing = client
        .post(format!("{base}/api/show"))
        .json(&serde_json::json!({"model": "nope"}))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status().as_u16(), 404);
}

#[tokio::test]
async fn a_non_streaming_chat_returns_one_object_marked_done() {
    let base = serve().await;
    let body: serde_json::Value = reqwest::Client::new()
        .post(format!("{base}/api/chat"))
        .json(&serde_json::json!({
            "model": "scripted",
            "stream": false,
            "options": {"num_predict": 3},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(body["done"], true);
    assert_eq!(body["message"]["role"], "assistant");
    assert!(body["message"]["content"].is_string());
    // Off `RawDecodeResult`, which is what an Ollama client divides to show
    // a rate. `num_predict` maps onto `max_tokens`.
    assert_eq!(body["eval_count"], 3);
    assert!(body["prompt_eval_count"].as_u64().unwrap() > 0);
}

/// **THE FRAMING CASE.** Asserted line by line rather than by looking for
/// substrings: an SSE response also contains these JSON objects, prefixed
/// with `data: `, and every one of those lines would fail to parse here.
///
/// Mutation check: returning the stream through `Sse::new` instead of
/// `ndjson` reddens this and leaves the non-streaming cases green.
#[tokio::test]
async fn a_streaming_chat_is_ndjson_ending_in_a_done_object() {
    let base = serve().await;
    let response = reqwest::Client::new()
        .post(format!("{base}/api/chat"))
        .json(&serde_json::json!({
            // `stream` omitted on purpose: Ollama's default is TRUE, unlike
            // every OpenAI-shaped endpoint in this crate.
            "model": "scripted",
            "options": {"num_predict": 3},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("application/x-ndjson")
    );

    let text = response.text().await.unwrap();
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    assert!(!lines.is_empty(), "the stream sent nothing");

    // EVERY line is a complete JSON object on its own. This is what an SSE
    // body cannot satisfy.
    let objects: Vec<serde_json::Value> = lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("line {l:?} is not JSON: {e}")))
        .collect();

    // No sentinel: the last object IS the terminator.
    let (last, rest) = objects.split_last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["eval_count"], 3);
    for object in rest {
        assert_eq!(object["done"], false, "only the last object is done");
        assert_eq!(object["message"]["role"], "assistant");
    }
}

/// `/api/generate` puts the text flat on `response` where `/api/chat` nests
/// it under `message.content`. Same core, two shapes, and a client of one
/// cannot read the other.
#[tokio::test]
async fn generate_uses_the_flat_response_field() {
    let base = serve().await;
    let body: serde_json::Value = reqwest::Client::new()
        .post(format!("{base}/api/generate"))
        .json(&serde_json::json!({
            "model": "scripted",
            "stream": false,
            "options": {"num_predict": 2},
            "prompt": "why is the sky blue",
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(body["done"], true);
    assert!(body["response"].is_string());
    assert!(
        body["message"].is_null(),
        "generate must not carry chat's nested shape"
    );
    assert_eq!(body["eval_count"], 2);
}

async fn post(base: &str, path: &str, body: serde_json::Value) -> (u16, serde_json::Value) {
    let response = reqwest::Client::new()
        .post(format!("{base}{path}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let text = response.text().await.unwrap();
    let value = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    (status, value)
}

fn chat_body(mut options: serde_json::Value) -> serde_json::Value {
    if options.is_object() {
        // Sampling the whole vocabulary is most of a debug build's time here.
        options["temperature"] = 0.0.into();
    }
    serde_json::json!({
        "model": "scripted", "stream": false, "options": options,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

/// Ollama's default `num_predict` is -1, "until the context is full". The
/// shared planner's OpenAI default of 256 tokens must not reach this route.
#[tokio::test]
async fn an_absent_or_negative_num_predict_runs_to_the_end_of_the_context() {
    // 64 is smaller than the 256 default, so a leaked default is a 400 there.
    for max_context in [320u64, 64] {
        let base = serve_h(max_context as u32).await;
        for options in [
            serde_json::json!({"temperature": 0.0}),
            serde_json::json!({"temperature": 0.0, "num_predict": -1}),
        ] {
            let (status, body) = post(&base, "/api/chat", chat_body(options.clone())).await;
            assert_eq!(status, 200, "{options}: {body}");
            let prompt = body["prompt_eval_count"].as_u64().unwrap();
            assert!(prompt < 60, "the budget must differ from 256");
            assert_eq!(
                body["eval_count"].as_u64().unwrap(),
                max_context - prompt,
                "{options}"
            );
            let (status, body) = post(
                &base,
                "/api/generate",
                serde_json::json!({
                    "model": "scripted", "stream": false, "options": options, "prompt": "hi"
                }),
            )
            .await;
            assert_eq!(status, 200, "{options}: {body}");
            assert_eq!(body["eval_count"].as_u64().unwrap(), max_context - prompt);
        }
    }

    // A prompt that fills the window is still refused.
    let base = serve_h(4).await;
    let (status, body) = post(&base, "/api/chat", chat_body(serde_json::json!({}))).await;
    assert_eq!(status, 400, "{body}");

    // The OpenAI routes keep their documented default.
    let base = serve_h(512).await;
    let (status, body) = post(
        &base,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "m", "temperature": 0.0, "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["usage"]["completion_tokens"], 256);
}

/// Go decodes JSON numbers as floats, and Ollama takes either.
#[tokio::test]
async fn num_predict_may_be_a_float_and_anything_else_is_refused() {
    let base = serve_h(512).await;
    let (status, body) = post(
        &base,
        "/api/chat",
        chat_body(serde_json::json!({"num_predict": 3.0})),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["eval_count"], 3);
    let (status, body) = post(
        &base,
        "/api/chat",
        chat_body(serde_json::json!({"num_predict": "3"})),
    )
    .await;
    assert_eq!(status, 400, "{body}");
}

#[tokio::test]
async fn options_stop_ends_the_text_before_the_stop_string() {
    let base = serve_h(4096).await;
    let (_, body) = post(
        &base,
        "/api/chat",
        chat_body(serde_json::json!({"num_predict": 8})),
    )
    .await;
    assert_eq!(body["message"]["content"], "hhhhhhhh");

    for stop in [serde_json::json!(["zz", "hhh"]), serde_json::json!("hhh")] {
        let (status, body) = post(
            &base,
            "/api/chat",
            chat_body(serde_json::json!({"num_predict": 8, "stop": stop})),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["message"]["content"], "", "{stop}");
        assert_eq!(body["eval_count"], 3, "{stop}");
        assert_eq!(body["done_reason"], "stop", "{stop}");
    }

    // Upstream skips a null option and refuses a mistyped one.
    let (status, _) = post(
        &base,
        "/api/chat",
        chat_body(serde_json::json!({"num_predict": 2, "stop": null, "top_k": null})),
    )
    .await;
    assert_eq!(status, 200);
    let (status, body) = post(
        &base,
        "/api/chat",
        chat_body(serde_json::json!({"num_predict": 2, "stop": 5})),
    )
    .await;
    assert_eq!(status, 400, "{body}");
}

/// Out-of-range values are what shows, over HTTP, that each knob reaches the
/// shared sampling checks. A dropped one answers 200.
#[tokio::test]
async fn min_p_and_both_penalties_reach_the_sampler_config() {
    let base = serve_h(4096).await;
    for key in ["min_p", "presence_penalty", "frequency_penalty"] {
        let (status, body) = post(
            &base,
            "/api/chat",
            chat_body(serde_json::json!({"num_predict": 2, key: 1000.0})),
        )
        .await;
        assert_eq!(status, 400, "{key}: {body}");
        let (status, body) = post(
            &base,
            "/api/chat",
            chat_body(serde_json::json!({"num_predict": 2, key: 0.1})),
        )
        .await;
        assert_eq!(status, 200, "{key}: {body}");
    }
}

/// Ollama's Go client marshals an unset options map as null.
#[tokio::test]
async fn null_options_mean_no_options() {
    let base = serve_h(32).await;
    for (path, mut body) in [
        ("/api/chat", chat_body(serde_json::Value::Null)),
        (
            "/api/generate",
            serde_json::json!({
                "model": "scripted", "stream": false, "options": null, "prompt": "hi"
            }),
        ),
    ] {
        let (null_status, null) = post(&base, path, body.clone()).await;
        body.as_object_mut().unwrap().remove("options");
        let (status, absent) = post(&base, path, body).await;
        assert_eq!((null_status, status), (200, 200), "{path}: {null}");
        for key in ["message", "response", "eval_count", "done_reason"] {
            assert_eq!(null[key], absent[key], "{path} {key}");
        }
    }
}

/// The Go client always sends `model` and the deprecated `name` together.
#[tokio::test]
async fn show_takes_model_name_or_both() {
    let base = serve().await;
    for body in [
        serde_json::json!({"model": "scripted", "name": ""}),
        serde_json::json!({"name": "scripted"}),
        serde_json::json!({"model": "", "name": "scripted"}),
        serde_json::json!({"model": "scripted", "name": "scripted"}),
        serde_json::json!({"model": "scripted", "system": "", "template": "",
            "verbose": false, "options": null, "name": ""}),
    ] {
        let (status, answer) = post(&base, "/api/show", body.clone()).await;
        assert_eq!(status, 200, "{body}: {answer}");
    }
}
