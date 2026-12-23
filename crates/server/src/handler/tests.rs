//! Seam tests for prompt planning and structured output decoding.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyllm_translate::openai::ChatCompletionRequest;
use tokenizer::{MfTokenizer, ReasoningEffort};

use super::*;
use crate::model::ScriptedChatModel;

struct CountedRequestLease(Arc<AtomicUsize>);

impl crate::registry::RequestUseLease for CountedRequestLease {}

impl Drop for CountedRequestLease {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct LeaseTestRegistry {
    model: AppState,
    dropped_leases: Arc<AtomicUsize>,
}

impl crate::registry::ModelRegistry for LeaseTestRegistry {
    fn resolve(&self, _requested: Option<&str>) -> crate::registry::Resolution {
        crate::registry::Resolution::Model(crate::registry::ResolvedModel::with_lease(
            Arc::clone(&self.model),
            Some(Box::new(CountedRequestLease(Arc::clone(
                &self.dropped_leases,
            )))),
        ))
    }

    fn rows(&self) -> Vec<crate::registry::ModelRow> {
        vec![crate::registry::model_row(&*self.model)]
    }
}

fn state() -> AppState {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let tok = MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load");
    Arc::new(ScriptedChatModel::new(tok, 4096, Vec::new()))
}

#[tokio::test]
async fn resolving_a_model_does_not_drop_its_request_lease() {
    let dropped_leases = Arc::new(AtomicUsize::new(0));
    let registry = Arc::new(LeaseTestRegistry {
        model: state(),
        dropped_leases: Arc::clone(&dropped_leases),
    });
    let state = crate::ServerState::new(registry);

    let lease_slot = RequestLeaseSlot::default();
    let model = resolve_backend(&state, &lease_slot, None, Some("scripted"), false)
        .await
        .expect("the fake registry should resolve its model");

    assert_eq!(
        dropped_leases.load(Ordering::SeqCst),
        0,
        "resolution must transfer its request lease instead of dropping it"
    );

    let pending_body = futures::stream::pending::<Result<axum::body::Bytes, axum::Error>>();
    let response = with_request_lease(
        Response::new(axum::body::Body::from_stream(pending_body)),
        lease_slot.take(),
    );
    drop(model);
    assert_eq!(dropped_leases.load(Ordering::SeqCst), 0);

    drop(response);
    assert_eq!(
        dropped_leases.load(Ordering::SeqCst),
        1,
        "cancelling the response body must release its request-use lease"
    );

    let lease_slot = RequestLeaseSlot::default();
    let model = resolve_backend(&state, &lease_slot, None, Some("scripted"), false)
        .await
        .expect("the fake registry should resolve its model again");
    let response = with_request_lease(
        Response::new(axum::body::Body::from("complete")),
        lease_slot.take(),
    );
    drop(model);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body should complete");
    assert_eq!(body, "complete");
    assert_eq!(
        dropped_leases.load(Ordering::SeqCst),
        2,
        "body completion must release its request-use lease"
    );
}

/// The request as a client would send it, so the test covers the
/// deserialization shape too.
fn request(body: serde_json::Value) -> ChatCompletionRequest {
    serde_json::from_value(body).expect("request body should deserialize")
}

fn prompt(model: &AppState, body: serde_json::Value) -> String {
    let planned = plan(model, &request(body)).expect("plan should succeed");
    model.tokenizer().decode(&planned.prompt_ids, false)
}

/// F20: two ids minted within the same wall-clock second must still differ.
#[test]
fn request_id_does_not_collide_within_the_same_second() {
    let ids: std::collections::HashSet<String> =
        (0..1000).map(|_| request_id("chatcmpl-")).collect();
    assert_eq!(ids.len(), 1000, "some ids collided");
    for id in &ids {
        assert!(id.starts_with("chatcmpl-"), "{id}");
    }
}

fn weather_tool() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up the weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    })
}

#[test]
fn an_assistant_turn_that_is_only_a_tool_call_survives() {
    let model = state();
    let rendered = prompt(
        &model,
        serde_json::json!({
            "model": "m",
            "tools": [weather_tool()],
            "messages": [
                {"role": "user", "content": "weather in Oslo?"},
                // No `content` at all: this is what an Anthropic
                // assistant turn holding a lone `tool_use` block
                // translates to.
                {"role": "assistant", "tool_calls": [{
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}
                }]},
                {"role": "tool", "tool_call_id": "toolu_1", "content": "12C and raining"},
                {"role": "user", "content": "and tomorrow?"}
            ]
        }),
    );

    // The turn is in the prompt, with its call rendered, rather than
    // deleted out of the middle of the history.
    assert!(rendered.contains("<function=get_weather>"), "{rendered}");
    assert!(rendered.contains("Oslo"), "{rendered}");
    // Its tool result rendered as a tool turn, not merged away.
    assert!(rendered.contains("12C and raining"), "{rendered}");
    assert!(rendered.contains("<tool_response>"), "{rendered}");
}

/// A command that prints nothing is still a result. Dropping its turn leaves
/// the call unanswered in the history.
#[test]
fn an_empty_tool_result_keeps_its_turn() {
    let model = state();
    for content in [serde_json::json!(""), serde_json::json!(null)] {
        let rendered = prompt(
            &model,
            serde_json::json!({
                "model": "m",
                "tools": [weather_tool()],
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": content}
                ]
            }),
        );
        assert!(
            rendered.contains("<tool_response>\n\n</tool_response>"),
            "{content}: {rendered}"
        );
    }
}

#[test]
fn tools_are_rendered_into_the_prompt() {
    let model = state();
    let with = prompt(
        &model,
        serde_json::json!({
            "model": "m",
            "tools": [weather_tool()],
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    assert!(with.contains("get_weather"), "{with}");
    assert!(with.contains("Look up the weather"), "{with}");
    assert!(with.contains("city"), "{with}");
}

/// `reasoning_effort` arrives in the flatten map (it has no field on the
/// OpenAI request type) and reaches the rendered prompt from there.
///
/// The fixture's template is `ToggleOnly`, so what moves is the pre-closed
/// `<think>` block rather than a level -- which is the point: the assertion
/// is that the request-side value reaches the RENDER, not that this
/// particular checkpoint can spell a level.
#[test]
fn reasoning_effort_arrives_in_extra_and_reaches_the_prompt() {
    let model = state();
    let plain = prompt(
        &model,
        serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    );
    let thinking = prompt(
        &model,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low",
        }),
    );
    assert_ne!(
        plain, thinking,
        "reasoning_effort reached no part of the prompt"
    );
    assert!(
        plain.contains("<think>\n\n</think>"),
        "the default must stay the pre-closed branch: {plain:?}"
    );
    assert!(!thinking.contains("<think>\n\n</think>"));
}

/// AN ABSENT KEY IS THE DEFAULT AND A MISSPELLED ONE IS A 400.
///
/// The flatten map swallows anything it does not recognize, so the failure
/// this guards is specific: a client sending `reasoning_effort: "xhi"` (or
/// `true`, the shape it is upstream on some APIs) would otherwise get a
/// perfectly good answer that did not think, with nothing on the wire saying
/// the request was dropped.
#[test]
fn a_misspelled_reasoning_effort_is_refused_rather_than_ignored() {
    let model = state();
    let base = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        reasoning_effort(&request(base.clone()), ReasoningEffort::Off).unwrap(),
        ReasoningEffort::Off,
        "an absent key is the default, not an error"
    );
    assert_eq!(
        reasoning_effort(&request(base.clone()), ReasoningEffort::Low).unwrap(),
        ReasoningEffort::Low,
        "an absent key inherits the server configured default"
    );

    for bad in [serde_json::json!("xhi"), serde_json::json!(true)] {
        let mut body = base.clone();
        body["reasoning_effort"] = bad.clone();
        assert!(
            plan(&model, &request(body)).is_err(),
            "{bad} should be refused"
        );
    }
}

#[test]
fn no_tools_keeps_the_text_only_template() {
    let model = state();
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "hi"}]
    });
    let planned = plan(&model, &request(body)).expect("plan should succeed");
    let ids = planned.prompt_ids;

    let messages = vec![
        tokenizer::Message::new(tokenizer::Role::System, "Be brief."),
        tokenizer::Message::new(tokenizer::Role::User, "hi"),
    ];
    let expected = model
        .tokenizer()
        .apply_chat_template(&messages)
        .expect("template should render");
    assert_eq!(ids, model.tokenizer().encode(&expected, false));
}

#[test]
fn reasoning_content_never_reaches_the_prompt() {
    let model = state();
    let rendered = prompt(
        &model,
        serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                // A replayed Anthropic `thinking` block. It is the
                // model's scratchpad, not something it said.
                {"role": "assistant", "reasoning_content": "SCRATCHPAD"},
                {"role": "user", "content": "again"}
            ]
        }),
    );
    assert!(!rendered.contains("SCRATCHPAD"), "{rendered}");
}

/// Drives a full generation whose output is a scripted Qwen tool call,
/// and checks the decoder turns it back into a structured call.
#[test]
fn a_generated_tool_call_is_decoded_out_of_the_stream() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let tok = MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load");
    let body = serde_json::json!({
        "model": "m",
        "max_tokens": 128,
        "temperature": 0.0,
        "tools": [weather_tool()],
        "messages": [{"role": "user", "content": "weather in Oslo?"}]
    });
    let request = request(body);

    // The prompt has to be rendered first: the scripted producer
    // consumes one step per prefill token, so the decode steps only
    // line up if they start at exactly `prompt_ids.len() - 1`.
    let planning_model: AppState = Arc::new(ScriptedChatModel::new(
        MfTokenizer::load_from_dir(&dir).unwrap(),
        4096,
        Vec::new(),
    ));
    let planned = plan(&planning_model, &request).expect("plan should succeed");
    let (prompt_ids, config) = (planned.prompt_ids, planned.config);

    let mut ids = tok.encode("<tool_call>\n<function=get_weather>\n", false);
    ids.extend(tok.encode("<parameter=city>\nOslo\n</parameter>\n", false));
    ids.extend(tok.encode("</function>\n</tool_call>", false));
    // ChatML's stop set is `<|im_end|>` and `<|endoftext|>` only:
    // `StopReason::ToolCalls` fires on `tool_response_id`, which is a
    // Gemma-only stop (`dialect.rs`), so it belongs to the real-model
    // gate rather than here.
    ids.push(tok.end_of_turn_id);

    let mut steps = vec![one_hot(tok.vocab_size, 0); prompt_ids.len() - 1];
    steps.extend(ids.iter().map(|&id| one_hot(tok.vocab_size, id as usize)));

    let model: AppState = Arc::new(ScriptedChatModel::new(tok, 4096, steps));
    let mut pieces = Vec::new();
    let result = stream_blocking(
        &model,
        &prompt_ids,
        &config,
        None,
        &tool_names(&request),
        ReasoningEffort::Off,
        &|| false,
        &mut |piece| pieces.push(piece),
    )
    .expect("generation should succeed");
    let (result, _) = result;

    assert_eq!(result.reason, runtime::StopReason::EndOfTurn);
    let calls: Vec<&tokenizer::ParsedToolCall> = pieces
        .iter()
        .filter_map(|p| match p {
            Piece::Tool(c) => Some(c),
            Piece::Text(_) | Piece::Reasoning(_) => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments_json, r#"{"city":"Oslo"}"#);
    // The markup itself is not content: nothing between the tool-call
    // markers leaks out as text.
    let text: String = pieces
        .iter()
        .filter_map(|p| match p {
            Piece::Text(t) => Some(t.as_str()),
            Piece::Tool(_) | Piece::Reasoning(_) => None,
        })
        .collect();
    assert!(!text.contains("get_weather"), "{text}");
}

/// Runs one scripted generation whose output is a Qwen XML call to `echo`
/// with parameter `x` holding `value`, against a request whose `echo` tool
/// carries `echo_function_extra` (merged into the function object, so it can
/// add or omit `parameters`). Returns the call's arguments JSON.
fn echoed_arguments(
    value: &str,
    echo_function_extra: serde_json::Value,
    tool_choice: Option<serde_json::Value>,
) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let tok = MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load");
    let mut function = serde_json::json!({"name": "echo", "description": "Echo"});
    function
        .as_object_mut()
        .unwrap()
        .extend(echo_function_extra.as_object().unwrap().clone());
    let mut body = serde_json::json!({
        "model": "m",
        "max_tokens": 128,
        "temperature": 0.0,
        "tools": [{"type": "function", "function": function}],
        "messages": [{"role": "user", "content": "echo it"}]
    });
    if let Some(choice) = tool_choice {
        body["tool_choice"] = choice;
    }
    let request = request(body);

    let planning_model: AppState = Arc::new(ScriptedChatModel::new(
        MfTokenizer::load_from_dir(&dir).unwrap(),
        4096,
        Vec::new(),
    ));
    let planned = plan(&planning_model, &request).expect("plan should succeed");
    let (prompt_ids, config) = (planned.prompt_ids, planned.config);

    let mut ids = tok.encode("<tool_call>\n<function=echo>\n", false);
    ids.extend(tok.encode(&format!("<parameter=x>\n{value}\n</parameter>\n"), false));
    ids.extend(tok.encode("</function>\n</tool_call>", false));
    ids.push(tok.end_of_turn_id);
    let mut steps = vec![one_hot(tok.vocab_size, 0); prompt_ids.len() - 1];
    steps.extend(ids.iter().map(|&id| one_hot(tok.vocab_size, id as usize)));

    let model: AppState = Arc::new(ScriptedChatModel::new(tok, 4096, steps));
    let mut calls = Vec::new();
    stream_blocking(
        &model,
        &prompt_ids,
        &config,
        None,
        &tool_names(&request),
        ReasoningEffort::Off,
        &|| false,
        &mut |piece| {
            if let Piece::Tool(call) = piece {
                calls.push(call);
            }
        },
    )
    .expect("generation should succeed");
    assert_eq!(calls.len(), 1, "exactly one decoded call");
    calls.remove(0).arguments_json
}

/// The end-to-end case the parser fix exists for: the request declares `x` as
/// a string, so `true`, `null`, `1e3` and `12` reach the caller as the text
/// the model wrote, not as a bool, null or number.
#[test]
fn a_string_parameter_stays_a_string_end_to_end() {
    let schema = serde_json::json!({
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}
    });
    for text in ["true", "null", "1e3", "12"] {
        assert_eq!(
            echoed_arguments(text, schema.clone(), None),
            format!(r#"{{"x":"{text}"}}"#),
            "string parameter {text:?} must stay a string"
        );
    }
}

/// An integer parameter is still typed as an integer by the same path.
#[test]
fn an_integer_parameter_is_an_integer_end_to_end() {
    let schema = serde_json::json!({
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
    });
    assert_eq!(echoed_arguments("12", schema, None), r#"{"x":12}"#);
}

/// Guard: a tool offered without a `parameters` schema keeps the old text
/// heuristic, so requests that declare no schema decode exactly as before.
#[test]
fn a_tool_without_a_schema_keeps_the_heuristic_end_to_end() {
    assert_eq!(
        echoed_arguments("true", serde_json::json!({}), None),
        r#"{"x":true}"#
    );
}

/// `tool_schemas` honors the same `tool_choice` filtering as `tool_names`: a
/// pinned function suppresses the others' schemas, `none` suppresses all.
#[test]
fn tool_schemas_follow_tool_choice_like_tool_names() {
    let tool = |name: &str| {
        serde_json::json!({"type": "function", "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        }})
    };
    let with_choice = |choice: Option<serde_json::Value>| {
        let mut body = serde_json::json!({
            "model": "m",
            "tools": [tool("a"), tool("b")],
            "messages": [{"role": "user", "content": "hi"}]
        });
        if let Some(choice) = choice {
            body["tool_choice"] = choice;
        }
        request(body)
    };
    let keys = |r: &ChatCompletionRequest| tool_schemas(r).into_keys().collect::<Vec<_>>();

    assert_eq!(keys(&with_choice(None)), ["a", "b"]);
    assert_eq!(
        keys(&with_choice(Some(
            serde_json::json!({"type": "function", "function": {"name": "b"}})
        ))),
        ["b"]
    );
    assert!(keys(&with_choice(Some(serde_json::json!("none")))).is_empty());
    for choice in [
        None,
        Some(serde_json::json!("none")),
        Some(serde_json::json!({"type": "function", "function": {"name": "a"}})),
    ] {
        let r = with_choice(choice);
        let names = tool_names(&r);
        assert!(tool_schemas(&r).keys().all(|k| names.contains(k)));
        assert_eq!(tool_schemas(&r).len(), names.len());
    }
}

fn one_hot(vocab_size: usize, index: usize) -> Vec<foundation::LogitValue> {
    let mut v = vec![foundation::LogitValue::from_f32(0.0); vocab_size];
    v[index] = foundation::LogitValue::from_f32(1.0);
    v
}

#[test]
fn a_plain_request_has_no_openai_warnings() {
    let request = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}]
    }));
    assert_eq!(openai_request_warnings(&request), None);
}

#[test]
fn response_format_json_is_reported_but_text_is_not() {
    let text = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "text"}
    }));
    assert_eq!(openai_request_warnings(&text), None);

    let json = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_object"}
    }));
    assert_eq!(
        openai_request_warnings(&json),
        Some("response_format".to_string())
    );
}

#[test]
fn only_a_strict_schema_or_extra_choices_are_refused() {
    let with = |extra: serde_json::Value| {
        let mut body = serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        });
        body.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        unsupported_request_field(&request(body))
    };
    let schema = |strict: bool| {
        serde_json::json!({"response_format": {"type": "json_schema",
            "json_schema": {"name": "a", "strict": strict, "schema": {}}}})
    };
    for accepted in [
        serde_json::json!({}),
        serde_json::json!({"n": 1}),
        serde_json::json!({"response_format": {"type": "json_object"}}),
        serde_json::json!({"response_format": {"type": "text"}}),
        schema(false),
    ] {
        assert_eq!(with(accepted.clone()), None, "{accepted}");
    }
    assert!(with(serde_json::json!({"n": 2})).is_some_and(|m| m.starts_with("n ")));
    assert!(with(schema(true)).is_some_and(|m| m.contains("strict=true")));
}

/// **`presence_penalty` AND `frequency_penalty` USED TO BE REPORTED HERE**
/// (this test used to assert exactly that, under the name
/// `presence_and_frequency_penalty_are_both_reported_together`), back when
/// neither reached `selection::shaping`. Commit B wired both through
/// `build_shaping`, so they are honoured rather than degraded now, and
/// `openai_request_warnings` no longer names either -- see
/// `handler::plan::build_config`'s own test coverage (through `select`, in
/// `crates/selection/tests/presence_frequency.rs`) for the half that
/// matters now: whether they actually change what gets generated.
#[test]
fn presence_and_frequency_penalty_no_longer_trigger_a_degradation_warning() {
    let request = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "presence_penalty": 0.1, "frequency_penalty": -0.1
    }));
    assert_eq!(openai_request_warnings(&request), None);
}

/// F23: a budget of 0 admits no generated token at all and used to pass
/// straight through to a wasted prefill-only round trip.
#[test]
fn max_tokens_zero_is_refused() {
    let model = state();
    let req = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0
    }));
    assert!(plan(&model, &req).is_err());
}

/// F23: a PRESENT but invalid `top_k` (negative, or not an integer) used to
/// be indistinguishable from an ABSENT one -- both silently fell back to the
/// default of 64, hiding a client-side bug rather than reporting it.
#[test]
fn a_negative_top_k_is_refused_rather_than_silently_defaulted() {
    let model = state();
    let req = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "top_k": -5
    }));
    match plan(&model, &req) {
        Err(err) => assert!(err.contains("top_k"), "{err}"),
        Ok(_) => panic!("expected a top_k refusal"),
    }
}

/// An absent `top_k` still defaults to 64, unaffected by the fix above.
#[test]
fn an_absent_top_k_still_defaults() {
    let model = state();
    let req = request(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}]
    }));
    assert!(plan(&model, &req).is_ok());
}

#[test]
fn merge_degradation_joins_two_notes_with_a_semicolon_and_passes_one_through() {
    assert_eq!(merge_degradation(None, None), None);
    assert_eq!(
        merge_degradation(Some("a".to_string()), None),
        Some("a".to_string())
    );
    assert_eq!(
        merge_degradation(None, Some("b".to_string())),
        Some("b".to_string())
    );
    assert_eq!(
        merge_degradation(Some("a".to_string()), Some("b".to_string())),
        Some("a; b".to_string())
    );
}

#[test]
fn a_null_top_k_or_reasoning_effort_is_an_absent_one() {
    let model = state();
    let plan_of = |extra: serde_json::Value| {
        let mut body = serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        plan(&model, &request(body))
            .map(|p| (p.prompt_ids, format!("{:?}", p.config)))
            .unwrap_or_else(|e| panic!("{extra}: {e}"))
    };
    let absent = plan_of(serde_json::json!({}));
    for key in ["top_k", "reasoning_effort"] {
        assert_eq!(plan_of(serde_json::json!({ key: null })), absent, "{key}");
    }
}

/// Muse Glimmer 1.5 with a tower. Its template refuses a tool turn that names
/// neither its function nor a known call id.
struct MuseVisionModel {
    tokenizer: MfTokenizer,
    vision: crate::vision::VisionInfo,
}

impl MuseVisionModel {
    fn new() -> Self {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tokenizer/tests/fixtures/MuseGlimmer15Tokenizer");
        // Tests here run in parallel in one process, so the pid is not enough.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-muse-vision-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["chat_template.jinja", "tokenizer_config.json"] {
            std::fs::copy(fixture.join(file), dir.join(file)).unwrap();
        }
        // The synthetic vocabulary has no image tokens.
        let json = std::fs::read_to_string(fixture.join("tokenizer.json")).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&json).unwrap();
        let added = json["added_tokens"].as_array_mut().unwrap();
        for (id, content) in [
            (290_100, "<|image_start|>"),
            (290_101, "<|image_end|>"),
            (290_102, "<|patch|>"),
        ] {
            added.push(serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
        let tokenizer = MfTokenizer::load_from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let id = |token: &str| tokenizer.token_to_id(token).unwrap();
        let vision = crate::vision::VisionInfo::Qwen {
            params: turbospark_vision_io::PreprocessParams {
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                in_channels: 3,
                min_pixels: 32 * 32,
                max_pixels: 32 * 32,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                rescale_factor: 1.0 / 255.0,
                resize: Default::default(),
            },
            specials: turbospark_vision_io::VisionSpecialIds {
                vision_start: id("<|image_start|>"),
                image_pad: id("<|patch|>"),
            },
            wrap_end: Some(id("<|image_end|>")),
        };
        Self { tokenizer, vision }
    }
}

impl crate::ChatModel for MuseVisionModel {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.tokenizer
    }
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size
    }
    fn max_context(&self) -> u32 {
        65_536
    }
    fn model_id(&self) -> &str {
        "muse"
    }
    fn vision(&self) -> Option<crate::vision::VisionInfo> {
        Some(self.vision.clone())
    }
    fn with_producer(
        &self,
        _: &mut dyn FnMut(
            &mut dyn runtime::LogitProducer,
        ) -> Result<runtime::RawDecodeResult, runtime::RuntimeError>,
    ) -> Result<runtime::RawDecodeResult, runtime::RuntimeError> {
        unreachable!("these tests only plan")
    }
}

/// A tool that returns a picture, with and without text beside it. Splicing
/// the image in must not cost the turn the id that names its function.
#[test]
fn an_image_in_a_tool_result_keeps_the_turns_call_id() {
    let model: AppState = Arc::new(MuseVisionModel::new());
    let image = serde_json::json!({"type": "image_url", "image_url": {"url":
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}});
    let text = serde_json::json!({"type": "text", "text": "a screenshot"});
    for content in [serde_json::json!([image, text]), serde_json::json!([image])] {
        let rendered = prompt(
            &model,
            serde_json::json!({
                "model": "m",
                "tools": [weather_tool()],
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": content}
                ]
            }),
        );
        let turn = rendered
            .split("<|start|>tool ")
            .nth(1)
            .unwrap_or_else(|| panic!("no tool turn: {rendered}"));
        assert!(turn.starts_with("get_weather<|message|>"), "{turn}");
        assert!(turn.contains("<|patch|>"), "{turn}");
        assert_eq!(
            turn.contains("a screenshot"),
            content.as_array().unwrap().len() == 2,
            "{turn}"
        );
    }
}

/// An assistant turn can carry a picture beside its calls. The calls have to
/// survive the splice too, or the tool turn after it answers nothing.
#[test]
fn an_image_in_an_assistant_turn_keeps_its_tool_calls() {
    let model: AppState = Arc::new(MuseVisionModel::new());
    let rendered = prompt(
        &model,
        serde_json::json!({
            "model": "m",
            "tools": [weather_tool()],
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url":
                    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}}],
                 "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "12C"}
            ]
        }),
    );
    assert!(
        rendered.contains("<|start|>assistant to=get_weather<|message|>"),
        "{rendered}"
    );
}
