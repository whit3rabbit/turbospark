//! Pure mapping and serialization tests for the Responses endpoint.
//!
//! No model needed for request shape decisions (`responses_to_chat_request`,
//! `flat_tool_to_chat_tool`, `item_to_message`) or for the item/event
//! constructors, which take their inputs directly.

use anyllm_translate::openai::responses::ResponsesRequest;
use anyllm_translate::openai::{ChatRole, ChatToolChoice, Stop};
use runtime::StopReason;
use serde_json::{json, Value};
use tokenizer::ParsedToolCall;

use super::map::*;
use super::sse::*;
use crate::handler::Generated;

fn request(body: Value) -> ResponsesRequest {
    serde_json::from_value(body).expect("request body should deserialize")
}

#[test]
fn a_text_input_becomes_one_user_message() {
    let r = request(json!({"model": "m", "input": "hi"}));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.messages.len(), 1);
    assert_eq!(chat.messages[0].role, ChatRole::User);
    assert_eq!(chat.messages[0].effective_text().as_deref(), Some("hi"));
}

#[test]
fn instructions_become_a_leading_system_message() {
    let r = request(json!({"model": "m", "input": "hi", "instructions": "be terse"}));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.messages.len(), 2);
    assert_eq!(chat.messages[0].role, ChatRole::System);
    assert_eq!(
        chat.messages[0].effective_text().as_deref(),
        Some("be terse")
    );
    assert_eq!(chat.messages[1].role, ChatRole::User);
}

#[test]
fn a_message_item_array_input_round_trips_role_and_text() {
    let r = request(json!({
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": "hi"}]
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.messages.len(), 1);
    assert_eq!(chat.messages[0].role, ChatRole::User);
    assert_eq!(chat.messages[0].effective_text().as_deref(), Some("hi"));
}

#[test]
fn a_function_call_item_becomes_an_assistant_tool_call() {
    let r = request(json!({
        "model": "m",
        "input": [{
            "type": "function_call", "call_id": "call_1",
            "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"
        }]
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.messages.len(), 1);
    assert_eq!(chat.messages[0].role, ChatRole::Assistant);
    let calls = chat.messages[0].tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1");
    assert_eq!(calls[0].function.name, "get_weather");
}

#[test]
fn a_function_call_output_item_becomes_a_tool_message() {
    let r = request(json!({
        "model": "m",
        "input": [{"type": "function_call_output", "call_id": "call_1", "output": "12C"}]
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.messages.len(), 1);
    assert_eq!(chat.messages[0].role, ChatRole::Tool);
    assert_eq!(chat.messages[0].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(chat.messages[0].effective_text().as_deref(), Some("12C"));
}

#[test]
fn an_unknown_item_type_is_refused() {
    let r = request(json!({"model": "m", "input": [{"type": "web_search_call", "id": "ws_1"}]}));
    let err = responses_to_chat_request(&r).unwrap_err();
    assert!(err.contains("web_search_call"), "{err}");
}

#[test]
fn previous_response_id_is_refused() {
    let r = request(json!({"model": "m", "input": "hi", "previous_response_id": "resp_1"}));
    let err = responses_to_chat_request(&r).unwrap_err();
    assert!(err.contains("previous_response_id"), "{err}");
}

#[test]
fn a_flat_tool_becomes_a_nested_chat_tool() {
    let r = request(json!({
        "model": "m", "input": "hi",
        "tools": [{"type": "function", "name": "get_weather", "description": "d", "parameters": {"type": "object"}}]
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    let tools = chat.tools.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].tool_type, "function");
    assert_eq!(tools[0].function.name, "get_weather");
    assert_eq!(tools[0].function.description.as_deref(), Some("d"));
}

#[test]
fn top_p_tool_choice_and_stop_arrive_via_extra() {
    let r = request(json!({
        "model": "m", "input": "hi",
        "top_p": 0.5, "tool_choice": "none", "stop": "zzz"
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.top_p, Some(0.5));
    assert!(matches!(chat.tool_choice, Some(ChatToolChoice::Simple(ref s)) if s == "none"));
    assert!(matches!(chat.stop, Some(Stop::Single(ref s)) if s == "zzz"));
    // Consumed out of extra, not left duplicated there.
    assert!(!chat.extra.contains_key("top_p"));
    assert!(!chat.extra.contains_key("tool_choice"));
    assert!(!chat.extra.contains_key("stop"));
}

/// The Responses-native forced-tool shape is FLAT
/// (`{"type":"function","name":...}`), unlike Chat Completions' nested
/// `{"type":"function","function":{"name":...}}`. Deserializing the flat
/// shape straight into `ChatToolChoice` fails silently under `.ok()`, which
/// is how a forced call used to vanish with no error and the model answered
/// in prose instead of calling the tool it was told to.
#[test]
fn a_flat_forced_tool_choice_is_recognised() {
    let r = request(json!({
        "model": "m", "input": "hi",
        "tool_choice": {"type": "function", "name": "get_weather"}
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    match chat.tool_choice {
        Some(ChatToolChoice::Named(named)) => {
            assert_eq!(named.function.name, "get_weather");
        }
        other => panic!("expected a named tool choice, got {other:?}"),
    }
}

/// The nested Chat Completions shape must still work for a client that sends
/// it directly against this endpoint.
#[test]
fn a_nested_forced_tool_choice_is_also_recognised() {
    let r = request(json!({
        "model": "m", "input": "hi",
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    match chat.tool_choice {
        Some(ChatToolChoice::Named(named)) => {
            assert_eq!(named.function.name, "get_weather");
        }
        other => panic!("expected a named tool choice, got {other:?}"),
    }
}

/// An unparseable `tool_choice`, `stop`, or `top_p` must 400 rather than be
/// silently dropped -- the `.ok()` this replaced made a malformed value
/// indistinguishable from an absent one.
#[test]
fn an_unparseable_tool_choice_stop_or_top_p_is_refused() {
    let bad_tool_choice = request(json!({
        "model": "m", "input": "hi", "tool_choice": {"type": "function"}
    }));
    assert!(responses_to_chat_request(&bad_tool_choice).is_err());

    let bad_stop = request(json!({"model": "m", "input": "hi", "stop": 5}));
    assert!(responses_to_chat_request(&bad_stop).is_err());

    let bad_top_p = request(json!({"model": "m", "input": "hi", "top_p": "high"}));
    assert!(responses_to_chat_request(&bad_top_p).is_err());
}

#[test]
fn max_output_tokens_becomes_max_tokens() {
    let r = request(json!({"model": "m", "input": "hi", "max_output_tokens": 200}));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.max_tokens, Some(200));
}

#[test]
fn store_true_is_reported_store_false_and_absent_are_not() {
    let plain = request(json!({"model": "m", "input": "hi"}));
    assert_eq!(responses_warnings(&plain, false), None);
    let off = request(json!({"model": "m", "input": "hi", "store": false}));
    assert_eq!(responses_warnings(&off, false), None);
    let on = request(json!({"model": "m", "input": "hi", "store": true}));
    assert_eq!(responses_warnings(&on, false), Some("store".to_string()));
}

#[test]
fn reasoning_dropped_is_reported_only_when_asked_for() {
    let r = request(json!({"model": "m", "input": "hi"}));
    assert_eq!(responses_warnings(&r, false), None);
    assert_eq!(responses_warnings(&r, true), Some("reasoning".to_string()));
}

#[test]
fn build_response_orders_reasoning_before_message_before_calls() {
    let generated = Generated {
        text: "hi there".to_string(),
        reasoning: "thinking...".to_string(),
        calls: vec![ParsedToolCall {
            id: "toolu_0".to_string(),
            name: "get_weather".to_string(),
            arguments: tokenizer::JsonValue::Null,
            arguments_json: "{}".to_string(),
        }],
        released_span_text: String::new(),
        decode: runtime::RawDecodeResult {
            prompt_tokens: 3,
            new_tokens: 5,
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
            reason: StopReason::EndOfTurn,
            kv_position: 0,
            kv_backed_token_ids: Vec::new(),
            reused_prefix_tokens: 0,
            session_slot_evicted: false,
            peak_memory_pressure: Default::default(),
        },
    };
    let response = build_response("resp_1".to_string(), "m".to_string(), generated);
    assert_eq!(response.status, "completed");
    assert_eq!(response.output.len(), 3);
    assert_eq!(response.output[0]["type"], "reasoning");
    assert_eq!(response.output[1]["type"], "message");
    assert_eq!(response.output[2]["type"], "function_call");
    assert_eq!(response.usage.unwrap().output_tokens, 5);
}

#[test]
fn max_tokens_stop_reason_reports_incomplete() {
    assert_eq!(response_status(StopReason::MaxTokens), "incomplete");
    assert_eq!(response_status(StopReason::EndOfTurn), "completed");
}

fn with_input(input: Value) -> ResponsesRequest {
    request(json!({"model": "m", "input": input}))
}

/// OpenAI's "easy" input message: `role` and `content` are required, `type`
/// is not.
#[test]
fn a_message_without_a_type_is_a_message() {
    for item in [
        json!({"role": "user", "content": "hi"}),
        json!({"type": null, "role": "user", "content": "hi"}),
    ] {
        let chat = responses_to_chat_request(&with_input(json!([item]))).unwrap();
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.messages[0].role, ChatRole::User);
        assert_eq!(chat.messages[0].effective_text().as_deref(), Some("hi"));
    }
    assert!(responses_to_chat_request(&with_input(json!([{"content": "hi"}]))).is_err());
}

fn generated(text: &str, reasoning: &str, calls: &[&str]) -> Generated {
    Generated {
        text: text.to_string(),
        reasoning: reasoning.to_string(),
        calls: calls
            .iter()
            .map(|id| ParsedToolCall {
                id: id.to_string(),
                name: format!("tool_{id}"),
                arguments: tokenizer::JsonValue::Null,
                arguments_json: "{}".to_string(),
            })
            .collect(),
        released_span_text: String::new(),
        decode: crate::handler::cancelled_before_start(),
    }
}

/// `previous_response_id` is refused, so replaying `output` is the only way
/// to continue a turn: whatever this server emits it has to take back, as the
/// one assistant turn it was.
#[test]
fn the_servers_own_output_replays_as_one_assistant_turn() {
    let turn = generated("checking", "thinking...", &["a", "b"]);
    let output = build_response("resp_1".to_string(), "m".to_string(), turn).output;
    assert_eq!(output[0]["type"], "reasoning");
    let mut input = vec![json!({"type": "message", "role": "user", "content": "weather?"})];
    input.extend(output);
    for id in ["a", "b"] {
        input.push(json!({"type": "function_call_output", "call_id": id, "output": id}));
    }
    let chat = responses_to_chat_request(&with_input(input.into())).unwrap();

    let roles: Vec<&ChatRole> = chat.messages.iter().map(|m| &m.role).collect();
    assert_eq!(
        roles,
        [
            &ChatRole::User,
            &ChatRole::Assistant,
            &ChatRole::Tool,
            &ChatRole::Tool
        ]
    );
    let assistant = &chat.messages[1];
    assert_eq!(assistant.effective_text().as_deref(), Some("checking"));
    let ids: Vec<&str> = assistant
        .tool_calls
        .iter()
        .flatten()
        .map(|c| c.id.as_str())
        .collect();
    assert_eq!(ids, ["a", "b"]);
    assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("a"));
    assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("b"));
}

/// One turn, however many items carry it: a template opens a new assistant
/// block per message, so splitting it renders a prompt the model never saw.
#[test]
fn an_assistant_message_and_its_calls_are_one_turn() {
    let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "f"});
    let result = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "x"});
    let chat = responses_to_chat_request(&with_input(json!([
        {"type": "message", "role": "assistant", "content": "checking"},
        call("a"),
        call("b"),
        result("a"),
        result("b")
    ])))
    .unwrap();
    assert_eq!(chat.messages.len(), 3);
    let assistant = &chat.messages[0];
    assert_eq!(assistant.effective_text().as_deref(), Some("checking"));
    let calls = assistant.tool_calls.as_ref().unwrap();
    assert_eq!((calls[0].id.as_str(), calls[1].id.as_str()), ("a", "b"));
    assert_eq!(chat.messages[1].tool_call_id.as_deref(), Some("a"));
    assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("b"));
}

/// A result between two calls means two turns.
#[test]
fn calls_on_either_side_of_a_result_stay_separate_turns() {
    let call =
        |id: &str| json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"});
    let result = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "x"});
    let chat = responses_to_chat_request(&with_input(json!([
        call("a"),
        result("a"),
        call("b"),
        result("b")
    ])))
    .unwrap();
    assert_eq!(chat.messages.len(), 4);
    for i in [0, 2] {
        assert_eq!(chat.messages[i].role, ChatRole::Assistant);
        assert_eq!(chat.messages[i].tool_calls.as_ref().unwrap().len(), 1);
    }
}

#[test]
fn reasoning_effort_is_read_from_the_responses_spelling() {
    use tokenizer::ReasoningEffort;
    let effort = |extra: Value| {
        let mut body = json!({"model": "m", "input": "hi"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let chat = responses_to_chat_request(&request(body)).unwrap();
        crate::handler::reasoning_effort(&chat, ReasoningEffort::Medium)
    };
    for (spelling, expected) in [
        ("none", ReasoningEffort::Off),
        ("minimal", ReasoningEffort::Low),
        ("low", ReasoningEffort::Low),
        ("high", ReasoningEffort::High),
        ("xhigh", ReasoningEffort::XHigh),
        ("max", ReasoningEffort::XHigh),
    ] {
        assert_eq!(
            effort(json!({"reasoning": {"effort": spelling}})),
            Ok(expected),
            "{spelling}"
        );
    }
    assert!(effort(json!({"reasoning": {"effort": "bogus"}})).is_err());
    assert!(effort(json!({"reasoning": {"effort": 3}})).is_err());
    for absent in [
        json!({}),
        json!({"reasoning": null}),
        json!({"reasoning": {"effort": null, "summary": "auto"}}),
    ] {
        assert_eq!(effort(absent), Ok(ReasoningEffort::Medium));
    }
    // This server's own top-level spelling wins when both are sent.
    assert_eq!(
        effort(json!({"reasoning_effort": "low", "reasoning": {"effort": "high"}})),
        Ok(ReasoningEffort::Low)
    );
}

#[test]
fn a_tool_result_may_be_an_array_of_parts() {
    let convert = |output: Value| {
        responses_to_chat_request(&with_input(json!([
            {"type": "function_call_output", "call_id": "c1", "output": output}
        ])))
        .map(|chat| chat.messages[0].effective_text())
    };
    let text = |t: &str| json!({"type": "input_text", "text": t});
    assert_eq!(convert(json!([text("12C")])), Ok(Some("12C".to_string())));
    assert_eq!(
        convert(json!([text("12C"), text("rain")])),
        Ok(Some("12C\nrain".to_string()))
    );
    // A tool that returned nothing lost nothing.
    assert_eq!(convert(json!([])), convert(json!("")));
    for lost in [
        json!([{"type": "input_file", "file_id": "f"}]),
        json!(12),
        json!(null),
    ] {
        let err = convert(lost.clone()).unwrap_err();
        assert!(err.contains("output"), "{lost}: {err}");
    }
    assert!(responses_to_chat_request(&with_input(json!([
        {"type": "function_call_output", "call_id": "c1"}
    ])))
    .is_err());
}

/// The images used to vanish here, with nothing telling the client.
#[test]
fn images_travel_as_the_parts_chat_completions_carries() {
    let url = "data:image/png;base64,AA==";
    let parts = json!([
        {"type": "input_text", "text": "a screenshot"},
        {"type": "input_image", "image_url": url, "detail": "high"},
    ]);
    let chat = responses_to_chat_request(&with_input(json!([
        {"role": "user", "content": parts},
        {"type": "function_call_output", "call_id": "c1", "output": parts},
    ])))
    .unwrap();
    for message in &chat.messages {
        assert_eq!(message.effective_text().as_deref(), Some("a screenshot"));
        assert_eq!(crate::vision::image_count(message), 1);
    }
    assert_eq!(chat.messages[1].tool_call_id.as_deref(), Some("c1"));

    // There is no file store to read the picture from.
    let by_id = json!([{"type": "input_image", "file_id": "f"}]);
    for item in [
        json!({"role": "user", "content": by_id}),
        json!({"type": "function_call_output", "call_id": "c1", "output": by_id}),
    ] {
        let err = responses_to_chat_request(&with_input(json!([item]))).unwrap_err();
        assert!(err.contains("image_url"), "{err}");
    }
}

#[test]
fn text_format_becomes_response_format() {
    let convert = |text: Value| {
        responses_to_chat_request(&request(json!({"model": "m", "input": "hi", "text": text})))
            .unwrap()
            .response_format
    };
    let schema = convert(json!({"format": {
        "type": "json_schema", "name": "a", "strict": true, "schema": {"type": "object"}
    }}))
    .unwrap();
    assert_eq!(schema.format_type, "json_schema");
    let body = schema.json_schema.unwrap();
    assert_eq!(body["name"], "a");
    assert_eq!(body["strict"], true);
    assert_eq!(body["schema"], json!({"type": "object"}));

    let object = convert(json!({"format": {"type": "json_object"}})).unwrap();
    assert_eq!(object.format_type, "json_object");
    assert!(convert(json!({"verbosity": "low"})).is_none());
    assert!(convert(json!(null)).is_none());
}

#[test]
fn null_optional_fields_are_absent() {
    let r = request(json!({
        "model": "m", "input": "hi", "previous_response_id": null, "top_p": null,
        "stop": null, "tool_choice": null
    }));
    let chat = responses_to_chat_request(&r).unwrap();
    assert_eq!(chat.top_p, None);
    assert!(chat.stop.is_none());
    assert!(chat.tool_choice.is_none());
}
