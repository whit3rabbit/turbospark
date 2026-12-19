//! The Tekken-era Mistral table (Mistral 5): detection, resolution, template
//! rendering, the `[THINK]` split, and `[TOOL_CALLS]NAME[ARGS]{json}` calls.
//!
//! **THE FIXTURE'S ADDED-TOKEN TABLE IS REAL.** `fixtures/Mistral5Tokenizer`
//! is reduced from `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`'s
//! own `tokenizer.json` (read 2026-12-18): its 28 named added tokens with
//! their real ids and special flags (the `<SPECIAL_N>` reserves dropped), the
//! real pre-tokenizer, post-processor and decoder, and the 256 byte-level
//! single-character vocab entries at their real ids. The BPE merges are
//! dropped, so text encodes one byte per token. `chat_template.jinja` is the
//! checkpoint's, byte for byte.
//!
//! **`mistral5_template_renders.json` IS A JINJA2 RENDERING**, captured once
//! with jinja2 3.1.6 in the environment transformers builds for chat
//! templates (`ImmutableSandboxedEnvironment`, `trim_blocks`,
//! `lstrip_blocks`, `tojson = json.dumps(ensure_ascii=False)`), over contexts
//! holding exactly the keys `render_generic_chat_template` passes. The
//! `reasoning_content` case cannot be expressed through `Message` and is
//! checked against the raw context in `jinja_chat_template.rs`'s unit test.
//!
//! **EVERY ID ASSERTION IS BY NAME** (crate Gotcha 2).

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use turbospark_tokenizer::{
    render_generic_chat_template, ChatDialect, FunctionDefinition, HistoricalToolCall, JsonValue,
    Message, MfTokenizer, MistralToolCallParser, ReasoningEffort, Role, StructuredAssistantDecoder,
    StructuredAssistantEvent, ToolCallParserError, ToolCallSupport, NO_SUCH_TOKEN_ID,
};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/Mistral5Tokenizer")
}

fn fixture() -> MfTokenizer {
    MfTokenizer::load_from_dir(&fixture_dir()).expect("the Mistral 5 fixture tokenizer should load")
}

fn id(tok: &MfTokenizer, name: &str) -> i32 {
    tok.token_to_id(name)
        .unwrap_or_else(|| panic!("{name} must resolve in the loaded table"))
}

/// The fixture with `drop` removed from its added tokens, in a scratch dir.
fn fixture_without(drop: &str, tag: &str) -> (MfTokenizer, PathBuf) {
    let dir =
        std::env::temp_dir().join(format!("turbospark-mistral5-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).expect("scratch fixture dir");
    let mut table: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture_dir().join("tokenizer.json")).unwrap()).unwrap();
    table["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["content"] != drop);
    table["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove(drop);
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&table).unwrap(),
    )
    .unwrap();
    let tok = MfTokenizer::load_from_dir(&dir).expect("reduced table should load");
    (tok, dir)
}

#[test]
fn the_real_table_resolves_to_mistral_with_its_think_pair() {
    let tok = fixture();
    assert_eq!(tok.dialect, ChatDialect::Mistral);
    assert_eq!(tok.bos_id, id(&tok, "<s>"));
    assert_eq!(tok.eos_id, id(&tok, "</s>"));
    assert_eq!(tok.end_of_turn_id, id(&tok, "</s>"));
    assert_eq!(tok.stop_token_ids, [id(&tok, "</s>")].into_iter().collect());
    assert_eq!(tok.tool_call_start_id, id(&tok, "[TOOL_CALLS]"));
    assert_eq!(tok.tool_call_end_id, NO_SUCH_TOKEN_ID);
    assert_eq!(tok.tool_call_stop_id, NO_SUCH_TOKEN_ID);
    assert_eq!(tok.think_start_id, Some(id(&tok, "[THINK]")));
    assert_eq!(tok.think_end_id, Some(id(&tok, "[/THINK]")));
    assert_eq!(tok.dialect.tool_call_support(), ToolCallSupport::Native);
}

/// Gotcha 52: the probe must not pass where the resolver fails. The resolver
/// requires only `<s>` and `</s>`, so a table missing half the think pair
/// still resolves (with no split) instead of being refused.
#[test]
fn half_a_think_pair_resolves_without_a_split() {
    for (drop, tag) in [("[/THINK]", "no-think-end"), ("[THINK]", "no-think-start")] {
        let (tok, dir) = fixture_without(drop, tag);
        assert_eq!(tok.dialect, ChatDialect::Mistral, "{drop}");
        assert_eq!(tok.think_start_id, None, "{drop}");
        assert_eq!(tok.think_end_id, None, "{drop}");
        fs::remove_dir_all(dir).unwrap();
    }
}

/// The pre-Tekken tables keep resolving exactly as before.
#[test]
fn the_old_mistral_table_has_no_think_pair() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ZephyrTokenizer");
    let tok = MfTokenizer::load_from_dir(&dir).unwrap();
    assert_eq!(tok.dialect, ChatDialect::Mistral);
    assert_eq!(tok.think_start_id, None);
    assert_eq!(tok.think_end_id, None);
}

// ---- template rendering -------------------------------------------------

fn reference(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/mistral5_template_renders.json");
    let fixture: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))["rendered"]
        .as_str()
        .unwrap()
        .to_string()
}

/// The rendered text with each JSON payload after `[AVAILABLE_TOOLS]` or
/// `[ARGS]` cut out, plus the payloads as values. See `assert_tojson_case`.
fn split_json(rendered: &str) -> (String, Vec<serde_json::Value>) {
    let mut skeleton = String::new();
    let mut values = Vec::new();
    let mut rest = rendered;
    loop {
        let next = ["[AVAILABLE_TOOLS]", "[ARGS]"]
            .iter()
            .filter_map(|m| rest.find(m).map(|at| at + m.len()))
            .min();
        let Some(at) = next else {
            skeleton.push_str(rest);
            return (skeleton, values);
        };
        skeleton.push_str(&rest[..at]);
        let mut stream =
            serde_json::Deserializer::from_str(&rest[at..]).into_iter::<serde_json::Value>();
        values.push(stream.next().expect("a JSON payload").expect("valid JSON"));
        skeleton.push_str("<json>");
        rest = &rest[at + stream.byte_offset()..];
    }
}

/// **KNOWN DIVERGENCE, PINNED.** The template applies a bare `| tojson` to
/// the tool list and to call arguments. minijinja's filter writes compact,
/// HTML-escaped JSON with sorted keys; transformers' writes
/// `json.dumps(ensure_ascii=False)` in insertion order. Everything else must
/// be Jinja2's bytes and every payload the same value. The `assert_ne` fails
/// once `tojson` writes Python's bytes, which is when this should become a
/// plain byte comparison.
fn assert_tojson_case(ours: &str, expected: &str) {
    assert_ne!(
        ours, expected,
        "tojson now matches Jinja2: tighten this test"
    );
    assert_eq!(split_json(ours), split_json(expected));
}

fn render(
    tok: &MfTokenizer,
    messages: &[Message],
    tools: &[FunctionDefinition],
    effort: ReasoningEffort,
) -> String {
    render_generic_chat_template(tok, messages, tools, true, effort)
        .expect("the checkpoint template should render")
}

fn tools() -> Vec<FunctionDefinition> {
    let schema = |key: &str| {
        JsonValue::parse(&format!(
            r#"{{"type": "object", "properties": {{"{key}": {{"type": "string"}}}}, "required": ["{key}"]}}"#
        ))
        .unwrap()
    };
    vec![
        FunctionDefinition {
            name: "get_weather".into(),
            description: "Current weather for a city, e.g. 'Oslo' & <Troms\u{f8}>".into(),
            parameters: schema("city"),
        },
        FunctionDefinition {
            name: "get_time".into(),
            description: "Local time in a timezone".into(),
            parameters: schema("tz"),
        },
    ]
}

fn system_user() -> Vec<Message> {
    vec![
        Message::new(Role::System, "You are terse."),
        Message::new(Role::User, "Hello there"),
    ]
}

#[test]
fn system_and_user_render_as_jinja2_does_at_each_effort() {
    let tok = fixture();
    // Off renders `enable_thinking: false`, which this template reads as low.
    assert_eq!(
        render(&tok, &system_user(), &[], ReasoningEffort::Off),
        reference("system_user_off")
    );
    assert_eq!(
        render(&tok, &system_user(), &[], ReasoningEffort::High),
        reference("system_user_high")
    );
    assert_eq!(
        render(
            &tok,
            &[Message::new(Role::User, "Hi")],
            &[],
            ReasoningEffort::Low
        ),
        reference("user_low")
    );
}

#[test]
fn tools_render_as_jinja2_does_up_to_json_serialization() {
    let tok = fixture();
    let ours = render(
        &tok,
        &[Message::new(Role::User, "Weather in Troms\u{f8}?")],
        &tools(),
        ReasoningEffort::Off,
    );
    assert_tojson_case(&ours, &reference("tools"));
}

#[test]
fn a_tool_round_trip_renders_as_jinja2_does_up_to_json_serialization() {
    let tok = fixture();
    let call = |id: &str, name: &str, args: &str| HistoricalToolCall {
        id: id.into(),
        name: name.into(),
        arguments: JsonValue::parse(args).unwrap(),
    };
    let mut assistant = Message::new(Role::Assistant, "");
    assistant.content = None;
    assistant.tool_calls = vec![
        call("call_1", "get_weather", r#"{"city": "Oslo"}"#),
        call("call_2", "get_time", r#"{"tz": "Europe/Oslo"}"#),
    ];
    let result = |id: &str, text: &str| {
        let mut m = Message::new(Role::Tool, text);
        m.tool_call_id = Some(id.into());
        m
    };
    let messages = [
        Message::new(Role::System, "Use tools."),
        Message::new(Role::User, "Weather in Oslo and the time there?"),
        assistant,
        result("call_1", r#"{"temp_c": -3, "sky": "snow"}"#),
        result("call_2", "14:05"),
        Message::new(Role::Assistant, "Snowing, -3 C, at 14:05."),
        Message::new(Role::User, "Thanks."),
    ];
    let ours = render(&tok, &messages, &tools(), ReasoningEffort::High);
    assert_tojson_case(&ours, &reference("tool_round_trip"));
}

/// The rendered markers encode to their own ids, and the template's BOS is
/// the only one (encode is called with `add_bos: false` on rendered text).
#[test]
fn the_rendered_prompt_encodes_markers_to_their_ids() {
    let tok = fixture();
    let ids = tok.encode(&reference("system_user_high"), false);
    assert_eq!(ids.first(), Some(&id(&tok, "<s>")));
    assert_eq!(ids.iter().filter(|&&i| i == id(&tok, "<s>")).count(), 1);
    for marker in [
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[INST]",
        "[/INST]",
    ] {
        assert!(ids.contains(&id(&tok, marker)), "{marker}");
    }
}

// ---- decoding -----------------------------------------------------------

fn decoder(tok: &MfTokenizer) -> StructuredAssistantDecoder<'_> {
    let allowed: HashSet<String> = ["get_weather", "get_time"]
        .into_iter()
        .map(String::from)
        .collect();
    let mut n = 0;
    StructuredAssistantDecoder::new(
        tok,
        allowed,
        move || {
            n += 1;
            format!("call_{n}")
        },
        &[],
    )
}

/// Feeds `text` one token at a time, each with the delta a streaming
/// detokenizer gives it (special tokens decode to nothing), then finishes.
fn run(
    tok: &MfTokenizer,
    text: &str,
) -> Result<Vec<StructuredAssistantEvent>, ToolCallParserError> {
    let mut d = decoder(tok);
    let mut events = Vec::new();
    for token in tok.encode(text, false) {
        events.extend(d.consume(token, &tok.decode(&[token], true))?);
    }
    events.extend(d.finish()?);
    Ok(merge(events))
}

/// Joins adjacent text events of one kind, so assertions read whole strings.
fn merge(events: Vec<StructuredAssistantEvent>) -> Vec<StructuredAssistantEvent> {
    use StructuredAssistantEvent::{Content, Reasoning};
    let mut out: Vec<StructuredAssistantEvent> = Vec::new();
    for event in events {
        match (out.last_mut(), event) {
            (Some(Content(a)), Content(b)) | (Some(Reasoning(a)), Reasoning(b)) => a.push_str(&b),
            (_, event) => out.push(event),
        }
    }
    out
}

fn call_of(event: &StructuredAssistantEvent) -> (&str, String) {
    match event {
        StructuredAssistantEvent::ToolCall(call) => {
            (call.name.as_str(), call.arguments_json.clone())
        }
        other => panic!("expected a tool call, got {other:?}"),
    }
}

#[test]
fn think_splits_into_reasoning_and_the_markers_are_swallowed() {
    let tok = fixture();
    assert_eq!(
        run(&tok, "[THINK]Two plus two.[/THINK]It is 4.").unwrap(),
        vec![
            StructuredAssistantEvent::Reasoning("Two plus two.".into()),
            StructuredAssistantEvent::Content("It is 4.".into()),
        ]
    );
}

/// A rendered history closes its think blocks, so a generation that follows
/// one starts visible.
#[test]
fn a_prompt_with_a_closed_think_block_starts_visible() {
    let tok = fixture();
    let prompt = tok.encode(&reference("multi_turn_reasoning"), false);
    assert!(prompt.contains(&id(&tok, "[/THINK]")));
    let mut d = StructuredAssistantDecoder::new(&tok, HashSet::new(), String::new, &prompt);
    let events = d.consume(id(&tok, "A"), "A").unwrap();
    assert_eq!(events, vec![StructuredAssistantEvent::Content("A".into())]);
}

#[test]
fn several_named_calls_in_a_row_each_parse() {
    let tok = fixture();
    let events = run(
        &tok,
        r#"[THINK]Need both.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}[TOOL_CALLS]get_time[ARGS]{"tz": "Europe/Oslo"}"#,
    )
    .unwrap();
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(
        events[0],
        StructuredAssistantEvent::Reasoning("Need both.".into())
    );
    assert_eq!(
        call_of(&events[1]),
        ("get_weather", r#"{"city":"Oslo"}"#.into())
    );
    assert_eq!(
        call_of(&events[2]),
        ("get_time", r#"{"tz":"Europe/Oslo"}"#.into())
    );
}

/// The first call is emitted when the second marker arrives, not at end of
/// turn, and nothing is emitted while a call's arguments are still arriving.
#[test]
fn a_named_call_is_emitted_only_once_the_next_marker_closes_it() {
    let tok = fixture();
    let mut d = decoder(&tok);
    for token in tok.encode(r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}"#, false) {
        assert!(d
            .consume(token, &tok.decode(&[token], true))
            .unwrap()
            .is_empty());
    }
    let events = d.consume(id(&tok, "[TOOL_CALLS]"), "").unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(call_of(&events[0]).0, "get_weather");
    assert!(d.has_tool_calls());
}

#[test]
fn a_call_cut_off_mid_arguments_is_malformed_and_released() {
    let tok = fixture();
    let mut d = decoder(&tok);
    for token in tok.encode(r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Os"#, false) {
        d.consume(token, &tok.decode(&[token], true)).unwrap();
    }
    assert_eq!(d.finish(), Err(ToolCallParserError::Malformed));
    assert_eq!(
        d.take_failed_span_text().as_deref(),
        Some(r#"get_weather[ARGS]{"city": "Os"#)
    );
}

#[test]
fn the_old_array_body_still_parses_on_the_new_table() {
    let tok = fixture();
    let events = run(
        &tok,
        r#"[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Oslo"}}]"#,
    )
    .unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(
        call_of(&events[0]),
        ("get_weather", r#"{"city":"Oslo"}"#.into())
    );
}

/// The array format frames every call under one marker, so a second marker
/// after an array body is still the malformed case it always was, refused
/// AT that marker rather than parsed as a finished call.
#[test]
fn a_second_marker_after_an_array_body_is_malformed() {
    let tok = fixture();
    let mut d = decoder(&tok);
    let body = r#"[TOOL_CALLS][{"name": "get_weather", "arguments": {}}]"#;
    for token in tok.encode(body, false) {
        d.consume(token, &tok.decode(&[token], true)).unwrap();
    }
    assert_eq!(
        d.consume(id(&tok, "[TOOL_CALLS]"), ""),
        Err(ToolCallParserError::Malformed)
    );
    assert!(!d.has_tool_calls());
}

/// Prose after a named call and before the next one has nowhere honest to
/// go, so the decoder fails the span exactly where the whole-body parser
/// would, and releases it for the rescue layer.
#[test]
fn text_between_named_calls_is_malformed_and_released() {
    let tok = fixture();
    let mut d = decoder(&tok);
    for token in tok.encode(r#"[TOOL_CALLS]get_weather[ARGS]{} and then"#, false) {
        d.consume(token, &tok.decode(&[token], true)).unwrap();
    }
    assert_eq!(
        d.consume(id(&tok, "[TOOL_CALLS]"), ""),
        Err(ToolCallParserError::Malformed)
    );
    assert!(!d.has_tool_calls());
    assert_eq!(
        d.take_failed_span_text().as_deref(),
        Some("get_weather[ARGS]{} and then")
    );
}

/// Prose after the LAST call is content, as after the array body.
#[test]
fn text_after_the_last_named_call_is_content() {
    let tok = fixture();
    let events = run(&tok, r#"[TOOL_CALLS]get_time[ARGS]{"tz": "UTC"} Checking."#).unwrap();
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(call_of(&events[0]).0, "get_time");
    assert_eq!(
        events[1],
        StructuredAssistantEvent::Content("Checking.".into())
    );
}

// ---- the body parser on its own -----------------------------------------

fn parse(text: &str) -> Result<(Vec<(String, String)>, String), ToolCallParserError> {
    let allowed: HashSet<String> = ["get_weather", "get_time"]
        .into_iter()
        .map(String::from)
        .collect();
    let (calls, rest) = MistralToolCallParser::new().parse(text, &allowed, || "id".into())?;
    Ok((
        calls
            .into_iter()
            .map(|c| (c.name, c.arguments_json))
            .collect(),
        rest,
    ))
}

#[test]
fn the_parser_reads_named_calls_and_returns_trailing_text() {
    let (calls, rest) =
        parse(r#"get_weather[ARGS]{"city": "Oslo"}[TOOL_CALLS]get_time[ARGS]{"tz": "UTC"} Done."#)
            .unwrap();
    assert_eq!(
        calls,
        vec![
            ("get_weather".to_string(), r#"{"city":"Oslo"}"#.to_string()),
            ("get_time".to_string(), r#"{"tz":"UTC"}"#.to_string()),
        ]
    );
    assert_eq!(rest, "Done.");
}

#[test]
fn the_parser_refuses_malformed_named_calls() {
    for bad in [
        r#"get_weather{"city": "Oslo"}"#,        // no [ARGS]
        r#"unknown_tool[ARGS]{"city": "Oslo"}"#, // not offered
        r#"get_weather[ARGS]["Oslo"]"#,          // not an object
        r#"get_weather[ARGS]{"city": "Oslo""#,   // cut off
        r#"get_weather[ARGS]{} and then[TOOL_CALLS]get_time[ARGS]{}"#, // text between
        r#"get weather[ARGS]{}"#,                // invalid name
    ] {
        assert_eq!(parse(bad), Err(ToolCallParserError::Malformed), "{bad}");
    }
}
