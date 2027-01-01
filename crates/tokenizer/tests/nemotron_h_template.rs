//! Nemotron-H (Cascade 3): dialect, stop set and chat template.
//!
//! `fixtures/NemotronHTokenizer` is reduced from
//! `mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @ `4c140920`: its
//! 18 named added tokens with their real ids and special flags (the
//! `<SPECIAL_N>` reserves dropped), the real pre-tokenizer, post-processor and
//! decoder, and the 256 byte-level entries at their real ids. The BPE merges
//! are dropped. `chat_template.jinja` and `generation_config.json` are the
//! checkpoint's, byte for byte. `nemotron_h_template_renders.json` is a Jinja2
//! rendering of that template.
//!
//! The table carries BOTH Mistral's `[INST]`/`[TOOL_CALLS]` and ChatML's
//! markers, which is what the first test is for.

use std::path::PathBuf;

use turbospark_tokenizer::{
    render_generic_chat_template, ChatDialect, FunctionDefinition, HistoricalToolCall, JsonValue,
    Message, MfTokenizer, ReasoningEffort, Role, ToolCallSupport,
};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture() -> MfTokenizer {
    MfTokenizer::load_from_dir(&fixtures().join("NemotronHTokenizer"))
        .expect("the Nemotron-H fixture tokenizer should load")
}

fn id(tok: &MfTokenizer, name: &str) -> i32 {
    tok.token_to_id(name)
        .unwrap_or_else(|| panic!("{name} must resolve"))
}

fn reference(name: &str) -> String {
    let bytes = std::fs::read(fixtures().join("nemotron_h_template_renders.json")).unwrap();
    let all: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))["rendered"]
        .as_str()
        .unwrap()
        .to_string()
}

fn render(messages: &[Message], tools: &[FunctionDefinition], effort: ReasoningEffort) -> String {
    render_generic_chat_template(&fixture(), messages, tools, true, effort)
        .expect("the checkpoint template should render")
}

fn tools() -> Vec<FunctionDefinition> {
    let tool = |name: &str, description: &str, parameters: &str| FunctionDefinition {
        name: name.into(),
        description: description.into(),
        parameters: JsonValue::parse(parameters).unwrap(),
    };
    vec![
        tool(
            "get_weather",
            "Current weather for a city, e.g. 'Oslo' & <Troms\u{f8}>",
            r#"{"type": "object", "required": ["city"],
                "properties": {"city": {"type": "string", "description": "City name "}}}"#,
        ),
        tool(
            "get_time",
            "Local time in a timezone",
            r#"{"type": "object", "required": ["tz"], "properties": {"tz": {"type": "string"}}}"#,
        ),
    ]
}

#[test]
fn the_table_is_chatml_with_both_stops_and_a_think_pair() {
    let tok = fixture();
    assert_eq!(tok.dialect, ChatDialect::ChatMl);
    assert_eq!(tok.dialect.tool_call_support(), ToolCallSupport::Native);
    for stop in ["<|im_end|>", "</s>"] {
        assert!(tok.stop_token_ids.contains(&id(&tok, stop)), "{stop}");
    }
    assert_eq!(tok.think_start_id, Some(id(&tok, "<think>")));
    assert_eq!(tok.think_end_id, Some(id(&tok, "</think>")));
    assert_eq!(tok.tool_call_start_id, id(&tok, "<tool_call>"));
    assert_eq!(tok.tool_call_end_id, id(&tok, "</tool_call>"));
}

/// The template writes no `<s>`, and the post-processor would add one.
#[test]
fn a_rendered_chat_encodes_without_a_beginning_token() {
    let tok = fixture();
    let ids = tok.encode(&reference("user_on"), false);
    assert_eq!(ids[0], id(&tok, "<|im_start|>"));
    assert_eq!(*ids.last().unwrap(), id(&tok, "<think>"));
}

#[test]
fn plain_turns_render_as_jinja2_does() {
    let off = [
        Message::new(Role::System, "You are terse."),
        Message::new(Role::User, "Hello there"),
    ];
    assert_eq!(
        render(&off, &[], ReasoningEffort::Off),
        reference("system_user_off")
    );
    assert_eq!(
        render(
            &[Message::new(Role::User, "Hi")],
            &[],
            ReasoningEffort::High
        ),
        reference("user_on")
    );
}

#[test]
fn tools_and_a_round_trip_render_as_jinja2_does() {
    let ask = [Message::new(Role::User, "Weather in Troms\u{f8}?")];
    assert_eq!(
        render(&ask, &tools(), ReasoningEffort::High),
        reference("tools")
    );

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
    let turns = [
        Message::new(Role::System, "Use tools."),
        Message::new(Role::User, "Weather in Oslo and the time there?"),
        assistant,
        result("call_1", r#"{"temp_c": -3}"#),
        result("call_2", "14:05"),
        Message::new(Role::Assistant, "Snowing, -3 C, at 14:05."),
        Message::new(Role::User, "Thanks."),
    ];
    assert_eq!(
        render(&turns, &tools(), ReasoningEffort::Off),
        reference("tool_round_trip")
    );
}
