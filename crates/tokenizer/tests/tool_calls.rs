//! Unit tests for the three tool-call DSL parsers and the JSON value schema
//! normalization, independent of any loaded tokenizer.

use std::collections::HashSet;

use turbospark_tokenizer::{
    DeepseekToolCallParser, GemmaToolCallParser, JsonValue, QwenToolCallParser, ToolCallParserError,
};

fn tools(names: &[&str]) -> HashSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

#[test]
fn gemma_parses_simple_call() {
    let parser = GemmaToolCallParser::new();
    let call = parser
        .parse(
            "call:get_weather{city:\"NYC\",days:3}",
            &tools(&["get_weather"]),
            "id1",
        )
        .unwrap();
    assert_eq!(call.name, "get_weather");
    assert_eq!(call.id, "id1");
    let obj = call.arguments.as_object().unwrap();
    assert_eq!(obj["city"], JsonValue::String("NYC".to_string()));
    assert_eq!(obj["days"], JsonValue::Integer(3));
}

#[test]
fn gemma_rejects_unknown_tool() {
    let parser = GemmaToolCallParser::new();
    let err = parser
        .parse("call:evil{}", &tools(&["good"]), "id1")
        .unwrap_err();
    assert_eq!(err, ToolCallParserError::UnknownTool("evil".to_string()));
}

// Gemma used to check only `allowed_tools`, so a name every other dialect
// refuses (non-ASCII, over 64 bytes) passed when the caller allow-listed it.
#[test]
fn gemma_rejects_invalid_function_name_even_when_allowed() {
    let parser = GemmaToolCallParser::new();
    let long = "a".repeat(65);
    for name in ["caf\u{e9}", long.as_str()] {
        let err = parser
            .parse(&format!("call:{name}{{}}"), &tools(&[name]), "id1")
            .unwrap_err();
        assert_eq!(err, ToolCallParserError::Malformed, "{name}");
    }
}

#[test]
fn gemma_rejects_malformed_call() {
    let parser = GemmaToolCallParser::new();
    let err = parser
        .parse("call:get_weather{city:}", &tools(&["get_weather"]), "id1")
        .unwrap_err();
    assert_eq!(err, ToolCallParserError::Malformed);
}

#[test]
fn gemma_custom_quoted_string_matches_json_quoted() {
    let parser = GemmaToolCallParser::new();
    let call = parser
        .parse("call:f{a:<|\"|>hi<|\"|>}", &tools(&["f"]), "id1")
        .unwrap();
    assert_eq!(
        call.arguments.as_object().unwrap()["a"],
        JsonValue::String("hi".to_string())
    );
}

/// The template writes `<|"|>` strings raw, so a backslash is a backslash.
/// Unescaping put a real newline inside a C literal and refused both a
/// Windows path and a regex.
#[test]
fn gemma_custom_quoted_strings_are_raw() {
    let parser = GemmaToolCallParser::new();
    for raw in [
        r#"printf("hi\n");"#,
        r"C:\Users\new",
        r"\d+",
        r"ends in \",
        "two\nlines",
    ] {
        let call = parser
            .parse(
                &format!("call:f{{a:<|\"|>{raw}<|\"|>,b:1}}"),
                &tools(&["f"]),
                "id1",
            )
            .unwrap_or_else(|e| panic!("{raw:?}: {e:?}"));
        let args = call.arguments.as_object().unwrap();
        assert_eq!(args["a"], JsonValue::String(raw.to_string()));
        assert_eq!(args["b"], JsonValue::Integer(1));
    }
    // A JSON-quoted string still carries JSON escapes.
    let call = parser
        .parse(r#"call:f{a:"x\ny"}"#, &tools(&["f"]), "id1")
        .unwrap();
    assert_eq!(
        call.arguments.as_object().unwrap()["a"],
        JsonValue::String("x\ny".to_string())
    );
}

/// MCP tool names carry hyphens, and the shared name check allows them.
#[test]
fn gemma_accepts_a_hyphenated_tool_name() {
    let call = GemmaToolCallParser::new()
        .parse("call:get-weather{a:1}", &tools(&["get-weather"]), "id1")
        .unwrap();
    assert_eq!(call.name, "get-weather");
    assert_eq!(call.arguments_json, r#"{"a":1}"#);
}

#[test]
fn qwen_parses_function_with_parameters() {
    let parser = QwenToolCallParser::new();
    let text = "\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n";
    let call = parser.parse(text, &tools(&["get_weather"]), "id2").unwrap();
    assert_eq!(call.name, "get_weather");
    let obj = call.arguments.as_object().unwrap();
    assert_eq!(obj["city"], JsonValue::String("NYC".to_string()));
    assert_eq!(obj["days"], JsonValue::Integer(3));
}

#[test]
fn qwen_string_values_stay_raw_even_if_json_like() {
    let parser = QwenToolCallParser::new();
    let text = "<function=f>\n<parameter=note>\nhello \"world\"\n</parameter>\n</function>";
    let call = parser.parse(text, &tools(&["f"]), "id3").unwrap();
    assert_eq!(
        call.arguments.as_object().unwrap()["note"],
        JsonValue::String("hello \"world\"".to_string())
    );
}

fn qwen_schemas(parameters: &str) -> std::collections::BTreeMap<String, JsonValue> {
    let mut m = std::collections::BTreeMap::new();
    m.insert("f".to_string(), JsonValue::parse(parameters).unwrap());
    m
}

fn qwen_call(
    params: &[(&str, &str)],
    schema: Option<&str>,
) -> std::collections::BTreeMap<String, JsonValue> {
    let mut text = String::from("<function=f>\n");
    for (k, v) in params {
        text.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    text.push_str("</function>");
    let schemas = schema.map(qwen_schemas).unwrap_or_default();
    QwenToolCallParser::new()
        .parse_with_schemas(&text, &tools(&["f"]), "id", &schemas)
        .unwrap()
        .arguments
        .as_object()
        .unwrap()
        .clone()
}

#[test]
fn qwen_schema_string_param_stays_string_even_if_json_like() {
    let schema = r#"{"type":"object","properties":{
        "a":{"type":"string"},"b":{"type":"string"},"c":{"type":"string"},
        "d":{"type":"string"},"e":{"type":"string"},"f":{"type":["string","null"]}}}"#;
    let obj = qwen_call(
        &[
            ("a", "true"),
            ("b", "null"),
            ("c", "1e3"),
            ("d", "12"),
            ("e", "[1, 2]"),
            ("f", "false"),
        ],
        Some(schema),
    );
    for (k, v) in [
        ("a", "true"),
        ("b", "null"),
        ("c", "1e3"),
        ("d", "12"),
        ("e", "[1, 2]"),
        ("f", "false"),
    ] {
        assert_eq!(obj[k], JsonValue::String(v.to_string()), "param {k}");
    }
}

#[test]
fn qwen_schema_typed_params_coerce_by_declared_type() {
    let schema = r#"{"type":"object","properties":{
        "n":{"type":"integer"},"x":{"type":"number"},"b":{"type":"boolean"},
        "l":{"type":"array"},"o":{"type":"object"}}}"#;
    let obj = qwen_call(
        &[
            ("n", " 7 "),
            ("x", "2.5"),
            ("b", "false"),
            ("l", "[1, \"a\"]"),
            ("o", "{\"k\": 1}"),
        ],
        Some(schema),
    );
    assert_eq!(obj["n"], JsonValue::Integer(7));
    assert_eq!(obj["x"], JsonValue::Number(2.5));
    assert_eq!(obj["b"], JsonValue::Bool(false));
    assert_eq!(
        obj["l"],
        JsonValue::Array(vec![JsonValue::Integer(1), JsonValue::String("a".into())])
    );
    assert_eq!(obj["o"].as_object().unwrap()["k"], JsonValue::Integer(1));
}

#[test]
fn qwen_schema_keeps_whitespace_and_markup_in_string_params() {
    let schema = r#"{"type":"object","properties":{"s":{"type":"string"}}}"#;
    let obj = qwen_call(&[("s", "  <b>x</b>\n  line2  ")], Some(schema));
    assert_eq!(obj["s"], JsonValue::String("  <b>x</b>\n  line2  ".into()));
}

#[test]
fn qwen_without_schema_or_property_keeps_heuristic() {
    // No schema at all, and a property the schema does not declare.
    let none = qwen_call(&[("a", "true"), ("b", "3")], None);
    assert_eq!(none["a"], JsonValue::Bool(true));
    assert_eq!(none["b"], JsonValue::Integer(3));
    let schema = r#"{"type":"object","properties":{"other":{"type":"string"}}}"#;
    let unk = qwen_call(&[("a", "true"), ("b", "3")], Some(schema));
    assert_eq!(unk["a"], JsonValue::Bool(true));
    assert_eq!(unk["b"], JsonValue::Integer(3));
}

#[test]
fn qwen_schema_mismatch_falls_back_to_heuristic() {
    // Declared integer but the text is not one: reaches the tool as before.
    let schema = r#"{"type":"object","properties":{"n":{"type":"integer"}}}"#;
    let obj = qwen_call(&[("n", "abc"), ("m", "true")], Some(schema));
    assert_eq!(obj["n"], JsonValue::String("abc".into()));
    assert_eq!(obj["m"], JsonValue::Bool(true));
}

#[test]
fn qwen_rejects_unknown_tool() {
    let parser = QwenToolCallParser::new();
    let text = "<function=evil>\n</function>";
    let err = parser.parse(text, &tools(&["good"]), "id").unwrap_err();
    assert_eq!(err, ToolCallParserError::UnknownTool("evil".to_string()));
}

/// Qwen2, Qwen2.5 and Qwen3 templates teach one JSON object per
/// `<tool_call>` span, not the XML of Qwen 3.5 and later.
#[test]
fn qwen_parses_a_json_call() {
    let call = QwenToolCallParser::new()
        .parse(
            "\n{\"name\": \"WebSearch\", \"arguments\": {\"query\": \"a }} b\", \"n\": 3}}\n",
            &tools(&["WebSearch"]),
            "id1",
        )
        .unwrap();
    assert_eq!((call.id.as_str(), call.name.as_str()), ("id1", "WebSearch"));
    assert_eq!(call.arguments_json, r#"{"n":3,"query":"a }} b"}"#);

    let bare = QwenToolCallParser::new()
        .parse(r#"{"name": "list"}"#, &tools(&["list"]), "id1")
        .unwrap();
    assert_eq!(bare.arguments_json, "{}");
}

/// Early Qwen2.5 uploads have a template showing `{{"name": ...}}` (a
/// format-string escape that was never unescaped), and the model copies it.
/// Both bodies are what Qwen2.5 7B wrote.
#[test]
fn qwen_parses_the_doubled_braces_of_an_early_template() {
    for (body, name, args) in [
        (
            "\n{{\"name\": \"WebSearch\", \"arguments\": {\"query\": \"capital of France\"}}}\n",
            "WebSearch",
            r#"{"query":"capital of France"}"#,
        ),
        (
            "\n{{\"name\": \"TaskList\", \"arguments\": {}}}\n",
            "TaskList",
            "{}",
        ),
    ] {
        let call = QwenToolCallParser::new()
            .parse(body, &tools(&["WebSearch", "TaskList"]), "id1")
            .unwrap();
        assert_eq!(
            (call.name.as_str(), call.arguments_json.as_str()),
            (name, args)
        );
    }
}

/// Qwen2.5 7B wrote this body in the app: the tool's name is the key.
#[test]
fn qwen_parses_a_call_keyed_by_the_tool_name() {
    let call = QwenToolCallParser::new()
        .parse(
            "\n{\"TaskCreate\": {\"subject\": \"Buy milk\"}}\n",
            &tools(&["TaskCreate"]),
            "id1",
        )
        .unwrap();
    assert_eq!(call.name, "TaskCreate");
    assert_eq!(call.arguments_json, r#"{"subject":"Buy milk"}"#);
}

#[test]
fn qwen_json_calls_stay_strict() {
    let parse = |body: &str| QwenToolCallParser::new().parse(body, &tools(&["f"]), "id1");
    assert_eq!(
        parse(r#"{{"name": "g", "arguments": {}}}"#),
        Err(ToolCallParserError::UnknownTool("g".to_string()))
    );
    for body in [
        "{{{\"name\": \"f\", \"arguments\": {}}}}",
        "{{\"name\": \"f\", \"arguments\": {}}",
        r#"{"name": "f", "arguments": {}} and more"#,
        r#"{"name": "f", "arguments": {}} {"name": "f", "arguments": {}}"#,
        r#"{"name": "f", "arguments": "{}"}"#,
        r#"{"name": "f", "arguments": [1]}"#,
        r#"{"name": "bad name", "arguments": {}}"#,
        r#"{"name": 3, "arguments": {}}"#,
        r#"{"arguments": {}}"#,
        // Keyed by name, but not an offered tool, not alone, not an object.
        r#"{"g": {}}"#,
        r#"{"f": {}, "g": {}}"#,
        r#"{"f": "x"}"#,
        "{{}}",
        "{",
    ] {
        assert_eq!(parse(body), Err(ToolCallParserError::Malformed), "{body}");
    }
}

#[test]
fn deepseek_parses_single_invoke() {
    let parser = DeepseekToolCallParser::new();
    let dsml = "\u{FF5C}DSML\u{FF5C}";
    let text = format!(
        "<{dsml}invoke name=\"get_weather\">\n<{dsml}parameter name=\"city\" string=\"true\">NYC</{dsml}parameter>\n<{dsml}parameter name=\"days\" string=\"false\">3</{dsml}parameter>\n</{dsml}invoke>"
    );
    let calls = parser
        .parse(&text, &tools(&["get_weather"]), || "id".to_string())
        .unwrap();
    assert_eq!(calls.len(), 1);
    let obj = calls[0].arguments.as_object().unwrap();
    assert_eq!(obj["city"], JsonValue::String("NYC".to_string()));
    assert_eq!(obj["days"], JsonValue::Integer(3));
}

#[test]
fn deepseek_parses_multiple_invokes() {
    let parser = DeepseekToolCallParser::new();
    let dsml = "\u{FF5C}DSML\u{FF5C}";
    let text = format!(
        "<{dsml}invoke name=\"a\">\n</{dsml}invoke>\n<{dsml}invoke name=\"b\">\n</{dsml}invoke>"
    );
    let mut n = 0;
    let calls = parser
        .parse(&text, &tools(&["a", "b"]), || {
            n += 1;
            format!("id{n}")
        })
        .unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id, "id1");
    assert_eq!(calls[1].id, "id2");
}

#[test]
fn json_value_encoded_round_trips_through_parse() {
    let parsed = JsonValue::parse("{\"a\":1,\"b\":[true,null,\"x\"]}").unwrap();
    let text = parsed.encoded();
    let reparsed = JsonValue::parse(&text).unwrap();
    assert_eq!(parsed, reparsed);
}

#[test]
fn gemma_schema_normalized_flattens_type_array() {
    let schema = JsonValue::parse("{\"type\":[\"string\",\"null\"]}").unwrap();
    let normalized = schema.gemma_schema_normalized();
    assert_eq!(
        normalized.as_object().unwrap()["type"],
        JsonValue::String("string".to_string())
    );
}

#[test]
fn gemma_schema_normalized_defaults_typeless_object_to_object_or_string() {
    let with_props = JsonValue::parse("{\"properties\":{}}").unwrap();
    let normalized = with_props.gemma_schema_normalized();
    assert_eq!(
        normalized.as_object().unwrap()["type"],
        JsonValue::String("object".to_string())
    );

    let bare = JsonValue::parse("{}").unwrap();
    let normalized = bare.gemma_schema_normalized();
    assert_eq!(
        normalized.as_object().unwrap()["type"],
        JsonValue::String("string".to_string())
    );
}

#[test]
fn gemma_tool_argument_body_sorts_keys() {
    let args = JsonValue::parse("{\"b\":1,\"a\":2}").unwrap();
    assert_eq!(args.gemma_tool_argument_body().unwrap(), "a:2,b:1");
}
