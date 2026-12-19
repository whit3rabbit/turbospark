//! Generative UI cards: OpenUI Lang (through `genui-lang`) against the app's
//! own component library.
//!
//! The model writes a short OpenUI Lang program (inside an `openui-lang`
//! fence, or as the `source` of the `gen_ui_render` tool); this module parses,
//! validates and evaluates it into a JSON tree of `{type, props}` nodes that
//! the app draws natively. Nothing here does I/O, fetches, or runs an action:
//! actions come back as data and the host decides what each one may do.
//!
//! Stateless on purpose. Each call re-parses the whole text, which is what
//! `genui_lang::Stream` does internally too ("streaming equals parsing"), so
//! the host can keep the user's control values in its own view state and pass
//! them back in, with no handle to free.

use std::sync::OnceLock;

use genui_lang::{Document, Host, Library, StateStore, Value};
use serde_json::{Map, Value as Json};

pub mod cards;

/// The component library of `openui-lang` fences, kept so that cards in saved
/// chats draw as they did; new cards use `cards`. The same file drives validation and the system
/// prompt, so the two cannot drift apart.
const LIBRARY_JSON: &str = include_str!("genui/library.json");

/// Host-supplied state is the person's control values: a few numbers,
/// booleans and short strings. Anything near this size is not that.
pub const MAX_STATE_BYTES: usize = 64 * 1024;

fn library_spec() -> &'static Json {
    static SPEC: OnceLock<Json> = OnceLock::new();
    // The file is compiled in and covered by `library_parses`, so a failure
    // here is a build defect, not an input error.
    SPEC.get_or_init(|| {
        serde_json::from_str(LIBRARY_JSON).expect("genui/library.json is valid JSON")
    })
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        Library::from_json(LIBRARY_JSON).expect("genui/library.json is a valid library")
    })
}

/// The library's one function. Pure and O(1): it runs on every render.
struct CardHost;

impl Host for CardHost {
    fn call_function(&self, name: &str, args: &StateStore) -> Result<Value, String> {
        match (name, args.get("base"), args.get("exponent")) {
            ("Pow", Some(Value::Num(b)), Some(Value::Num(e))) => {
                let r = b.powf(*e);
                // An infinite or NaN result would draw as text like "inf".
                if r.is_finite() {
                    Ok(Value::Num(r))
                } else {
                    Err(format!("@Pow({b}, {e}) is not a finite number"))
                }
            }
            ("Pow", _, _) => Err("@Pow needs two numbers".into()),
            _ => Err(format!("no implementation for @{name}")),
        }
    }
}

/// Prompt options. Tool calls stay OFF: `Query`, `Mutation` and `@Run` would
/// need the host to run tools on the model's behalf, which would take this
/// surface off the "safe" rung of the permission ladder.
fn prompt_options() -> Json {
    serde_json::json!({
        "toolCalls": false,
        "bindings": true,
        // The steps the app keeps (`GenUiStep`); the prompt documents no others.
        "builtinActions": ["ToAssistant", "Set", "Reset"],
        "preamble": "You can draw a small interactive card in your reply when adjusting values, comparing options or seeing a chart helps more than prose. Write the card as an OpenUI Lang program inside one ```openui-lang fenced block. Text outside the fence is shown as normal chat. The app draws the card with its own native controls; it cannot run HTML or script, call tools, or reach the network.",
        "additionalRules": [
            "Use at most one ```openui-lang fence per reply, and only when the card helps. Most replies need none.",
            "The root is always a Card.",
            "@ToAssistant(message) does not send anything: it puts the message in the person's message box, and they decide whether to send it. Its context argument is dropped, so put everything needed in the message.",
            // A real model wrote `(1 + r)^n` for a loan payment: the lexer skips
            // `^`, so the statement vanished or computed a wrong number. Told only
            // "there is no power", it wrote `(1 + r) * n` instead: a clean card
            // with a payment 30% of the truth. Hence @Pow, and the last sentence.
            "There is no ^ or ** operator. For a power use @Pow(base, exponent): (1 + r)^n is @Pow(1 + r, n). Never replace a power with multiplication. @Pow works in ordinary statements and component arguments, not in a $variable's default value."
        ],
        "examples": [
            "root = Card(\"Loan interest\", [amount, rate, interest, ask])\n$amount = 20000\n$rate = 6\namount = Slider(\"Amount\", $amount, 1000, 50000, 500, \"USD\")\nrate = Slider(\"Rate\", $rate, 1, 15, 0.25, \"%\")\ninterest = Text(\"First month interest: \" + @Round($amount * $rate / 1200, 2) + \" USD\", \"heading\")\nask = Button(\"Explain this\", @ToAssistant(\"Explain the interest on \" + $amount + \" USD at \" + $rate + \"%\"))"
        ]
    })
}

/// The system prompt section that teaches the model the card components.
pub fn system_prompt() -> Result<String, String> {
    genui_lang::system_prompt(library_spec(), &prompt_options()).map_err(|e| e.to_string())
}

/// Renders `text` (a fence body or a whole reply; fences are extracted) to
/// the wire JSON: genui's `Rendered` plus a `state` object.
///
/// `user_state_json` is a JSON object of `$name` values the person set. Only
/// names the program itself declares or reads are applied; anything else is
/// ignored, so a host cannot plant variables the program never mentions.
pub fn render(text: &str, is_final: bool, user_state_json: Option<&str>) -> Result<String, String> {
    let user = parse_user_state(user_state_json)?;
    Ok(rendered_json(text, is_final, user, library(), &CardHost)?.to_string())
}

fn rendered_json(
    text: &str,
    is_final: bool,
    user: Map<String, Json>,
    lib: &Library,
    host: &dyn Host,
) -> Result<Json, String> {
    let doc = Document::parse(text, lib, is_final);
    let (mut state, default_errors) = doc.initial_state_report(lib, host);
    for (name, value) in user {
        if let Some(slot) = state.get_mut(&name) {
            *slot = Value::from_json(&value);
        }
    }
    let mut rendered = doc.render(lib, &state, host);
    rendered.errors.extend(default_errors);
    let mut out = serde_json::to_value(&rendered).map_err(|e| e.to_string())?;
    if let Json::Object(m) = &mut out {
        m.insert("state".into(), Json::Object(plain_state(&state)));
    }
    Ok(out)
}

fn parse_user_state(raw: Option<&str>) -> Result<Map<String, Json>, String> {
    let Some(raw) = raw else {
        return Ok(Map::new());
    };
    if raw.len() > MAX_STATE_BYTES {
        return Err(format!("state_json is over {MAX_STATE_BYTES} bytes"));
    }
    match serde_json::from_str::<Json>(raw) {
        Ok(Json::Object(m)) => Ok(m),
        Ok(_) => Err("state_json must be a JSON object".into()),
        Err(e) => Err(format!("state_json: {e}")),
    }
}

fn plain_state(state: &StateStore) -> Map<String, Json> {
    state
        .iter()
        .map(|(k, v)| (k.clone(), v.to_plain_json()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered(text: &str, is_final: bool, state: Option<&str>) -> Json {
        serde_json::from_str(&render(text, is_final, state).unwrap()).unwrap()
    }

    #[test]
    fn library_parses() {
        // Forces both OnceLocks; a bad library.json panics here, not in the app.
        let _ = library();
        let _ = library_spec();
    }

    #[test]
    fn prompt_names_every_component_and_keeps_tools_off() {
        let p = system_prompt().unwrap();
        for c in [
            "Card(", "Stack(", "Text(", "Slider(", "Stepper(", "Toggle(", "Picker(", "Table(",
            "Bars(", "Bar(", "Button(",
        ] {
            assert!(p.contains(c), "prompt is missing {c}");
        }
        assert!(p.contains("```openui-lang"));
        // The tool workflow section only appears with toolCalls on.
        assert!(
            !p.contains("## Data Workflow"),
            "tool workflow leaked into the prompt"
        );
        // Only the steps the app keeps are taught.
        assert!(
            p.contains("@Pow(base: number, exponent: number)")
                && p.contains("Never replace a power")
        );
        assert!(!p.contains("OpenUrl") && !p.contains("@Run"), "{p}");
        assert!(p.contains("@ToAssistant(message") && p.contains("@Set(variable"));
    }

    #[test]
    fn renders_a_card_with_a_bound_slider() {
        let src = "root = Card(\"T\", [s, t])\ns = Slider(\"Rate\", $rate, 0, 10, 1, \"%\")\nt = Text(\"Rate is \" + $rate)\n$rate = 3";
        let r = rendered(src, true, None);
        assert_eq!(r["errors"], serde_json::json!([]), "{r}");
        assert_eq!(r["root"]["type"], "Card");
        let kids = r["root"]["props"]["children"].as_array().unwrap();
        assert_eq!(
            kids[0]["props"]["value"],
            serde_json::json!({"$binding": "$rate"})
        );
        assert_eq!(kids[1]["props"]["text"], "Rate is 3");
        assert_eq!(r["state"]["$rate"], 3);
    }

    #[test]
    fn user_state_overrides_the_default_and_rerenders_dependents() {
        let src = "root = Card(\"T\", [s, t])\ns = Slider(\"Rate\", $rate, 0, 10)\nt = Text(\"Rate is \" + $rate)\n$rate = 3";
        let r = rendered(src, true, Some(r#"{"$rate": 7}"#));
        assert_eq!(
            r["root"]["props"]["children"][1]["props"]["text"],
            "Rate is 7"
        );
        assert_eq!(r["state"]["$rate"], 7);
    }

    #[test]
    fn user_state_cannot_plant_undeclared_names() {
        let src = "root = Card(\"T\", [Text(\"hi\")])";
        let r = rendered(src, true, Some(r#"{"$planted": "x"}"#));
        assert!(r["state"].get("$planted").is_none(), "{r}");
    }

    #[test]
    fn unknown_component_is_reported_for_the_model() {
        let r = rendered("root = Card(\"T\", [Html(\"<b>x</b>\")])", true, None);
        let codes: Vec<&str> = r["errors"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["code"].as_str())
            .collect();
        assert!(codes.contains(&"unknown-component"), "{r}");
    }

    #[test]
    fn a_partial_stream_renders_without_final_errors() {
        let r = rendered("root = Card(\"T\", [Text(\"hel", false, None);
        assert_eq!(r["incomplete"], true);
        assert_eq!(r["root"]["type"], "Card");
    }

    #[test]
    fn button_action_comes_back_as_data() {
        let src =
            "root = Card(\"T\", [b])\nb = Button(\"Ask\", @ToAssistant(\"Why \" + $n))\n$n = 2";
        let r = rendered(src, true, None);
        let action = &r["root"]["props"]["children"][0]["props"]["action"];
        assert_eq!(
            action,
            &serde_json::json!({"actions": [{"action": "ToAssistant", "args": ["Why 2"]}]}),
            "{r}"
        );
    }

    #[test]
    fn table_and_bars_render_their_rows_and_items() {
        let src = "root = Card(\"T\", [t, b])\nt = Table([\"A\", \"B\"], [[\"1\", \"2\"], [\"3\", \"4\"]])\nb = Bars(\"Sales\", [Bar(\"Q1\", 3), Bar(\"Q2\", 5)])";
        let r = rendered(src, true, None);
        assert_eq!(r["errors"], serde_json::json!([]), "{r}");
        let kids = &r["root"]["props"]["children"];
        assert_eq!(
            kids[0]["props"]["rows"],
            serde_json::json!([["1", "2"], ["3", "4"]]),
            "{r}"
        );
        assert_eq!(
            kids[1]["props"]["items"][1],
            serde_json::json!({"type": "Bar", "props": {"label": "Q2", "value": 5}}),
            "{r}"
        );
    }

    #[test]
    fn the_prompt_example_renders_without_errors() {
        let opts = prompt_options();
        let example = opts["examples"][0].as_str().unwrap();
        let r = rendered(example, true, None);
        assert_eq!(r["errors"], serde_json::json!([]), "{r}");
        assert_eq!(r["orphans"], serde_json::json!([]), "{r}");
        assert_eq!(
            r["root"]["props"]["children"].as_array().unwrap().len(),
            4,
            "{r}"
        );
    }

    #[test]
    fn bad_state_is_refused() {
        assert!(render("root = Card(\"T\", [])", true, Some("[1]")).is_err());
        assert!(render("root = Card(\"T\", [])", true, Some("{")).is_err());
        let big = format!("{{\"$a\":\"{}\"}}", "x".repeat(MAX_STATE_BYTES));
        assert!(render("root = Card(\"T\", [])", true, Some(&big)).is_err());
    }

    /// The loan formula a real model got wrong twice: once with `^`, once by
    /// replacing the power with multiplication.
    #[test]
    fn pow_computes_a_loan_payment() {
        let src = "root = Card(\"Loan\", [s, pay])\n$rate = 7\nr = $rate / 1200\nn = 60\n\
                   s = Slider(\"Rate\", $rate, 1, 15, 0.25, \"%\")\n\
                   pay = Text(\"Payment \" + @Round(25000 * r * @Pow(1 + r, n) / (@Pow(1 + r, n) - 1), 2))";
        let j = rendered(src, true, None);
        assert_eq!(j["errors"], serde_json::json!([]), "{j}");
        assert_eq!(
            j["root"]["props"]["children"][1]["props"]["text"],
            "Payment 495.03"
        );
        // The person's rate flows through @Pow too.
        let j = rendered(src, true, Some(r#"{"$rate": 6}"#));
        assert_eq!(
            j["root"]["props"]["children"][1]["props"]["text"],
            "Payment 483.32"
        );
    }

    #[test]
    fn pow_refuses_a_non_finite_result() {
        let j = rendered(
            "root = Card(\"T\", [a, b])\na = Text(\"x \" + @Pow(10, 400))\nb = Text(\"ok\")",
            true,
            None,
        );
        let errors = j["errors"].to_string();
        assert!(errors.contains("not a finite number"), "{j}");
        // A failed call reads as null, so the text keeps only its literal part.
        assert_eq!(j["root"]["props"]["children"][0]["props"]["text"], "x ");
    }

    /// What the prompt rule says: a library function reads as null in a
    /// `$variable` default, so the value must live in an ordinary statement.
    #[test]
    fn pow_in_a_state_default_reads_null() {
        let j = rendered(
            "root = Card(\"T\", [Text(\"x \" + $p)])\n$p = @Pow(2, 3)",
            true,
            None,
        );
        assert_eq!(j["state"]["$p"], serde_json::Value::Null, "{j}");
    }
}
