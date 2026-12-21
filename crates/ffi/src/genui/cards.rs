//! The `ui` cards: 24 components (and `ListItem`) named and ordered as in
//! OpenUI's Intelligent UI library, so a model that knows that library is
//! already right. Adapted from it under the MIT license (`NOTICE`).
//!
//! The spec holds two things. `schema` decides what is valid, and takes every
//! argument and function of that library for these components. The
//! `signature`s and the top-level `functions` are all the prompt teaches, and
//! stay shorter: an argument left out there is still accepted and drawn.
//!
//! The older library (`super`) stays for `openui-lang` fences in saved chats:
//! `Card` and `Slider` take their arguments in another order here, so an old
//! program read against this library would draw wrong or not at all.

use std::sync::OnceLock;

use genui_lang::lexer::{lex, Tok};
use genui_lang::parser::{parse_statement, split};
use genui_lang::{Env, Library, StdHost};
use serde_json::{json, Map, Value as Json};

use super::{parse_user_state, rendered_json, MAX_STATE_BYTES};

/// Drives validation and the system prompt, so the two cannot drift apart.
const LIBRARY_JSON: &str = include_str!("cards.json");

fn library_spec() -> &'static Json {
    static SPEC: OnceLock<Json> = OnceLock::new();
    // Compiled in and covered by `library_parses`: a failure is a build defect.
    SPEC.get_or_init(|| serde_json::from_str(LIBRARY_JSON).expect("genui/cards.json is valid JSON"))
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        Library::from_json(LIBRARY_JSON).expect("genui/cards.json is a valid library")
    })
}

/// Tool calls stay OFF, as for the older library: `Query`, `Mutation` and
/// `@Run` would need the host to run tools on the model's behalf.
///
/// `fence` matters: without it the generated text is for a reply that is only
/// a program, and says three times that `root` is the first line. Qwen2.5 7B
/// follows that, leaves the fence out, and the person sees raw code. For the
/// same reason the example is a whole reply with its fence, next to one that
/// needs no card. Plain text comes first in the preamble because the model
/// otherwise drew cards for tips and sums.
///
/// `ToAssistant` is declared here and not in `builtinActions`: the library's
/// own text says it sends the message and can carry hidden context, and the
/// app does neither.
fn prompt_options() -> Json {
    json!({
        "toolCalls": false,
        "bindings": true,
        "fence": "ui",
        "builtinActions": ["Set", "Reset"],
        "actions": {
            "ToAssistant": {
                "signature": "ToAssistant(message: string)",
                "description": "Fill the person's message box; they decide whether to send it. Put everything needed in the message"
            }
        },
        "preamble": "Reply in plain text by default. Only when the person would adjust values, compare options or read a chart, add one card: an OpenUI Lang program in one ```ui fenced block. The app draws it with native controls: no HTML, script, images or network.",
        "additionalRules": [
            "The root is always a Col. Start it with a Title.",
            "There is no ^ or ** operator: (1 + r)^n is @Pow(1 + r, n). Never replace a power with multiplication. For a loan payment use @Payment; its rate is a percent per period, so 6% a year is 6 / 12, never 0.06 / 12.",
            "Library functions do not work in a $variable's default value.",
            "Facts, math, tips, explanations, messages and code are plain text with no card."
        ],
        "examples": [format!("{EXAMPLE_REPLIES}```ui\n{EXAMPLE}\n```")]
    })
}

/// Two whole replies; the second ends with [`EXAMPLE`] in its fence.
const EXAMPLE_REPLIES: &str = "Q: Who wrote Hamlet?
A: William Shakespeare.

Q: What would a mortgage cost me?
A: Move the sliders to compare.

";

const EXAMPLE: &str = r#"root = Col([title, amount, rate, years, pay, chart, ask])
$amount = 300000
$rate = 6.5
$years = 30
title = Title("Mortgage payment")
amount = Slider($amount, 50000, 1000000, 10000, "Loan amount", "$")
rate = Slider($rate, 1, 12, 0.25, "Interest rate", "%")
years = Slider($years, 5, 40, 5, "Term", "years")
monthly = @Payment($amount, $rate / 12, $years * 12)
pay = Card([Caption("Monthly payment"), Title(@Format(monthly, "currency"), "2xl")], "soft")
chart = Chart("donut", [{part: "Loan", total: $amount}, {part: "Interest", total: @Round(monthly * $years * 12 - $amount)}], "part")
ask = Button("Explain this", @ToAssistant("Explain a " + $amount + " USD mortgage at " + $rate + "%"))"#;

/// The system prompt section that teaches a model the card components.
pub fn system_prompt() -> Result<String, String> {
    genui_lang::system_prompt(library_spec(), &prompt_options()).map_err(|e| e.to_string())
}

/// The clock and time zone for the date functions (`genui_lang::Env`). With
/// none, those functions give null and an error instead of a made-up date.
///
/// `@Random`, `@Pick` and `@Shuffle` take their seed from `text` unless the
/// caller sends one: a card is rendered again on every control change, and
/// its values must not jump each time.
fn host(text: &str, env_json: Option<&str>) -> Result<StdHost, String> {
    let mut env = Env::default();
    if let Some(raw) = env_json {
        if raw.len() > MAX_STATE_BYTES {
            return Err(format!("env_json is over {MAX_STATE_BYTES} bytes"));
        }
        let json: Json = serde_json::from_str(raw).map_err(|e| format!("env_json: {e}"))?;
        env = Env::from_json(&json).map_err(|e| format!("env_json: {e}"))?;
    }
    // FNV-1a: the same on every run, unlike the standard hasher.
    env.seed.get_or_insert_with(|| {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    });
    Ok(StdHost::new(env))
}

/// As [`super::render`], against this library.
pub fn render(
    text: &str,
    is_final: bool,
    user_state_json: Option<&str>,
    env_json: Option<&str>,
) -> Result<String, String> {
    let host = host(text, env_json)?;
    let user = parse_user_state(user_state_json)?;
    let mut out = rendered_json(text, is_final, user, library(), &host)?;
    name_chart_keys(&mut out["root"]);
    Ok(out.to_string())
}

/// Writes a chart's default `x` and `series` into its props, in the order the
/// rows give their keys. The app decodes JSON objects into a Swift dictionary,
/// which has no order, so it could only guess which column comes first.
fn name_chart_keys(v: &mut Json) {
    match v {
        Json::Array(a) => a.iter_mut().for_each(name_chart_keys),
        Json::Object(o) => {
            if o.get("type").and_then(Json::as_str) == Some("Chart") {
                if let Some(Json::Object(props)) = o.get_mut("props") {
                    chart_defaults(props);
                }
                return;
            }
            o.values_mut().for_each(name_chart_keys);
        }
        _ => {}
    }
}

fn chart_defaults(props: &mut Map<String, Json>) {
    let mut numbers: Vec<String> = Vec::new();
    let mut category = None;
    for row in props
        .get("data")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
    {
        for (k, v) in row.as_object().into_iter().flatten() {
            if v.is_number() && !numbers.contains(k) {
                // More than a chart can draw; also keeps this linear.
                if numbers.len() < 32 {
                    numbers.push(k.clone());
                }
            } else if v.is_string() && category.is_none() {
                category = Some(k.clone());
            }
        }
    }
    let scatter = props.get("type").and_then(Json::as_str) == Some("scatter");
    if !props.get("x").is_some_and(Json::is_string) {
        let x = if scatter {
            numbers.first().cloned()
        } else {
            category
        };
        if let Some(x) = x {
            props.insert("x".into(), Json::String(x));
        }
    }
    if !props.get("series").is_some_and(Json::is_array) {
        let x = props.get("x").and_then(Json::as_str).map(str::to_owned);
        numbers.retain(|k| Some(k) != x.as_ref());
        props.insert("series".into(), json!(numbers));
    }
}

/// The message that asks a model to fix a finished card, or `None` when the
/// card is as the model wrote it.
pub fn repair_prompt(text: &str, env_json: Option<&str>) -> Result<Option<String>, String> {
    Ok(genui_lang::repair_prompt(
        text,
        library(),
        &host(text, env_json)?,
    ))
}

/// What a model's answer to [`repair_prompt`] makes of the card, or `None`
/// when it is no better. The answer may hold the changed statements or, though
/// not asked to, the whole program: both readings are tried, and one is kept
/// only if it has strictly fewer problems than `text` and loses nothing.
///
/// "Loses nothing" needs more than counting what is drawn. A statement that
/// does not parse was never drawn, and `genui_lang::merge` leaves it out: with
/// an empty answer the card came back shorter, had fewer problems, and passed
/// for repaired. So a broken statement the answer does not fix stays as it was
/// written, and an answer that removes any statement must still draw all that
/// the card was meant to show.
pub fn apply_repair(
    text: &str,
    reply: &str,
    env_json: Option<&str>,
) -> Result<Option<String>, String> {
    let host = host(text, env_json)?;
    let before = drawing(text, &host);
    let broken: Vec<(String, String)> = statements(text)
        .into_iter()
        .filter(|s| !s.parses && s.name != "root" && before.unresolved.contains(&s.name))
        .map(|s| (s.name, s.source))
        .collect();
    // Merging nothing leaves the statements in use, without the broken ones.
    // State is left out: a control may be rewritten to use another name.
    let mut names: Vec<String> = statements(&genui_lang::merge(text, ""))
        .into_iter()
        .map(|s| s.name)
        .filter(|n| !n.starts_with('$'))
        .collect();
    names.extend(broken.iter().map(|(n, _)| n.clone()));

    let mut fewest = before.problems;
    let mut best = None;
    for mut candidate in [genui_lang::merge(text, reply), genui_lang::prepare(reply)] {
        let mut defined: Vec<String> = statements(&candidate).into_iter().map(|s| s.name).collect();
        let unresolved = drawing(&candidate, &host).unresolved;
        for (name, source) in &broken {
            if unresolved.contains(name) && !defined.contains(name) {
                candidate.push('\n');
                candidate.push_str(source);
                defined.push(name.clone());
            }
        }
        let after = drawing(&candidate, &host);
        let removes = names.iter().any(|n| !defined.contains(n));
        let expected = before.elements + if removes { broken.len() } else { 0 };
        if after.problems < fewest && after.elements >= expected.max(1) {
            fewest = after.problems;
            best = Some(candidate);
        }
    }
    Ok(best)
}

struct Statement {
    name: String,
    source: String,
    parses: bool,
}

/// The named statements of a program, those that do not parse included.
fn statements(text: &str) -> Vec<Statement> {
    let prepared = genui_lang::prepare(text);
    let lexed = lex(&prepared);
    split(&lexed.tokens, lexed.unterminated_string, true)
        .iter()
        .filter_map(|raw| {
            let tok = |i: usize| raw.tokens.get(i).map(|t| &t.tok);
            // The parser does not name a statement it cannot parse. A model
            // may also have put a list marker or `const` before the name.
            let at = usize::from(tok(1) != Some(&Tok::Eq));
            let (Some(Tok::Ident(name) | Tok::Type(name) | Tok::State(name)), Some(Tok::Eq)) =
                (tok(at), tok(at + 1))
            else {
                return None;
            };
            Some(Statement {
                name: name.clone(),
                source: prepared[raw.start..raw.end].to_string(),
                parses: parse_statement(raw).is_some(),
            })
        })
        .collect()
}

/// What a finished card comes to.
struct Drawing {
    /// How many things are wrong with it.
    problems: usize,
    /// How many elements it draws.
    elements: usize,
    /// Names it uses that no statement gives a value.
    unresolved: Vec<String>,
}

fn drawing(text: &str, host: &StdHost) -> Drawing {
    let (r, _) = genui_lang::render(text, library(), true, host);
    let errors = r.errors.iter().filter(|e| e.severity != Some("warning"));
    let dropped = r.diagnostics.iter().filter(|d| d.severity == "error");
    Drawing {
        problems: errors.count() + dropped.count() + r.unresolved.len(),
        elements: elements(&r.root),
        unresolved: r.unresolved,
    }
}

/// The tree's depth is bounded by the parser, so this can recurse.
fn elements(v: &Json) -> usize {
    match v {
        Json::Array(a) => a.iter().map(elements).sum(),
        Json::Object(o) => {
            let own = usize::from(o.contains_key("type") && o.contains_key("props"));
            own + o.values().map(elements).sum::<usize>()
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests;
