//! Tool calls: what a slow answer may say, and how an earlier step is written
//! back into the prompt. A malformed answer is refused whole. Nothing here
//! repairs one or takes part of it.

use std::sync::LazyLock;

use serde_json::{Map, Value};

use super::actions::{Domain, Op, DIRECTIONS, HOTKEYS, KEYS};
use super::text::{has_control_token, has_think_tag, is_safe, neutralize_thought, strip};
use super::text::{THINK_CLOSE, THINK_OPEN};
use super::types::{ActionPlan, AtomicAction, Failure, Terminal};

/// One JSON object a line, exactly as the prompt shows it. The last
/// [`MOBILE_TOOLS`] are for phones only.
const TOOLS: &str = include_str!("assets/tools.jsonl");
const MOBILE_TOOLS: usize = 4;
const MAX_TYPED_NEWLINES: usize = 512;
const COORDINATES: f64 = 999.0;

struct Tool {
    name: String,
    parameters: Value,
}

static SCHEMAS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
    TOOLS
        .lines()
        .map(|line| {
            let mut tool: Value = serde_json::from_str(line).expect("a bundled tool is JSON");
            let function = &mut tool["function"];
            Tool {
                name: function["name"].as_str().expect("a tool has a name").into(),
                parameters: function["parameters"].take(),
            }
        })
        .collect()
});

/// The tool lines of `domain`'s prompt.
pub(crate) fn tool_lines(domain: Domain) -> impl Iterator<Item = &'static str> {
    let shown = match domain {
        Domain::Mobile => SCHEMAS.len(),
        _ => SCHEMAS.len() - MOBILE_TOOLS,
    };
    TOOLS.lines().take(shown)
}

fn is_mobile_only(name: &str) -> bool {
    let first = SCHEMAS.len() - MOBILE_TOOLS;
    SCHEMAS[first..].iter().any(|tool| tool.name == name)
}

/// The shared tools a phone has no use for.
fn is_desktop_only(name: &str) -> bool {
    matches!(
        name,
        "RightClick" | "MiddleClick" | "KeyDown" | "KeyUp" | "MouseDown" | "MouseUp" | "Copy"
    )
}

/// One call, with its arguments in the order they are written.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Call {
    pub(crate) name: String,
    pub(crate) args: Vec<(String, Value)>,
}

impl Call {
    fn new(name: &str, args: Vec<(&str, Value)>) -> Self {
        Self {
            name: name.into(),
            args: args.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        self.args.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn text(&self, key: &str) -> Option<String> {
        self.get(key)?.as_str().map(str::to_string)
    }
}

/// Why an answer was refused.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) kind: Failure,
    pub(crate) why: String,
}

fn bad<T>(why: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal {
        kind: Failure::InvalidModelOutput,
        why: why.into(),
    })
}

fn unsupported<T>(name: &str) -> Result<T, Refusal> {
    Err(Refusal {
        kind: Failure::UnsupportedAction,
        why: format!("unsupported or misplaced tool {name}"),
    })
}

/// Checks the thought's boundary and returns the answer with it, in the form
/// a later prompt quotes.
pub(crate) fn response_text(raw: &str, thinking: bool) -> Result<String, Refusal> {
    let raw = strip(raw);
    let raw = raw.strip_suffix("<|im_end|>").unwrap_or(raw);
    let raw = strip(raw.strip_suffix("<|endoftext|>").unwrap_or(raw));
    match raw.matches(THINK_CLOSE).count() {
        0 if thinking || raw.contains(THINK_OPEN) => return bad("incomplete thought"),
        0 => return Ok(raw.to_string()),
        1 => {}
        _ => return bad("ambiguous thought boundary"),
    }
    let (thought, answer) = raw.split_once(THINK_CLOSE).expect("counted above");
    let thought = match thought.strip_prefix(THINK_OPEN) {
        Some(thought) => neutralize_thought(thought),
        None => neutralize_thought(&format!("\n{thought}")),
    };
    if has_think_tag(answer) {
        return bad("ambiguous thought boundary");
    }
    Ok(format!("{THINK_OPEN}{thought}{THINK_CLOSE}{answer}"))
}

/// The plan in a slow answer.
pub(crate) fn parse_response(
    raw: &str,
    domain: Domain,
    thinking: bool,
) -> Result<ActionPlan, Refusal> {
    let text = response_text(raw, thinking)?;
    let answer = answer_of(&text);
    if domain != Domain::Grounding {
        return plan(&parse_calls(answer, domain)?, text);
    }
    let point = if answer.contains("<tool_call>") {
        match parse_calls(answer, Domain::Desktop)?.as_slice() {
            [call] if call.name == "CallUser" => {
                return Ok(ActionPlan {
                    terminal: Some(Terminal::GroundingRefusal),
                    terminal_message: call.text("content").unwrap_or_default(),
                    ..ActionPlan::new(Some(text))
                })
            }
            [call] if call.name == "Click" => call.get("point").cloned(),
            _ => None,
        }
    } else {
        serde_json::from_str(answer).ok()
    };
    let Some([x, y]) = point.as_ref().and_then(pair) else {
        return bad("expected one grounding point");
    };
    if (x, y) == (-1.0, -1.0) {
        return Ok(ActionPlan {
            terminal: Some(Terminal::GroundingRefusal),
            ..ActionPlan::new(Some(text))
        });
    }
    if !on_screen([x, y]) {
        return bad("the point is off the screen");
    }
    let mut click = AtomicAction::new("click");
    click.point = Some([x / COORDINATES, y / COORDINATES]);
    Ok(ActionPlan {
        actions: vec![click],
        ..ActionPlan::new(Some(text))
    })
}

fn answer_of(text: &str) -> &str {
    strip(text.rsplit_once(THINK_CLOSE).map_or(text, |(_, a)| a))
}

/// The calls of an earlier slow step, for the history. `text` comes from
/// [`response_text`].
pub(crate) fn past_calls(text: &str, domain: Domain) -> Result<Vec<Call>, Refusal> {
    let calls = parse_calls(answer_of(text), domain)?;
    Ok(calls.into_iter().flat_map(as_written).collect())
}

/// Reads `text`, which may say something before its first call and nothing
/// after the last one.
fn parse_calls(text: &str, domain: Domain) -> Result<Vec<Call>, Refusal> {
    let Some(start) = text.find("<tool_call>") else {
        return bad("no tool call");
    };
    let mut blocks = Vec::new();
    let mut tail = &text[start..];
    while !tail.is_empty() {
        let Some((name, body, rest)) = block(tail) else {
            return bad("malformed tool call");
        };
        blocks.push((name, body));
        tail = strip(rest);
    }
    let extended = domain == Domain::Mobile && blocks.iter().any(|(name, _)| is_mobile_only(name));
    let mut calls = Vec::with_capacity(blocks.len());
    for (i, (name, body)) in blocks.iter().enumerate() {
        let known = SCHEMAS.iter().find(|tool| tool.name == *name);
        let Some(tool) = known.filter(|_| domain == Domain::Mobile || !is_mobile_only(name)) else {
            return bad(format!("unknown tool {name}"));
        };
        let last = i + 1 == blocks.len();
        if !last && is_terminal(name) && extended {
            return bad("a call follows the end of the task");
        }
        if !last && is_terminal(name) || domain == Domain::Mobile && is_desktop_only(name) {
            return unsupported(name);
        }
        calls.push(call(tool, body)?);
    }
    Ok(calls)
}

fn is_terminal(name: &str) -> bool {
    matches!(name, "Finished" | "CallUser")
}

/// `(name, body, the text after)` of the call that `text` starts with.
fn block(text: &str) -> Option<(&str, &str, &str)> {
    let open = text.strip_prefix("<tool_call>")?.trim_start();
    let (name, body) = open.strip_prefix("<function=")?.split_once('>')?;
    body.match_indices("</function>").find_map(|(at, close)| {
        let rest = body[at + close.len()..].trim_start();
        Some((name, &body[..at], rest.strip_prefix("</tool_call>")?))
    })
}

fn call(tool: &Tool, mut body: &str) -> Result<Call, Refusal> {
    let refuse = |what: &str| bad(format!("{}: {what}", tool.name));
    let properties = &tool.parameters["properties"];
    let mut call = Call::new(&tool.name, Vec::new());
    while !strip(body).is_empty() {
        let parameter = body.trim_start().strip_prefix("<parameter=");
        let Some((key, rest)) = parameter.and_then(|p| p.split_once('>')) else {
            return refuse("malformed parameter");
        };
        let (Some(schema), None) = (properties.get(key), call.get(key)) else {
            return refuse("unknown or repeated parameter");
        };
        let Some((value, rest)) = rest.split_once("</parameter>") else {
            return refuse("unclosed parameter");
        };
        // Only the delimiters' own newlines go. Any other blank is data.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let value = match schema["type"].as_str() {
            Some("string") => Some(Value::from(value)),
            _ => serde_json::from_str(value).ok(),
        };
        let Some(value) = value.filter(|value| fits(value, schema)) else {
            return refuse(&format!("invalid {key}"));
        };
        call.args.push((key.to_string(), value));
        body = rest;
    }
    let required = tool.parameters["required"].as_array();
    let mut required = required.into_iter().flatten().filter_map(Value::as_str);
    if required.any(|key| call.get(key).is_none()) {
        return refuse("missing parameter");
    }
    if tool.name == "Type" {
        let text = call.text("content").unwrap_or_default();
        let newlines = text.replace("\r\n", "\n").matches(['\n', '\r']).count();
        if newlines > MAX_TYPED_NEWLINES {
            return refuse("too many newlines");
        }
    }
    Ok(call)
}

/// The parts of JSON Schema the bundled tools use.
fn fits(value: &Value, schema: &Value) -> bool {
    let bound = |key: &str| schema.get(key).and_then(Value::as_f64);
    let within = |n: f64, low: &str, high: &str| {
        bound(low).is_none_or(|low| n >= low) && bound(high).is_none_or(|high| n <= high)
    };
    let typed = match (schema["type"].as_str(), value) {
        (Some("string"), Value::String(s)) => {
            within(s.chars().count() as f64, "minLength", "maxLength")
                // The one pattern in use, `\S`.
                && (schema.get("pattern").is_none() || !strip(s).is_empty())
        }
        (Some("array"), Value::Array(items)) => {
            within(items.len() as f64, "minItems", "maxItems")
                && items.iter().all(|item| fits(item, &schema["items"]))
        }
        // Upstream wants a literal integer, except inside a point.
        (Some("integer"), Value::Number(n)) => {
            let whole = n.is_i64() || n.as_f64().is_some_and(|n| n.fract() == 0.0);
            whole && n.as_f64().is_some_and(|n| within(n, "minimum", "maximum"))
        }
        (Some("number"), Value::Number(n)) => {
            n.as_f64().is_some_and(|n| within(n, "minimum", "maximum"))
        }
        _ => false,
    };
    let choices = schema.get("enum").and_then(Value::as_array);
    typed && choices.is_none_or(|choices| choices.contains(value))
}

fn pair(value: &Value) -> Option<[f64; 2]> {
    match value.as_array()?.as_slice() {
        [x, y] => Some([x.as_f64()?, y.as_f64()?]),
        _ => None,
    }
}

fn on_screen(point: [f64; 2]) -> bool {
    point.iter().all(|x| (0.0..=COORDINATES).contains(x))
}

fn plan(calls: &[Call], text: String) -> Result<ActionPlan, Refusal> {
    let mut plan = ActionPlan::new(Some(text));
    for call in calls {
        let point = |key: &str| -> Result<Option<[f64; 2]>, Refusal> {
            match call.get(key).and_then(pair) {
                Some(p) if !on_screen(p) => bad("the point is off the screen"),
                p => Ok(p.map(|[x, y]| [x / COORDINATES, y / COORDINATES])),
            }
        };
        let integer = |key: &str| match call.get(key) {
            Some(n) if !n.is_i64() => bad(format!("{key} is not an integer")),
            n => Ok(n.and_then(Value::as_i64)),
        };
        if is_terminal(&call.name) {
            plan.terminal = Some(match call.name.as_str() {
                "Finished" => Terminal::Finished,
                _ => Terminal::NeedsUser,
            });
            plan.terminal_message = call.text("content").unwrap_or_default();
            continue;
        }
        let mut action = AtomicAction::new(&match call.name.as_str() {
            "PressBack" => "navigate_back".to_string(),
            "PressHome" => "navigate_home".to_string(),
            "LaunchApp" => "open_app".to_string(),
            "Swipe" => "scroll".to_string(),
            name => snake_case(name),
        });
        action.point = point("point")?.or(point("start")?);
        action.end_point = point("end")?;
        action.text = call.text("content");
        action.app = call.text("app");
        action.repeat = integer("repeat")?.unwrap_or(1);
        if let Some(Value::Array(keys)) = call.get("keys") {
            let keys = keys.iter().filter_map(Value::as_str);
            action.keys = keys.map(str::to_string).collect();
        }
        if let Some(amount) = integer("amount")? {
            let vertical = call.get("axis").and_then(Value::as_str) == Some("vertical");
            let direction = match (vertical, amount > 0) {
                (true, true) => "up",
                (true, false) => "down",
                (false, true) => "right",
                (false, false) => "left",
            };
            action.direction = Some(direction.into());
            action.amount = Some(amount.abs());
        }
        if matches!(call.name.as_str(), "MouseDown" | "MouseUp") {
            action.button = Some("left".into());
        }
        action.raw_args = call.args.iter().cloned().collect::<Map<_, _>>();
        plan.actions.push(action);
    }
    Ok(plan)
}

fn snake_case(name: &str) -> String {
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if i > 0 && c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// A slow step's call as the next prompt shows it: whole coordinates, after
/// the other arguments.
fn as_written(mut call: Call) -> Option<Call> {
    for key in ["point", "start", "end"] {
        if let Some(at) = call.args.iter().position(|(k, _)| k == key) {
            let (key, value) = call.args.remove(at);
            call.args.push((key, whole(pair(&value)?)));
        }
    }
    Some(call)
}

fn whole(point: [f64; 2]) -> Value {
    let along = |x: f64| x.round_ties_even().min(COORDINATES) as i64;
    Value::from(point.map(along).to_vec())
}

/// A fast step as the calls that say the same, or why there are none.
pub(crate) fn calls_of(domain: Domain, a: &AtomicAction) -> Result<Vec<Call>, String> {
    let op = Op::parse(&a.kind)
        .filter(|&op| domain != Domain::Grounding && domain.support().contains(op))
        .ok_or_else(|| format!("{} is not a fast action here", a.kind))?;
    let text = check_fields(op, a)?;
    let scale = match domain {
        Domain::Desktop => COORDINATES,
        _ => 1000.0,
    };
    let at = |p: [f64; 2]| whole(p.map(|x| x * COORDINATES / COORDINATES * scale));
    let point = || a.point.map(|p| ("point", at(p)));
    let one = |name: &str, args| Ok(vec![Call::new(name, args)]);
    match op {
        Op::Drag => {
            let points = a.point.zip(a.end_point).expect("checked above");
            one("Drag", vec![("start", at(points.0)), ("end", at(points.1))])
        }
        Op::Scroll => {
            let direction = a.direction.as_deref().unwrap_or_default();
            let steps = match domain {
                Domain::Mobile => 1,
                _ => a.amount.unwrap_or(3),
            };
            let (vertical, positive) = (
                matches!(direction, "up" | "down"),
                matches!(direction, "up" | "right"),
            );
            let amount = if positive { steps } else { -steps };
            let axis = if vertical { "vertical" } else { "horizontal" };
            let swipe = Call::new(
                "Swipe",
                vec![("amount", amount.into()), ("axis", axis.into())],
            );
            match (domain, point()) {
                (Domain::Mobile, _) => Ok(vec![swipe]),
                (_, Some(point)) => Ok(vec![Call::new("Hover", vec![point]), swipe]),
                (_, None) => Err("a scroll needs a point here".into()),
            }
        }
        Op::Type => {
            let desktop = domain == Domain::Desktop;
            if a.select
                || !desktop && (a.point.is_some() || a.clear)
                || domain == Domain::Mobile && a.enter
            {
                return Err("this typing step needs separate actions".into());
            }
            let mut calls = Vec::new();
            if let Some(point) = point() {
                calls.push(Call::new("Click", vec![point]));
            }
            if a.clear {
                let keys = vec!["ctrl", "a"];
                calls.push(Call::new("Hotkey", vec![("keys", keys.into())]));
            }
            let submits = a.enter && (domain == Domain::Browser || !text.ends_with('\n'));
            let text = format!("{text}{}", if submits { "\n" } else { "" });
            calls.push(Call::new("Type", vec![("content", text.into())]));
            Ok(calls)
        }
        Op::Key | Op::Hotkey => {
            let mut keys: Vec<&str> = match op {
                Op::Key => vec![text],
                _ => a.keys.iter().flat_map(|k| k.split('+')).collect(),
            };
            if domain == Domain::Desktop {
                let chord = chord(&keys);
                let known = KEYS.iter().chain(&HOTKEYS);
                let known = known.map(|k| k.split('+').collect::<Vec<_>>());
                keys = known
                    .into_iter()
                    .find(|k| chord.is_some() && self::chord(k) == chord)
                    .ok_or("a key or chord outside the policy's table")?;
            } else if keys.len() > 3 {
                return Err("too many keys".into());
            }
            if keys
                .iter()
                .any(|key| strip(key).is_empty() || !is_safe(key))
            {
                return Err("an invalid key".into());
            }
            one("Hotkey", vec![("keys", keys.into())])
        }
        Op::OpenApp if strip(text).is_empty() => Err("no application named".into()),
        Op::OpenApp => one("LaunchApp", vec![("app", text.into())]),
        Op::NavigateBack | Op::NavigateHome if domain == Domain::Browser => {
            let key = match op {
                Op::NavigateBack => "left",
                _ => "home",
            };
            one("Hotkey", vec![("keys", vec!["alt", key].into())])
        }
        Op::NavigateBack => one("PressBack", vec![]),
        Op::NavigateHome => one("PressHome", vec![]),
        Op::Done => one("Finished", vec![]),
        Op::Fail => one("Fail", vec![]),
        Op::Wait => one("Wait", vec![]),
        Op::Click => one("Click", point().into_iter().collect()),
        Op::DoubleClick => one("DoubleClick", point().into_iter().collect()),
        Op::RightClick => one("RightClick", point().into_iter().collect()),
        Op::TripleClick => one("TripleClick", point().into_iter().collect()),
        Op::LongPress => one("LongPress", point().into_iter().collect()),
        Op::Hover => one("Hover", point().into_iter().collect()),
    }
}

/// Checks that the action has the fields its kind needs and no others, and
/// returns its text, key or application.
fn check_fields(op: Op, a: &AtomicAction) -> Result<&str, String> {
    let optional = matches!(op, Op::Scroll | Op::Type);
    let spatial = op == Op::Drag || Domain::Desktop.is_spatial(op);
    let direction = a.direction.as_deref();
    let fields = [
        (op == Op::Type, a.text.is_some()),
        (op == Op::Key, a.key.is_some()),
        (op == Op::Hotkey, !a.keys.is_empty()),
        (op == Op::OpenApp, a.app.is_some()),
        (op == Op::Scroll, direction.is_some()),
        (op == Op::Drag, a.end_point.is_some()),
    ];
    let amount = a.amount.unwrap_or(3);
    if fields.iter().any(|(needed, given)| needed != given)
        || !optional && spatial != a.point.is_some()
        || direction.is_some_and(|d| !DIRECTIONS.contains(&d))
        || !(1..=8).contains(&amount)
        || op != Op::Scroll && amount != 3
        || op != Op::Type && (a.clear || a.enter || a.select)
    {
        return Err(format!("a malformed {} step", a.kind));
    }
    let text = a.text.as_deref().or(a.key.as_deref()).or(a.app.as_deref());
    let text = text.unwrap_or_default();
    if !is_safe(text) {
        return Err(format!("a {} step with reserved text", a.kind));
    }
    Ok(text)
}

/// A chord in the executor's own key names, its modifiers sorted.
fn chord(keys: &[&str]) -> Option<Vec<String>> {
    let mut chord: Vec<String> = keys.iter().map(|key| desktop_key(key)).collect();
    let primary = chord.pop()?;
    chord.sort();
    chord.push(primary);
    Some(chord)
}

fn desktop_key(raw: &str) -> String {
    let key = match raw {
        " " | "\t" | "\r" | "\n" => raw.to_string(),
        _ => strip(raw).to_lowercase(),
    };
    let alias = match key.as_str() {
        "super" | "super_l" | "super_r" | "meta" | "meta_l" | "meta_r" | "cmd" | "command"
        | "win_l" | "win_r" | "windows" => "win",
        "control" | "control_l" | "control_r" | "ctrl_l" | "ctrl_r" => "ctrl",
        "alt_l" | "alt_r" | "option" => "alt",
        "shift_l" | "shift_r" => "shift",
        "back_space" => "backspace",
        "return" | "kp_enter" => "enter",
        "escape" => "esc",
        "space" => " ",
        "prior" | "page_up" => "pageup",
        "next" | "page_down" => "pagedown",
        "iso_left_tab" => "tab",
        "arrowup" | "kp_up" => "up",
        "arrowdown" | "kp_down" => "down",
        "arrowleft" | "kp_left" => "left",
        "arrowright" | "kp_right" => "right",
        "kp_home" => "home",
        "kp_end" => "end",
        "kp_delete" => "delete",
        // Upstream's other names are for keys the policy's table lacks.
        _ => return key,
    };
    alias.to_string()
}

/// The calls as the chat template writes them.
pub(crate) fn render(calls: &[Call]) -> Result<String, String> {
    let mut out = Vec::with_capacity(calls.len());
    for call in calls {
        let mut block = format!("<tool_call>\n<function={}>\n", call.name);
        for (key, value) in &call.args {
            let value = match value {
                Value::String(text) => text.clone(),
                value => python_json(value),
            };
            if has_control_token(&value) {
                return Err("an earlier step contains a control token".into());
            }
            block += &format!("<parameter={key}>\n{value}\n</parameter>\n");
        }
        out.push(block + "</function>\n</tool_call>");
    }
    Ok(out.join("\n"))
}

/// Python's spacing. The arguments hold no objects.
fn python_json(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<_> = items.iter().map(python_json).collect();
            format!("[{}]", items.join(", "))
        }
        value => value.to_string(),
    }
}
