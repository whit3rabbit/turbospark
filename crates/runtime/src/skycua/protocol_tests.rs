//! The prompts, parses and routing against upstream's own
//! (`tests/skycua/generate_protocol.py`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use foundation::LogitValue;
use serde_json::{json, Value};
use tokenizer::MfTokenizer;
use turbospark_vision_io::{PreprocessParams, Rgb8Image};

use super::actions::{Action, Domain, Op, Support, DIRECTIONS, HOTKEYS};
use super::agent::{read_value, Agent, Backend};
use super::heads::Decision;
use super::prompt::{check_template, Compiled, Compiler, Marks};
use super::text::truncate_thought;
use super::tools::parse_response;
use super::types::{ActRequest, CuaError, RouteName};
use crate::config::GenerationConfig;

const FIXTURE: &str = include_str!("../../tests/skycua/protocol.json");
const TEMPLATE: &str = include_str!("../../tests/skycua/tokenizer/chat_template.jinja");
const CONTEXT: u32 = 131_072;

fn fixture(part: &str) -> Vec<Value> {
    let mut all: Value = serde_json::from_str(FIXTURE).unwrap();
    serde_json::from_value(all[part].take()).unwrap()
}

fn tokenizer() -> MfTokenizer {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/skycua/tokenizer");
    MfTokenizer::load_from_dir(&dir).unwrap()
}

fn params() -> PreprocessParams {
    PreprocessParams::from_preprocessor_config_json(
        r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16,
            "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5]}"#,
    )
    .unwrap()
}

/// `generate_protocol.py`'s `frame`.
fn pixels(width: usize, height: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                out.push((x * 3 + y * 5 + c * 40 + seed * 17 + x * y / 64) as u8);
            }
        }
    }
    out
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let bits = (0..3).fold(0, |b, i| b << 8 | u32::from(*group.get(i).unwrap_or(&0)));
        for i in 0..4 {
            out.push(match i <= group.len() {
                true => DIGITS[(bits >> (18 - 6 * i) & 63) as usize] as char,
                false => '=',
            });
        }
    }
    out
}

/// A screenshot as a request carries it. The cases share a few of them.
fn drawn(width: usize, height: usize, seed: usize) -> String {
    type Drawn = HashMap<(usize, usize, usize), String>;
    static DRAWN: LazyLock<Mutex<Drawn>> = LazyLock::new(Mutex::default);
    let key = (width, height, seed);
    if let Some(data) = DRAWN.lock().unwrap().get(&key) {
        return data.clone();
    }
    let data = base64(&pixels(width, height, seed));
    DRAWN.lock().unwrap().insert(key, data.clone());
    data
}

/// The request of a case, its pictures drawn from their seeds.
fn request(case: &Value) -> Result<ActRequest, CuaError> {
    let mut body = case["request"].clone();
    let draw = |frame: &mut Value| {
        let n = |key: &str| frame[key].as_u64().unwrap() as usize;
        let seed = frame["data"].as_str().unwrap().parse().unwrap();
        frame["data"] = drawn(n("width"), n("height"), seed).into();
    };
    draw(&mut body["observation"]);
    let earlier = body["history_frames"].as_array_mut().unwrap();
    earlier.iter_mut().for_each(draw);
    ActRequest::from_json(body)
}

/// `result` as JSON text reads back. The reader can miss the last bit of a
/// number, and then misses it on both sides.
fn reread(result: &impl serde::Serialize) -> Value {
    serde_json::from_str(&serde_json::to_string(result).unwrap()).unwrap()
}

/// Runs `check` on every case, on a few threads: most of the time goes into
/// drawing and resizing screenshots.
fn each_case(cases: &[Value], check: impl Fn(&Value) + Sync) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next = || next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                while let Some(case) = cases.get(next()) {
                    check(case);
                }
            });
        }
    });
}

fn digest(values: impl IntoIterator<Item = i32>) -> String {
    let hash = values.into_iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, v| {
        (h ^ u64::from(v as u32)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

fn checksum(image: &Rgb8Image) -> String {
    let weighted = image.data.iter().enumerate();
    let sum: u64 = weighted
        .map(|(i, &b)| u64::from(b) * (i as u64 % 65521 + 1))
        .sum();
    format!("{sum:016x}")
}

/// The prompt with each run of image tokens counted and the tools left out.
fn readable(tokenizer: &MfTokenizer, prompt: &Compiled, route: RouteName) -> String {
    let mut text = tokenizer.decode(&prompt.ids, false);
    for span in &prompt.positions.spans {
        let run = "<|image_pad|>".repeat(span.len);
        text = text.replacen(&run, &format!("<{} image tokens>", span.len), 1);
    }
    if route == RouteName::Native {
        let (open, close) = (text.find("<tools>"), text.find("</tools>"));
        text.replace_range(open.unwrap()..close.unwrap(), "");
    }
    text
}

#[test]
fn every_prompt_is_upstreams() {
    check_template(TEMPLATE).unwrap();
    assert!(check_template(&TEMPLATE.replace("xhigh", "high")).is_err());
    let (tokenizer, params) = (tokenizer(), params());
    let compiler = Compiler {
        tokenizer: &tokenizer,
        marks: Marks::resolve(&tokenizer).unwrap(),
        params: &params,
    };
    each_case(&fixture("prompts"), |case| {
        let name = case["name"].as_str().unwrap();
        let route: RouteName = serde_json::from_value(case["route"].clone()).unwrap();
        let got = request(case).and_then(|request| {
            let image = request.observation.decode()?;
            compiler.compile(&request, &image, route)
        });
        if case["refused"] == true {
            assert!(matches!(got, Err(CuaError::Invalid(_))), "{name}");
            return;
        }
        let got = got.unwrap_or_else(|e| panic!("{name}: {e}"));
        let text = readable(&tokenizer, &got, route);
        pretty(name, &text, case["text"].as_str().unwrap());
        assert_eq!(case["ids"], digest(got.ids.iter().copied()), "{name}");
        let positions = got.positions.triples.iter();
        let positions = positions.flat_map(|&(t, h, w)| [t, h, w]);
        assert_eq!(case["positions"], digest(positions), "{name}: positions");
        let images = got.images.iter();
        let images: Vec<Value> = images
            .map(|i| json!([i.width, i.height, checksum(i)]))
            .collect();
        assert_eq!(case["images"], json!(images), "{name}: images");
        assert_eq!(case["grid"], json!([got.grid.0, got.grid.1]), "{name}");
        let (index, kept) = got.plan.unzip();
        assert_eq!(case["plan_event_index"], json!(index), "{name}");
        assert_eq!(
            case["retained_plan_tokens"],
            json!(kept.unwrap_or(0)),
            "{name}"
        );
    });
}

/// Shows where two long texts part, instead of both of them.
fn pretty(name: &str, got: &str, want: &str) {
    if got != want {
        let same = got.chars().zip(want.chars()).take_while(|(a, b)| a == b);
        let at = same.count().saturating_sub(40);
        let near = |text: &str| text.chars().skip(at).take(200).collect::<String>();
        panic!("{name}: got {:?}\nwant {:?}", near(got), near(want));
    }
}

#[test]
fn every_answer_parses_as_upstream_parses_it() {
    for case in fixture("responses") {
        let raw = case["raw"].as_str().unwrap();
        let domain = Domain::parse(case["domain"].as_str().unwrap()).unwrap();
        match parse_response(raw, domain, case["thinking"] == true) {
            Ok(plan) => assert_eq!(reread(&plan), case["plan"], "{raw}"),
            Err(refusal) => assert_eq!(case["failure"], refusal.kind.name(), "{raw}"),
        }
    }
}

#[test]
fn a_written_value_ends_where_upstream_ends_it() {
    let tokenizer = tokenizer();
    for case in fixture("written") {
        let tokens: Vec<i32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let used = case["used"].as_u64().unwrap() as usize;
        let ended = (1..=tokens.len().min(96)).find_map(|n| {
            let result = read_value(&tokenizer, &tokens[..n])?;
            Some((n, result))
        });
        match ended {
            None => assert_eq!(case["reason"], "unclosed_at_96"),
            Some((n, result)) => {
                let (value, reason) = match result {
                    Ok(value) => (Some(value), "closed"),
                    Err(why) => (None, why),
                };
                assert_eq!(
                    (n, json!(value), json!(reason)),
                    (used, case["value"].clone(), case["reason"].clone())
                );
            }
        }
    }
}

#[test]
fn a_long_thought_is_cut_where_upstream_cuts_it() {
    let tokenizer = tokenizer();
    for case in fixture("thoughts") {
        let limit = case["limit"].as_u64().unwrap() as usize;
        let text = case["text"].as_str().unwrap();
        let kept = truncate_thought(&tokenizer, text, limit);
        assert_eq!(case["kept"], kept, "{limit}");
    }
}

/// Answers from a fixture, and notes what is left open.
struct Scripted {
    decision: Value,
    writer: Vec<i32>,
    slow: Vec<Vec<i32>>,
    opener: Option<Vec<i32>>,
    open: bool,
}

impl Scripted {
    fn new(case: &Value) -> Self {
        let ids = |v: &Value| serde_json::from_value::<Vec<i32>>(v.clone()).unwrap();
        let writer = &case["fast"]["writer"];
        Self {
            decision: case["fast"].clone(),
            writer: if writer.is_null() {
                Vec::new()
            } else {
                ids(writer)
            },
            slow: case["slow"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| ids(&s["ids"]))
                .collect(),
            opener: None,
            open: false,
        }
    }
}

fn known(table: &[&'static str], value: &Value) -> Option<&'static str> {
    table.iter().copied().find(|k| value == k)
}

impl Backend for Scripted {
    fn decide(&mut self, _: &Compiled, _: Domain, _: &Support) -> Result<Decision, CuaError> {
        let d = &self.decision;
        let mut action = Action::new(Op::parse(d["kind"].as_str().unwrap()).unwrap());
        (action.x, action.y) = (d["x"].as_f64(), d["y"].as_f64());
        action.direction = known(&DIRECTIONS, &d["direction"]);
        action.combo = known(&HOTKEYS, &d["combo"]);
        action.enter = d["enter"] == true;
        action.amount = d["amount"].as_u64().map_or(action.amount, |n| n as u8);
        self.open = true;
        Ok(Decision {
            action,
            entropy: d["entropy"].as_f64().unwrap() as f32,
            uncertainty: d["uncertainty"].as_f64().unwrap() as f32,
        })
    }

    fn write(&mut self, tokens: &[i32]) -> Result<Vec<LogitValue>, CuaError> {
        assert!(self.open, "the writer needs the decided prompt");
        self.opener.get_or_insert_with(|| tokens.to_vec());
        let next = self.writer.remove(0) as usize;
        let mut logits = vec![LogitValue::from_f32(0.0); next + 2];
        logits[next] = LogitValue::from_f32(1.0);
        logits[next + 1] = LogitValue::NAN;
        Ok(logits)
    }

    fn finish(&mut self) {
        self.open = false;
    }

    fn generate(&mut self, _: &Compiled, c: &GenerationConfig) -> Result<Vec<i32>, CuaError> {
        assert!(!self.open, "the fast prompt is still in the cache");
        assert!(c.max_new_tokens <= 8192);
        Ok(self.slow.remove(0))
    }
}

fn run(
    case: &Value,
    backend: &mut Scripted,
    max_context: u32,
    cancel: crate::CancelFlag<'_>,
) -> Result<Value, CuaError> {
    let (tokenizer, params) = (tokenizer(), params());
    let compiler = Compiler {
        tokenizer: &tokenizer,
        marks: Marks::resolve(&tokenizer).unwrap(),
        params: &params,
    };
    let mut agent = Agent {
        compiler,
        backend,
        max_context,
        cancel,
    };
    let result = agent.act(&request(case)?)?;
    Ok(reread(&result))
}

#[test]
fn every_route_ends_as_upstreams_does() {
    each_case(&fixture("routes"), |case| {
        let name = case["name"].as_str().unwrap();
        let mut backend = Scripted::new(case);
        let mut got = run(case, &mut backend, CONTEXT, &|| false).unwrap();
        assert!(backend.slow.is_empty() && !backend.open, "{name}");
        assert!(got["timing_ms"]["server_total"].is_f64());
        got.as_object_mut().unwrap().remove("timing_ms");
        let mut want = case["result"].clone();
        // The wording is this port's own, and the ids are left out when they
        // were not asked for.
        for result in [&mut got, &mut want] {
            let message = &mut result["error_message"];
            *message = json!(!message.is_null());
            if result["generated_ids"].is_null() {
                result.as_object_mut().unwrap().remove("generated_ids");
            }
        }
        for (key, value) in want.as_object().unwrap() {
            assert_eq!(&got[key], value, "{name}: {key}");
        }
        assert_eq!(
            got.as_object().unwrap().len(),
            want.as_object().unwrap().len()
        );
    });
}

fn case(name: &str) -> Value {
    let all = fixture("routes");
    all.into_iter().find(|case| case["name"] == name).unwrap()
}

#[test]
fn the_writer_starts_inside_the_value_it_fills() {
    let tokenizer = tokenizer();
    for (name, tool) in [
        ("typing", "Type>\n<parameter=content>\n"),
        ("opening an app", "LaunchApp>\n<parameter=app>\n"),
    ] {
        let case = case(name);
        let mut backend = Scripted::new(&case);
        run(&case, &mut backend, CONTEXT, &|| false).unwrap();
        let opener = tokenizer.decode(&backend.opener.unwrap(), false);
        assert_eq!(opener, format!("<tool_call>\n<function={tool}"));
    }
}

#[test]
fn a_cancelled_request_has_no_result() {
    let case = case("typing");
    let polls = std::cell::Cell::new(0);
    for stop in 1..4 {
        polls.set(0);
        let cancel = || {
            polls.set(polls.get() + 1);
            polls.get() >= stop
        };
        let mut backend = Scripted::new(&case);
        let got = run(&case, &mut backend, CONTEXT, &cancel);
        assert_eq!(got, Err(CuaError::Cancelled), "{stop}");
        assert!(!backend.open, "the prompt is dropped");
    }
}

#[test]
fn a_prompt_that_fills_the_context_says_so() {
    let case = case("slow only");
    let mut backend = Scripted::new(&case);
    let got = run(&case, &mut backend, 1000, &|| false).unwrap();
    assert_eq!(got["status"], "error");
    assert_eq!(got["failure_kind"], "truncated_output");
    assert_eq!(got["plan"]["actions"], json!([]));
    assert_eq!(backend.slow.len(), 1, "nothing was generated");

    let case = self::case("typing");
    let mut backend = Scripted::new(&case);
    let got = run(&case, &mut backend, 200, &|| false);
    assert!(matches!(got, Err(CuaError::Invalid(why)) if why.contains("opened with 200")));
    assert!(backend.opener.is_none());
}
