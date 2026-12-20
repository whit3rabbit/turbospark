//! The stage rules against upstream's own functions (`rules.json`, written
//! by `tools/gen_ace_flash_lm_fixtures.py`), and the two-stage driver
//! against a scripted model.

use std::collections::VecDeque;
use std::slice::from_ref;

use serde_json::Value;

use super::fixtures::testdata;
use super::plan::{fields, Request, MAX_SECONDS};
use super::stages::{write, LmTokenizer, Progress, RepeatGuard, Sampling, Scores};
use crate::Result;

fn rules(section: &str) -> Vec<Value> {
    let text = std::fs::read(testdata("ace_flash_lm", "rules.json")).unwrap();
    let all: Value = serde_json::from_slice(&text).unwrap();
    all[section].as_array().unwrap().clone()
}

fn floats(v: &Value) -> Vec<f32> {
    let v = v.as_array().unwrap().iter();
    v.map(|x| x.as_f64().unwrap() as f32).collect()
}

fn ints(v: &Value) -> Vec<i32> {
    floats(v).iter().map(|&x| x as i32).collect()
}

#[test]
fn sampling_matches_upstream() {
    for (i, case) in rules("sampling").iter().enumerate() {
        let rule = floats(&case["rule"]);
        let sampling = Sampling {
            penalty: rule[0],
            window: rule[1] as usize,
            temperature: rule[2],
            top_k: rule[3] as usize,
            top_p: rule[4],
        };
        let history = ints(&case["history"]);
        let rows = sampling
            .distribution(&floats(&case["scores"]), from_ref(&(0..64)), &history)
            .unwrap();
        let mut got = [0.0f32; 64];
        rows.iter().for_each(|&(id, p)| got[id as usize] = p);
        for (id, (g, w)) in got.iter().zip(floats(&case["probabilities"])).enumerate() {
            assert_eq!(*g == 0.0, w == 0.0, "case {i}: token {id} {g} against {w}");
            assert!((g - w).abs() < 1e-6, "case {i}: token {id} {g} against {w}");
        }
    }
}

#[test]
fn sampling_stays_inside_the_stage() {
    let mut scores = vec![0.0f32; 12];
    scores[0] = 50.0;
    let rows = Sampling::MUSIC
        .distribution(&scores, &[2..3, 8..10], &[])
        .unwrap();
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), [2, 8, 9]);
    scores[8] = f32::NAN;
    assert!(Sampling::MUSIC
        .distribution(&scores, from_ref(&(8..10)), &[])
        .is_err());
    assert!(Sampling::MUSIC
        .distribution(&scores, from_ref(&(0..2)), &[])
        .is_ok());
}

#[test]
fn prompts_match_upstream() {
    for case in rules("prompts") {
        let request = Request {
            caption: case["caption"].as_str().unwrap().into(),
            lyrics: case["lyrics"].as_str().unwrap().into(),
            ..Request::default()
        };
        assert_eq!(request.prompt().unwrap(), case["prompt"].as_str().unwrap());
    }
    let refused = |caption: &str, lyrics: String| {
        let caption = caption.into();
        let request = Request {
            caption,
            lyrics,
            ..Request::default()
        };
        request.prompt().is_err()
    };
    assert!(refused("\u{feff} ", String::new()));
    assert!(refused("a", "word ".repeat(900)));
}

#[test]
fn plans_read_as_upstream_reads_them() {
    for (i, case) in rules("plans").iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let given = |key: &str| match &case["given"][key] {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            other => Some(other.to_string()),
        };
        let request = Request {
            duration_seconds: case["given"]["duration"].as_f64(),
            bpm: given("bpm"),
            key_scale: given("keyscale"),
            time_signature: given("timesignature"),
            language: given("language"),
            ..Request::default()
        };
        let correction = request.correction(text);
        assert_eq!(
            correction.as_deref(),
            case["correction"].as_str(),
            "case {i}"
        );
        let want = &case["read"];
        let Ok((plan, read)) = request.read(text) else {
            assert!(want.is_null(), "case {i} should read");
            continue;
        };
        assert!(!want.is_null(), "case {i} should be refused");
        assert_eq!(plan, want["plan"].as_str().unwrap(), "case {i}");
        assert_eq!(read.duration_seconds, want["duration"].as_f64().unwrap());
        for (key, got) in [
            ("bpm", &read.bpm),
            ("caption", &read.caption),
            ("keyscale", &read.key_scale),
            ("language", &read.vocal_language),
            ("timesignature", &read.time_signature),
        ] {
            assert_eq!(got, want[key].as_str().unwrap(), "case {i}: {key}");
        }
    }
}

#[test]
fn yaml_outside_the_plan_format_is_refused() {
    let read = |body: &str| fields(&format!("<think>{body}</think>"));
    for body in [
        "",
        "\n  indented: 1\n",
        "\na: 'x' y\n",
        "\na: 'it's'\n",
        "\na: \"x\" y\"\n",
        "\na: \"\\q\"\n",
        "\na: \"\\u12\"\n",
        "\na: |\n  block\n",
        "\na: x # comment\n",
        "\n# comment\n",
        "\na:b\n",
        "\n- a\n",
    ] {
        assert!(read(body).is_err(), "{body:?}");
    }
    let one = read("\na: \"\\u00e9\\x41\"\n").unwrap();
    assert_eq!(one[0].value.as_deref(), Some("\u{e9}A"));
    assert!(fields("a: 1</think>").is_err() && fields("</think><think>").is_err());
}

#[test]
fn repeat_guard_matches_upstream() {
    for case in rules("guard") {
        let mut guard = RepeatGuard::new(&Sampling {
            penalty: floats(
                &case["penalty"]
                    .as_array()
                    .map_or(Value::Array(vec![case["penalty"].clone()]), |_| {
                        case["penalty"].clone()
                    }),
            )[0],
            window: 50,
            ..Sampling::MUSIC
        });
        let (mut released, mut taken, mut stuck) = (Vec::new(), 0, 0);
        for id in ints(&case["ids"]) {
            taken += 1;
            match guard.push(id) {
                Ok(free) if free.is_empty() => {}
                Ok(free) => released.push(free),
                Err(run) => {
                    stuck = run;
                    break;
                }
            }
        }
        if stuck == 0 {
            released.push(guard.finish());
        }
        let want = case["released"].as_array().unwrap().iter().map(ints);
        assert_eq!(released, want.collect::<Vec<_>>());
        assert_eq!(taken, case["taken"].as_u64().unwrap());
        assert_eq!(stuck as u64, case["stuck"].as_u64().unwrap());
    }
}

#[test]
fn length_limits() {
    let limit = |seconds| {
        Request {
            duration_seconds: seconds,
            ..Request::default()
        }
        .token_limit()
        .ok()
    };
    assert_eq!(limit(None), Some(15_000));
    assert_eq!(limit(Some(10.03)), Some(250));
    assert_eq!(limit(Some(MAX_SECONDS)), Some(15_000));
    for bad in [600.5, 0.04, 0.0, -3.0, f64::NAN, f64::INFINITY] {
        assert_eq!(limit(Some(bad)), None, "{bad}");
    }
}

/// In a [`Script`]: no token is wanted more than another, so the draw decides.
const ANY: i32 = -1;

/// Wants one token after another, whatever it is fed, and keeps the record.
struct Script {
    turns: VecDeque<Vec<i32>>,
    now: VecDeque<i32>,
    scores: Vec<f32>,
    restarts: Vec<Vec<i32>>,
    fed: Vec<i32>,
    /// Also wants, even more, a token the stage must not write.
    tempt: bool,
}

impl Script {
    fn new(vocabulary: i32, turns: Vec<Vec<i32>>) -> Self {
        Script {
            turns: turns.into(),
            now: VecDeque::new(),
            scores: vec![0.0; vocabulary as usize],
            restarts: Vec::new(),
            fed: Vec::new(),
            tempt: false,
        }
    }

    fn show(&mut self) -> Result<&[f32]> {
        self.scores.fill(0.0);
        let token = self.now.pop_front().expect("the script ran out");
        if token != ANY {
            self.scores[token as usize] = 1e4;
        }
        if self.tempt {
            let forbidden = if self.restarts.len() == 1 {
                MUSIC + 9
            } else {
                3
            };
            self.scores[forbidden as usize] = 2e4;
        }
        Ok(&self.scores)
    }
}

impl Scores for Script {
    fn restart(&mut self, tokens: &[i32]) -> Result<&[f32]> {
        self.restarts.push(tokens.to_vec());
        self.now = self.turns.pop_front().expect("a turn too many").into();
        self.show()
    }

    fn next(&mut self, token: i32) -> Result<&[f32]> {
        self.fed.push(token);
        self.show()
    }
}

/// A byte-level tokenizer with the stages' special tokens and all 32768
/// music tokens, so that the driver can run without the released files.
fn tokenizer() -> &'static LmTokenizer {
    static BUILT: std::sync::OnceLock<LmTokenizer> = std::sync::OnceLock::new();
    BUILT.get_or_init(build_tokenizer)
}

fn build_tokenizer() -> LmTokenizer {
    let bytes: Vec<char> = {
        let plain = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
        let mut extra = 256;
        let map = (0..256u32).map(|b| {
            if plain(b) {
                return char::from_u32(b).unwrap();
            }
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        });
        map.collect()
    };
    let vocabulary: serde_json::Map<String, Value> = bytes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i.into()))
        .collect();
    let names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"].map(String::from);
    let names = names.into_iter().chain(["</think>".into()]);
    let names = names.chain((0..32768).map(|i| format!("<|{i:05}|>")));
    let added: Vec<Value> = names
        .enumerate()
        .map(|(i, name)| {
            serde_json::json!({"id": 256 + i, "content": name, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false,
        "trim_offsets": false, "use_regex": false});
    let file = serde_json::json!({"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": null, "pre_tokenizer": level.clone(),
        "post_processor": null, "decoder": level,
        "model": {"type": "BPE", "vocab": vocabulary, "merges": []}});
    let dir = std::env::temp_dir().join(format!(
        "ace-flash-tokenizer-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), file.to_string()).unwrap();
    let loaded = LmTokenizer::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    loaded
}

const MUSIC: i32 = 260;
const END: i32 = 258;

fn request() -> Request {
    Request {
        caption: "Folk".into(),
        lyrics: "[Verse]\nla".into(),
        duration_seconds: Some(1.0),
        ..Request::default()
    }
}

fn run(lm: &mut Script, request: &Request) -> (Result<super::stages::Song>, Vec<i32>, usize) {
    let (mut streamed, mut plans) = (Vec::new(), 0);
    let song = write(
        lm,
        tokenizer(),
        request,
        [Sampling::PLAN, Sampling::MUSIC],
        &mut |progress| {
            match progress {
                Progress::Plan(_) => plans += 1,
                Progress::Tokens(tokens) => streamed.extend_from_slice(tokens),
            }
            Ok(())
        },
    );
    (song, streamed, plans)
}

#[test]
fn writes_a_plan_then_music() {
    let t = tokenizer();
    let plan = "<think>\nduration: 1\nlanguage: en\n</think>";
    let music = vec![MUSIC + 5, MUSIC + 32767, MUSIC, MUSIC, END];
    let mut lm = Script::new(MUSIC + 32768, vec![t.encode(plan).unwrap(), music]);
    lm.tempt = true;
    let (song, streamed, plans) = run(&mut lm, &request());
    let song = song.unwrap();
    assert_eq!(song.tokens, [5, 32767, 0, 0]);
    assert!(song.ended && song.plan == plan);
    assert_eq!((streamed, plans), (song.tokens, 1));
    let prompt = request().prompt().unwrap();
    assert_eq!(t.decode(&lm.restarts[0]).unwrap(), prompt);
    assert_eq!(
        t.decode(&lm.restarts[1]).unwrap(),
        format!("{prompt}{plan}\n\n")
    );
}

#[test]
fn stops_at_the_length_and_never_feeds_the_last_token() {
    let t = tokenizer();
    let plan = t
        .encode("<think>\nduration: 1\nlanguage: en\n</think>")
        .unwrap();
    let music: Vec<i32> = (0..25).map(|i| MUSIC + i).collect();
    let mut lm = Script::new(MUSIC + 32768, vec![plan, music.clone()]);
    let (song, ..) = run(&mut lm, &request());
    let song = song.unwrap();
    assert!(!song.ended && song.tokens.len() == 25);
    assert_eq!(lm.fed[lm.fed.len() - 24..], music[..24]);
}

#[test]
fn bad_plans_are_drawn_again_and_wrong_fields_put_right() {
    let t = tokenizer();
    let encode = |s: &str| t.encode(s).unwrap();
    let turns = vec![
        encode("<think>\nnonsense\n</think>"),
        encode("<think>\nduration: 9\nlanguage: en\n</think>"),
        encode("language: en\n</think>"),
        vec![MUSIC, END],
    ];
    let mut lm = Script::new(MUSIC + 32768, turns);
    // `nonsense` lacks the given length, so the first turn is corrected too.
    lm.turns.insert(1, encode("no field either</think>"));
    let (song, ..) = run(&mut lm, &request());
    assert_eq!(
        song.unwrap().plan,
        "<think>\nduration: 1\nlanguage: en\n</think>"
    );
    let prompt = request().prompt().unwrap();
    assert_eq!(t.decode(&lm.restarts[2]).unwrap(), prompt);
    assert_eq!(
        t.decode(&lm.restarts[3]).unwrap(),
        format!("{prompt}<think>\nduration: 1\n")
    );
}

#[test]
fn gives_up_after_five_plans() {
    let bad = tokenizer().encode("<think>\nx\n</think>").unwrap();
    let mut lm = Script::new(MUSIC + 32768, vec![bad; 5]);
    let mut request = request();
    request.duration_seconds = None;
    assert!(run(&mut lm, &request).0.is_err());
    assert_eq!(lm.restarts.len(), 5);
}

#[test]
fn a_missing_language_is_reported_before_the_music() {
    let plan = tokenizer()
        .encode("<think>\nduration: 1\n</think>")
        .unwrap();
    let mut lm = Script::new(MUSIC + 32768, vec![plan]);
    let (song, _, plans) = run(&mut lm, &request());
    assert!(song.unwrap_err().to_string().contains("language"));
    assert_eq!((lm.restarts.len(), plans), (1, 0));
}

#[test]
fn a_stuck_run_is_cut_and_the_stage_restarted() {
    let t = tokenizer();
    let plan = t
        .encode("<think>\nduration: 1\nlanguage: en\n</think>")
        .unwrap();
    let mut stuck = vec![MUSIC + 1, MUSIC + 2];
    stuck.extend([MUSIC + 3; 16]);
    let after = vec![MUSIC + 4, END];
    let mut lm = Script::new(MUSIC + 32768, vec![plan.clone(), stuck, after]);
    let (song, streamed, _) = run(&mut lm, &request());
    assert_eq!(song.unwrap().tokens, [1, 2, 4]);
    assert_eq!(streamed, [1, 2, 4]);
    assert_eq!(lm.restarts[2].len(), lm.restarts[1].len() + 2);
    assert_eq!(
        lm.restarts[2][lm.restarts[1].len()..],
        [MUSIC + 1, MUSIC + 2]
    );

    let mut turns = vec![vec![MUSIC + 3; 16]; 5];
    turns[0] = plan;
    let mut lm = Script::new(MUSIC + 32768, turns);
    let (song, streamed, _) = run(&mut lm, &request());
    assert!(song.is_err() && streamed.is_empty());
    assert_eq!(lm.restarts.len(), 5);
}

/// A retry that drew with the same seed would fail the same way again.
#[test]
fn every_retry_draws_anew() {
    let plan = tokenizer()
        .encode("<think>\nduration: 1\nlanguage: en\n</think>")
        .unwrap();
    let after = |stuck: usize| {
        let mut turns = vec![vec![MUSIC + 3; 16]; stuck];
        turns.insert(0, plan.clone());
        turns.push(vec![ANY, ANY, ANY, END]);
        let mut lm = Script::new(MUSIC + 32768, turns);
        run(&mut lm, &request()).0.unwrap().tokens
    };
    let songs = [after(0), after(1), after(2), after(3)];
    for (i, song) in songs.iter().enumerate() {
        assert!(song.len() == 3 && !songs[..i].contains(song), "{songs:?}");
    }

    let think = tokenizer().encode("</think>").unwrap();
    let mut lm = Script::new(
        MUSIC + 32768,
        vec![[&[ANY, ANY, ANY], &think[..]].concat(); 5],
    );
    let mut request = request();
    request.duration_seconds = None;
    assert!(run(&mut lm, &request).0.is_err());
    let plans: Vec<&[i32]> = lm.fed.chunks(3).collect();
    assert_eq!(plans.len(), 5);
    for (i, plan) in plans.iter().enumerate() {
        assert!(!plans[..i].contains(plan), "{plans:?}");
    }
}

/// `TURBOSPARK_ACE_FLASH` and `TURBOSPARK_ACE_FLASH_REF`, as in
/// `turbospark-runtime`'s `ace_flash_lm` gate.
#[test]
#[ignore = "needs the released tokenizer and the reference text"]
fn released_tokenizer_encodes_as_upstream() {
    let env = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let t = LmTokenizer::load(&env("TURBOSPARK_ACE_FLASH").join("lm-mlx-4bit")).unwrap();
    let root = env("TURBOSPARK_ACE_FLASH_REF").join("lm");
    let read = |name: &str| std::fs::read_to_string(root.join(name)).unwrap();
    let manifest: Value = serde_json::from_str(&read("manifest.json")).unwrap();
    let request = Request {
        caption: manifest["request"]["caption"].as_str().unwrap().into(),
        lyrics: manifest["request"]["lyrics"].as_str().unwrap().into(),
        ..Request::default()
    };
    assert_eq!(request.prompt().unwrap(), read("prompt.txt"));
    let (plan, _) = request.read(&read("plan.txt")).unwrap();
    assert_eq!(plan, read("plan.txt"));
    let (_, ids) = super::fixtures::read_npy(&root.join("ids.npy"));
    let prefix = manifest["prefix_tokens"].as_u64().unwrap() as usize;
    let want: Vec<i32> = ids[..prefix].iter().map(|&id| id as i32).collect();
    let text = format!("{}{plan}\n\n", request.prompt().unwrap());
    assert_eq!(t.encode(&text).unwrap(), want);
    assert_eq!(t.decode(&want).unwrap(), text);
}
