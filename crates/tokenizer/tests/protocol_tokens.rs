//! Lumine2's output protocol tokens survive `decode(_, skip_special = true)`
//! while every other special token is still dropped. The ChatML fixture is
//! copied and given the five tokens as special added tokens, the way the
//! real Lumine2 `tokenizer.json` declares them.

use std::path::PathBuf;

use turbospark_tokenizer::{MfDetokenizer, MfTokenizer};

const PROTOCOL: [&str; 5] = [
    "<|action_start|>",
    "<|action_end|>",
    "<|action_sep|>",
    "<|thought_start|>",
    "<|thought_end|>",
];

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer")
}

fn with_protocol_tokens(tag: &str) -> MfTokenizer {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-tokenizer-protocol-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create dir");
    for file in ["tokenizer_config.json", "chat_template.jinja"] {
        std::fs::copy(fixture_dir().join(file), dir.join(file)).expect("copy fixture");
    }
    let mut json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_dir().join("tokenizer.json")).unwrap(),
    )
    .unwrap();
    let added = json["added_tokens"].as_array_mut().expect("added_tokens");
    let next = added.iter().filter_map(|t| t["id"].as_u64()).max().unwrap() + 1;
    for (i, content) in PROTOCOL.iter().enumerate() {
        added.push(serde_json::json!({
            "id": next + i as u64, "content": content, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }));
    }
    std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
    MfTokenizer::load_from_dir(&dir).expect("load")
}

const REPLY: &str = "<|action_start|>0 0 0<|action_sep|><|action_sep|> W<|action_end|>";

#[test]
fn protocol_tokens_are_kept_and_framing_is_still_dropped() {
    let tok = with_protocol_tokens("kept");
    let mut ids = tok.encode(REPLY, false);
    let im_end = tok.token_to_id("<|im_end|>").expect("fixture has im_end");
    ids.push(im_end);
    assert_eq!(tok.decode(&ids, true), REPLY);
    // Not skipping still shows everything, framing included.
    assert_eq!(tok.decode(&ids, false), format!("{REPLY}<|im_end|>"));
}

#[test]
fn the_streaming_detokenizer_emits_the_markers() {
    let tok = with_protocol_tokens("stream");
    let mut detok = MfDetokenizer::new(&tok);
    let mut out = String::new();
    for id in tok.encode(REPLY, false) {
        out += &detok.push(id);
    }
    out += &detok.flush();
    assert_eq!(out, REPLY);
}

/// A vocabulary without the protocol tokens decodes exactly as before:
/// every special token, `<|im_end|>` included, is dropped.
#[test]
fn a_checkpoint_without_them_is_unchanged() {
    let tok = MfTokenizer::load_from_dir(&fixture_dir()).unwrap();
    let mut ids = tok.encode("hello", false);
    ids.push(tok.token_to_id("<|im_end|>").unwrap());
    assert_eq!(tok.decode(&ids, true), "hello");
}
