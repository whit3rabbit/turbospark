use std::str::FromStr;

use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use super::{byte_level_char, TokenBound};

fn tokenizer(value: &Value) -> Tokenizer {
    Tokenizer::from_str(&value.to_string()).expect("test tokenizer parses")
}

/// A BPE whose single characters are `alphabet`, plus runs of `a` up to 8.
fn spec(alphabet: impl Iterator<Item = String>) -> Value {
    let mut vocab = Map::new();
    for piece in alphabet.chain(["aa", "aaaa", "aaaaaaaa"].map(String::from)) {
        let id = vocab.len();
        vocab.entry(piece).or_insert(json!(id));
    }
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": ["a a", "aa aa", "aaaa aaaa"],
        },
    })
}

fn byte_level() -> Value {
    let mut value = spec((0..=255).map(|b| byte_level_char(b).to_string()));
    value["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
    value
}

/// The Gemma and Llama 2 shape: spaces become a mark, other bytes fall back.
fn sentencepiece() -> Value {
    let pieces = ["<unk>".to_string(), "\u{2581}".to_string(), "a".to_string()];
    let mut value = spec(
        pieces
            .into_iter()
            .chain((0..=255u8).map(|b| format!("<{b:#04X}>"))),
    );
    value["model"]["byte_fallback"] = json!(true);
    value["model"]["fuse_unk"] = json!(true);
    value["model"]["unk_token"] = json!("<unk>");
    value["normalizer"] = json!({"type": "Sequence", "normalizers": [
        {"type": "Prepend", "prepend": "\u{2581}"},
        {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
    ]});
    value
}

fn added(content: &str, rstrip: bool) -> Value {
    json!([{"id": 9000, "content": content, "single_word": false, "lstrip": false,
            "rstrip": rstrip, "normalized": false, "special": true}])
}

fn hard_texts() -> Vec<String> {
    let mut texts = vec![String::new(), "hello world".into()];
    for piece in [
        "a",
        " ",
        "\n\t",
        "e\u{301}",
        // Decomposes to four characters that NFC folds back into one.
        "\u{3b1}\u{313}\u{300}\u{345}",
        "\u{1112}\u{1161}\u{11ab}",
        // Singletons whose NFC form is shorter: K, ohm, semicolon.
        "\u{212a}\u{2126}\u{37e}",
        "\u{4f60}\u{597d}",
        "\u{1f600}",
        "<|end|>    ",
        "x<|end|>y",
    ] {
        texts.push(piece.repeat(500));
    }
    texts
}

/// Never above the real count, and close to it when tokens are long.
#[test]
fn the_bound_never_exceeds_the_real_count() {
    let mut nfc = byte_level();
    nfc["normalizer"] = json!({"type": "NFC"});
    let mut added_token = byte_level();
    added_token["added_tokens"] = added("<|end|>", false);
    let mut stripping = byte_level();
    stripping["added_tokens"] = added("<|end|>", true);
    for (name, spec) in [
        ("byte level", byte_level()),
        ("nfc", nfc),
        ("added token", added_token),
        ("stripping added token", stripping),
        ("sentencepiece", sentencepiece()),
    ] {
        let tokenizer = tokenizer(&spec);
        let bound = TokenBound::of(&tokenizer).unwrap_or_else(|| panic!("{name} has a bound"));
        for text in hard_texts() {
            let real = tokenizer.encode(text.as_str(), false).unwrap().len();
            let floor = bound.min_tokens(&text);
            assert!(floor <= real, "{name}: {floor} > {real} for {text:.12}");
        }
        let long = "a".repeat(8000);
        assert!(bound.min_tokens(&long) >= 250, "{name}: a usable bound");
    }
}

/// Each of these can turn any amount of text into no tokens, or into one.
#[test]
fn a_pipeline_that_can_drop_text_has_no_bound() {
    let mut cases = Vec::new();
    for normalizer in [
        json!({"type": "Strip", "strip_left": true, "strip_right": true}),
        json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}),
        json!({"type": "Lowercase"}),
    ] {
        let mut value = byte_level();
        value["normalizer"] = normalizer;
        cases.push(value);
    }
    for splitter in [
        json!({"type": "WhitespaceSplit"}),
        json!({"type": "Split", "pattern": {"String": " "}, "behavior": "Removed", "invert": false}),
    ] {
        let mut value = byte_level();
        value["pre_tokenizer"] = splitter;
        cases.push(value);
    }
    let mut truncating = byte_level();
    truncating["truncation"] = json!({"direction": "Right", "max_length": 8,
        "strategy": "LongestFirst", "stride": 0});
    cases.push(truncating);
    for value in cases {
        assert!(TokenBound::of(&tokenizer(&value)).is_none(), "{value:.200}");
    }
}

/// A character outside the vocabulary is dropped by the model, so a prompt of
/// nothing else encodes to nothing however long it is.
#[test]
fn a_byte_missing_from_the_vocabulary_counts_for_nothing() {
    let mut value = byte_level();
    let missing = byte_level_char(b'z').to_string();
    value["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove(&missing);
    let tokenizer = tokenizer(&value);
    let bound = TokenBound::of(&tokenizer).expect("the rest still counts");
    let text = "z".repeat(5000);
    assert_eq!(tokenizer.encode(text.as_str(), false).unwrap().len(), 0);
    assert_eq!(bound.min_tokens(&text), 0);
    assert_eq!(bound.min_tokens(&"a".repeat(80)), 10);
}

/// The published vocabularies, when a directory of them is at hand:
/// `TURBOSPARK_TOKENIZER_CORPUS=<dir of */tokenizer.json>`.
#[test]
#[ignore = "needs a directory of real tokenizers"]
fn the_bound_holds_on_real_tokenizers() {
    let root = std::env::var("TURBOSPARK_TOKENIZER_CORPUS").expect("set the corpus directory");
    let source = include_str!("token_bound.rs");
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path().join("tokenizer.json");
        let Ok(tokenizer) = Tokenizer::from_file(&path) else {
            continue;
        };
        let Some(bound) = TokenBound::of(&tokenizer) else {
            println!("{}: no bound", path.display());
            continue;
        };
        for text in hard_texts().iter().map(String::as_str).chain([source]) {
            let real = tokenizer.encode(text, false).unwrap().len();
            let floor = bound.min_tokens(text);
            assert!(floor <= real, "{}: {floor} > {real}", path.display());
        }
        println!("{}: longest {}", path.display(), bound.longest);
    }
}
