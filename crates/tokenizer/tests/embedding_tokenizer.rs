//! `load_for_embeddings` opens BERT tables and EmbeddingGemma's bare
//! `tokenizer.json`, which the chat loader refuses, and XLM-RoBERTa tables,
//! which it takes for Mistral. Both loaders encode whole texts.

use turbospark_tokenizer::MfTokenizer;

fn dir(tag: &str, cls: &str, sep: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ts-embed-tok-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let json = format!(
        r#"{{"version":"1.0",
        "truncation":{{"direction":"Right","max_length":4,"strategy":"LongestFirst","stride":0}},
        "padding":{{"strategy":{{"Fixed":9}},"direction":"Right","pad_to_multiple_of":null,
            "pad_id":0,"pad_type_id":0,"pad_token":"[PAD]"}},
        "added_tokens":[
            {{"id":1,"content":"{cls}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},
            {{"id":2,"content":"{sep}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],
        "normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},
        "post_processor":{{"type":"BertProcessing","sep":["{sep}",2],"cls":["{cls}",1]}},
        "decoder":null,"model":{{"type":"WordLevel","unk_token":"[PAD]",
        "vocab":{{"[PAD]":0,"{cls}":1,"{sep}":2,"fox":3}}}}}}"#
    );
    std::fs::write(d.join("tokenizer.json"), json).unwrap();
    d
}

#[test]
fn encoder_tables_open_and_count_the_whole_text() {
    for (tag, cls, sep) in [
        ("bert", "[CLS]", "[SEP]"),
        ("gemma", "<bos>", "<eos>"),
        ("xlmr", "<s>", "</s>"),
    ] {
        let d = dir(tag, cls, sep);
        assert_eq!(MfTokenizer::load_from_dir(&d).is_err(), tag != "xlmr");
        let t = MfTokenizer::load_for_embeddings(&d).unwrap();
        assert_eq!(t.encode(&"fox ".repeat(20), false), [3; 20], "{tag}");
        assert_eq!(t.encode("fox", true), [3], "{tag}: no BOS to add");
        assert!(t.stop_token_ids.is_empty(), "{tag}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}

/// simplescaling/s1.1-32B ships `truncation: {max_length: 20000}` in its
/// `tokenizer.json`. Honouring it drops the end of a long prompt, the last
/// user turn and the generation prompt included, with no error.
#[test]
fn a_chat_table_encodes_the_whole_text_too() {
    let src =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    let d = std::env::temp_dir().join(format!("ts-chat-truncation-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let mut table: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("tokenizer.json")).unwrap()).unwrap();
    table["truncation"] = serde_json::json!({
        "direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0});
    table["padding"] = serde_json::json!({
        "strategy": {"Fixed": 64}, "direction": "Right", "pad_to_multiple_of": null,
        "pad_id": 0, "pad_type_id": 0, "pad_token": "!"});
    std::fs::write(d.join("tokenizer.json"), table.to_string()).unwrap();
    std::fs::copy(
        src.join("tokenizer_config.json"),
        d.join("tokenizer_config.json"),
    )
    .unwrap();

    let limited = MfTokenizer::load_from_dir(&d).unwrap();
    let plain = MfTokenizer::load_from_dir(&src).unwrap();
    std::fs::remove_dir_all(&d).unwrap();
    let text = "hello there this is a long string";
    assert!(plain.encode(text, false).len() > 4);
    for text in [text, "hi"] {
        assert_eq!(limited.encode(text, false), plain.encode(text, false));
    }
}
