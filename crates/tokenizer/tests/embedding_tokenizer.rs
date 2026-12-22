//! `load_for_embeddings` opens BERT tables and EmbeddingGemma's bare
//! `tokenizer.json`, which the chat loader refuses, and XLM-RoBERTa tables,
//! which it takes for Mistral. It counts whole texts.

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
