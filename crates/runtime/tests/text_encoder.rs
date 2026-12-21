//! `TextEncoder` against the scalar `EncoderRunner` on the embeddings
//! crate's tiny checkpoints, plus its length rule and refusals.
#![cfg(target_os = "macos")]

mod common;

use std::path::{Path, PathBuf};

use common::TempDir;
use turbospark_runtime::encoder::TextEncoder;
use turbospark_runtime::{cosine_similarity, EncoderRunner};

/// A tiny checkpoint with a tokenizer whose word `tN` is id N. Its own
/// 6-token cut and fixed padding must both be ignored.
fn checkpoint(name: &str, cls: u32, sep: u32) -> TempDir {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../embeddings/testdata/bert")
        .join(name);
    let dir = TempDir::new("text-encoder");
    copy(&src, &dir);
    if src.join("1_Pooling").is_dir() {
        std::fs::create_dir(dir.join("1_Pooling")).unwrap();
        copy(&src.join("1_Pooling"), &dir.join("1_Pooling"));
    }
    let vocab: Vec<String> = (0..96).map(|i| format!(r#""t{i}":{i}"#)).collect();
    let json = format!(
        r#"{{"version":"1.0",
        "truncation":{{"direction":"Right","max_length":6,"strategy":"LongestFirst","stride":0}},
        "padding":{{"strategy":{{"Fixed":9}},"direction":"Right","pad_to_multiple_of":null,
            "pad_id":0,"pad_type_id":0,"pad_token":"t0"}},
        "added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},
        "post_processor":{{"type":"BertProcessing","sep":["t{sep}",{sep}],"cls":["t{cls}",{cls}]}},
        "decoder":null,"model":{{"type":"WordLevel","unk_token":"t4","vocab":{{{}}}}}}}"#,
        vocab.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), json).unwrap();
    dir
}

fn copy(from: &Path, to: &Path) {
    for f in std::fs::read_dir(from).unwrap().map(|f| f.unwrap()) {
        if f.file_type().unwrap().is_file() {
            std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
        }
    }
}

fn words(ids: &[u32]) -> String {
    let w: Vec<String> = ids.iter().map(|i| format!("t{i}")).collect();
    w.join(" ")
}

fn assert_same(got: &[f32], want: &[f32], label: &str) {
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(got.len(), want.len(), "{label}");
    assert!(worst < 5e-6, "{label}: worst difference {worst}");
}

#[test]
fn matches_the_reference_runner_and_cuts_at_the_model_limit() {
    // (checkpoint, cls, sep, the model's limit)
    for (name, cls, sep, limit) in [
        ("tiny_bert", 2, 3, 16),
        ("tiny_xlmr", 0, 2, 20),
        ("tiny_xlmr_mlx_bf16", 0, 2, 20),
    ] {
        let dir = checkpoint(name, cls, sep);
        let encoder = TextEncoder::open(&dir).unwrap();
        let reference = EncoderRunner::open(&dir).unwrap();
        assert_eq!(encoder.max_tokens(), limit, "{name}");
        let body: Vec<u32> = (0..60).map(|i| 5 + i * 7 % 90).collect();
        let texts = [words(&body[..3]), words(&body)];
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let got = encoder.encode_batch_text(&refs).unwrap();
        for (v, kept) in got.iter().zip([3, limit - 2]) {
            let mut ids = vec![cls];
            ids.extend_from_slice(&body[..kept]);
            ids.push(sep);
            let want = reference.encode_tokens(&ids, None).unwrap();
            assert_same(v, &want, &format!("{name}, {kept} words"));
        }
        assert!(cosine_similarity(&got[0], &got[1]) < 0.9999, "{name}");
    }
}

#[test]
fn a_plain_transformers_directory_is_read_as_cls() {
    let dir = checkpoint("tiny_bert", 2, 3);
    let want = TextEncoder::open(&dir).unwrap();
    let want = want.encode_batch_text(&["t7 t12"]).unwrap();
    std::fs::remove_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::remove_file(dir.join("modules.json")).unwrap();
    let got = TextEncoder::open(&dir).unwrap();
    assert_eq!(got.encode_batch_text(&["t7 t12"]).unwrap(), want);
}

#[test]
fn refuses_before_loading_weights() {
    let open = |f: &dyn Fn(&Path)| {
        let dir = checkpoint("tiny_bert", 2, 3);
        std::fs::write(dir.join("model.safetensors"), b"x").unwrap();
        f(&dir);
        TextEncoder::open(&dir).err().unwrap()
    };
    let edit = |dir: &Path, file: &str, from: &str, to: &str| {
        let s = std::fs::read_to_string(dir.join(file)).unwrap();
        let s: String = s.split_whitespace().collect();
        assert!(s.contains(from), "{file}: {s}");
        std::fs::write(dir.join(file), s.replace(from, to)).unwrap();
    };
    let e = open(&|d| std::fs::remove_file(d.join("tokenizer.json")).unwrap());
    assert!(e.contains("tokenizer.json is missing"), "{e}");
    let e = open(&|d| {
        edit(
            d,
            "config.json",
            r#""num_hidden_layers":2"#,
            r#""num_hidden_layers":99999999"#,
        )
    });
    assert!(e.contains("num_hidden_layers"), "{e}");
    let e = open(&|d| {
        std::fs::write(d.join("modules.json"), " ".repeat((1 << 20) + 1)).unwrap();
    });
    assert!(e.contains("byte limit"), "{e}");
    let e = open(&|d| {
        std::fs::write(
            d.join("1_Pooling/config.json"),
            r#"{"word_embedding_dimension":64,"pooling_mode_mean_tokens":true}"#,
        )
        .unwrap();
    });
    assert!(e.contains("not CLS"), "{e}");
}
