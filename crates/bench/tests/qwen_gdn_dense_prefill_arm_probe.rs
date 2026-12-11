#![cfg(target_os = "macos")]
//! How far the batched chunked-prefill arm moves the logits away from the
//! per-token reference arm on a REAL dense Qwen GDN (`qwen3_5`) install, on
//! the two prompt kinds that arm used to refuse: an INT8-affine install
//! (the lossless form of a 6-bit MLX checkpoint, Lumine2) and an image
//! prompt (mRoPE triples through `rope_mrope_interleaved_rows`).
//!
//! The per-token arm is the byte-identical reference against sequential
//! prefill (`docs/BATCHED_PREFILL.md`). The batched arm is forced on
//! (`set_batched_gemv_prefill(true)`), so a refusal fails the probe by name
//! instead of silently measuring the per-token arm twice. Both arms prefill
//! in 128-token chunks, as the CLI and the server do, and the final
//! position's next-token distribution is compared: KL(reference || batched)
//! in nats over the full vocabulary, the worst logit difference, and top-1
//! and top-5 agreement, held to the dense family's 1e-3 nats mean bound.
//!
//! Text prompts are slices of `docs/*.md` at 64 to 3000 tokens. Image
//! prompts are one user turn per file in `TURBOSPARK_QWEN_GDN_DENSE_IMAGES`
//! (colon-separated paths), each spliced and walked the way the CLI does.
//! Not run by default (needs the install):
//!
//!   TURBOSPARK_QWEN_GDN_DENSE_INSTALL_DIR=~/.turbospark/models/text/lumine2-6bit.gturbo \
//!   TURBOSPARK_QWEN_GDN_DENSE_IMAGES=corridor.png:room.png \
//!     cargo test -p turbospark-bench --test qwen_gdn_dense_prefill_arm_probe --release \
//!     -- --ignored --nocapture

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use turbospark_bench::logit_compare;
use turbospark_bench::real_model::open_model_runner_with_context;
use turbospark_vision_io::{
    decode_image_file, preprocess, splice_and_walk, MropePositions, PreprocessParams,
    PreprocessedImage, VisionSpecialIds,
};

const CHUNK: usize = 128;
const LENGTHS: [usize; 6] = [64, 200, 500, 1000, 2000, 3000];
/// The dense family's mean KL bound in nats (`qwen38_prefill_arm_probe`).
const MEAN_KL_BOUND: f64 = 1e-3;

/// One prompt: its ids, and for an image prompt what `set_prompt_vision`
/// needs again after every `reset()` (which drops the injection map).
struct Prompt {
    label: String,
    ids: Vec<i32>,
    vision: Option<(PreprocessedImage, MropePositions)>,
}

fn prefill(
    runner: &mut RealForwardRunner,
    prompt: &Prompt,
    params: Option<&PreprocessParams>,
    vocab: usize,
) -> (Vec<f64>, f64) {
    runner.reset();
    // `reset()` keeps the injection map on purpose (a generation loop resets
    // between turns of one prompt), so a text prompt after an image one would
    // otherwise be blitted with that image's rows.
    runner.clear_prompt_vision();
    if let Some((image, positions)) = prompt.vision.as_ref() {
        let params = params.expect("an image prompt has preprocess params");
        let embedding = runner.encode_image(image, params).expect("the tower runs");
        runner
            .set_prompt_vision(
                std::slice::from_ref(&embedding),
                positions,
                prompt.ids.len(),
            )
            .expect("the map validates");
    }
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    let started = std::time::Instant::now();
    let mut offset = 0;
    while offset < prompt.ids.len() {
        let take = (prompt.ids.len() - offset).min(CHUNK);
        runner
            .prefill_chunk(&prompt.ids[offset..offset + take], offset, &mut logits)
            .expect("chunked prefill");
        offset += take;
    }
    let seconds = started.elapsed().as_secs_f64();
    (logits.iter().map(|v| v.to_f32() as f64).collect(), seconds)
}

#[test]
#[ignore = "needs a real qwen3_5 .gturbo install (TURBOSPARK_QWEN_GDN_DENSE_INSTALL_DIR)"]
fn batched_prefill_stays_within_the_distribution_bound() {
    let Some(dir) = std::env::var_os("TURBOSPARK_QWEN_GDN_DENSE_INSTALL_DIR") else {
        eprintln!("TURBOSPARK_QWEN_GDN_DENSE_INSTALL_DIR is not set; skipping");
        return;
    };
    for var in [
        "TURBOSPARK_BATCHED_GEMV",
        "TURBOSPARK_PREFILL_STEEL",
        "TURBOSPARK_PREFILL_ROWS_ATTN",
    ] {
        assert!(
            std::env::var_os(var).is_none(),
            "{var} is set; this probe chooses the arms itself"
        );
    }
    let dir = std::path::PathBuf::from(dir);
    let (mut runner, tokenizer) = open_model_runner_with_context(&dir, 16, 8192).expect("open");
    let vocab = runner.vocab_size();

    let docs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
    let mut text = String::new();
    let mut files: Vec<_> = std::fs::read_dir(&docs)
        .expect("docs dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    for f in files.iter().take(12) {
        text.push_str(&std::fs::read_to_string(f).unwrap_or_default());
        text.push_str("\n\n");
    }
    let corpus = tokenizer.encode(&text, false);
    assert!(corpus.len() >= *LENGTHS.last().unwrap(), "corpus too short");
    let mut prompts: Vec<Prompt> = LENGTHS
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let start = (i * 997) % (corpus.len() - n);
            Prompt {
                label: format!("text {n}"),
                ids: corpus[start..start + n].to_vec(),
                vision: None,
            }
        })
        .collect();

    let images: Vec<std::path::PathBuf> = std::env::var("TURBOSPARK_QWEN_GDN_DENSE_IMAGES")
        .ok()
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(Into::into)
                .collect()
        })
        .unwrap_or_default();
    let params = if images.is_empty() {
        None
    } else {
        assert!(
            runner.has_vision_tower(),
            "images given but the install has no tower"
        );
        let json = std::fs::read_to_string(runner.vision_dir().join("preprocessor_config.json"))
            .expect("preprocessor_config.json");
        Some(PreprocessParams::from_preprocessor_config_json(&json).expect("preprocess params"))
    };
    for path in &images {
        let params = params.as_ref().expect("set above");
        let vision = runner.vision_config();
        let special = VisionSpecialIds {
            vision_start: vision.vision_start_token_id as i32,
            image_pad: vision.image_token_id as i32,
        };
        let vision_end = vision.vision_end_token_id as i32;
        // One user turn around the image, rendered by hand from the
        // template's own pieces so the special ids are the config's.
        let piece = |s: &str| tokenizer.encode(s, false);
        let mut rendered = piece("<|im_start|>user\n");
        rendered.extend([special.vision_start, special.image_pad, vision_end]);
        rendered.extend(piece("What should the player press next?<|im_end|>\n"));
        rendered.extend(piece("<|im_start|>assistant\n"));
        let rgb = decode_image_file(path).expect("decode the image");
        let image = preprocess(&rgb, params).expect("preprocess the image");
        let spliced = splice_and_walk(&rendered, &[image.grid], special, params.merge_size)
            .expect("the walk places the image");
        prompts.push(Prompt {
            label: format!(
                "image {} ({} rows)",
                path.file_name().unwrap_or_default().to_string_lossy(),
                image.merged_tokens
            ),
            ids: spliced.ids,
            vision: Some((image, spliced.positions)),
        });
    }

    // The reference arm first, so nothing it does can see the batched
    // scratch (allocated on the batched arm's first micro-batch).
    runner.set_batched_gemv_prefill(false);
    let reference: Vec<(Vec<f64>, f64)> = prompts
        .iter()
        .map(|p| prefill(&mut runner, p, params.as_ref(), vocab))
        .collect();
    runner.set_batched_gemv_prefill(true);
    runner.set_prefill_steel(true);
    runner.set_prefill_rows_attention(true);
    let batched: Vec<(Vec<f64>, f64)> = prompts
        .iter()
        .map(|p| prefill(&mut runner, p, params.as_ref(), vocab))
        .collect();

    let mut text_kls = Vec::new();
    let mut image_kls = Vec::new();
    eprintln!(
        "prompt                          tokens   KL(ref||batched)   max|dlogit|   top1   top5   \
         ref s   batched s"
    );
    for ((p, (r, rs)), (b, bs)) in prompts.iter().zip(&reference).zip(&batched) {
        let c = logit_compare::compare(r, b);
        eprintln!(
            "{:<30} {:>7}   {:>16.3e}   {:>11.4}   {:>4}   {}/5   {:>6.2}   {:>9.2}",
            p.label,
            p.ids.len(),
            c.kl,
            c.max_abs_dlogit,
            c.top1_agree,
            c.top5_overlap,
            rs,
            bs
        );
        assert!(c.kl.is_finite(), "{}: non-finite KL", p.label);
        if p.vision.is_some() {
            image_kls.push(c.kl);
        } else {
            text_kls.push(c.kl);
        }
    }
    for (label, kls) in [("text", &text_kls), ("image", &image_kls)] {
        if kls.is_empty() {
            continue;
        }
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        eprintln!(
            "{label}: mean KL {mean:.3e} nats over {} prompts",
            kls.len()
        );
        assert!(
            mean < MEAN_KL_BOUND,
            "{label}: mean KL {mean} nats over the {MEAN_KL_BOUND} bound"
        );
    }
}
