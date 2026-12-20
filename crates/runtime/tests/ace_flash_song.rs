//! One song from text to audio on Metal, with the released ACE Music V1
//! Flash weights: the language model writes a plan and music tokens, then
//! the transformer and the decoder render them window by window.
//!
//! `TURBOSPARK_ACE_FLASH` names the weights root and
//! `TURBOSPARK_ACE_FLASH_OUT` a folder outside the repository for
//! `song.wav`, `plan.txt` and `tokens.json`. With `tokens.json` already
//! there the language model is skipped, so that each half's peak memory can
//! be read on its own.
#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::time::Instant;

use audio::music::ace_flash::dit::window_noise;
use audio::music::ace_flash::plan::Request;
use audio::music::ace_flash::prompt::TextTokenizer;
use audio::music::ace_flash::stages::{write, LmTokenizer, Progress, Sampling};
use audio::music::ace_flash::timeline::{DEFAULT_REDO, SAMPLE_RATE};
use audio::music::ace_flash::{encode_text, DecoderConfig, Dit, FlashConfig, Text, Timeline};
use audio::music::ace_step15::transformer::Loader;
use model_io::safetensors::SafetensorsFile;
use turbospark_runtime::ace_flash::{load_decoder, placement};
use turbospark_runtime::ace_flash_lm::AceFlashLm;

fn request() -> Request {
    Request {
        caption: "Warm acoustic folk pop with fingerpicked guitar, soft brushed drums, upright \
                  bass and a close female vocal"
            .into(),
        lyrics: "[Verse]\nMorning light across the floor\nCoffee steam beside the door\n\n\
                 [Chorus]\nStay a little, stay with me\nLike the river finds the sea"
            .into(),
        duration_seconds: Some(30.0),
        language: Some("en".into()),
        seed: 11,
        ..Request::default()
    }
}

#[test]
#[ignore = "needs the released weights, writes a WAV"]
fn renders_a_song() {
    let env = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
    let (root, out) = (env("TURBOSPARK_ACE_FLASH"), env("TURBOSPARK_ACE_FLASH_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    let request = request();
    let saved = out.join("tokens.json");
    if !saved.exists() {
        let install = std::env::temp_dir().join(format!("ace-flash-song-{}", std::process::id()));
        let source = root.join("lm-mlx-4bit");
        let (arch, _) = turbospark_repack::write_ace_flash_lm_install(
            &source,
            &install,
            "ace-flash-lm",
            |_| {},
        )
        .unwrap();
        let tokenizer = LmTokenizer::load(&source).unwrap();
        let mut lm = AceFlashLm::open(&install, arch, None, 4096).unwrap();
        let started = Instant::now();
        let mut planned = started.elapsed();
        let song = write(
            &mut lm,
            &tokenizer,
            &request,
            [Sampling::PLAN, Sampling::MUSIC],
            &mut |progress| {
                if let Progress::Plan(condition) = progress {
                    planned = started.elapsed();
                    println!("plan in {planned:?}: {condition:?}");
                }
                Ok(())
            },
        )
        .unwrap();
        let took = (started.elapsed() - planned).as_secs_f64();
        println!(
            "depth {}: {} music tokens in {took:.2} s with their prompt, {:.1} tokens/s, ended {}",
            lm.depth(),
            song.tokens.len(),
            song.tokens.len() as f64 / took,
            song.ended
        );
        std::fs::write(out.join("plan.txt"), &song.plan).unwrap();
        std::fs::write(&saved, serde_json::to_string(&song.tokens).unwrap()).unwrap();
        std::fs::remove_dir_all(&install).unwrap();
        if std::env::var_os("TURBOSPARK_ACE_FLASH_LM_ONLY").is_some() {
            return;
        }
    }
    let text = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    let tokens: Vec<i32> = serde_json::from_str(&text("tokens.json")).unwrap();
    let (_, condition) = request.read(&text("plan.txt")).unwrap();

    let json = |name: &str| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let at = placement().unwrap();
    let config = FlashConfig::from_json(&json("dit/config.json")).unwrap();
    let file = SafetensorsFile::open(&root.join("dit/weights.safetensors")).unwrap();
    let l = Loader::with_backend(&file, at.compute.clone().unwrap());
    let ids = TextTokenizer::load(&root.join("dit/tokenizer")).unwrap();
    let (caption, lyrics) = ids.encode(&condition).unwrap();
    let caption = encode_text(&l, &config, &at, Text::Caption, &caption.ids).unwrap();
    let lyrics = encode_text(&l, &config, &at, Text::Lyrics, &lyrics.ids).unwrap();
    let dit = Dit::load(&l, config, &at).unwrap();
    let condition = dit.condition(&caption, &lyrics).unwrap();
    let config = DecoderConfig::from_json(&json("decoder/config.json")).unwrap();
    let file = SafetensorsFile::open(&root.join("decoder/weights.safetensors")).unwrap();
    let decoder = load_decoder(config, &file).unwrap();

    let noise = window_noise(request.seed);
    let mut timeline = Timeline::new(DEFAULT_REDO).unwrap();
    let mut pcm = Vec::new();
    while let Some(span) = timeline.next(tokens.len(), true) {
        let started = Instant::now();
        let window = dit
            .window(&condition, &tokens[span.start..span.end])
            .unwrap();
        let latent = dit
            .sample(
                &window,
                timeline.reference(&span),
                span.redo,
                &noise,
                16,
                |_, _| Ok(()),
            )
            .unwrap();
        let sampled = started.elapsed();
        let mut audio = Vec::new();
        decoder
            .decode_from(&latent, timeline.decode_from(&span), |part| {
                audio.extend_from_slice(part);
                Ok(())
            })
            .unwrap();
        println!(
            "frames {}..{}: transformer {sampled:?}, decoder {:?}",
            span.start,
            span.end,
            started.elapsed() - sampled
        );
        pcm.extend(timeline.accept(&span, &latent, audio).unwrap());
    }
    pcm.extend(timeline.finish());
    assert_eq!(pcm.len(), tokens.len() * 1920 * 2);
    assert!(pcm.iter().all(|v| v.is_finite()));
    let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len() as f32).sqrt();
    let peak = pcm.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("{} samples, peak {peak}, rms {rms}", pcm.len() / 2);
    assert!(rms > 1e-3, "silence");
    let wave = audio::Waveform {
        samples: pcm,
        sample_rate: SAMPLE_RATE,
        channels: 2,
    };
    std::fs::write(out.join("song.wav"), audio::wav::write_wav_i16(&wave)).unwrap();
}
