//! Window, prompt and noise parity with upstream's pure-Python code
//! (`tools/gen_ace_flash_session_fixtures.py`).

use serde_json::Value;

use super::dit::{window_noise, LATENT_CHANNELS, WINDOW_FRAMES};
use super::fixtures::{peak_err, read_npy, testdata};
use super::prompt::Condition;
use super::timeline::{Timeline, SAMPLES_PER_FRAME};

fn session() -> Value {
    let path = testdata("ace_flash_session", "session.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn sizes(v: &Value) -> Vec<usize> {
    let cells = v.as_array().unwrap().iter();
    cells.map(|n| n.as_u64().unwrap() as usize).collect()
}

/// The generator's `audio`, interleaved.
fn audio(window: usize, samples: std::ops::Range<usize>) -> Vec<f32> {
    let pair = |i: usize| {
        [
            (i * 7 + window * 131) % 1021,
            (i * 11 + window * 257) % 1019,
        ]
    };
    let scaled = samples.flat_map(pair);
    scaled.map(|n| (n as f64 / 1024.0 - 0.5) as f32).collect()
}

#[test]
fn windows_and_crossfades_match_upstream() {
    for song in session()["songs"].as_array().unwrap() {
        let total = song["total"].as_u64().unwrap() as usize;
        let mut line = Timeline::new(song["redo"].as_u64().unwrap() as usize).unwrap();
        let (mut windows, mut pcm) = (Vec::new(), Vec::new());
        for available in sizes(&song["arrivals"]) {
            while let Some(span) = line.next(available, available == total) {
                let (number, frames) = (windows.len(), span.end - span.start);
                let locked = (span.overlap - span.redo) * LATENT_CHANNELS;
                let mut latent = vec![(number + 1) as f32; frames * LATENT_CHANNELS];
                latent[..locked].copy_from_slice(&line.reference(&span)[..locked]);
                let start = line.decode_from(&span);
                let decoded = audio(number, start..frames * SAMPLES_PER_FRAME);
                let piece = line.accept(&span, &latent, decoded).unwrap();
                windows.push(vec![
                    available,
                    span.start,
                    span.end,
                    span.overlap,
                    span.redo,
                    usize::from(span.last),
                    start,
                    piece.len() / 2,
                ]);
                pcm.extend(piece);
            }
        }
        pcm.extend(line.finish());
        let want: Vec<_> = song["windows"]
            .as_array()
            .unwrap()
            .iter()
            .map(sizes)
            .collect();
        assert_eq!(windows, want);
        assert_eq!(pcm.len(), 2 * total * SAMPLES_PER_FRAME);
        for pick in song["picks"].as_array().unwrap() {
            let at = pick[0].as_u64().unwrap() as usize;
            for side in 0..2 {
                let want = pick[1 + side].as_f64().unwrap() as f32;
                let got = pcm[2 * at + side];
                // linspace rounds its weights differently in NumPy.
                assert!((got - want).abs() < 2e-7, "sample {at}: {got} {want}");
            }
        }
    }
}

#[test]
fn timeline_refuses_stale_windows() {
    assert!(Timeline::new(15).is_err());
    let mut line = Timeline::new(16).unwrap();
    assert!(line.next(0, true).is_none());
    assert!(line.next(255, false).is_none());
    let span = line.next(256, false).unwrap();
    let latent = vec![0.0; 256 * LATENT_CHANNELS];
    let pcm = vec![0.0; 2 * 256 * SAMPLES_PER_FRAME];
    assert!(line.accept(&span, &latent[1..], pcm.clone()).is_err());
    assert!(line.accept(&span, &latent, pcm[2..].to_vec()).is_err());
    assert!(line.accept(&span, &latent, pcm.clone()).unwrap().is_empty());
    assert!(line.accept(&span, &latent, pcm).is_err());
}

#[test]
fn prompt_texts_match_upstream() {
    for case in session()["prompts"].as_array().unwrap() {
        let r = &case["request"];
        let text = |name: &str| match &r[name] {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        let condition = Condition {
            caption: text("caption"),
            lyrics: text("lyrics"),
            duration_seconds: r["duration_seconds"].as_f64().unwrap(),
            bpm: text("bpm"),
            time_signature: text("timesignature"),
            key_scale: text("keyscale"),
            vocal_language: text("vocal_language"),
        };
        assert_eq!(case["texts"][0], condition.caption_text().unwrap());
        assert_eq!(case["texts"][1], condition.lyric_text().unwrap());
    }
    let sung = Condition {
        lyrics: "la la".into(),
        ..Default::default()
    };
    assert!(sung.lyric_text().is_err(), "no language to fall back to");
    let endless = Condition {
        duration_seconds: f64::INFINITY,
        ..Default::default()
    };
    assert!(endless.caption_text().is_err());
}

#[test]
fn window_noise_matches_mlx() {
    let (_, want) = read_npy(&testdata("ace_flash_session", "noise.npy"));
    let noise = window_noise(session()["seed"].as_u64().unwrap());
    assert_eq!(noise.len(), WINDOW_FRAMES * LATENT_CHANNELS);
    let edge = 8 * LATENT_CHANNELS;
    let got = [&noise[..edge], &noise[noise.len() - edge..]].concat();
    let err = peak_err(&got, &want);
    println!("ace_flash noise: {err:e}");
    assert!(err < 5e-7, "{err:e}");
}
