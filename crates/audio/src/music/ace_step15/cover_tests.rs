//! Restyle inputs: source preparation and its limits, the tiled source
//! encode, and where the strengths put the sampler. Fixtures come from
//! `tools/gen_ace_step15_cover_fixtures.py` (upstream's own functions);
//! the real-checkpoint tiled gate is ignored and needs
//! TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_COVER_TILED_REF.

use std::path::{Path, PathBuf};

use turbospark_model_io::safetensors::SafetensorsFile;

use super::dit::{cover_noise_start, cover_switch_step, renoise, turbo_schedule};
use super::source::{
    check_source, prepare_source, MAX_SOURCE_FRAMES, MIN_SOURCE_FRAMES, SOURCE_RATES,
};
use super::tests::{read_npy, rel_err};
use super::vae::{Moments, OobleckConfig, OobleckVae};

fn testdata(dir: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(dir)
        .join(name)
}

fn vae_at(config: &Path, weights: &Path) -> OobleckVae {
    let text = std::fs::read_to_string(config).unwrap();
    let config = OobleckConfig::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
    OobleckVae::load(config, &SafetensorsFile::open(weights).unwrap()).unwrap()
}

#[test]
fn source_preparation_matches_upstream() {
    for (tag, rate, channels) in [
        ("mono8k", 8_000, 1),
        ("three44k", 44_100, 3),
        ("stereo48k", 48_000, 2),
        ("stereo96k", 96_000, 2),
    ] {
        let file = |s: &str| testdata("ace_step15_cover", &format!("{tag}_{s}.npy"));
        let (_, pcm) = read_npy(&file("pcm"));
        let (shape, want) = read_npy(&file("prepared"));
        let (got, frames) = prepare_source(&pcm, rate, channels).unwrap();
        assert_eq!(frames, shape[1], "{tag}: frames");
        let e = rel_err(&got, &want);
        eprintln!("source {tag}: {e:.2e}");
        // Measured 1.02e-5 at 44.1 kHz: torchaudio rounds each phase offset
        // through f32 inside its f64 kernel, which the shared resampler does
        // not reproduce (kernel gap 4.7e-6, under half a 16-bit step).
        assert!(e <= 2e-5, "{tag}: {e:.2e}");
        // The clamp ran (the fixtures are louder than full scale).
        assert!(got.iter().all(|v| v.abs() <= 1.0), "{tag}: unclamped");
    }
    assert!(prepare_source(&[0.0, f32::NAN], 48_000, 2).is_err());
    assert!(prepare_source(&[0.0; 3], 48_000, 2).is_err());
    assert!(prepare_source(&[0.0; 2], 48_000, 0).is_err());
}

#[test]
fn source_limits_are_inclusive_and_measured_at_48k() {
    assert_eq!(MIN_SOURCE_FRAMES, 245_760);
    assert_eq!(MAX_SOURCE_FRAMES, 14_400_000);
    let ok = |values, rate, channels| check_source(values, rate, channels);
    assert_eq!(ok(MIN_SOURCE_FRAMES, 48_000, 1).unwrap(), MIN_SOURCE_FRAMES);
    assert!(ok(MIN_SOURCE_FRAMES - 1, 48_000, 1).is_err());
    assert_eq!(
        ok(2 * MAX_SOURCE_FRAMES, 48_000, 2).unwrap(),
        MAX_SOURCE_FRAMES
    );
    assert!(ok(2 * (MAX_SOURCE_FRAMES + 1), 48_000, 2).is_err());
    // 5.12 s at 8 kHz is 40,960 frames; the length that counts is the
    // resampled one.
    assert_eq!(ok(40_960, 8_000, 1).unwrap(), MIN_SOURCE_FRAMES);
    assert!(ok(40_959, 8_000, 1).is_err());
    assert!(ok(300 * 8_000 + 1, 8_000, 1).is_err());
    assert!(ok(480_000, *SOURCE_RATES.start() - 1, 1).is_err());
    assert!(ok(4_800_000, *SOURCE_RATES.end() + 1, 1).is_err());
    assert!(ok(480_000, 48_000, 0).is_err());
    assert!(ok(480_000 * 9, 48_000, 9).is_err());
    assert!(ok(480_000 * 8, 48_000, 8).is_ok());
    // Not a whole number of frames.
    assert!(ok(480_001, 48_000, 2).is_err());
}

fn check_moments(got: &Moments, dir: &Path, prefix: &str, tag: &str, tol: f32) {
    let file = |s: &str| dir.join(format!("{prefix}{s}.npy"));
    let (shape, mean) = read_npy(&file("mean"));
    assert_eq!(got.frames, shape[1], "{tag}: latent frames");
    let (_, std) = read_npy(&file("std"));
    let (_, noise) = read_npy(&file("noise"));
    let (_, sample) = read_npy(&file("sample"));
    let errors = [
        rel_err(&got.mean, &mean),
        rel_err(&got.std, &std),
        rel_err(&got.sample(&noise).unwrap(), &sample),
    ];
    eprintln!("tiled encode {tag}: mean, std, sample {errors:?}");
    assert!(errors.iter().all(|&e| e <= tol), "{tag}: {errors:?}");
}

#[test]
fn tiled_encode_matches_upstream() {
    let vae = vae_at(
        &testdata("ace_step15_vae", "tiny_config.json"),
        &testdata("ace_step15_vae", "tiny_weights.safetensors"),
    );
    let hop = vae.config().hop_length();
    let (chunk, overlap) = (10 * hop, 2 * hop);
    let dir = testdata("ace_step15_cover", "");
    // Window counts as upstream ran them; the "half" cases end 0.5 and 1.5
    // hops past a core, where the ties-to-even trim shows.
    for (tag, windows) in [
        ("short", 1),
        ("aligned", 6),
        ("half_even", 5),
        ("half_odd", 5),
    ] {
        let (shape, audio) = read_npy(&dir.join(format!("{tag}_audio.npy")));
        let mut seen = Vec::new();
        let got = vae
            .encode_tiled(&audio, shape[1], chunk, overlap, |i, total| {
                seen.push((i, total));
                true
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            seen,
            (0..windows).map(|i| (i, windows)).collect::<Vec<_>>(),
            "{tag}: windows"
        );
        check_moments(&got, &dir, &format!("{tag}_"), tag, 3e-5);
    }
    let (shape, audio) = read_npy(&dir.join("aligned_audio.npy"));
    let cancelled = vae
        .encode_tiled(&audio, shape[1], chunk, overlap, |i, _| i < 2)
        .unwrap();
    assert!(cancelled.is_none());
    for (c, o) in [
        (chunk + 1, overlap),
        (chunk, overlap + 1),
        (4 * hop, overlap),
    ] {
        assert!(
            vae.encode_tiled(&audio, shape[1], c, o, |_, _| true)
                .is_err(),
            "chunk {c} overlap {o}"
        );
    }
}

/// The real VAE over 33 s with upstream's 30 s windows and 2 s overlap.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_COVER_TILED_REF; CPU, minutes"]
fn real_tiled_encode_matches_upstream() {
    let dir = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_VAE").unwrap());
    let reference = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_COVER_TILED_REF").unwrap());
    let vae = vae_at(
        &dir.join("config.json"),
        &dir.join("diffusion_pytorch_model.safetensors"),
    );
    let (shape, audio) = read_npy(&reference.join("audio.npy"));
    let mut windows = 0;
    let got = vae
        .encode_tiled(&audio, shape[1], 30 * 48_000, 2 * 48_000, |_, _| {
            windows += 1;
            true
        })
        .unwrap()
        .unwrap();
    assert_eq!(windows, 2);
    // Measured 2.0e-5 on the means (std 6e-8). torch's own f32 encode of
    // the first window is 3.6e-5 from its f64 encode, same scale.
    check_moments(&got, &reference, "", "real", 5e-5);
}

#[test]
fn noise_strength_picks_the_nearest_timestep_and_moves_the_switch() {
    assert_eq!(cover_noise_start(3.0, 0.0), None);
    assert_eq!(cover_noise_start(3.0, f32::NAN), None);
    // 1 - 0.2 = 0.8 is nearest 0.8333 (index 3 of the shift-3 table).
    assert_eq!(cover_noise_start(3.0, 0.2), Some((3, 0.8333333333333334)));
    assert_eq!(cover_noise_start(3.0, 0.4), Some((5, 0.6428571428571429)));
    // Full strength enters at the last timestep, one step left.
    assert_eq!(cover_noise_start(3.0, 1.0), Some((7, 0.3)));
    // 1 - 0.0625 sits exactly between 1.0 and 0.875: the first wins, as
    // Python's min does.
    assert_eq!(cover_noise_start(1.0, 0.0625), Some((0, 1.0)));
    assert_eq!(cover_noise_start(1.0, 0.5), Some((4, 0.5)));

    // The switch step counts the steps that remain after the entry.
    let (start, _) = cover_noise_start(3.0, 0.2).unwrap();
    let left = turbo_schedule(3.0).len() - start;
    assert_eq!(left, 5);
    assert_eq!(cover_switch_step(left, 0.5), Some(2));
    assert_eq!(cover_switch_step(8, 0.5), Some(4));
    assert_eq!(cover_switch_step(8, 0.0), Some(0));
    assert_eq!(cover_switch_step(8, 1.0), None);

    // t * noise + (1 - t) * source.
    assert_eq!(renoise(&[4.0, 0.0], &[0.0, 4.0], 0.25), vec![3.0, 1.0]);
}
