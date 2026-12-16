//! End-to-end text2music and restyle against
//! `tools/gen_ace_step15_e2e_reference.py`.
//! The unit tests run by default; the real run is ignored and needs
//! TURBOSPARK_ACE_STEP15_ROOT (checkpoint root, with
//! `silence_latent.safetensors` converted) and TURBOSPARK_ACE_STEP15_E2E_REF.

use std::path::PathBuf;

use super::pipeline::{gaussian, AceStep15, Source, Stage, Text2Music, SAMPLE_RATE};
use super::tests::{read_npy, rel_err};

#[test]
fn gaussian_is_deterministic_and_standard() {
    let a = gaussian(7, 100_001);
    assert_eq!(a, gaussian(7, 100_001));
    assert_ne!(a[..16], gaussian(8, 16)[..]);
    let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
    let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
    assert!(
        mean.abs() < 0.01 && (var - 1.0).abs() < 0.02,
        "mean {mean} var {var}"
    );
    assert!(a.iter().all(|v| v.is_finite()));
}

#[test]
fn frames_follow_upstream_sizing() {
    assert_eq!(AceStep15::frames_for(10.0), 250);
    assert_eq!(AceStep15::frames_for(30.0), 750);
    // int(duration * 48000) // 1920, floored, then max(128, ...).
    assert_eq!(AceStep15::frames_for(47.9), 1197);
    assert_eq!(AceStep15::frames_for(2.0), 128);
    assert_eq!(AceStep15::frames_for(600.0), 15_000);
}

/// One end-to-end run against a reference directory; `dcw` must match
/// how the reference was made (its request.json records it). The DiT comes
/// from TURBOSPARK_ACE_STEP15_DIT_DIR when set (the XL turbo gate), which
/// must be the generator's `--dit` folder.
fn run_e2e(refdir_var: &str, dcw: Option<super::dcw::Dcw>, wav: &str, tol: (f32, f32)) {
    let (latents_tol, audio_tol) = tol;
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refdir = PathBuf::from(std::env::var(refdir_var).unwrap());
    let req: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(refdir.join("request.json")).unwrap())
            .unwrap();
    let (_, noise) = read_npy(&refdir.join("noise.npy"));
    let dit = std::env::var_os("TURBOSPARK_ACE_STEP15_DIT_DIR").map(PathBuf::from);
    let mut model = AceStep15::load_with_parts(&root, None, dit.as_deref(), None, None).unwrap();
    let mut stages = Vec::new();
    let out = model
        .text2music(
            &Text2Music {
                caption: req["caption"].as_str().unwrap(),
                lyrics: req["lyrics"].as_str().unwrap(),
                language: req["language"].as_str().unwrap(),
                bpm: req["bpm"].as_u64().map(|b| b as u32),
                key_scale: req["key_scale"].as_str().unwrap(),
                time_signature: req["time_signature"].as_str().unwrap(),
                duration_seconds: req["duration"].as_f64().unwrap(),
                shift: req["shift"].as_f64().unwrap() as f32,
                steps: None,
                guidance: None,
                seed: 0,
                noise: Some(&noise),
                variation: None,
                repaint: None,
                codes: None,
                dcw,
                source: None,
            },
            |s| {
                stages.push(s);
                true
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(out.frames, req["frames"].as_u64().unwrap() as usize);
    assert_eq!(
        req["dcw"].as_bool().unwrap_or(false),
        dcw.is_some(),
        "reference DCW setting"
    );
    assert_eq!(stages.first(), Some(&Stage::Text));
    assert_eq!(stages.last(), Some(&Stage::Decode));
    let (_, want_latents) = read_npy(&refdir.join("latents.npy"));
    let (_, want_audio) = read_npy(&refdir.join("audio.npy"));
    let (le, ae) = (
        rel_err(&out.latents, &want_latents),
        rel_err(&out.audio, &want_audio),
    );
    eprintln!(
        "e2e cpu ({wav}): latents {le:.2e} audio {ae:.2e}; text {:.1} s, condition {:.1} s, sampling {:.1} s, decode {:.1} s",
        out.timings.text.as_secs_f64(),
        out.timings.condition.as_secs_f64(),
        out.timings.sampling.as_secs_f64(),
        out.timings.decode.as_secs_f64()
    );
    // Interleave and write for listening (not part of the gate).
    let mut interleaved = Vec::with_capacity(out.audio.len());
    for i in 0..out.samples {
        interleaved.push(out.audio[i]);
        interleaved.push(out.audio[out.samples + i]);
    }
    let wave = crate::waveform::Waveform::new(SAMPLE_RATE, 2, interleaved).unwrap();
    std::fs::write(refdir.join(wav), crate::wav::write_wav_f32(&wave)).unwrap();
    // Measured on M4 Max at 10 s (250 frames): latents 1.3e-5 with or
    // without DCW. The latent gap grows with length (5.8e-6 at 48 frames in
    // the DiT gate); the 2B bound keeps about 3x headroom. XL turbo has its
    // own bounds (`xl_tol`).
    assert!(le <= latents_tol, "latents: relative error {le:.3e}");
    assert!(
        ae <= audio_tol,
        "audio: relative error {ae:.3e} > {audio_tol:.1e}"
    );
}

/// The XL turbo bounds, (latents, audio), when TURBOSPARK_ACE_STEP15_DIT_DIR
/// holds an XL DiT; why they are wider is beside `XL_DCW_TOL` in
/// `crates/runtime/tests/ace_step15_metal.rs` and in the README.
fn xl_tol(dcw: bool) -> Option<(f32, f32)> {
    let dir = PathBuf::from(std::env::var_os("TURBOSPARK_ACE_STEP15_DIT_DIR")?);
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = super::AceConfig::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
    config
        .xl
        .then_some(if dcw { (4e-4, 2.5e-3) } else { (4e-5, 2e-4) })
}

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_E2E_REF; CPU, minutes"]
fn real_text2music_matches_reference() {
    // Audio measured 9.7e-6.
    let tol = xl_tol(false).unwrap_or((4e-5, 4e-5));
    run_e2e("TURBOSPARK_ACE_STEP15_E2E_REF", None, "rust_cpu.wav", tol);
}

/// Upstream's turbo default sampler (DCW double 0.05 / 0.02, haar),
/// reference from `gen_ace_step15_e2e_reference.py --dcw`.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_E2E_DCW_REF; CPU, minutes"]
fn real_text2music_dcw_matches_reference() {
    // Audio measured 1.06e-4. The decoder is 10x more sensitive at this
    // louder DCW operating point: a ~1e-4 latent perturbation moves the
    // diffusers decode by 1.1e-4 here against 1.1e-5 without DCW, so the
    // unchanged 1.3e-5 latent gap accounts for it. About 3x headroom.
    run_e2e(
        "TURBOSPARK_ACE_STEP15_E2E_DCW_REF",
        Some(super::dcw::Dcw::TURBO),
        "rust_cpu_dcw.wav",
        xl_tol(true).unwrap_or((4e-5, 3e-4)),
    );
}

/// Planner codes replayed into text2music against
/// `gen_ace_step15_e2e_reference.py --codes`: upstream's code decode and
/// detokenizer, the silence pad (`duration_only`: 52 codes give 260 hint
/// frames for 262 latent frames; `meta` fits exactly), the cover
/// instruction and every step on the hints (upstream's turbo file, DCW
/// on). Bounds are in `PLANNED_TOL`.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_PLANNED_REF; CPU, minutes"]
fn real_planned_codes_match_reference() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_PLANNED_REF").unwrap());
    let mut model = AceStep15::load(&root, None).unwrap();
    let mut worst = [0.0f32; 3];
    for case in ["meta", "duration_only"] {
        let dir = refs.join(case);
        let req: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).unwrap())
                .unwrap();
        let npy = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
        let noise = npy("noise");
        let codes = super::text_tests::read_i32(&dir.join("codes.npy"));
        let mut stages = Vec::new();
        let out = model
            .text2music(
                &Text2Music {
                    caption: req["caption"].as_str().unwrap(),
                    lyrics: req["lyrics"].as_str().unwrap(),
                    language: req["language"].as_str().unwrap(),
                    bpm: req["bpm"].as_u64().map(|b| b as u32),
                    key_scale: req["key_scale"].as_str().unwrap(),
                    time_signature: req["time_signature"].as_str().unwrap(),
                    duration_seconds: req["duration"].as_f64().unwrap(),
                    shift: req["shift"].as_f64().unwrap() as f32,
                    steps: None,
                    guidance: None,
                    seed: 0,
                    noise: Some(&noise),
                    variation: None,
                    repaint: None,
                    codes: Some(&codes),
                    dcw: Some(super::dcw::Dcw::TURBO),
                    source: None,
                },
                |s| {
                    stages.push(s);
                    true
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(out.frames, req["frames"].as_u64().unwrap() as usize);
        assert_eq!(stages.first(), Some(&Stage::Text));
        let errors = [
            rel_err(&out.cover_hints, &npy("hints")),
            rel_err(&out.latents, &npy("latents")),
            rel_err(&out.audio, &npy("audio")),
        ];
        eprintln!(
            "planned cpu {case}: hints, latents, audio {errors:?}; sampling {:.1} s",
            out.timings.sampling.as_secs_f64()
        );
        let mut interleaved = Vec::with_capacity(out.audio.len());
        for i in 0..out.samples {
            interleaved.push(out.audio[i]);
            interleaved.push(out.audio[out.samples + i]);
        }
        let wave = crate::waveform::Waveform::new(SAMPLE_RATE, 2, interleaved).unwrap();
        std::fs::write(dir.join("rust_cpu.wav"), crate::wav::write_wav_f32(&wave)).unwrap();
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    for (error, tol) in worst.iter().zip(PLANNED_TOL) {
        assert!(*error <= tol, "worst {worst:?} against {PLANNED_TOL:?}");
    }
}

/// Bounds for planned hints, latents and audio. Measured worst on CPU
/// (M4 Max): 1.5e-6, 6.2e-5, 3.6e-4, inside the restyle gate's range (the
/// same cover sampler); about 3x headroom. The text2music instruction in
/// place of the cover one moves latents 0.49; zeros in place of the
/// silence pad move `duration_only`'s
/// hints 1.0 and latents 0.55.
const PLANNED_TOL: [f32; 3] = [5e-6, 2e-4, 1.2e-3];

/// Bounds for source latents, cover hints, final latents and audio.
/// Measured worst on CPU and Metal: 1.3e-5, 1.0e-6, 1.7e-4, 9.4e-4. The
/// last two are far above text2music's because this sampler run amplifies:
/// upstream's own PyTorch moves its latents 1.3e-3 (and 9.7e-5 with the
/// noise strength) when its text states are jittered by 5e-6, the text
/// encoder gap. A wrong switch step, second caption or noise source gives
/// errors near 1.
const COVER_TOL: [f32; 4] = [4e-5, 4e-5, 5e-4, 3e-3];

/// Restyle against `gen_ace_step15_e2e_reference.py --cover`: replayed
/// posterior and diffusion noise, strength 0.5 without and with a noise
/// strength (upstream's turbo file, DCW on).
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_COVER_REF; CPU, minutes"]
fn real_restyle_matches_reference() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_COVER_REF").unwrap());
    let mut model = AceStep15::load(&root, None).unwrap();
    let mut worst = [0.0f32; 4];
    for case in ["s50_n00", "s50_n20"] {
        let dir = refs.join(case);
        let req: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).unwrap())
                .unwrap();
        let npy = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
        let (pcm, vae_noise, noise) = (npy("source"), npy("vae_noise"), npy("noise"));
        let mut stages = Vec::new();
        let out = model
            .text2music(
                &Text2Music {
                    caption: req["caption"].as_str().unwrap(),
                    lyrics: req["lyrics"].as_str().unwrap(),
                    language: req["language"].as_str().unwrap(),
                    bpm: req["bpm"].as_u64().map(|b| b as u32),
                    key_scale: req["key_scale"].as_str().unwrap(),
                    time_signature: req["time_signature"].as_str().unwrap(),
                    duration_seconds: 0.0,
                    shift: req["shift"].as_f64().unwrap() as f32,
                    steps: None,
                    guidance: None,
                    seed: 0,
                    noise: Some(&noise),
                    variation: None,
                    repaint: None,
                    codes: None,
                    dcw: Some(super::dcw::Dcw::TURBO),
                    source: Some(Source {
                        pcm: &pcm,
                        sample_rate: SAMPLE_RATE,
                        channels: 2,
                        cover_strength: req["cover_strength"].as_f64().unwrap() as f32,
                        noise_strength: req["cover_noise_strength"].as_f64().unwrap() as f32,
                        vae_noise: Some(&vae_noise),
                    }),
                },
                |s| {
                    stages.push(s);
                    true
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(out.frames, req["frames"].as_u64().unwrap() as usize);
        assert_eq!(stages.first(), Some(&Stage::Source { index: 0, total: 1 }));
        assert_eq!(stages.get(1), Some(&Stage::Text));
        let errors = [
            rel_err(&out.source_latents, &npy("source_latents")),
            rel_err(&out.cover_hints, &npy("cover_hints")),
            rel_err(&out.latents, &npy("latents")),
            rel_err(&out.audio, &npy("audio")),
        ];
        eprintln!(
            "restyle cpu {case}: source latents, hints, latents, audio {errors:?}; source {:.1} s, \
             sampling {:.1} s, decode {:.1} s",
            out.timings.source.as_secs_f64(),
            out.timings.sampling.as_secs_f64(),
            out.timings.decode.as_secs_f64()
        );
        let mut interleaved = Vec::with_capacity(out.audio.len());
        for i in 0..out.samples {
            interleaved.push(out.audio[i]);
            interleaved.push(out.audio[out.samples + i]);
        }
        let wave = crate::waveform::Waveform::new(SAMPLE_RATE, 2, interleaved).unwrap();
        std::fs::write(dir.join("rust_cpu.wav"), crate::wav::write_wav_f32(&wave)).unwrap();
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    for (error, tol) in worst.iter().zip(COVER_TOL) {
        assert!(*error <= tol, "worst {worst:?} against {COVER_TOL:?}");
    }
}

/// The step count of a `--dit` (SFT or base) reference; `None` for turbo.
fn guided_steps(req: &serde_json::Value) -> Option<usize> {
    req["guided"]["infer_steps"].as_u64().map(|s| s as usize)
}

/// The guidance of a `--dit` (SFT or base) reference; `None` for turbo.
fn guided(req: &serde_json::Value) -> Option<super::guidance::Guidance> {
    let g = req.get("guided").filter(|g| !g.is_null())?;
    Some(super::guidance::Guidance {
        scale: g["diffusion_guidance_scale"].as_f64().unwrap() as f32,
        start: g["cfg_interval_start"].as_f64().unwrap() as f32,
        end: g["cfg_interval_end"].as_f64().unwrap() as f32,
    })
}

/// Bounds for repaint source latents, final latents and audio, the restyle
/// gate's. Measured worst on CPU (M4 Max): 1.30e-5, 2.19e-4 (the extend,
/// x_s30), 6.09e-4.
/// Dropping the injection, the boundary blend or the splice moves latents
/// or audio by 0.1 or more.
const REPAINT_TOL: [f32; 3] = [4e-5, 5e-4, 3e-3];

/// Repaint and extend against `gen_ace_step15_e2e_reference.py --repaint`:
/// replayed posterior and diffusion noise, upstream's turbo file with DCW,
/// one region inside the source at strength 0.5, one extend at 0.3 (a
/// rounding tie in the crossfade), one region at 1.0 (no blend, no
/// injection, a hard splice). A `--dit` reference (TURBOSPARK_ACE_STEP15_DIT_DIR)
/// holds a region at 0.5 and one at 0.0 (injection on every step, the last
/// included) and is made with `--steps 2`, as the device gate explains.
/// Measured on CPU at 2 steps: latents 1.7e-4, audio 6.3e-4.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_REPAINT_REF; CPU, minutes"]
fn real_repaint_matches_reference() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_REPAINT_REF").unwrap());
    // A `--dit` reference (SFT or base) needs that DiT folder.
    let dit = std::env::var("TURBOSPARK_ACE_STEP15_DIT_DIR")
        .ok()
        .map(PathBuf::from);
    let mut model = AceStep15::load_with_parts(&root, None, dit.as_deref(), None, None).unwrap();
    let mut worst = [0.0f32; 3];
    for case in ["r_s50", "x_s30", "r_s100", "r_s00"] {
        let dir = refs.join(case);
        if !dir.is_dir() {
            continue;
        }
        let req: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).unwrap())
                .unwrap();
        let npy = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
        let (pcm, vae_noise, noise) = (npy("source"), npy("vae_noise"), npy("noise"));
        let repaint = super::repaint::Repaint {
            start_seconds: req["repaint_start"].as_f64().unwrap(),
            end_seconds: req["repaint_end"].as_f64().unwrap(),
            strength: req["repaint_strength"].as_f64().unwrap(),
        };
        let config = repaint.config();
        assert_eq!(
            (
                config.injection_ratio,
                config.crossfade_frames as u64,
                config.wav_crossfade_seconds
            ),
            (
                req["injection_ratio"].as_f64().unwrap(),
                req["crossfade_frames"].as_u64().unwrap(),
                req["wav_crossfade_seconds"].as_f64().unwrap()
            )
        );
        let frames = req["frames"].as_u64().unwrap() as usize;
        let region = repaint.latent_region(frames);
        assert_eq!(
            [region.0 as u64, region.1 as u64],
            [
                req["region"][0].as_u64().unwrap(),
                req["region"][1].as_u64().unwrap()
            ]
        );
        let out = model
            .text2music(
                &Text2Music {
                    caption: req["caption"].as_str().unwrap(),
                    lyrics: req["lyrics"].as_str().unwrap(),
                    language: req["language"].as_str().unwrap(),
                    bpm: req["bpm"].as_u64().map(|b| b as u32),
                    key_scale: req["key_scale"].as_str().unwrap(),
                    time_signature: req["time_signature"].as_str().unwrap(),
                    duration_seconds: 0.0,
                    shift: req["shift"].as_f64().unwrap() as f32,
                    steps: guided_steps(&req),
                    guidance: guided(&req),
                    seed: 0,
                    noise: Some(&noise),
                    variation: None,
                    dcw: req["dcw"]
                        .as_bool()
                        .unwrap_or(true)
                        .then_some(super::dcw::Dcw::TURBO),
                    source: Some(Source {
                        pcm: &pcm,
                        sample_rate: SAMPLE_RATE,
                        channels: 2,
                        cover_strength: 1.0,
                        noise_strength: 0.0,
                        vae_noise: Some(&vae_noise),
                    }),
                    repaint: Some(repaint),
                    codes: None,
                },
                |_| true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(out.frames, frames);
        assert!(out.cover_hints.is_empty());
        let errors = [
            rel_err(&out.source_latents, &npy("source_latents")),
            rel_err(&out.latents, &npy("latents")),
            rel_err(&out.audio, &npy("audio")),
        ];
        eprintln!(
            "repaint cpu {case}: source latents, latents, audio {errors:?}; source {:.1} s, \
             sampling {:.1} s, decode {:.1} s",
            out.timings.source.as_secs_f64(),
            out.timings.sampling.as_secs_f64(),
            out.timings.decode.as_secs_f64()
        );
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    for (error, tol) in worst.iter().zip(REPAINT_TOL) {
        assert!(*error <= tol, "worst {worst:?} against {REPAINT_TOL:?}");
    }
}

/// Upstream's retake mix (`retake_variance`): 0 keeps the noise, 1 is
/// the other draw, and the blend keeps unit variance.
#[test]
fn variation_follows_the_retake_formula() {
    use super::pipeline::vary;
    let base = gaussian(3, 200_000);
    let other = gaussian(4, 200_000);

    let mut kept = base.clone();
    vary(&mut kept, &other, 0.0);
    assert_eq!(kept, base);

    let mut swapped = base.clone();
    vary(&mut swapped, &other, 1.0);
    for (got, want) in swapped.iter().zip(&other) {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }

    // cos(pi/4) = sin(pi/4) = 0.70710677 in f32.
    let mut half = vec![1.0f32, -2.0];
    vary(&mut half, &[3.0, 0.5], 0.5);
    let w = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(half, vec![w * 1.0 + w * 3.0, w * -2.0 + w * 0.5]);

    let mut blend = base.clone();
    vary(&mut blend, &other, 0.3);
    let var = blend.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / blend.len() as f64;
    assert!((var - 1.0).abs() < 0.02, "variance {var}");
}
