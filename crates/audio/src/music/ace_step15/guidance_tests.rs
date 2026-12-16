//! SFT and base sampling parity against upstream's `apg_forward` and
//! `generate_audio` schedule (`testdata/ace_step15_guidance/`, from
//! `tools/gen_ace_step15_guidance_fixtures.py`).

use std::path::Path;

use super::guidance::{apg, schedule, Guidance, Momentum};
use super::tests::{read_npy, rel_err};

fn fixtures() -> (std::path::PathBuf, serde_json::Value) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/ace_step15_guidance");
    let doc =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    (dir, doc)
}

#[test]
fn schedule_matches_torch_bits() {
    let (_, doc) = fixtures();
    for c in doc["schedules"].as_array().unwrap() {
        let steps = c["steps"].as_u64().unwrap() as usize;
        let shift = c["shift"].as_f64().unwrap() as f32;
        let want: Vec<u32> = c["bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got: Vec<u32> = schedule(steps, shift).iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{steps} steps at shift {shift}");
    }
}

/// Measured on M4 Max: worst 1.7e-7 relative over four cases of three to
/// five momentum steps each (f32 rounding of the norm). Dropping the
/// momentum, the norm cap or the projection each fails it by more than
/// 1e-2.
const APG_TOL: f32 = 1e-6;

#[test]
fn apg_matches_upstream_across_momentum_steps() {
    let (dir, doc) = fixtures();
    for c in doc["apg"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let (frames, channels) = (
            c["frames"].as_u64().unwrap() as usize,
            c["channels"].as_u64().unwrap() as usize,
        );
        let scale = c["scale"].as_f64().unwrap() as f32;
        let mut momentum = Momentum::default();
        for k in 0..c["steps"].as_u64().unwrap() {
            let read = |tag: &str| read_npy(&dir.join(format!("{name}_{k}_{tag}.npy"))).1;
            let (cond, uncond, want) = (read("cond"), read("uncond"), read("out"));
            let got = apg(&cond, &uncond, scale, &mut momentum, frames, channels).unwrap();
            let e = rel_err(&got, &want);
            eprintln!(
                "apg {name} step {k}: {e:.2e} (guidance moved it {:.2e})",
                rel_err(&cond, &want)
            );
            assert!(e <= APG_TOL, "{name} step {k}: relative error {e:.3e}");
        }
    }
}

#[test]
fn apg_refuses_mismatched_shapes() {
    let mut m = Momentum::default();
    assert!(apg(&[0.0; 6], &[0.0; 5], 7.0, &mut m, 3, 2).is_err());
    assert!(apg(&[], &[], 7.0, &mut m, 0, 2).is_err());
}

#[test]
fn guidance_checks_and_interval() {
    assert!(Guidance::default().check().is_ok());
    assert!(Guidance::default().is_active());
    let off = Guidance {
        scale: 1.0,
        ..Guidance::default()
    };
    assert!(off.check().is_ok() && !off.is_active());
    for bad in [
        Guidance {
            scale: 0.5,
            ..Guidance::default()
        },
        Guidance {
            scale: 15.5,
            ..Guidance::default()
        },
        Guidance {
            scale: f32::NAN,
            ..Guidance::default()
        },
        Guidance {
            start: 0.6,
            end: 0.4,
            ..Guidance::default()
        },
        Guidance {
            start: -0.1,
            ..Guidance::default()
        },
        Guidance {
            end: 1.1,
            ..Guidance::default()
        },
    ] {
        assert!(bad.check().is_err(), "{bad:?}");
    }
    let window = Guidance {
        start: 0.25,
        end: 0.75,
        ..Guidance::default()
    };
    assert!(window.applies(0.25) && window.applies(0.75) && window.applies(0.5));
    assert!(!window.applies(0.2) && !window.applies(0.8));
}
