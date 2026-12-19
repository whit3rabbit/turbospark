//! Diffusion transformer parity on tiny seeded weights.
//!
//! Fixtures in `testdata/ace_flash_dit/` come from
//! `tools/gen_ace_flash_dit_fixtures.py`, which runs upstream's own code in
//! float32 (MLX) or float64 (PyTorch). A result file is named after the
//! backend that wrote it. Tests never download.

use std::path::PathBuf;

use serde_json::{json, Value};
use turbospark_model_io::safetensors::SafetensorsFile;

use super::dit::{encode_text, Dit, FlashConfig, Text};
use super::fixtures::{self, peak_err, read_npy};
use super::tower::{GatedDelta, HostScan, Placement, Scan};
use crate::music::ace_step15::transformer::Loader;
use crate::Result;

/// Measured 3.2e-6 at worst; upstream's own backends are 4.0e-6 apart on
/// these weights (see the README).
const TINY_BOUND: f32 = 5e-6;

fn testdata(name: &str) -> PathBuf {
    fixtures::testdata("ace_flash_dit", name)
}

fn values(name: &str) -> Vec<f32> {
    read_npy(&testdata(&format!("{name}.npy"))).1
}

fn ids(name: &str) -> Vec<i32> {
    values(name).into_iter().map(|v| v as i32).collect()
}

fn config_json() -> Value {
    serde_json::from_str(&std::fs::read_to_string(testdata("config.json")).unwrap()).unwrap()
}

fn weights() -> SafetensorsFile {
    SafetensorsFile::open(&testdata("weights.safetensors")).unwrap()
}

/// The backends whose results are committed.
fn references() -> Vec<&'static str> {
    let all = ["mlx", "torch"];
    let found = all
        .into_iter()
        .filter(|b| testdata(&format!("first_{b}.npy")).is_file());
    let found: Vec<_> = found.collect();
    assert!(!found.is_empty(), "no reference results");
    found
}

fn check(stage: &str, got: &[f32]) {
    for backend in references() {
        let err = peak_err(got, &values(&format!("{stage}_{backend}")));
        println!("ace_flash dit {stage} against {backend}: {err:e}");
        assert!(err < TINY_BOUND, "{stage} against {backend}: {err:e}");
    }
}

#[test]
fn tiny_stages_match_upstream() {
    let file = weights();
    let l = Loader::cpu(&file);
    let at = Placement::host();
    let config = FlashConfig::from_json(&config_json()).unwrap();
    let caption = encode_text(&l, &config, &at, Text::Caption, &ids("caption_ids")).unwrap();
    check("caption", &caption);
    let lyric = encode_text(&l, &config, &at, Text::Lyrics, &ids("lyric_ids")).unwrap();
    check("lyric", &lyric);

    let dit = Dit::load(&l, config, &at).unwrap();
    let condition = dit.condition(&caption, &lyric).unwrap();
    let tokens = ids("tokens");
    let (noise, reference) = (values("noise"), values("reference"));
    let first = dit.window(&condition, &tokens[..12]).unwrap();
    for backend in references() {
        let state = values(&format!("velocity_in_{backend}"));
        let velocity = dit.velocity(&first, &state, 0.75).unwrap();
        let err = peak_err(&velocity, &values(&format!("velocity_{backend}")));
        println!("ace_flash dit velocity against {backend}: {err:e}");
        assert!(err < TINY_BOUND, "velocity against {backend}: {err:e}");
    }
    let mut calls = Vec::new();
    let latent = dit.sample(&first, &[], 0, &noise, 2, |at, of| {
        calls.push((at, of));
        Ok(())
    });
    check("first", &latent.unwrap());
    assert_eq!(calls, [(0, 4), (1, 4), (2, 4), (3, 4)]);

    let next = dit.window(&condition, &tokens).unwrap();
    let latent = dit.sample(&next, &reference, 4, &noise, 2, |_, _| Ok(()));
    let latent = latent.unwrap();
    check("next", &latent);
    // Five rows are held fixed, and the first resampled row is all old.
    assert!(latent[..6 * 128] == reference[..6 * 128]);
    assert!(latent[6 * 128..7 * 128] != reference[6 * 128..7 * 128]);
}

#[test]
fn refuses_bad_inputs_and_stops_on_request() {
    let file = weights();
    let l = Loader::cpu(&file);
    let at = Placement::host();
    let config = FlashConfig::from_json(&config_json()).unwrap();
    assert!(encode_text(&l, &config, &at, Text::Caption, &[]).is_err());
    assert!(encode_text(&l, &config, &at, Text::Caption, &[40]).is_err());
    assert!(encode_text(&l, &config, &at, Text::Caption, &[-1]).is_err());

    let dit = Dit::load(&l, config, &at).unwrap();
    assert!(dit.condition(&[], &[0.0; 16]).is_err());
    let condition = dit.condition(&[0.5; 16], &[0.5; 16]).unwrap();
    assert!(dit.window(&condition, &[]).is_err());
    assert!(dit.window(&condition, &[24]).is_err());
    assert!(dit.window(&condition, &[0; 769]).is_err());
    let window = dit.window(&condition, &[1, 2, 3]).unwrap();
    let noise = [0.1; 3 * 128];
    let run = |reference: &[f32], redo, noise: &[f32], steps| {
        dit.sample(&window, reference, redo, noise, steps, |_, _| Ok(()))
    };
    assert!(run(&[], 0, &noise, 1).is_ok());
    assert!(run(&[], 0, &noise, 0).is_err());
    assert!(run(&[], 1, &noise, 1).is_err());
    assert!(run(&[0.0; 3 * 128], 0, &noise, 1).is_err());
    assert!(run(&[], 0, &noise[1..], 1).is_err());
    let mut calls = 0;
    let stopped = dit.sample(&window, &[], 0, &noise, 4, |at, _| {
        calls += 1;
        if at == 3 {
            return Err(super::tower::bad("test", "stop"));
        }
        Ok(())
    });
    assert!(stopped.is_err());
    assert_eq!(calls, 4);
}

#[test]
fn refuses_configs_it_would_run_wrongly() {
    let reject = |path: &str, value: Value| {
        let mut config = config_json();
        *config.pointer_mut(path).unwrap_or_else(|| panic!("{path}")) = value;
        FlashConfig::from_json(&config).is_err()
    };
    assert!(reject("/patch_size", json!(2)));
    assert!(reject("/sampler/cfg_scale", json!(2.0)));
    assert!(reject("/sampler/shift", json!(0.0)));
    assert!(reject("/tower/num_key_value_heads", json!(3)));
    assert!(reject("/tower/linear_num_value_heads", json!(2)));
    assert!(reject("/tower/hidden_size", json!(0)));
    assert!(reject("/tower/rope_parameters", json!({})));
    let mut config = config_json();
    config["text_tower"]["full_attention_interval"] = json!(3);
    assert!(FlashConfig::from_json(&config).is_err());

    // Upstream refuses to render without the refiner; so does this.
    let mut config = config_json();
    config["tower"]["num_hidden_layers"] = json!(20);
    let config = FlashConfig::from_json(&config).unwrap();
    let file = weights();
    assert!(Dit::load(&Loader::cpu(&file), config, &Placement::host()).is_err());
}

/// The recurrence against its definition, one matrix product at a time.
#[test]
fn host_scan_follows_the_recurrence() -> Result<()> {
    let (rows, heads, dim) = (5, 2, 3);
    let wave = |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
    let n = rows * heads * dim;
    let (q, k, v) = (wave(n, 0.7), wave(n, 1.1), wave(n, 1.9));
    let decay: Vec<f32> = wave(rows * heads, 0.3)
        .iter()
        .map(|x| 0.6 + 0.3 * x)
        .collect();
    let beta: Vec<f32> = wave(rows * heads, 0.9)
        .iter()
        .map(|x| 0.5 + 0.4 * x)
        .collect();
    let got = HostScan.scan(Scan {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        rows,
        heads,
        dim,
    })?;
    for head in 0..heads {
        let mut s = vec![vec![0.0f64; dim]; dim];
        for row in 0..rows {
            let cell = row * heads + head;
            let at = |x: &[f32], i: usize| f64::from(x[cell * dim + i]);
            let (decay, beta) = (f64::from(decay[cell]), f64::from(beta[cell]));
            s.iter_mut().flatten().for_each(|x| *x *= decay);
            let read: Vec<f64> = (0..dim)
                .map(|i| (0..dim).map(|j| s[i][j] * at(&k, j)).sum())
                .collect();
            for i in 0..dim {
                for (j, cell) in s[i].iter_mut().enumerate() {
                    *cell += beta * (at(&v, i) - read[i]) * at(&k, j);
                }
                let y: f64 = (0..dim).map(|j| s[i][j] * at(&q, j)).sum();
                assert!((at(&got, i) - y).abs() < 1e-6, "row {row} head {head}");
            }
        }
    }
    Ok(())
}
