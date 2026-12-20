//! Decoder parity against upstream's MLX decoder.
//!
//! Tiny fixtures in `testdata/ace_flash_decoder/` come from
//! `tools/gen_ace_flash_decoder_fixtures.py`: upstream's own code at f32 on
//! seeded weights in the checkpoint's layout. Tests never download.

use std::cell::RefCell;
use std::path::PathBuf;

use serde_json::{json, Value};
use turbospark_model_io::safetensors::SafetensorsFile;

use super::decoder::{Decoder, DecoderConfig};
use super::fixtures::{self, peak_err, read_npy};

/// Measured 2.7e-6 at worst (see the README).
const TINY_BOUND: f32 = 1e-5;

fn testdata(name: &str) -> PathBuf {
    fixtures::testdata("ace_flash_decoder", name)
}

fn config_json() -> Value {
    serde_json::from_str(&std::fs::read_to_string(testdata("config.json")).unwrap()).unwrap()
}

fn tiny() -> Decoder {
    let config = DecoderConfig::from_json(&config_json()).unwrap();
    let file = SafetensorsFile::open(&testdata("weights.safetensors")).unwrap();
    Decoder::load(config, &file).unwrap()
}

#[test]
fn tiny_decoder_matches_mlx() {
    let decoder = tiny();
    for case in ["one", "many"] {
        let (_, latent) = read_npy(&testdata(&format!("{case}_latent.npy")));
        let (shape, want) = read_npy(&testdata(&format!("{case}_pcm.npy")));
        let got = decoder.decode(&latent).unwrap();
        assert_eq!(shape, [got.len() / 2, 2]);
        let err = peak_err(&got, &want);
        println!("ace_flash decoder {case}: {err:e}");
        assert!(err < TINY_BOUND, "{case}: {err:e}");
    }
}

#[test]
fn decode_from_resumes_on_the_same_chunk_grid() {
    let decoder = tiny();
    let (_, latent) = read_npy(&testdata("many_latent.npy"));
    let whole = decoder.decode(&latent).unwrap();
    // Chunks cover latents 0..8, 6..14 and 9..17; the first ends (less the
    // one-frame margin) at 7, so a start there must skip it.
    for (start, pieces) in [(0, 3), (7 * 1920 - 1, 3), (7 * 1920, 2), (17 * 1920, 0)] {
        let got = RefCell::new((Vec::new(), 0));
        decoder
            .decode_from(&latent, start, |piece| {
                let mut got = got.borrow_mut();
                got.0.extend_from_slice(piece);
                got.1 += 1;
                Ok(())
            })
            .unwrap();
        let (pcm, count) = got.into_inner();
        assert_eq!(count, pieces, "start {start}");
        assert!(pcm == whole[2 * start..], "start {start}");
    }
    let past = decoder.decode_from(&latent, 17 * 1920 + 1, |_| Ok(()));
    assert!(past.is_err());
}

#[test]
fn refuses_bad_inputs_and_configs() {
    let decoder = tiny();
    assert!(decoder.decode(&[]).is_err());
    assert!(decoder.decode(&[0.0; 9]).is_err());
    let mut latent = vec![0.0; 16];
    latent[3] = f32::NAN;
    assert!(decoder.decode(&latent).is_err());

    for (field, value) in [
        ("fft_size", json!(2048)),
        ("hop_size", json!(0)),
        ("samples_per_latent", json!(1921)),
        ("chunk_overlap", json!(8)),
        ("chunk_frames", json!(0)),
        ("width", json!(null)),
    ] {
        let mut config = config_json();
        config[field] = value;
        assert!(DecoderConfig::from_json(&config).is_err(), "{field}");
    }
    // A width the weights do not have is a load error, not a panic.
    let mut config = config_json();
    config["width"] = json!(4);
    let config = DecoderConfig::from_json(&config).unwrap();
    let file = SafetensorsFile::open(&testdata("weights.safetensors")).unwrap();
    assert!(Decoder::load(config, &file).is_err());
}
