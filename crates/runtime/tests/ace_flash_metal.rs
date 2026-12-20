#![cfg(target_os = "macos")]
//! ACE Music V1 Flash on Metal, against the reference arrays of the CPU
//! gates in `crates/audio/src/music/ace_flash/` and, at widths that fill
//! several tiles, against the CPU port itself. See the README there for the
//! measured numbers. Nothing here downloads.

use std::path::{Path, PathBuf};

use audio::music::ace_flash::decoder::{Block, ConvStack, Kernel2d, Snake, SpectrumStack, STRIDES};
use audio::music::ace_flash::prompt::{Condition, TextTokenizer};
use audio::music::ace_flash::tower::{HostScan, Scan};
use audio::music::ace_flash::{
    encode_text, Decoder, DecoderConfig, Dit, FlashConfig, Placement, Text,
};
use audio::music::ace_step15::transformer::Loader;
use audio::nn::Linear;
use model_io::safetensors::SafetensorsFile;
use turbospark_runtime::ace_flash::{load_decoder, placement, MetalStack};

/// The bounds of the CPU gates.
const DECODER_BOUND: f32 = 1e-5;
const DIT_BOUND: f32 = 5e-6;

fn testdata(folder: &str, name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata");
    root.join(folder).join(name)
}

fn values(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let end = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..end]).unwrap();
    assert!(header.contains("'fortran_order': False"), "{header}");
    let ints = header.contains("'<i4'");
    assert!(ints || header.contains("'<f4'"), "{header}");
    let words = bytes[end..].chunks_exact(4).map(|c| c.try_into().unwrap());
    words
        .map(|b| match ints {
            true => i32::from_le_bytes(b) as f32,
            false => f32::from_le_bytes(b),
        })
        .collect()
}

fn config(folder: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(testdata(folder, "config.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Max absolute difference over the reference peak.
fn peak_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    worst.fold(0.0f32, f32::max) / peak
}

fn below(what: &str, err: f32, bound: f32) {
    println!("ace_flash metal {what}: {err:e}");
    assert!(err < bound, "{what}: {err:e}");
}

/// Seeded values in `-scale..scale` (splitmix64).
fn noise(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    };
    (0..count).map(|_| next() * scale).collect()
}

#[test]
fn tiny_decoder_matches_mlx() {
    let folder = "ace_flash_decoder";
    let config = DecoderConfig::from_json(&config(folder)).unwrap();
    let file = SafetensorsFile::open(&testdata(folder, "weights.safetensors")).unwrap();
    let decoder = load_decoder(config, &file).unwrap();
    let host = Decoder::load(config, &file).unwrap();
    for case in ["one", "many"] {
        let latent = values(&testdata(folder, &format!("{case}_latent.npy")));
        let want = values(&testdata(folder, &format!("{case}_pcm.npy")));
        let got = decoder.decode(&latent).unwrap();
        below(
            &format!("decoder {case}"),
            peak_err(&got, &want),
            DECODER_BOUND,
        );
        // The device must really have run: it does not round like the host.
        assert!(got != host.decode(&latent).unwrap(), "{case}");
    }
}

#[test]
fn tiny_transformer_matches_upstream() {
    let folder = "ace_flash_dit";
    let file = SafetensorsFile::open(&testdata(folder, "weights.safetensors")).unwrap();
    let at = placement().unwrap();
    let compute = at.compute.clone().unwrap();
    let l = Loader::with_backend(&file, compute);
    let config = FlashConfig::from_json(&config(folder)).unwrap();
    let load = |name: &str| values(&testdata(folder, &format!("{name}.npy")));
    let ids = |name: &str| load(name).into_iter().map(|v| v as i32).collect::<Vec<_>>();
    let backends = ["mlx", "torch"].into_iter();
    let backends: Vec<_> = backends
        .filter(|b| testdata(folder, &format!("first_{b}.npy")).is_file())
        .collect();
    assert!(!backends.is_empty());
    let check = |stage: &str, got: &[f32]| {
        for backend in &backends {
            let err = peak_err(got, &load(&format!("{stage}_{backend}")));
            below(&format!("{stage} against {backend}"), err, DIT_BOUND);
        }
    };

    let caption = encode_text(&l, &config, &at, Text::Caption, &ids("caption_ids")).unwrap();
    check("caption", &caption);
    let lyric = encode_text(&l, &config, &at, Text::Lyrics, &ids("lyric_ids")).unwrap();
    check("lyric", &lyric);
    let dit = Dit::load(&l, config, &at).unwrap();
    let condition = dit.condition(&caption, &lyric).unwrap();
    let (tokens, noise, reference) = (ids("tokens"), load("noise"), load("reference"));
    let first = dit.window(&condition, &tokens[..12]).unwrap();
    for backend in &backends {
        let state = load(&format!("velocity_in_{backend}"));
        let velocity = dit.velocity(&first, &state, 0.75).unwrap();
        let err = peak_err(&velocity, &load(&format!("velocity_{backend}")));
        below(&format!("velocity against {backend}"), err, DIT_BOUND);
    }
    let latent = dit.sample(&first, &[], 0, &noise, 2, |_, _| Ok(()));
    check("first", &latent.unwrap());
    let next = dit.window(&condition, &tokens).unwrap();
    let latent = dit.sample(&next, &reference, 4, &noise, 2, |_, _| Ok(()));
    check("next", &latent.unwrap());
}

/// The checkpoint's head dimension (128), the shader's limit, and one below
/// a SIMD group, over enough rows for old state to have decayed away.
#[test]
fn recurrence_matches_the_host_at_full_width() {
    let at = placement().unwrap();
    for (seed, (rows, heads, dim)) in [(97, 16, 128), (33, 3, 256), (40, 3, 20)]
        .into_iter()
        .enumerate()
    {
        let draw = |part: u64, n: usize, scale| noise(seed as u64 * 10 + part, n, scale);
        let n = rows * heads * dim;
        let unit = (dim as f32).sqrt().recip();
        let (q, k, v) = (draw(1, n, unit), draw(2, n, 1.5 * unit), draw(3, n, 2.0));
        let half = |x: Vec<f32>| -> Vec<f32> { x.iter().map(|v| 0.5 + v / 2.0).collect() };
        let decay = half(draw(4, rows * heads, 0.95));
        let beta = half(draw(5, rows * heads, 0.95));
        let scan = Scan {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            rows,
            heads,
            dim,
        };
        let want = audio::music::ace_flash::tower::GatedDelta::scan(&HostScan, scan).unwrap();
        let got = at.scan.scan(scan).unwrap();
        below(
            &format!("recurrence dim {dim}"),
            peak_err(&got, &want),
            2e-6,
        );
    }
}

/// A seeded stack: `channels` are the shared block's input and output, then
/// each later block's output.
fn stack(channels: [usize; 2], outputs: &[usize], strides: &[(usize, usize)]) -> ConvStack {
    let seed = std::cell::Cell::new(100);
    let draw = |count: usize, scale: f32| {
        seed.set(seed.get() + 1);
        noise(seed.get(), count, scale)
    };
    let kernel = |output: usize, taps: (usize, usize), input: usize| {
        let fan = taps.0 * taps.1 * input;
        Kernel2d {
            weight: draw(output * fan, 2.0 / (fan as f32).sqrt()),
            output,
            input,
            taps,
        }
    };
    let block = |input: usize, output: usize, stride: (usize, usize), bins: usize| Block {
        stride,
        act: Snake {
            alpha: draw(bins, 2.0),
            inverse_beta: draw(bins, 0.5),
        },
        conv: kernel(output, (3, 3), input),
        conv_bias: draw(output, 0.1),
        up: kernel(
            output,
            ((2 * stride.0).max(3), (2 * stride.1).max(3)),
            output,
        ),
        projection: Linear {
            weight: draw(input * output, 1.0 / (input as f32).sqrt()),
            bias: None,
            input,
            output,
        },
        shortcut_bias: draw(output, 0.1),
    };
    let (mut input, mut bins) = (channels[1] / 2, 8);
    let pre = block(channels[0], channels[1], (1, 1), bins);
    let mut stream = Vec::new();
    for (&output, &stride) in outputs.iter().zip(strides) {
        stream.push(block(input, output, stride, bins));
        (input, bins) = (output, bins * stride.1);
    }
    ConvStack {
        pre,
        stream,
        output: kernel(2, (7, 7), input),
        output_bias: draw(2, 0.1),
    }
}

/// Wider than the fixtures, so kernels span several tiles both ways and
/// leave partial ones.
#[test]
fn convolutions_match_the_host_across_tiles() {
    let stack = stack([40, 80], &[36, 33, 5], &[(2, 4), (1, 4), (2, 2)]);
    let frames = 5;
    let x = noise(1, frames * 8 * 40, 1.0);
    let want = stack.spectrum(x.clone(), frames).unwrap();
    let got = MetalStack::new(&stack).unwrap();
    let got = got.spectrum(x, frames).unwrap();
    assert_eq!(got.len(), 2 * 4 * frames * 256 * 2);
    below("convolutions", peak_err(&got, &want), DECODER_BOUND);
}

/// The checkpoint's decoder shape (width 128) on seeded weights: the host
/// agrees on two frames, and a whole 128-frame chunk fits the device's
/// command buffer limits. Needs about 4 GB; run it in release.
#[test]
#[ignore = "full-size decoder shapes, several GB and release speed"]
fn full_width_decoder_chunk_runs() {
    let w = 128;
    let outputs = [8 * w, 4 * w, 4 * w, 4 * w, 2 * w, 2 * w, w];
    let stack = stack([8 * w, 16 * w], &outputs, &STRIDES);
    let device = MetalStack::new(&stack).unwrap();
    let x = noise(1, 128 * 8 * 8 * w, 1.0);
    let short = x[..2 * 8 * 8 * w].to_vec();
    let want = stack.spectrum(short.clone(), 2).unwrap();
    let got = device.spectrum(short, 2).unwrap();
    below("full width", peak_err(&got, &want), DECODER_BOUND);
    for _ in 0..3 {
        let started = std::time::Instant::now();
        let got = device.spectrum(x.clone(), 128).unwrap();
        assert_eq!(got.len(), 2 * 512 * 2048 * 2);
        println!("ace_flash metal 128-frame chunk: {:?}", started.elapsed());
    }
}

/// The released weights, against `--real` output of the two reference tools:
/// `TURBOSPARK_ACE_FLASH` is the weights root, `TURBOSPARK_ACE_FLASH_REF` a
/// folder holding `dit/` and `decoder/`. `TURBOSPARK_ACE_FLASH_DEVICE=cpu`
/// runs the host, which skips the long window.
///
/// The port has to be ten times closer to upstream's float32 result than
/// upstream's own shipped precision is.
#[test]
#[ignore = "needs the 6.6 GB checkpoint and recorded references"]
fn released_weights_match_upstream() {
    let path =
        |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
    let (root, reference) = (
        path("TURBOSPARK_ACE_FLASH"),
        path("TURBOSPARK_ACE_FLASH_REF"),
    );
    let cpu = std::env::var("TURBOSPARK_ACE_FLASH_DEVICE").is_ok_and(|v| v == "cpu");
    let json = |path: PathBuf| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let started = std::cell::Cell::new(std::time::Instant::now());
    let check = |what: &str, got: &[f32], want: &[f32], shipped: &[f32]| {
        let took = started.get().elapsed();
        let (err, scale) = (peak_err(got, want), peak_err(shipped, want));
        println!("ace_flash real {what}: {err:e}, upstream as shipped {scale:e}, {took:?}");
        assert!(err < scale / 10.0, "{what}: {err:e}");
        started.set(std::time::Instant::now());
    };

    let refs = reference.join("decoder");
    let load = |name: &str| values(&refs.join(format!("{name}.npy")));
    let config = DecoderConfig::from_json(&json(root.join("decoder/config.json"))).unwrap();
    let file = SafetensorsFile::open(&root.join("decoder/weights.safetensors")).unwrap();
    let decoder = match cpu {
        true => Decoder::load(config, &file).unwrap(),
        false => load_decoder(config, &file).unwrap(),
    };
    for case in if cpu { &["one"][..] } else { &["one", "many"] } {
        let got = decoder.decode(&load(&format!("{case}_latent"))).unwrap();
        let (want, half) = (
            load(&format!("{case}_pcm")),
            load(&format!("{case}_pcm_f16")),
        );
        check(&format!("decoder {case}"), &got, &want, &half);
    }
    drop(decoder);

    let refs = reference.join("dit");
    let load = |name: &str| values(&refs.join(format!("{name}.npy")));
    let check = |stage: &str, got: &[f32]| {
        let (want, shipped) = (format!("{stage}_mlx"), format!("{stage}_shipped"));
        check(stage, got, &load(&want), &load(&shipped));
    };
    let request = json(refs.join("request.json"));
    let text = |name: &str| request[name].as_str().unwrap().to_owned();
    let condition = Condition {
        caption: text("caption"),
        lyrics: text("lyrics"),
        duration_seconds: request["duration_seconds"].as_f64().unwrap(),
        bpm: request["bpm"].to_string(),
        time_signature: text("timesignature"),
        key_scale: text("keyscale"),
        vocal_language: text("vocal_language"),
    };
    let tokenizer = TextTokenizer::load(&root.join("dit/tokenizer")).unwrap();
    let ids = |name: &str| load(name).into_iter().map(|v| v as i32).collect::<Vec<_>>();
    let (caption, lyric) = tokenizer.encode(&condition).unwrap();
    assert_eq!(caption.ids, ids("caption_ids"));
    assert_eq!(lyric.ids, ids("lyric_ids"));

    let config = FlashConfig::from_json(&json(root.join("dit/config.json"))).unwrap();
    let file = SafetensorsFile::open(&root.join("dit/weights.safetensors")).unwrap();
    let at = match cpu {
        true => Placement::host(),
        false => placement().unwrap(),
    };
    let l = match &at.compute {
        Some(compute) => Loader::with_backend(&file, compute.clone()),
        None => Loader::cpu(&file),
    };
    let caption = encode_text(&l, &config, &at, Text::Caption, &caption.ids).unwrap();
    check("caption", &caption);
    let lyric = encode_text(&l, &config, &at, Text::Lyrics, &lyric.ids).unwrap();
    check("lyric", &lyric);
    let dit = Dit::load(&l, config, &at).unwrap();
    let condition = dit.condition(&caption, &lyric).unwrap();
    let (tokens, noise) = (ids("tokens"), load("noise"));
    let first = dit.window(&condition, &tokens[..256]).unwrap();
    // Both precisions see their own sampler state, so `velocity` also holds
    // the difference of half a step.
    let time = 1.0 - 0.5 / 16.0;
    let velocity = dit
        .velocity(&first, &load("velocity_in_mlx"), time)
        .unwrap();
    check("velocity", &velocity);
    let quiet = |_, _| Ok(());
    let latent = dit.sample(&first, &[], 0, &noise[..256 * 128], 16, quiet);
    check("first", &latent.unwrap());
    if !cpu {
        let next = dit.window(&condition, &tokens).unwrap();
        let latent = dit.sample(&next, &load("reference"), 16, &noise, 16, quiet);
        check("next", &latent.unwrap());
    }
}

#[test]
fn refuses_shapes_the_kernels_cannot_run() {
    let device = gpu::AceFlashDevice::new().unwrap();
    let x = vec![0.0; 2 * 257];
    let gate = vec![0.5; 2];
    // A head wider than the state registers.
    let wide = device.gdn_scan(&x, &x, &x, &gate, &gate, 2, 1, 257);
    assert!(wide.is_err());
    let short = device.gdn_scan(&x, &x, &x[1..], &gate, &gate, 2, 1, 257);
    assert!(short.is_err());
    assert!(device.gdn_scan(&[], &[], &[], &[], &[], 0, 1, 4).is_err());
}
