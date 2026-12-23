//! Parity and regression tests for the VibeVoice family.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{DiffusionNoise, GenerateParams, Model};
use crate::SpeechError;

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/tts_vibevoice")
        .join(name)
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).expect("fixture json");
    serde_json::from_str(&text).expect("fixture json")
}

fn f32_vec(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("values")
        .iter()
        .map(|v| v.as_f64().expect("value") as f32)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Both gates are relative to the reference magnitude: the latents are
/// diffusion outputs divided by the seeded scaling factor and the
/// waveform peaks above unit amplitude on the tiny fixture. Measured
/// when the gates were frozen: latents 1.1e-6 relative worst case,
/// waveform 1.5e-6 (f32 accumulation order over the f16-mantissa
/// fixture weights), so the 2e-4 gates sit above with margin.
/// `VIBEVOICE_MEASURE=1` re-prints the measured diffs.
const LATENTS_RELATIVE_TOLERANCE: f32 = 2e-4;
const WAVEFORM_TOLERANCE: f32 = 2e-4;

fn assert_relative(got: &[f32], want: &[f32], relative: f32, what: &str) {
    let magnitude = want.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let gate = relative * magnitude;
    let diff = max_abs_diff(got, want);
    if std::env::var("VIBEVOICE_MEASURE").is_ok() {
        eprintln!(
            "{what}: diff {diff:e} magnitude {magnitude:e} relative {:.3e}",
            diff / magnitude
        );
    }
    assert!(diff <= gate, "{what} diff {diff} exceeds {gate}");
}

/// Replays the recorded reference `mx.random.normal` draws in order.
struct RecordedNoise {
    draws: Vec<Vec<f32>>,
    cursor: usize,
}

impl RecordedNoise {
    fn new(draws: &[Value]) -> Self {
        Self {
            draws: draws.iter().map(|draw| f32_vec(&draw["values"])).collect(),
            cursor: 0,
        }
    }
}

impl DiffusionNoise for RecordedNoise {
    fn normal(&mut self, rows: usize, cols: usize) -> Vec<f32> {
        let draw = self
            .draws
            .get(self.cursor)
            .unwrap_or_else(|| panic!("draw {} missing", self.cursor))
            .clone();
        self.cursor += 1;
        assert_eq!(draw.len(), rows * cols, "draw {} shape", self.cursor - 1);
        draw
    }
}

fn prompt_of(traces: &Value) -> Vec<i32> {
    f32_vec(&traces["prompt_ids"])
        .iter()
        .map(|v| *v as i32)
        .collect()
}

fn params_of(traces: &Value) -> GenerateParams {
    GenerateParams {
        cfg_scale: traces["cfg_scale"].as_f64().expect("cfg") as f32,
        max_tokens: traces["max_tokens"].as_u64().expect("max") as usize,
        ddpm_steps: None,
    }
}

/// V1: zero DDPM steps would return the initial Gaussian as the latent.
#[test]
fn zero_ddpm_steps_is_rejected() {
    let traces = read_json(&testdata("generate/traces.json"));
    let prompt = prompt_of(&traces);
    let mut m = Model::open(&testdata("generate")).expect("vibevoice model loads");
    let params = GenerateParams {
        ddpm_steps: Some(0),
        ..GenerateParams::default()
    };
    let mut noise = RecordedNoise::new(&[]);
    let error = m.generate(&prompt, &params, &mut noise).unwrap_err();
    assert!(matches!(error, SpeechError::Input { .. }), "{error}");
}

/// V2: the full-budget greedy run matches the reference latents and
/// waveform end to end (three text windows, eight diffusion samples,
/// the classifier never firing).
#[test]
fn greedy_generation_matches_the_reference_latents_and_waveform() {
    let traces = read_json(&testdata("generate/traces.json"));
    let prompt = prompt_of(&traces);
    let mut m = Model::open(&testdata("generate")).expect("vibevoice model loads");
    let params = params_of(&traces);
    let mut noise = RecordedNoise::new(traces["draws"].as_array().expect("draws"));
    let got = m
        .generate(&prompt, &params, &mut noise)
        .expect("generate runs");
    assert_eq!(
        got.latent_frames,
        traces["latent_frames"].as_u64().expect("frames") as usize
    );
    assert_eq!(
        got.token_count,
        traces["token_count"].as_u64().expect("tokens") as usize
    );
    assert_relative(
        &got.latents,
        &f32_vec(&traces["latents"]),
        LATENTS_RELATIVE_TOLERANCE,
        "latents",
    );
    assert_relative(
        &got.samples,
        &f32_vec(&traces["waveform"]),
        WAVEFORM_TOLERANCE,
        "waveform",
    );
}

/// V3: the engineered classifier ends the run after the first latent.
#[test]
fn engineered_eos_ends_after_the_first_latent() {
    let traces = read_json(&testdata("stop/traces.json"));
    let prompt = prompt_of(&traces);
    let mut m = Model::open(&testdata("stop")).expect("vibevoice model loads");
    let params = params_of(&traces);
    let mut noise = RecordedNoise::new(traces["draws"].as_array().expect("draws"));
    let got = m
        .generate(&prompt, &params, &mut noise)
        .expect("generate runs");
    assert_eq!(
        got.latent_frames,
        traces["latent_frames"].as_u64().expect("frames") as usize
    );
    assert_relative(
        &got.latents,
        &f32_vec(&traces["latents"]),
        LATENTS_RELATIVE_TOLERANCE,
        "latents",
    );
    assert_relative(
        &got.samples,
        &f32_vec(&traces["waveform"]),
        WAVEFORM_TOLERANCE,
        "waveform",
    );
}

/// V4: generation from a loaded voice cache matches the reference run
/// that starts from the same caches (both 4D and 3D storage paths ride
/// the fixture; see the voice_kv unit test for the 3D normalizer).
#[test]
fn voice_conditioned_generation_matches_the_reference() {
    let traces = read_json(&testdata("voice/traces.json"));
    let prompt = prompt_of(&traces);
    let mut m = Model::open(&testdata("voice")).expect("vibevoice model loads");
    m.load_voice(&testdata("voice/voices/myvoice.safetensors"))
        .expect("voice cache loads");
    let params = params_of(&traces);
    let mut noise = RecordedNoise::new(traces["draws"].as_array().expect("draws"));
    let got = m
        .generate(&prompt, &params, &mut noise)
        .expect("generate runs");
    assert_eq!(
        got.latent_frames,
        traces["latent_frames"].as_u64().expect("frames") as usize
    );
    assert_relative(
        &got.latents,
        &f32_vec(&traces["latents"]),
        LATENTS_RELATIVE_TOLERANCE,
        "latents",
    );
    assert_relative(
        &got.samples,
        &f32_vec(&traces["waveform"]),
        WAVEFORM_TOLERANCE,
        "waveform",
    );
}

/// V5: the config parser resolves the documented defaults.
#[test]
fn config_defaults_match_the_reference_dataclasses() {
    let value: Value =
        serde_json::from_str(&std::fs::read_to_string(testdata("generate/config.json")).unwrap())
            .unwrap();
    let config = super::ModelConfig::from_json(&value).expect("config parses");
    assert_eq!(config.sample_rate, 8000);
    assert_eq!(config.acoustic_vae_dim, 8);
    assert_eq!(config.tts_backbone_num_hidden_layers, 1);
    // decoder_ratios/depths absent: the encoder values fall back, the
    // depths reversed.
    assert_eq!(config.acoustic_tokenizer.ratios, vec![2, 2]);
    assert_eq!(config.acoustic_tokenizer.depths, vec![2, 2]);
    assert_eq!(config.acoustic_tokenizer.channels, 1);
    assert!(config.acoustic_tokenizer.conv_bias);
    assert_eq!(config.diffusion_head.prediction_type, "v_prediction");
    assert_eq!(config.diffusion_head.ddpm_num_steps, 20);
    assert_eq!(config.diffusion_head.ddpm_num_inference_steps, 4);
    assert_eq!(config.diffusion_head.ddpm_beta_schedule, "cosine");
    // The split: 2 total layers, 1 upper.
    assert_eq!(config.decoder.num_hidden_layers, 2);
    assert_eq!(config.decoder.head_dim, 4);
}

/// V6: the documented empty-text refusal path (no tts state builds, so
/// the reference breaks out of the loop with no audio).
#[test]
fn empty_prompt_produces_no_audio() {
    let mut m = Model::open(&testdata("generate")).expect("vibevoice model loads");
    let params = GenerateParams::default();
    let mut noise = RecordedNoise::new(&[]);
    let got = m.generate(&[], &params, &mut noise).expect("generate runs");
    assert_eq!(got.latent_frames, 0);
    assert!(got.samples.is_empty());
}

/// V7: the batch-free 3D (rows, kv, d) voice-key normalizer rotates to
/// head-major; the fixture's 4D files cover the identity branch.
#[test]
fn voice_kv_normalizes_both_storage_orders() {
    use super::voice_kv;
    // 3D (rows=2, kv=2, dim=1): row-major [r0k0, r0k1, r1k0, r1k1].
    let got = voice_kv("k", &[2, 2, 1], vec![1.0, 2.0, 3.0, 4.0], 2, 1).expect("3d");
    assert_eq!(got, (2, vec![1.0, 3.0, 2.0, 4.0]));
    // 4D Swift-style (1, kv=2, rows=2, dim=1) is already head-major.
    let got = voice_kv("k", &[1, 2, 2, 1], vec![1.0, 3.0, 2.0, 4.0], 2, 1).expect("4d");
    assert_eq!(got, (2, vec![1.0, 3.0, 2.0, 4.0]));
    assert!(voice_kv("k", &[2, 2, 2, 1], vec![0.0; 8], 2, 1).is_err());
}

/// The ddpm step counts come from the checkpoint config.json. Zero
/// training steps indexes an empty schedule, a huge count is an
/// allocation bomb, and zero (or more than the training steps)
/// inference steps would return the initial noise or a degenerate grid.
/// Each must fail at parse time as BadConfig.
#[test]
fn ddpm_step_counts_out_of_range_are_refused() {
    let base: Value = serde_json::from_str(
        &std::fs::read_to_string(testdata("generate/config.json")).expect("fixture"),
    )
    .expect("fixture json");
    assert!(super::ModelConfig::from_json(&base).is_ok());
    let cases: [(&str, u64); 4] = [
        ("ddpm_num_steps", 0),
        ("ddpm_num_steps", 1 << 40),
        ("ddpm_num_inference_steps", 0),
        // The fixture trains 20 steps.
        ("ddpm_num_inference_steps", 21),
    ];
    for (field, bad) in cases {
        let mut value = base.clone();
        value["diffusion_head_config"][field] = Value::from(bad);
        match super::ModelConfig::from_json(&value) {
            Err(SpeechError::BadConfig { .. }) => {}
            Err(other) => panic!("{field}={bad}: expected BadConfig, got {other:?}"),
            Ok(_) => panic!("{field}={bad}: accepted"),
        }
    }
}

/// Writes a safetensors file of f32 tensors.
fn write_voice(path: &Path, tensors: &[(&str, Vec<usize>, &[f32])]) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, values) in tensors {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(path, file).expect("voice file writes");
}

/// The state of a voiceless run as a voice cache.
#[derive(Clone, Default)]
struct RunState {
    lm: crate::lm::KvCache,
    tts: crate::lm::KvCache,
    neg: crate::lm::KvCache,
    tts_hidden: Vec<f32>,
    neg_hidden: Vec<f32>,
}

impl RunState {
    fn text(&mut self, m: &mut Model, ids: &[i32]) {
        use crate::lm::Input;
        let c = &m.config.decoder;
        let (vocab, hidden) = (c.vocab_size, c.hidden_size);
        let embeds = crate::lm::engine::lookup_embeddings(
            m.language_model.embed_table(),
            vocab,
            hidden,
            ids,
        )
        .unwrap();
        let mut lm = vec![std::mem::take(&mut self.lm)];
        let mut tts_in = m
            .language_model
            .forward_hidden(Input::Embeddings(&embeds), Some(&mut lm))
            .unwrap();
        self.lm = lm.remove(0);
        let text_type = m.type_embed(1, ids.len()).unwrap();
        for (value, add) in tts_in.iter_mut().zip(&text_type) {
            *value += add;
        }
        Self::upper(m, &mut self.tts, &mut self.tts_hidden, &tts_in);
        if self.neg_hidden.is_empty() {
            Self::upper(m, &mut self.neg, &mut self.neg_hidden, &text_type);
        }
    }

    fn latent(&mut self, m: &mut Model, cfg_scale: f32, noise: &mut RecordedNoise) {
        let hidden = m.config.decoder.hidden_size;
        let condition = self.tts_hidden[self.tts_hidden.len() - hidden..].to_vec();
        let neg = self.neg_hidden[self.neg_hidden.len() - hidden..].to_vec();
        let latent = m
            .sample_speech_tokens(&condition, &neg, cfg_scale, None, noise)
            .unwrap();
        let mut tts_in = m.acoustic_connector.forward(&latent, 1);
        for (value, add) in tts_in.iter_mut().zip(m.type_embed(0, 1).unwrap()) {
            *value += add;
        }
        Self::upper(m, &mut self.tts, &mut self.tts_hidden, &tts_in);
        Self::upper(m, &mut self.neg, &mut self.neg_hidden, &tts_in);
    }

    fn upper(m: &mut Model, cache: &mut crate::lm::KvCache, hidden: &mut Vec<f32>, x: &[f32]) {
        let mut caches = vec![std::mem::take(cache)];
        let out = m
            .tts_language_model
            .forward_hidden(crate::lm::Input::Embeddings(x), Some(&mut caches))
            .unwrap();
        hidden.extend(out);
        *cache = caches.remove(0);
    }

    /// Writes the voice file; `reshape` may change a tensor's shape.
    fn write(&self, path: &Path, hidden: usize, reshape: impl Fn(&str, &mut Vec<usize>)) {
        let kv = |c: &crate::lm::KvCache| vec![1, c.n_kv_heads(), c.offset, c.head_dim()];
        let rows = |h: &[f32]| vec![1, h.len() / hidden, hidden];
        let mut tensors = [
            ("lm_key_0", kv(&self.lm), self.lm.keys.as_slice()),
            ("lm_value_0", kv(&self.lm), self.lm.values.as_slice()),
            ("tts_lm_key_0", kv(&self.tts), self.tts.keys.as_slice()),
            ("tts_lm_value_0", kv(&self.tts), self.tts.values.as_slice()),
            ("neg_tts_lm_key_0", kv(&self.neg), self.neg.keys.as_slice()),
            (
                "neg_tts_lm_value_0",
                kv(&self.neg),
                self.neg.values.as_slice(),
            ),
            (
                "tts_lm_hidden",
                rows(&self.tts_hidden),
                self.tts_hidden.as_slice(),
            ),
            (
                "neg_tts_lm_hidden",
                rows(&self.neg_hidden),
                self.neg_hidden.as_slice(),
            ),
        ];
        for (name, shape, _) in &mut tensors {
            reshape(name, shape);
        }
        write_voice(path, &tensors);
    }
}

/// V8: each cache of a voice file has its own length (a published voice
/// has 108 lm rows, 316 tts_lm rows and 1 neg_tts_lm row). The recorded
/// voiceless run passes through such states, so saving one as a voice and
/// continuing from it must give the reference's remaining latents.
#[test]
fn voice_caches_of_different_lengths_continue_the_reference_run() {
    let traces = read_json(&testdata("generate/traces.json"));
    let prompt = prompt_of(&traces);
    let params = params_of(&traces);
    let draws = traces["draws"].as_array().expect("draws");
    let want = f32_vec(&traces["latents"]);
    let mut m = Model::open(&testdata("generate")).expect("vibevoice model loads");
    let hidden = m.config.decoder.hidden_size;
    let split = super::TTS_SPEECH_WINDOW_SIZE;

    let mut noise = RecordedNoise::new(draws);
    let mut before_text = RunState::default();
    before_text.text(&mut m, &prompt[..super::TTS_TEXT_WINDOW_SIZE]);
    for _ in 0..split {
        before_text.latent(&mut m, params.cfg_scale, &mut noise);
    }
    let mut after_text = before_text.clone();
    after_text.text(&mut m, &prompt[super::TTS_TEXT_WINDOW_SIZE..]);
    let rows = |s: &RunState| (s.lm.offset, s.tts.offset, s.neg.offset);
    assert_eq!(rows(&before_text), (5, 11, 11));
    assert_eq!(rows(&after_text), (9, 15, 11));

    let path = std::env::temp_dir().join(format!(
        "vibevoice-uneven-{}.safetensors",
        std::process::id()
    ));
    for (state, rest) in [
        (&before_text, &prompt[super::TTS_TEXT_WINDOW_SIZE..]),
        (&after_text, &prompt[..0]),
    ] {
        state.write(&path, hidden, |_, _| {});
        m.load_voice(&path).expect("voice cache loads");
        let got = m
            .generate(
                rest,
                &GenerateParams {
                    max_tokens: draws.len() - split,
                    ..params.clone()
                },
                &mut RecordedNoise::new(&draws[split..]),
            )
            .unwrap_or_else(|error| panic!("rows {:?}: {error}", rows(state)));
        assert_relative(
            &got.latents,
            &want[split * m.config.acoustic_vae_dim..],
            LATENTS_RELATIVE_TOLERANCE,
            "continued latents",
        );
    }

    // Heads and head width swapped: the element count still fits.
    after_text.write(&path, hidden, |name, shape| {
        if name == "lm_key_0" {
            shape.swap(1, 3);
        }
    });
    let refused = m.load_voice(&path);
    let _ = std::fs::remove_file(&path);
    assert!(matches!(refused, Err(SpeechError::Tensor { .. })));
}

/// Each layer has a cache of its own, so a branch whose layers disagree
/// would run its layers at different positions.
#[test]
fn voice_layers_of_one_branch_must_hold_the_same_rows() {
    let config = {
        let mut config = Model::open(&testdata("generate"))
            .expect("vibevoice model loads")
            .config
            .decoder;
        config.num_hidden_layers = 2;
        config
    };
    let (heads, dim) = (config.num_key_value_heads, config.head_dim);
    let data = vec![0.5f32; heads * dim * 3];
    let kv = |rows: usize| (vec![1, heads, rows, dim], &data[..heads * dim * rows]);
    let path = std::env::temp_dir().join(format!(
        "vibevoice-layers-{}.safetensors",
        std::process::id()
    ));
    let load = |rows: [usize; 4]| {
        let tensors: Vec<(&str, Vec<usize>, &[f32])> =
            ["lm_key_0", "lm_value_0", "lm_key_1", "lm_value_1"]
                .into_iter()
                .zip(rows.map(kv))
                .map(|(name, (shape, values))| (name, shape, values))
                .collect();
        write_voice(&path, &tensors);
        let file = turbospark_model_io::safetensors::SafetensorsFile::open(&path).unwrap();
        super::load_voice_kv(&file, "lm", &config)
    };
    let rows: Vec<usize> = load([3, 3, 3, 3])
        .expect("equal layers load")
        .iter()
        .map(|layer| layer.rows)
        .collect();
    assert_eq!(rows, [3, 3]);
    assert!(load([3, 3, 2, 2]).is_err());
    assert!(load([3, 2, 3, 3]).is_err());
    let _ = std::fs::remove_file(&path);
}
