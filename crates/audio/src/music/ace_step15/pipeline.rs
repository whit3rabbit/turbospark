//! ACE-Step 1.5 text2music and restyle (upstream "cover"), end to end:
//! prompt, text encoder, condition encoder, turbo sampling, VAE decode.
//!
//! Reference: upstream's handler at the pinned commit for the inputs it
//! builds for one request (`prepare_batch_data`,
//! `_prepare_text_conditioning_inputs`, `_build_chunk_masks_and_src_latents`,
//! `infer_refer_latent`, `_prepare_target_latents_and_wavs`) and the
//! decode post-processing (`generate_music_decode.py`):
//!
//! - latent frames `max(128, int(duration * 48000) // 1920)`;
//! - source latents and the timbre reference come from the silence latent
//!   (an all-zero reference is `silence[:750]`), the chunk mask is all ones;
//! - turbo schedule at `shift` (upstream recommends 3.0 for turbo), ODE;
//! - non-finite or all-zero latents are refused;
//! - the silence latent comes from the checkpoint's `silence_latent.pt`
//!   through [`super::silence::read_pt`], which never unpickles;
//! - the decoded waveform is divided by its peak when the peak exceeds 1.
//!
//! A restyle ([`Text2Music::source`]) differs as upstream's `cover` task
//! does, with `generate_audio` of the turbo modeling file:
//!
//! - the source is prepared ([`super::source`]), tiled-encoded (30 s
//!   windows, 2 s overlap) and *sampled* from the posterior; its latent
//!   length is the output length and its duration goes into the metadata;
//! - the context channels hold the 5 Hz FSQ round trip of those latents
//!   and the caption carries the cover instruction;
//! - after `int(steps * cover_strength)` steps the loop switches to the
//!   silence context and the same caption under the default instruction,
//!   padded or cut to the cover prompt's token count (the DiT attends to
//!   that padding, so it matters);
//! - `noise_strength` starts from the noised *raw* source latents and
//!   drops the earlier steps, which also moves the switch step;
//! - the timbre reference stays the silence latent.
//!
//! A repaint ([`Text2Music::repaint`], upstream task `repaint` in its
//! balanced mode) regenerates one region of the source and keeps the rest
//! ([`super::repaint`]):
//!
//! - a region past the source's end pads the source with zeros (extend);
//!   the metadata keeps the unpadded duration;
//! - the padded source is encoded as for a restyle; the context holds
//!   those latents with the region replaced by the silence latent, and a
//!   0/1 region mask instead of the all-ones chunk mask;
//! - the caption carries the repaint instruction; no FSQ hints;
//! - outside the region the first steps re-inject the noised source, the
//!   latents are blended into the source at the region's edges, and the
//!   decoded audio outside the region is the source waveform itself.
//!
//! The SFT and base DiTs ([`AceStep15::load_with_parts`]) share turbo's
//! network and differ in sampling (`modeling_acestep_v15_base.py`):
//! [`Text2Music::steps`] steps of a `linspace` schedule at any shift, and
//! classifier-free guidance with APG ([`super::guidance`]); a repaint
//! injects on its last step too.
//!
//! Not reproduced: torch's RNG (the initial noise comes from [`gaussian`]
//! or the caller, so a seed does not give upstream's audio). Upstream's
//! DCW sampler correction is available ([`Text2Music::dcw`]); upstream
//! enables [`Dcw::TURBO`] by default for turbo.

use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use turbospark_model_io::safetensors::SafetensorsFile;

use super::dcw::Dcw;
use super::dit::{
    cover_noise_start, cover_noise_start_in, cover_switch_step, renoise, sample, turbo_schedule,
    ConditionEncoder, Conditioning, Dit, Guided, Injection, Sampling, StepCondition,
};
use super::guidance::{self, Guidance};
use super::lora::Lora;
use super::prompt::{
    caption_prompt, lyric_prompt, Metas, PromptTokenizer, Task, DEFAULT_DIT_INSTRUCTION,
};
use super::repaint::{boundary_blend, injection_steps, waveform_splice, Repaint};
use super::source::{check_source, prepare_source};
use super::text::TextEncoder;
use super::tokenizer::{code_hints, cover_hints, AudioDetokenizer, AudioTokenizer};
use super::transformer::{check_unique_tensors, AceConfig, Loader};
use super::vae::{OobleckConfig, OobleckVae};
use crate::backend::ComputeBackend;
use crate::nn::load_tensor;
use crate::{Result, SpeechError};

/// Output sample rate of the Oobleck VAE.
pub const SAMPLE_RATE: u32 = 48_000;
/// Upstream's duration range for one request, in seconds.
pub const MAX_DURATION_SECONDS: f64 = 600.0;
/// Frames of silence latent used as the default timbre reference (30 s).
const REFERENCE_FRAMES: usize = 750;
/// Minimum latent length upstream generates (`max(128, ...)`).
const MIN_FRAMES: usize = 128;
/// Tiled decode window, upstream's CUDA default; bit-identical to untiled
/// on the real checkpoint.
const DECODE_CHUNK: usize = 512;
const DECODE_OVERLAP: usize = 64;
/// Tiled source encode, in samples: upstream's 30 s windows with 2 s of
/// overlap on each side.
const ENCODE_CHUNK: usize = 30 * SAMPLE_RATE as usize;
const ENCODE_OVERLAP: usize = 2 * SAMPLE_RATE as usize;
/// Separates the VAE posterior draw from the diffusion noise of one seed.
/// Turbo's fixed step count (`fix_nfe`).
const TURBO_STEPS: usize = 8;

const VAE_SEED: u64 = 0x5EED_50DA_7A1E_0001;

/// The song a restyle keeps the melody, rhythm and structure of.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    /// Interleaved samples at `sample_rate`.
    pub pcm: &'a [f32],
    pub sample_rate: u32,
    pub channels: usize,
    /// Upstream `audio_cover_strength`, 0 through 1: the share of the
    /// steps that follow the source hints.
    pub cover_strength: f32,
    /// Upstream `cover_noise_strength`, 0 through 1: 0 starts from noise,
    /// higher starts nearer the source and runs fewer steps.
    pub noise_strength: f32,
    /// Standard-normal draw for the VAE posterior sample, channel-major
    /// `[64, frames]`, replacing the seeded one (parity tests).
    pub vae_noise: Option<&'a [f32]>,
}

/// One text2music or restyle request.
#[derive(Debug, Clone)]
pub struct Text2Music<'a> {
    pub caption: &'a str,
    /// Lyrics with section tags, or `[Instrumental]`.
    pub lyrics: &'a str,
    /// Vocal language code written into the lyric prompt (upstream
    /// default `en`).
    pub language: &'a str,
    pub bpm: Option<u32>,
    pub key_scale: &'a str,
    pub time_signature: &'a str,
    /// Ignored with a `source`, which sets the length.
    pub duration_seconds: f64,
    /// Timestep shift. Turbo rounds it to the trained 1, 2 or 3; the
    /// SFT and base DiTs take any positive value.
    pub shift: f32,
    /// Sampling steps. Turbo runs 8 and refuses any other count; SFT and
    /// base take 1 through [`guidance::MAX_STEPS`] (default
    /// [`guidance::BASE_STEPS`]).
    pub steps: Option<usize>,
    /// Classifier-free guidance, SFT and base only (default
    /// [`Guidance::default`]); turbo refuses a scale above 1.
    pub guidance: Option<Guidance>,
    pub seed: u64,
    /// Initial latent noise `[frames, 64]`, replacing the seeded draw
    /// (parity tests replay a reference draw).
    pub noise: Option<&'a [f32]>,
    /// Wavelet sampler correction; upstream's turbo default is
    /// [`Dcw::TURBO`], `None` reproduces the checkpoint's own sampler.
    pub dcw: Option<Dcw>,
    /// Restyle this song instead of generating from noise alone.
    pub source: Option<Source<'a>>,
    /// Blend a second seed's noise into the first (upstream
    /// `retake_variance`): a take near the one `seed` alone gives.
    pub variation: Option<Variation>,
    /// Regenerate this region of `source` and keep the rest. Needs a
    /// `source` with cover strength 1 and noise strength 0, which a
    /// repaint does not use.
    pub repaint: Option<Repaint>,
    /// 5 Hz audio codes from the planner ([`super::planner`]): the run
    /// follows their hints for every step as upstream's text2music does
    /// once its LM has written codes (the cover task at strength 1). Not
    /// with a `source`.
    pub codes: Option<&'a [i32]>,
}

/// A seed variation. Strength 0 leaves the noise of `Text2Music::seed`,
/// 1 is the noise of `seed` alone; in between is upstream's
/// variance-preserving blend ([`vary`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variation {
    pub seed: u64,
    pub strength: f32,
}

/// Upstream's retake mix, `cos(v pi/2) noise + sin(v pi/2) other`
/// (`modeling_acestep_v15_turbo.py`, `retake_variance`). The two scalars
/// are taken in f64 and rounded once, as a Python float times an f32
/// tensor is.
pub fn vary(noise: &mut [f32], other: &[f32], strength: f32) {
    let angle = f64::from(strength) * std::f64::consts::FRAC_PI_2;
    let (keep, add) = (angle.cos() as f32, angle.sin() as f32);
    for (n, o) in noise.iter_mut().zip(other) {
        *n = keep * *n + add * *o;
    }
}

/// Where a run is, for progress and cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Planner code `index` of `total` ([`super::planner`]). The pipeline
    /// never emits it; a host that plans first reports it through the same
    /// progress channel.
    Plan {
        index: usize,
        total: usize,
    },
    /// Encoding window `index` of `total` of a restyle's source.
    Source {
        index: usize,
        total: usize,
    },
    Text,
    Condition,
    Step {
        index: usize,
        total: usize,
    },
    Decode,
}

/// The rendered song and what produced it.
#[derive(Debug, Clone)]
pub struct Generated {
    /// Channel-major `[2, samples]` at [`SAMPLE_RATE`].
    pub audio: Vec<f32>,
    pub samples: usize,
    /// Time-major `[frames, 64]` latents before decode.
    pub latents: Vec<f32>,
    pub frames: usize,
    /// A restyle's or repaint's sampled source latents and a restyle's
    /// FSQ round trip, time-major `[frames, 64]`; empty for text2music.
    pub source_latents: Vec<f32>,
    pub cover_hints: Vec<f32>,
    pub caption_truncated: bool,
    pub lyrics_truncated: bool,
    pub timings: Timings,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    /// Source preparation and VAE encode; zero for text2music.
    pub source: Duration,
    pub text: Duration,
    pub condition: Duration,
    pub sampling: Duration,
    pub decode: Duration,
}

/// Seeded standard-normal draws (SplitMix64 uniforms, Box-Muller).
/// Deterministic per seed; not torch's generator.
pub fn gaussian(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // 53-bit uniform in (0, 1].
        ((z >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(count + 1);
    while out.len() < count {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        out.push((r * a.cos()) as f32);
        out.push((r * a.sin()) as f32);
    }
    out.truncate(count);
    out
}

/// The loaded model: checkpoint root with `acestep-v15-turbo/`, `vae/`
/// and `Qwen3-Embedding-0.6B/`.
pub struct AceStep15 {
    tokenizer: PromptTokenizer,
    text: TextEncoder,
    cond: ConditionEncoder,
    dit: Dit,
    vae: OobleckVae,
    /// Time-major `[frames, 64]`.
    silence: Vec<f32>,
    silence_frames: usize,
    acoustic: usize,
    /// FSQ tokenizer and detokenizer, loaded at the first restyle so a
    /// text2music session does not pay for them.
    codec: Option<(AudioTokenizer, AudioDetokenizer)>,
    /// The DiT folder, reopened for the codec (one file or the shards).
    dit_dir: std::path::PathBuf,
    config: AceConfig,
    backend: Option<Rc<dyn ComputeBackend>>,
    /// `null_condition_emb` `[hidden]` of a non-turbo DiT, the encoder
    /// state of guidance's unconditional row; `None` for turbo.
    null_condition: Option<Vec<f32>>,
    /// The DiT LoRA, kept to set its strength per request.
    lora: Option<Rc<Lora>>,
}

/// A restyle's or repaint's encoded source.
struct EncodedSource {
    /// Time-major `[frames, 64]` posterior sample.
    latents: Vec<f32>,
    frames: usize,
    /// The source's own length, before any extend padding.
    seconds: f64,
    /// A repaint's padded 48 kHz source, channel-major `[2, samples]`,
    /// for the waveform splice.
    audio: Option<(Vec<f32>, usize)>,
}

impl AceStep15 {
    /// Loads every component. With `backend`, DiT projections and VAE
    /// convolutions are resident on the device; the text encoder stays on
    /// the host.
    pub fn load(root: &Path, backend: Option<Rc<dyn ComputeBackend>>) -> Result<Self> {
        Self::load_with_vae(root, None, backend)
    }

    /// [`Self::load`] with the VAE read from `vae_dir` instead of the
    /// checkpoint's `vae/`: a drop-in Oobleck VAE such as ScragVAE. It
    /// encodes restyle and repaint sources and decodes every song, as
    /// upstream uses one VAE for both. Its config must fit the DiT.
    pub fn load_with_vae(
        root: &Path,
        vae_dir: Option<&Path>,
        backend: Option<Rc<dyn ComputeBackend>>,
    ) -> Result<Self> {
        Self::load_with_parts(root, vae_dir, None, None, backend)
    }

    /// [`Self::load_with_vae`] with the DiT read from `dit_dir` instead of
    /// `acestep-v15-turbo/`: a folder holding `config.json`,
    /// `model.safetensors` and `silence_latent.pt`, such as the SFT or
    /// base checkpoint. A non-turbo DiT samples with guidance. `lora_dir`
    /// is a PEFT LoRA folder for the DiT ([`super::lora`]), run unmerged
    /// at the strength [`Self::set_lora_strength`] last set (1 at load).
    pub fn load_with_parts(
        root: &Path,
        vae_dir: Option<&Path>,
        dit_dir: Option<&Path>,
        lora_dir: Option<&Path>,
        backend: Option<Rc<dyn ComputeBackend>>,
    ) -> Result<Self> {
        // The adapter is small and untrusted: refuse it before the
        // checkpoint loads.
        let lora = lora_dir.map(Lora::load).transpose()?.map(Rc::new);
        let dit_dir = dit_dir.map_or_else(|| root.join("acestep-v15-turbo"), Path::to_path_buf);
        let read_json = |path: &Path| -> Result<serde_json::Value> {
            let text = std::fs::read_to_string(path).map_err(|e| SpeechError::BadConfig {
                field: path.display().to_string(),
                why: e.to_string(),
            })?;
            serde_json::from_str(&text).map_err(|e| SpeechError::BadConfig {
                field: path.display().to_string(),
                why: e.to_string(),
            })
        };
        let config = AceConfig::from_json(&read_json(&dit_dir.join("config.json"))?)?;
        let acoustic = config.audio_acoustic_hidden_dim;
        // The checkpoint's pickle is read structurally (no unpickling); a
        // trusted conversion to safetensors is accepted when that is all
        // there is.
        let pt = dit_dir.join("silence_latent.pt");
        let converted = dit_dir.join("silence_latent.safetensors");
        let (silence, frames) = if pt.is_file() {
            if acoustic != super::silence::CHANNELS {
                return Err(SpeechError::BadConfig {
                    field: "audio_acoustic_hidden_dim".into(),
                    why: format!("{acoustic} does not match the silence latent's 64 channels"),
                });
            }
            (super::silence::read_pt(&pt)?, super::silence::FRAMES)
        } else if converted.is_file() {
            let sfile = SafetensorsFile::open(&converted)?;
            let frames = sfile
                .descriptor("silence_latent")
                .and_then(|d| (d.shape.len() == 2 && d.shape[1] == acoustic).then_some(d.shape[0]))
                .ok_or_else(|| SpeechError::Tensor {
                    name: "silence_latent".into(),
                    why: format!("expected [frames, {acoustic}]"),
                })?;
            (
                load_tensor(&sfile, "silence_latent", &[frames, acoustic])?,
                frames,
            )
        } else {
            return Err(SpeechError::BadConfig {
                field: "silence_latent.pt".into(),
                why: format!("missing from {}", dit_dir.display()),
            });
        };
        if frames < REFERENCE_FRAMES {
            return Err(SpeechError::Tensor {
                name: "silence_latent".into(),
                why: format!("{frames} frames, need at least {REFERENCE_FRAMES}"),
            });
        }

        // One file, or XL's shards under model.safetensors.index.json.
        let files = crate::nn::open_shards(&dit_dir)?;
        check_unique_tensors(&files)?;
        // XL ships f32 weights and runs in bf16 (the user's choice: half
        // the memory); the reference rounds the same way.
        let loader = Loader::sharded(&files, backend.clone()).rounding_to_bf16(config.xl);
        let cond = ConditionEncoder::load(&loader, &config)?;
        // Upstream adapts `model.decoder` only, so the encoder never sees it.
        let dit = Dit::load(&loader.clone().with_lora(lora.clone()), &config)?;
        if let Some(lora) = &lora {
            lora.finish()?;
            lora.check_variant(config.is_turbo, config.xl)?;
        }
        // An encoder state, so encoder wide (2048 on XL).
        let null_condition = if config.is_turbo {
            None
        } else {
            Some(loader.tensor("null_condition_emb", &[1, 1, config.encoder_hidden_size])?)
        };

        let vae_dir = vae_dir.map_or_else(|| root.join("vae"), Path::to_path_buf);
        let vae_config = OobleckConfig::from_json(&read_json(&vae_dir.join("config.json"))?)?;
        if vae_config.sampling_rate != SAMPLE_RATE
            || vae_config.latent_channels() != acoustic
            || vae_config.audio_channels != 2
        {
            return Err(SpeechError::BadConfig {
                field: "vae/config.json".into(),
                why: "expected the 48 kHz stereo VAE with the DiT's latent width".into(),
            });
        }
        let vfile = SafetensorsFile::open(&vae_dir.join("diffusion_pytorch_model.safetensors"))?;
        let mut vae = OobleckVae::load(vae_config, &vfile)?;
        if let Some(b) = &backend {
            vae.attach_backend(b.as_ref())?;
        }

        let text_dir = root.join("Qwen3-Embedding-0.6B");
        let text = TextEncoder::load(&text_dir)?;
        if text.hidden_size() != config.text_hidden_dim {
            return Err(SpeechError::BadConfig {
                field: "text_hidden_dim".into(),
                why: "text encoder width does not match the DiT".into(),
            });
        }
        Ok(Self {
            tokenizer: PromptTokenizer::load(&text_dir)?,
            text,
            cond,
            dit,
            vae,
            silence,
            silence_frames: frames,
            acoustic,
            codec: None,
            dit_dir,
            config,
            backend,
            null_condition,
            lora,
        })
    }

    /// Whether a DiT LoRA is loaded.
    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    /// The LoRA strength the following runs use, 0 (the DiT alone) through
    /// 1, as upstream's `set_lora_scale` takes it. Refused without a LoRA.
    pub fn set_lora_strength(&self, strength: f64) -> Result<()> {
        match &self.lora {
            Some(lora) => lora.set_strength(strength),
            None => Err(SpeechError::Unsupported {
                why: "no LoRA is loaded".into(),
            }),
        }
    }

    /// Whether the DiT is the 8-step turbo one (no guidance).
    pub fn is_turbo(&self) -> bool {
        self.null_condition.is_none()
    }

    /// Prepares and encodes a restyle's or repaint's source, padded with
    /// zeros to the end of a repaint region; `Ok(None)` on cancel.
    fn encode_source(
        &self,
        seed: u64,
        source: &Source<'_>,
        repaint: Option<&Repaint>,
        progress: &mut impl FnMut(Stage) -> bool,
    ) -> Result<Option<EncodedSource>> {
        let a = self.acoustic;
        let (audio, samples) = prepare_source(source.pcm, source.sample_rate, source.channels)?;
        let seconds = samples as f64 / f64::from(SAMPLE_RATE);
        let (audio, samples) = match repaint.map(|r| r.right_padding(samples)) {
            Some(pad) if pad > 0 => {
                let padded = samples + pad;
                let mut out = vec![0.0f32; 2 * padded];
                for c in 0..2 {
                    out[c * padded..c * padded + samples]
                        .copy_from_slice(&audio[c * samples..(c + 1) * samples]);
                }
                (out, padded)
            }
            _ => (audio, samples),
        };
        let keep = |audio: Vec<f32>| repaint.is_some().then_some((audio, samples));
        // Upstream does not encode silence; it substitutes the silence
        // latent.
        if audio.iter().all(|v| v.abs() < 1e-6) {
            if !progress(Stage::Source { index: 0, total: 1 }) {
                return Ok(None);
            }
            let frames = samples / self.vae.config().hop_length();
            return Ok(Some(EncodedSource {
                latents: self.silence_slice(frames),
                frames,
                seconds,
                audio: keep(audio),
            }));
        }
        let Some(moments) = self.vae.encode_tiled(
            &audio,
            samples,
            ENCODE_CHUNK,
            ENCODE_OVERLAP,
            |index, total| progress(Stage::Source { index, total }),
        )?
        else {
            return Ok(None);
        };
        let frames = moments.frames;
        let sample = match source.vae_noise {
            Some(noise) => moments.sample(noise)?,
            None => moments.sample(&gaussian(seed ^ VAE_SEED, a * frames))?,
        };
        let mut latents = vec![0.0f32; frames * a];
        for f in 0..frames {
            for c in 0..a {
                latents[f * a + c] = sample[c * frames + f];
            }
        }
        Ok(Some(EncodedSource {
            latents,
            frames,
            seconds,
            audio: keep(audio),
        }))
    }

    /// The 5 Hz FSQ round trip of the source latents (`prepare_condition`
    /// with `is_covers`).
    fn hints(&mut self, source: &EncodedSource) -> Result<Vec<f32>> {
        self.load_codec()?;
        let (tokenizer, detokenizer) = self.codec()?;
        cover_hints(
            tokenizer,
            detokenizer,
            &source.latents,
            source.frames,
            &self.silence,
        )
    }

    /// Hints from planner codes, `frames` long.
    fn planned_hints(&mut self, codes: &[i32], frames: usize) -> Result<Vec<f32>> {
        self.load_codec()?;
        let (tokenizer, detokenizer) = self.codec()?;
        code_hints(tokenizer.fsq(), detokenizer, codes, frames, &self.silence)
    }

    /// Loads the FSQ tokenizer and detokenizer on first use.
    fn load_codec(&mut self) -> Result<()> {
        if self.codec.is_none() {
            let files = crate::nn::open_shards(&self.dit_dir)?;
            let loader =
                Loader::sharded(&files, self.backend.clone()).rounding_to_bf16(self.config.xl);
            self.codec = Some((
                AudioTokenizer::load(&loader, &self.config)?,
                AudioDetokenizer::load(&loader, &self.config)?,
            ));
        }
        Ok(())
    }

    /// The loaded FSQ tokenizer and detokenizer (after [`Self::load_codec`]).
    fn codec(&self) -> Result<&(AudioTokenizer, AudioDetokenizer)> {
        self.codec.as_ref().ok_or_else(|| SpeechError::Unsupported {
            why: "the FSQ tokenizer did not load".into(),
        })
    }

    /// Context channels: `[frames, 64]` latents and an all-ones chunk mask.
    fn context(&self, latents: &[f32]) -> Vec<f32> {
        self.masked_context(latents, None)
    }

    /// Context channels with the chunk mask 1 only inside `region`, as
    /// upstream repeats its boolean mask across the 64 channels.
    fn masked_context(&self, latents: &[f32], region: Option<(usize, usize)>) -> Vec<f32> {
        let a = self.acoustic;
        let mut context = Vec::with_capacity(2 * latents.len());
        for (f, row) in latents.chunks_exact(a).enumerate() {
            let inside = region.is_none_or(|(s, e)| (s..e).contains(&f));
            context.extend_from_slice(row);
            context.extend(std::iter::repeat_n(if inside { 1.0f32 } else { 0.0 }, a));
        }
        context
    }

    /// `_get_silence_latent_slice`: the first `len` frames, tiled when the
    /// stored latent is shorter.
    fn silence_slice(&self, len: usize) -> Vec<f32> {
        let a = self.acoustic;
        let mut out = Vec::with_capacity(len * a);
        while out.len() < len * a {
            let take = (len * a - out.len()).min(self.silence_frames * a);
            out.extend_from_slice(&self.silence[..take]);
        }
        out
    }

    /// Checks steps, shift and guidance against the loaded DiT. `None`
    /// for turbo (its fixed schedule), else the step count.
    fn check_sampling(&self, req: &Text2Music<'_>) -> Result<Option<usize>> {
        let bad = |why: String| Err(SpeechError::Input { why });
        if !(req.shift.is_finite() && req.shift > 0.0) {
            return bad(format!("shift {} must be above 0", req.shift));
        }
        if self.is_turbo() {
            if req.steps.is_some_and(|n| n != TURBO_STEPS) {
                return bad(format!("the turbo DiT runs {TURBO_STEPS} steps"));
            }
            if req.guidance.is_some_and(|g| g.is_active()) {
                return bad("the turbo DiT takes no guidance".into());
            }
            return Ok(None);
        }
        let steps = req.steps.unwrap_or(guidance::BASE_STEPS);
        if !(1..=guidance::MAX_STEPS).contains(&steps) {
            return bad(format!(
                "{steps} steps; the SFT and base DiTs take 1 through {}",
                guidance::MAX_STEPS
            ));
        }
        if let Some(g) = &req.guidance {
            g.check()?;
        }
        Ok(Some(steps))
    }

    /// Latent frames for a duration, as upstream sizes its silent target.
    pub fn frames_for(duration_seconds: f64) -> usize {
        let samples = (duration_seconds * SAMPLE_RATE as f64) as usize;
        (samples / 1920).max(MIN_FRAMES)
    }

    /// Runs one request, text2music or restyle. `progress` sees each stage
    /// before it runs and cancels the run by returning false (`Ok(None)`).
    pub fn text2music(
        &mut self,
        req: &Text2Music<'_>,
        mut progress: impl FnMut(Stage) -> bool,
    ) -> Result<Option<Generated>> {
        match &req.source {
            None => {
                let d = req.duration_seconds;
                if !(d.is_finite() && d > 0.0 && d <= MAX_DURATION_SECONDS) {
                    return Err(SpeechError::Input {
                        why: format!("duration {d} s outside (0, {MAX_DURATION_SECONDS}]"),
                    });
                }
            }
            Some(source) => {
                check_source(source.pcm.len(), source.sample_rate, source.channels)?;
                let unit = 0.0..=1.0;
                if !(unit.contains(&source.cover_strength) && unit.contains(&source.noise_strength))
                {
                    return Err(SpeechError::Input {
                        why: format!(
                            "cover strength {} and noise strength {} must be 0 through 1",
                            source.cover_strength, source.noise_strength
                        ),
                    });
                }
            }
        }
        let steps = self.check_sampling(req)?;
        if let Some(codes) = req.codes {
            if req.source.is_some() {
                return Err(SpeechError::Input {
                    why: "planner codes are for text2music, not with a source song".into(),
                });
            }
            if codes.is_empty() {
                return Err(SpeechError::Input {
                    why: "no audio codes".into(),
                });
            }
        }
        if let Some(v) = req.variation {
            if !(0.0..=1.0).contains(&v.strength) {
                return Err(SpeechError::Input {
                    why: format!("variation strength {} must be 0 through 1", v.strength),
                });
            }
        }
        if let Some(r) = &req.repaint {
            let Some(source) = &req.source else {
                return Err(SpeechError::Input {
                    why: "a repaint needs the source song".into(),
                });
            };
            if source.cover_strength != 1.0 || source.noise_strength != 0.0 {
                return Err(SpeechError::Input {
                    why: "a repaint takes no cover or noise strength".into(),
                });
            }
            let frames = check_source(source.pcm.len(), source.sample_rate, source.channels)?;
            r.check(frames as f64 / f64::from(SAMPLE_RATE))?;
        }
        let mut timings = Timings::default();
        let a = self.acoustic;

        let started = Instant::now();
        let encoded = match &req.source {
            None => None,
            Some(source) => {
                let Some(encoded) =
                    self.encode_source(req.seed, source, req.repaint.as_ref(), &mut progress)?
                else {
                    return Ok(None);
                };
                timings.source = started.elapsed();
                Some(encoded)
            }
        };
        let (frames, duration) = match &encoded {
            Some(e) => (e.frames, e.seconds),
            None => (Self::frames_for(req.duration_seconds), req.duration_seconds),
        };

        if !progress(Stage::Text) {
            return Ok(None);
        }
        let started = Instant::now();
        let metas = Metas {
            bpm: req.bpm,
            key_scale: req.key_scale.to_string(),
            time_signature: req.time_signature.to_string(),
            duration_seconds: Some(duration),
        };
        // Upstream switches a text2music request with codes to the cover
        // task (`generate_music_request.py`).
        let task = match (&encoded, &req.repaint) {
            (Some(_), Some(_)) => Task::Repaint,
            (Some(_), None) => Task::Cover,
            (None, _) if req.codes.is_some() => Task::Cover,
            (None, _) => Task::Text2Music,
        };
        let caption =
            self.tokenizer
                .caption(&caption_prompt(task.instruction(), req.caption, &metas))?;
        let lyrics = self
            .tokenizer
            .lyrics(&lyric_prompt(req.lyrics, req.language))?;
        let text = self.text.encode_caption(&caption.ids)?;
        let lyric = self.text.embed_lyrics(&lyrics.ids)?;
        let mut caption_truncated = caption.truncated;
        // The caption for the steps after a restyle leaves the source:
        // upstream resizes its ids to the cover prompt's length.
        let plain_text = match &req.source {
            Some(source) if source.cover_strength < 1.0 => {
                let plain = self.tokenizer.caption(&caption_prompt(
                    DEFAULT_DIT_INSTRUCTION,
                    req.caption,
                    &metas,
                ))?;
                caption_truncated |= plain.truncated;
                let mut ids = plain.ids;
                ids.resize(caption.ids.len(), self.tokenizer.pad_id()?);
                Some(self.text.encode_caption(&ids)?)
            }
            _ => None,
        };
        timings.text = started.elapsed();

        if !progress(Stage::Condition) {
            return Ok(None);
        }
        let started = Instant::now();
        let hints = match (&encoded, &req.repaint, req.codes) {
            (Some(e), None, _) => self.hints(e)?,
            (None, _, Some(codes)) => self.planned_hints(codes, frames)?,
            _ => Vec::new(),
        };
        let silence = self.silence_slice(frames);
        // A repaint's context: the source latents with the region replaced
        // by the silence latent, and the region as the chunk mask.
        let region = req.repaint.map(|r| r.latent_region(frames));
        let context = match (&encoded, region) {
            (Some(e), Some((start, end))) => {
                let mut src = e.latents.clone();
                src[start * a..end * a].copy_from_slice(&silence[start * a..end * a]);
                self.masked_context(&src, region)
            }
            (Some(_), None) => self.context(&hints),
            (None, _) if req.codes.is_some() => self.context(&hints),
            (None, _) => self.context(&silence),
        };
        let refer = &self.silence[..REFERENCE_FRAMES * a];
        let condition = |text: &[f32]| -> Result<(Vec<f32>, usize)> {
            let (enc, enc_seq) = self.cond.forward(&Conditioning {
                text,
                text_len: caption.ids.len(),
                lyric: &lyric,
                lyric_len: lyrics.ids.len(),
                refer,
                refer_len: REFERENCE_FRAMES,
            })?;
            Ok((self.dit.embed_condition(&enc, enc_seq)?, enc_seq))
        };
        let (enc, enc_seq) = condition(&text)?;
        let plain = match &plain_text {
            Some(text) => Some((condition(text)?, self.context(&silence))),
            None => None,
        };
        // Guidance's unconditional rows: every encoder state of each
        // condition replaced by null_condition_emb, then embedded.
        let guidance = req.guidance.unwrap_or_default();
        let null_states = |enc_seq: usize| -> Result<Option<Vec<f32>>> {
            match (&self.null_condition, guidance.is_active()) {
                (Some(null), true) => Ok(Some(
                    self.dit.embed_condition(&null.repeat(enc_seq), enc_seq)?,
                )),
                _ => Ok(None),
            }
        };
        let null_primary = null_states(enc_seq)?;
        let null_plain = match &plain {
            Some(((_, seq), _)) => null_states(*seq)?,
            None => None,
        };
        let noise = match req.noise {
            Some(n) if n.len() == frames * a => n.to_vec(),
            Some(n) => {
                return Err(SpeechError::Input {
                    why: format!("noise has {} values, expected {frames} x {a}", n.len()),
                })
            }
            None => gaussian(req.seed, frames * a),
        };
        // Upstream mixes the retake draw in before a restyle renoises, and
        // skips it at strength 0.
        let noise = match req.variation {
            Some(v) if v.strength > 0.0 => {
                let mut noise = noise;
                vary(&mut noise, &gaussian(v.seed, frames * a), v.strength);
                noise
            }
            _ => noise,
        };
        // A noise strength starts part way down the schedule, from the
        // source latents themselves (not the FSQ hints).
        let full_schedule = match steps {
            None => turbo_schedule(req.shift).to_vec(),
            Some(n) => guidance::schedule(n, req.shift),
        };
        let entry = req.source.as_ref().and_then(|s| match steps {
            None => cover_noise_start(req.shift, s.noise_strength),
            Some(_) => cover_noise_start_in(&full_schedule, s.noise_strength),
        });
        let (noise, skip) = match (entry, &encoded) {
            (Some((skip, t)), Some(e)) => (renoise(&e.latents, &noise, t), skip),
            _ => (noise, 0),
        };
        timings.condition = started.elapsed();

        let started = Instant::now();
        let schedule = &full_schedule[skip..];
        let total = schedule.len();
        // The switch step counts the steps that remain.
        let switch = req
            .source
            .as_ref()
            .and_then(|s| cover_switch_step(total, s.cover_strength));
        let fallback = match (switch, &plain) {
            (Some(at), Some(((enc, enc_seq), context))) => Some((
                at,
                StepCondition {
                    context,
                    enc,
                    enc_seq: *enc_seq,
                },
            )),
            _ => None,
        };
        let config = req.repaint.map(|r| r.config());
        let inject = match (&encoded, region, config) {
            (Some(e), Some(region), Some(c)) => Some(Injection {
                clean: &e.latents,
                noise: &noise,
                region,
                steps: injection_steps(c.injection_ratio, total),
            }),
            _ => None,
        };
        let guided = null_primary.as_ref().map(|null| Guided {
            guidance,
            null_primary: StepCondition {
                context: &context,
                enc: null,
                enc_seq,
            },
            null_fallback: match (&plain, &null_plain) {
                (Some(((_, seq), context)), Some(null)) => Some(StepCondition {
                    context,
                    enc: null,
                    enc_seq: *seq,
                }),
                _ => None,
            },
        });
        // A guided run whose switch step lies past the schedule never
        // uses the fallback; keep both or neither.
        let (fallback, guided) = match (fallback, guided) {
            (None, Some(g)) => (
                None,
                Some(Guided {
                    null_fallback: None,
                    ..g
                }),
            ),
            other => other,
        };
        let mut cancelled = false;
        let latents = sample(
            &self.dit,
            &noise,
            frames,
            &Sampling {
                schedule,
                primary: StepCondition {
                    context: &context,
                    enc: &enc,
                    enc_seq,
                },
                fallback,
                dcw: req.dcw,
                inject,
                guided,
                inject_last_step: !self.is_turbo(),
            },
            |index| {
                let go = progress(Stage::Step { index, total });
                cancelled |= !go;
                go
            },
        )?;
        let Some(mut latents) = latents.filter(|_| !cancelled) else {
            return Ok(None);
        };
        if let (Some(e), Some(region), Some(c)) = (&encoded, region, config) {
            boundary_blend(&mut latents, &e.latents, a, region, c.crossfade_frames);
        }
        timings.sampling = started.elapsed();
        if latents.iter().any(|v| !v.is_finite()) {
            return Err(SpeechError::Unsupported {
                why: "generation produced non-finite latents".into(),
            });
        }
        if latents.iter().all(|&v| v == 0.0) {
            return Err(SpeechError::Unsupported {
                why: "generation produced all-zero latents".into(),
            });
        }

        if !progress(Stage::Decode) {
            return Ok(None);
        }
        let started = Instant::now();
        let mut channel_major = vec![0.0f32; frames * a];
        for f in 0..frames {
            for c in 0..a {
                channel_major[c * frames + f] = latents[f * a + c];
            }
        }
        let (mut audio, samples) =
            self.vae
                .decode_tiled(&channel_major, frames, DECODE_CHUNK, DECODE_OVERLAP)?;
        let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if peak > 1.0 {
            for v in &mut audio {
                *v /= peak;
            }
        }
        // Upstream splices after the peak normalization.
        if let (Some(r), Some(c), Some((src, src_samples))) = (
            &req.repaint,
            config,
            encoded.as_ref().and_then(|e| e.audio.as_ref()),
        ) {
            waveform_splice(
                &mut audio,
                samples,
                src,
                *src_samples,
                r,
                c.wav_crossfade_seconds,
            )?;
        }
        timings.decode = started.elapsed();
        Ok(Some(Generated {
            audio,
            samples,
            latents,
            frames,
            source_latents: encoded.map(|e| e.latents).unwrap_or_default(),
            cover_hints: hints,
            caption_truncated,
            lyrics_truncated: lyrics.truncated,
            timings,
        }))
    }
}
