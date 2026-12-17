//! ACE-Step 1.5 turbo text2music and restyle on the native audio worker.
//!
//! The pipeline is `audio::music::ace_step15`. With Metal, the DiT and
//! condition-encoder projections live on `gpu::Music3Device` as resident
//! bf16 weights (tiled float32 GEMM), unmasked attention runs there, and
//! the VAE convolutions run there as F32 weights; norms, RoPE, residuals,
//! windowed attention, Snake and the text encoder stay on the host. The
//! portable path runs everything on the host (slow; correct).
//!
//! Defaults follow upstream's turbo recipe: 8 steps at shift 3 and the
//! DCW sampler correction upstream enables for turbo. A restyle
//! (upstream "cover") defaults to cover strength 0.5 and noise strength 0.
//! A repaint regenerates one region of the source (or extends it) at
//! upstream's balanced strength, default 0.5.
//!
//! A session can load the SFT or base DiT instead of turbo
//! ([`AceStep15Runner::open_with_parts`]). Those sample with classifier-free
//! guidance (APG) over a free step count, at any shift from 1 to 5, with
//! DCW off by default, as upstream defaults non-turbo models.
//!
//! A session can also hold the 5 Hz LM planner
//! ([`AceStep15Runner::with_planner`]): a text2music request with
//! `plan_with_lm` first writes audio codes from the caption, lyrics and the
//! metadata the user set, then the DiT follows their hints on every step
//! (upstream's text2music with its LM). The planner runs on the host.

use std::path::Path;
use std::rc::Rc;

use audio::backend::{
    AttentionShape, ComputeBackend, ConvShape, DType, DeviceWeight, WeightData, WeightEncoding,
};
pub use audio::music::ace_step15::guidance::{
    Guidance, BASE_STEPS, DEFAULT_SCALE, MAX_SCALE, MAX_STEPS, SFT_STEPS,
};
use audio::music::ace_step15::planner::{self, PlanRequest, Planner};
use audio::music::ace_step15::{AceStep15, Dcw, Stage, Text2Music, SAMPLE_RATE};
pub use audio::music::ace_step15::{Repaint, Source, Variation};
use audio::{Result as AudioResult, SpeechError};
use gpu::{Music3DType, Music3Device, Music3Encoding, Music3Weight};

/// The persisted family string.
pub const FAMILY: &str = "ace_step15";
/// Turbo runs a fixed 8-step schedule.
pub const STEPS: usize = 8;
/// Upstream's recommended turbo shift.
pub const SHIFT: f32 = 3.0;
/// A restyle's default share of steps that follow the source, so half the
/// steps run without it. Upstream's API default is 1.0 (every step).
pub const COVER_STRENGTH: f32 = 0.5;
/// A restyle starts from pure noise unless asked otherwise (upstream's
/// default).
pub const COVER_NOISE_STRENGTH: f32 = 0.0;

/// The shifts the SFT and base DiTs take (upstream's slider).
pub const GUIDED_SHIFTS: std::ops::RangeInclusive<f32> = 1.0..=5.0;

/// Whether `dir` holds a DiT that can replace `acestep-v15-turbo/`: its
/// config, weights (one file, or XL's shards under an index) and silence
/// latent.
pub fn detect_dit(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("silence_latent.pt").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
}

/// Whether `dir` holds a 5 Hz LM planner (`acestep-5Hz-lm-*`): its config,
/// weights and tokenizer.
pub fn detect_planner(dir: &Path) -> bool {
    ["config.json", "model.safetensors", "tokenizer.json"]
        .iter()
        .all(|f| dir.join(f).is_file())
}

/// Whether `path` is an ACE-Step 1.5 checkpoint root: the turbo DiT, the
/// VAE and the text encoder. Loading checks the silence latent.
pub fn detect(path: &Path) -> bool {
    let dit = path.join("acestep-v15-turbo");
    dit.join("config.json").is_file()
        && dit.join("model.safetensors").is_file()
        && path.join("vae").join("config.json").is_file()
        && path
            .join("Qwen3-Embedding-0.6B")
            .join("tokenizer.json")
            .is_file()
}

fn metal_error(e: gpu::GpuError) -> SpeechError {
    SpeechError::Unsupported {
        why: format!("ACE-Step Metal: {e}"),
    }
}

/// Dense 16- or 32-bit weights computed in F32, F32 non-causal
/// attention, F32 convolutions. Anything else is refused, not
/// approximated.
struct MetalBackend {
    device: Music3Device,
}
struct MetalWeight(Music3Weight);

impl ComputeBackend for MetalBackend {
    fn load_weight(&self, data: WeightData<'_>) -> AudioResult<Rc<dyn DeviceWeight>> {
        let encoding = match data.encoding {
            WeightEncoding::Bf16 => Music3Encoding::Bf16,
            WeightEncoding::F16 => Music3Encoding::F16,
            WeightEncoding::F32 => Music3Encoding::F32,
            other => {
                return Err(SpeechError::Unsupported {
                    why: format!("ACE-Step Metal loads dense weights only, got {other:?}"),
                })
            }
        };
        if data.dtype != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step Metal computes in F32".into(),
            });
        }
        let w = self
            .device
            .load_weight(data.shape, data.bytes, encoding, &[], &[], &[])
            .map_err(metal_error)?;
        Ok(Rc::new(MetalWeight(if data.tiled_f32 {
            w.tiled_for_f32()
        } else {
            w
        })))
    }

    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s: AttentionShape,
        d: DType,
    ) -> AudioResult<Vec<f32>> {
        if d != DType::F32 || s.causal || s.kv_time_major || s.offset != 0 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step attention is non-causal F32".into(),
            });
        }
        self.device
            .attention_typed(
                q,
                k,
                v,
                s.batch,
                s.queries,
                s.keys,
                s.heads,
                s.kv_heads,
                s.dim,
                false,
                false,
                0,
                Music3DType::F32,
            )
            .map_err(metal_error)
    }
}

impl DeviceWeight for MetalWeight {
    fn linear(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input: usize,
        output: usize,
        d: DType,
    ) -> AudioResult<Vec<f32>> {
        if d != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step linear is F32".into(),
            });
        }
        self.0
            .linear_typed(x, bias, rows, input, output, Music3DType::F32)
            .map_err(metal_error)
    }
    fn embedding(&self, _ids: &[i32], _width: usize) -> AudioResult<Vec<f32>> {
        Err(SpeechError::Unsupported {
            why: "ACE-Step has no device embeddings".into(),
        })
    }
    fn convolution(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        s: ConvShape,
        d: DType,
    ) -> AudioResult<Vec<f32>> {
        if d != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step VAE convolution is F32".into(),
            });
        }
        self.0
            .convolution_f32_grouped(
                x,
                bias,
                s.input_channels,
                s.output_channels,
                s.kernel,
                s.stride,
                s.padding,
                s.dilation,
                s.transpose,
                1,
            )
            .map_err(metal_error)
    }
}

/// Where the heavy operations run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal,
}

/// One text2music or restyle request as the audio session hands it over.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    pub caption: &'a str,
    pub lyrics: &'a str,
    /// Vocal language code for the lyric prompt; upstream defaults to `en`.
    pub language: &'a str,
    /// Ignored with a `source`, which sets the length.
    pub duration_seconds: f64,
    pub seed: u64,
    pub bpm: Option<u32>,
    /// Empty renders as `N/A`, as an empty `time_signature` does.
    pub key_scale: &'a str,
    pub time_signature: &'a str,
    /// Turbo: one of the trained 1, 2 or 3; SFT and base: within
    /// [`GUIDED_SHIFTS`]. [`SHIFT`] is the recommendation for both.
    pub shift: f32,
    /// SFT and base only: the step count (unset: the pipeline's default).
    pub steps: Option<usize>,
    /// SFT and base only: classifier-free guidance (unset: upstream's).
    pub guidance: Option<Guidance>,
    /// Apply [`Dcw::TURBO`]; false runs the checkpoint's own sampler.
    pub dcw: bool,
    /// Restyle this song.
    pub source: Option<Source<'a>>,
    /// Blend a second seed's noise in (upstream `retake_variance`).
    pub variation: Option<Variation>,
    /// Regenerate this region of `source` (cover strength 1, noise
    /// strength 0) and keep the rest.
    pub repaint: Option<Repaint>,
    /// Write audio codes with the session's planner first (text2music
    /// only).
    pub plan_with_lm: bool,
    /// The session's DiT LoRA strength, 0 through 1 (unset: 1, the
    /// strength upstream loads an adapter at). Needs a session opened with
    /// a LoRA.
    pub lora_strength: Option<f64>,
}

/// The pipeline request for `req`, apart from the model so the mapping can
/// be tested without one.
fn text2music_request<'a>(req: &Request<'a>, codes: Option<&'a [i32]>) -> Text2Music<'a> {
    Text2Music {
        caption: req.caption,
        lyrics: req.lyrics,
        language: req.language,
        bpm: req.bpm,
        key_scale: req.key_scale,
        time_signature: req.time_signature,
        duration_seconds: req.duration_seconds,
        shift: req.shift,
        steps: req.steps,
        guidance: req.guidance,
        seed: req.seed,
        noise: None,
        dcw: req.dcw.then_some(Dcw::TURBO),
        source: req.source,
        variation: req.variation,
        repaint: req.repaint,
        codes,
    }
}

/// The planner request for `req`, at upstream's LM sampling defaults and
/// the request's seed.
fn plan_request<'a>(req: &Request<'a>) -> PlanRequest<'a> {
    PlanRequest {
        caption: req.caption,
        lyrics: req.lyrics,
        bpm: req.bpm,
        key_scale: req.key_scale,
        time_signature: req.time_signature,
        duration_seconds: req.duration_seconds,
        temperature: planner::DEFAULT_TEMPERATURE,
        cfg_scale: planner::DEFAULT_CFG_SCALE,
        top_p: planner::DEFAULT_TOP_P,
        seed: req.seed,
    }
}

/// The rendered song, interleaved stereo at [`SAMPLE_RATE`].
#[derive(Debug, Clone)]
pub struct Rendered {
    pub interleaved: Vec<f32>,
    pub sample_rate: u32,
    pub caption_truncated: bool,
    pub lyrics_truncated: bool,
}

pub struct AceStep15Runner {
    model: AceStep15,
    planner: Option<Planner>,
    device: Device,
}

impl AceStep15Runner {
    /// Opens `path` on Metal, or on the host when `device` is
    /// [`Device::Cpu`].
    pub fn open(path: &Path, device: Device) -> AudioResult<Self> {
        Self::open_with_vae(path, None, device)
    }

    /// [`Self::open`] with the VAE folder `vae` (config.json and
    /// diffusion_pytorch_model.safetensors) in place of the checkpoint's.
    pub fn open_with_vae(path: &Path, vae: Option<&Path>, device: Device) -> AudioResult<Self> {
        Self::open_with_parts(path, vae, None, device)
    }

    /// [`Self::open_with_vae`] with the DiT folder `dit` ([`detect_dit`])
    /// in place of `acestep-v15-turbo/`: the SFT or base DiT.
    pub fn open_with_parts(
        path: &Path,
        vae: Option<&Path>,
        dit: Option<&Path>,
        device: Device,
    ) -> AudioResult<Self> {
        Self::open_with_lora(path, vae, dit, None, device)
    }

    /// [`Self::open_with_parts`] with `lora`, a PEFT LoRA folder
    /// (`adapter_config.json`, `adapter_model.safetensors`) for the DiT.
    /// Requests set its strength ([`Request::lora_strength`]).
    pub fn open_with_lora(
        path: &Path,
        vae: Option<&Path>,
        dit: Option<&Path>,
        lora: Option<&Path>,
        device: Device,
    ) -> AudioResult<Self> {
        if let Some(dir) = dit.filter(|d| !detect_dit(d)) {
            return Err(SpeechError::BadConfig {
                field: dir.display().to_string(),
                why: "not an ACE-Step 1.5 DiT folder (config.json, model.safetensors or \
                      model.safetensors.index.json, silence_latent.pt)"
                    .into(),
            });
        }
        if !detect(path) {
            return Err(SpeechError::BadConfig {
                field: path.display().to_string(),
                why: "not an ACE-Step 1.5 checkpoint root (acestep-v15-turbo/, vae/, \
                      Qwen3-Embedding-0.6B/)"
                    .into(),
            });
        }
        let backend: Option<Rc<dyn ComputeBackend>> = match device {
            Device::Cpu => None,
            Device::Metal => Some(Rc::new(MetalBackend {
                device: Music3Device::new().map_err(metal_error)?,
            })),
        };
        Ok(Self {
            model: AceStep15::load_with_parts(path, vae, dit, lora, backend)?,
            planner: None,
            device,
        })
    }

    /// Loads the 5 Hz LM planner from `dir` ([`detect_planner`]) for
    /// requests with `plan_with_lm`.
    pub fn with_planner(mut self, dir: &Path) -> AudioResult<Self> {
        if !detect_planner(dir) {
            return Err(SpeechError::BadConfig {
                field: dir.display().to_string(),
                why: "not an ACE-Step 1.5 planner folder (config.json, model.safetensors, \
                      tokenizer.json)"
                    .into(),
            });
        }
        self.planner = Some(Planner::load(dir, None)?);
        Ok(self)
    }

    /// Whether requests can plan with the LM.
    pub fn has_planner(&self) -> bool {
        self.planner.is_some()
    }

    /// Whether the DiT runs a LoRA.
    pub fn has_lora(&self) -> bool {
        self.model.has_lora()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Whether the loaded DiT is turbo (8 fixed steps, no guidance).
    pub fn is_turbo(&self) -> bool {
        self.model.is_turbo()
    }

    /// Renders one request. `progress` sees each stage first and cancels
    /// by returning false (`Ok(None)`).
    pub fn generate(
        &mut self,
        req: &Request<'_>,
        mut progress: impl FnMut(Stage) -> bool,
    ) -> AudioResult<Option<Rendered>> {
        // Every request sets the strength, so one never inherits the last.
        match (self.model.has_lora(), req.lora_strength) {
            (true, strength) => self.model.set_lora_strength(strength.unwrap_or(1.0))?,
            (false, None) => {}
            (false, Some(_)) => {
                return Err(SpeechError::Input {
                    why: "this session has no LoRA; open it with one".into(),
                })
            }
        }
        let codes = if req.plan_with_lm {
            if req.source.is_some() {
                return Err(SpeechError::Input {
                    why: "planning with the LM is for text2music, not a restyle or repaint".into(),
                });
            }
            let planner = self.planner.as_mut().ok_or_else(|| SpeechError::Input {
                why: "this session has no planner; open it with one".into(),
            })?;
            let planned = planner.plan(&plan_request(req), |index, total| {
                progress(Stage::Plan { index, total })
            })?;
            let Some(codes) = planned else {
                return Ok(None);
            };
            Some(codes)
        } else {
            None
        };
        let request = text2music_request(req, codes.as_deref());
        let Some(out) = self.model.text2music(&request, progress)? else {
            return Ok(None);
        };
        let n = out.samples;
        let mut interleaved = Vec::with_capacity(2 * n);
        for i in 0..n {
            interleaved.push(out.audio[i]);
            interleaved.push(out.audio[n + i]);
        }
        Ok(Some(Rendered {
            interleaved,
            sample_rate: SAMPLE_RATE,
            caption_truncated: out.caption_truncated,
            lyrics_truncated: out.lyrics_truncated,
        }))
    }
}

/// Open-time memory estimate for admission: the DiT as bf16 (its
/// projections become device bf16, the rest host f32; XL's f32 shards are
/// rounded to bf16 at load, so they count at half their size), the text encoder
/// widened to f32 on the host, the VAE as host f32 plus its device copy and
/// phase-split transposed weights, and a 512 MiB reserve. Checked against a
/// measured session footprint in the runtime tests.
pub fn open_bytes(
    path: &Path,
    vae: Option<&Path>,
    dit: Option<&Path>,
    planner: Option<&Path>,
    lora: Option<&Path>,
) -> Result<u64, String> {
    let size = |p: std::path::PathBuf| -> Result<u64, String> {
        std::fs::metadata(&p)
            .map(|m| m.len())
            .map_err(|e| format!("{}: {e}", p.display()))
    };
    let dit_dir = dit.map_or_else(|| path.join("acestep-v15-turbo"), Path::to_path_buf);
    let dit = dit_bf16_bytes(&dit_dir)?;
    let text = size(path.join("Qwen3-Embedding-0.6B").join("model.safetensors"))?;
    let vae_dir = vae.map_or_else(|| path.join("vae"), Path::to_path_buf);
    let vae = vae_bf16_bytes(&vae_dir.join("diffusion_pytorch_model.safetensors"))?;
    // The planner's bf16 weights widen to host f32, as the text encoder's.
    let planner = match planner {
        Some(dir) => size(dir.join("model.safetensors"))?.saturating_mul(2),
        None => 0,
    };
    // LoRA factors widen to f32 on the host, then upload as f32: twice
    // their f32 size while the DiT loads.
    let lora = match lora {
        Some(dir) => element_count(&dir.join("adapter_model.safetensors"))?.saturating_mul(8),
        None => 0,
    };
    Ok(dit
        .saturating_add(planner)
        .saturating_add(lora)
        .saturating_add(text.saturating_mul(2))
        .saturating_add(vae.saturating_mul(3))
        .saturating_add(512 << 20))
}

/// A DiT folder's weights as bf16, over every shard.
fn dit_bf16_bytes(dir: &Path) -> Result<u64, String> {
    let files = audio::nn::open_shards(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut elements = 0u64;
    for file in &files {
        elements = elements.saturating_add(file_elements(file)?);
    }
    Ok(elements.saturating_mul(2))
}

/// The VAE's size as bf16, whatever it is stored as: the official VAE is
/// bf16 and ScragVAE f32, but both widen to the same f32 weights at load,
/// so the session they open needs the same memory.
fn vae_bf16_bytes(file: &Path) -> Result<u64, String> {
    Ok(element_count(file)?.saturating_mul(2))
}

/// The number of values a safetensors file holds.
fn element_count(file: &Path) -> Result<u64, String> {
    let st = model_io::safetensors::SafetensorsFile::open(file)
        .map_err(|e| format!("{}: {e}", file.display()))?;
    file_elements(&st).map_err(|e| format!("{}: {e}", file.display()))
}

fn file_elements(st: &model_io::safetensors::SafetensorsFile) -> Result<u64, String> {
    let mut elements = 0u64;
    for name in st.tensor_names() {
        let desc = st.descriptor(name).ok_or("tensor without a descriptor")?;
        let count = desc
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or_else(|| format!("{name} overflows"))?;
        elements = elements.saturating_add(count);
    }
    Ok(elements)
}

/// Run-time memory a restyle of `frames` 48 kHz source frames needs on
/// top of the open session, for admission: 9.5 GiB plus 8 MiB per second
/// of source.
///
/// Measured on M4 Max (process footprint above the open session): 8.2 GiB
/// at 30 s, 9.3 to 9.75 at 120 s, 10.1 at 300 s. The 30 s VAE encode
/// windows set the peak, so it barely grows with length; text2music's
/// duration estimate would undercount a short source by more than half.
pub fn restyle_run_bytes(frames: usize) -> u64 {
    let seconds = (frames as u64).div_ceil(u64::from(SAMPLE_RATE));
    (9u64 << 30)
        .saturating_add(512 << 20)
        .saturating_add(seconds.saturating_mul(8 << 20))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The estimate grows with the source and covers every measured peak.
    #[test]
    fn restyle_admission_covers_the_measured_peaks() {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let at = |seconds: usize| gib(restyle_run_bytes(seconds * 48_000));
        for (seconds, measured) in [(30, 8.2), (120, 9.75), (300, 10.13)] {
            assert!(
                at(seconds) >= measured + 0.5,
                "{seconds} s: {}",
                at(seconds)
            );
        }
        assert_eq!(at(0), 9.5);
        assert_eq!(at(128), 10.5);
        // A part second counts as a whole one.
        assert_eq!(restyle_run_bytes(1), restyle_run_bytes(48_000));
    }

    /// Writes a one-tensor safetensors file of `elements` values in `dtype`.
    fn tiny_safetensors(path: &Path, dtype: &str, width: usize, elements: usize) {
        let bytes = elements * width;
        let header = format!(
            r#"{{"w":{{"dtype":"{dtype}","shape":[{elements}],"data_offsets":[0,{bytes}]}}}}"#
        );
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.resize(out.len() + bytes, 0);
        std::fs::write(path, out).unwrap();
    }

    /// The official bf16 VAE and an f32 one of the same shapes (ScragVAE)
    /// widen to the same weights, so they admit the same session.
    #[test]
    fn open_bytes_counts_the_chosen_vae_by_its_elements() {
        let root = std::env::temp_dir().join(format!("ts-ace-open-bytes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["acestep-v15-turbo", "Qwen3-Embedding-0.6B", "vae", "scrag"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        tiny_safetensors(
            &root.join("acestep-v15-turbo/model.safetensors"),
            "BF16",
            2,
            50,
        );
        std::fs::write(
            root.join("Qwen3-Embedding-0.6B/model.safetensors"),
            [0u8; 10],
        )
        .unwrap();
        let weights = "diffusion_pytorch_model.safetensors";
        tiny_safetensors(&root.join("vae").join(weights), "BF16", 2, 1000);
        tiny_safetensors(&root.join("scrag").join(weights), "F32", 4, 1000);
        let official = open_bytes(&root, None, None, None, None).unwrap();
        assert_eq!(official, 100 + 2 * 10 + 3 * 2000 + (512 << 20));
        assert_eq!(
            open_bytes(&root, Some(&root.join("scrag")), None, None, None).unwrap(),
            official
        );
        // A bigger VAE counts as bigger.
        tiny_safetensors(&root.join("scrag").join(weights), "F32", 4, 2000);
        assert_eq!(
            open_bytes(&root, Some(&root.join("scrag")), None, None, None).unwrap(),
            official + 3 * 2000
        );
        assert!(open_bytes(&root, Some(&root.join("missing")), None, None, None).is_err());
        // The planner widens its bf16 weights to f32.
        std::fs::create_dir_all(root.join("lm")).unwrap();
        std::fs::write(root.join("lm/model.safetensors"), [0u8; 50]).unwrap();
        assert_eq!(
            open_bytes(&root, None, None, Some(&root.join("lm")), None).unwrap(),
            official + 100
        );
        assert!(open_bytes(&root, None, None, Some(&root.join("missing")), None).is_err());
        // A LoRA counts as f32 twice over, whatever it is stored as.
        std::fs::create_dir_all(root.join("lora")).unwrap();
        tiny_safetensors(&root.join("lora/adapter_model.safetensors"), "BF16", 2, 300);
        assert_eq!(
            open_bytes(&root, None, None, None, Some(&root.join("lora"))).unwrap(),
            official + 8 * 300
        );
        assert!(open_bytes(&root, None, None, None, Some(&root.join("missing"))).is_err());
        // An XL-style DiT: f32 over two shards under an index counts as the
        // bf16 it loads as, every shard included.
        let xl = root.join("xl");
        std::fs::create_dir_all(&xl).unwrap();
        tiny_safetensors(&xl.join("a.safetensors"), "F32", 4, 20);
        tiny_safetensors(&xl.join("b.safetensors"), "F32", 4, 30);
        std::fs::write(
            xl.join("model.safetensors.index.json"),
            r#"{"weight_map": {"w": "a.safetensors", "v": "b.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(
            open_bytes(&root, None, Some(&xl), None, None).unwrap(),
            official
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn every_request_value_reaches_the_pipeline() {
        let unset = Request {
            caption: "piano",
            lyrics: "[Instrumental]",
            language: "en",
            duration_seconds: 10.0,
            seed: 7,
            bpm: None,
            key_scale: "",
            time_signature: "",
            shift: SHIFT,
            steps: None,
            guidance: None,
            dcw: true,
            source: None,
            variation: None,
            repaint: None,
            plan_with_lm: false,
            lora_strength: None,
        };
        let got = text2music_request(&unset, None);
        assert_eq!(
            (got.caption, got.lyrics, got.language),
            ("piano", "[Instrumental]", "en")
        );
        assert_eq!((got.duration_seconds, got.seed), (10.0, 7));
        assert_eq!(
            (got.bpm, got.key_scale, got.time_signature, got.shift),
            (None, "", "", 3.0)
        );
        assert_eq!(got.dcw, Some(Dcw::TURBO));
        assert_eq!((got.steps, got.guidance), (None, None));
        assert!(got.noise.is_none());
        assert!(got.source.is_none());
        assert!(got.variation.is_none());
        assert!(got.repaint.is_none());
        assert!(got.codes.is_none());
        let codes = [3, 63_999];
        assert_eq!(
            text2music_request(&unset, Some(&codes)).codes,
            Some(&codes[..])
        );
        let plan = plan_request(&unset);
        assert_eq!((plan.caption, plan.lyrics), ("piano", "[Instrumental]"));
        assert_eq!(
            (plan.duration_seconds, plan.seed, plan.bpm),
            (10.0, 7, None)
        );
        assert_eq!(
            (plan.temperature, plan.cfg_scale, plan.top_p),
            (0.85, 2.0, 0.9)
        );

        let set = Request {
            bpm: Some(96),
            key_scale: "F# minor",
            time_signature: "6",
            shift: 1.5,
            steps: Some(50),
            guidance: Some(Guidance {
                scale: 4.0,
                start: 0.1,
                end: 0.9,
            }),
            dcw: false,
            source: Some(Source {
                pcm: &[0.5, -0.5],
                sample_rate: 44_100,
                channels: 2,
                cover_strength: 0.25,
                noise_strength: 0.75,
                vae_noise: None,
            }),
            variation: Some(Variation {
                seed: 11,
                strength: 0.25,
            }),
            repaint: Some(Repaint {
                start_seconds: 1.5,
                end_seconds: 4.0,
                strength: 0.3,
            }),
            ..unset
        };
        let plan = plan_request(&set);
        assert_eq!(
            (plan.bpm, plan.key_scale, plan.time_signature),
            (Some(96), "F# minor", "6")
        );
        let got = text2music_request(&set, None);
        assert_eq!(
            (got.bpm, got.key_scale, got.time_signature, got.shift),
            (Some(96), "F# minor", "6", 1.5)
        );
        assert_eq!(got.dcw, None);
        assert_eq!(got.steps, Some(50));
        assert_eq!(
            got.guidance,
            Some(Guidance {
                scale: 4.0,
                start: 0.1,
                end: 0.9
            })
        );
        let s = got.source.expect("source reaches the pipeline");
        assert_eq!((s.pcm.len(), s.sample_rate, s.channels), (2, 44_100, 2));
        assert_eq!((s.cover_strength, s.noise_strength), (0.25, 0.75));
        assert_eq!(
            got.variation,
            Some(Variation {
                seed: 11,
                strength: 0.25
            })
        );
        assert_eq!(
            got.repaint,
            Some(Repaint {
                start_seconds: 1.5,
                end_seconds: 4.0,
                strength: 0.3
            })
        );
    }
}
