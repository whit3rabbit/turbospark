//! The diffusion transformer: music tokens, caption and lyrics to 25 Hz
//! audio latents, one window at a time.
//!
//! Transcribed from upstream `acemusic/backend/mlx/dit.py`
//! (`AceMusicFlashDiT`) and `acemusic/solver.py`. The released settings run
//! the midpoint sampler for 16 intervals, 32 model evaluations, without
//! guidance; `dit/config.json` says 50 steps, which upstream never reads.

use std::rc::Rc;

use serde_json::Value;

use super::tower::{bad, Placement, Tower, TowerConfig};
use crate::music::ace_step15::transformer::{linear, round_bf16, Loader, Proj};
use crate::music::minimax_music3::backend::{ComputeBackend, WeightData, WeightEncoding};
use crate::music::minimax_music3::precision::DType;
use crate::music::minimax_music3::rng::{normal_from_uniform, uniform01, Key};
use crate::nn::{load_tensor, Linear};
use crate::{ops, Result, SpeechError};

/// Latent channels, fixed by upstream's code.
pub const LATENT_CHANNELS: usize = 128;

/// The longest window. Noise is drawn at this size whatever the window's,
/// because MLX's generator lays its counters out by the total count.
pub const WINDOW_FRAMES: usize = 768;

/// Midpoint intervals; each evaluates the model twice.
pub const DEFAULT_STEPS: usize = 16;

/// Sinusoid pairs of the time embedding.
const TIME_PAIRS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashConfig {
    pub tower: TowerConfig,
    pub text_tower: TowerConfig,
    pub shift: f32,
}

impl FlashConfig {
    /// `dit/config.json`.
    pub fn from_json(v: &Value) -> Result<Self> {
        let part = |name: &str| v.get(name).ok_or_else(|| bad(name, "missing"));
        let sampler = part("sampler")?;
        let number = |name: &str| {
            let n = sampler.get(name).and_then(Value::as_f64);
            n.ok_or_else(|| bad(name, "missing from sampler"))
        };
        if v.get("patch_size").and_then(Value::as_u64) != Some(1) {
            return Err(bad("patch_size", "only one frame per token is supported"));
        }
        if number("cfg_scale")? != 1.0 {
            return Err(SpeechError::Unsupported {
                why: "ACE Flash guidance (cfg_scale other than 1) is not ported".into(),
            });
        }
        let shift = number("shift")? as f32;
        if !(shift.is_finite() && shift > 0.0) {
            return Err(bad("shift", "must be positive"));
        }
        Ok(Self {
            tower: TowerConfig::from_json(part("tower")?)?,
            text_tower: TowerConfig::from_json(part("text_tower")?)?,
            shift,
        })
    }
}

fn input(why: impl Into<String>) -> SpeechError {
    SpeechError::Input { why: why.into() }
}

/// Which text encoder to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Text {
    Caption,
    Lyrics,
}

/// Token ids to `[ids, text hidden]` states. Loads one text encoder, runs
/// it and drops it, as upstream does: each holds 1.4 GB and runs once per
/// song.
pub fn encode_text(
    l: &Loader<'_>,
    config: &FlashConfig,
    at: &Placement,
    text: Text,
    ids: &[i32],
) -> Result<Vec<f32>> {
    let root = match text {
        Text::Caption => "prompt_encoder",
        Text::Lyrics => "lyrics_encoder",
    };
    if ids.is_empty() {
        return Err(input("the text encoder needs at least one token"));
    }
    let c = config.text_tower;
    let x = embedding_rows(l, &format!("{root}.embed_tokens.weight"), c.hidden, ids)?;
    let names = (
        &*format!("{root}.transformer.layers"),
        &*format!("{root}.norm"),
    );
    Tower::text(l, names, c, at)?.forward(x, 0)
}

/// The rows `ids` of a bf16 or f32 table, without widening the rest of it.
fn embedding_rows(l: &Loader<'_>, name: &str, width: usize, ids: &[i32]) -> Result<Vec<f32>> {
    let file = l.file(name)?;
    let tensor = |why: String| SpeechError::Tensor {
        name: name.to_owned(),
        why,
    };
    let d = file
        .descriptor(name)
        .ok_or_else(|| tensor("tensor is missing".into()))?;
    if d.shape.len() != 2 || d.shape[1] != width {
        return Err(tensor(format!("expected [_, {width}], got {:?}", d.shape)));
    }
    let size = match d.dtype.as_str() {
        "BF16" => 2,
        "F32" => 4,
        other => return Err(tensor(format!("unsupported embedding dtype {other}"))),
    };
    let (rows, bytes) = (d.shape[0], file.raw_bytes(name)?);
    let mut out = Vec::with_capacity(ids.len() * width);
    for &id in ids {
        let id = usize::try_from(id).ok().filter(|&i| i < rows);
        let id = id.ok_or_else(|| input(format!("text token outside the {rows}-row table")))?;
        let row = &bytes[id * width * size..(id + 1) * width * size];
        if size == 2 {
            let cells = row.chunks_exact(2);
            out.extend(cells.map(|b| f32::from_bits(u32::from_le_bytes([0, 0, b[0], b[1]]))));
        } else {
            let cells = row.chunks_exact(4);
            out.extend(cells.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        }
    }
    Ok(out)
}

/// A one-tap convolution stored `[rows, columns, 1]`, as a projection.
/// `transposed` is the transposed convolution's `[input, output, 1]`.
fn pointwise(
    l: &Loader<'_>,
    name: &str,
    (from, to): (usize, usize),
    transposed: bool,
    compute: Option<&Rc<dyn ComputeBackend>>,
) -> Result<Proj> {
    let wname = format!("{name}.weight");
    let bias = Some(l.tensor(&format!("{name}.bias"), &[to])?);
    let weight = if transposed {
        let stored = l.tensor(&wname, &[from, to, 1])?;
        let column = |o: usize| stored.iter().skip(o).step_by(to);
        (0..to).flat_map(column).copied().collect()
    } else {
        l.tensor(&wname, &[to, from, 1])?
    };
    let Some(compute) = compute else {
        return Ok(Proj::Cpu(Linear::new(weight, bias, from, to)));
    };
    // Keep bf16 weights bf16 on the device; `weight` widened them exactly.
    let half = weight.iter().all(|&v| round_bf16(v) == v);
    let (bytes, encoding): (Vec<u8>, _) = if half {
        let words = weight.iter().map(|v| (v.to_bits() >> 16) as u16);
        (
            words.flat_map(u16::to_le_bytes).collect(),
            WeightEncoding::Bf16,
        )
    } else {
        let words = weight.iter().flat_map(|v| v.to_le_bytes());
        (words.collect(), WeightEncoding::F32)
    };
    let weight = compute.load_weight(WeightData {
        name: &wname,
        shape: &[to, from],
        bytes: &bytes,
        encoding,
        dtype: DType::F32,
        scales_dtype: None,
        offsets_dtype: None,
        scales: &[],
        offsets: &[],
        block_scales: &[],
        planned_rows: None,
        tiled_f32: true,
    })?;
    Ok(Proj::Device {
        weight,
        bias,
        input: from,
        output: to,
    })
}

/// A lookup table held on the host.
struct Table {
    values: Vec<f32>,
    width: usize,
}

impl Table {
    /// `{name}.weight [_, width]` with at least `rows` rows.
    fn load(l: &Loader<'_>, name: &str, rows: usize, width: usize) -> Result<Self> {
        let name = format!("{name}.weight");
        let file = l.file(&name)?;
        let shape = file.descriptor(&name).map(|d| d.shape.clone());
        let shape = shape.unwrap_or_default();
        if shape.len() != 2 || shape[0] < rows || shape[1] != width {
            return Err(SpeechError::Tensor {
                name,
                why: format!("expected at least [{rows}, {width}], got {shape:?}"),
            });
        }
        let values = load_tensor(file, &name, &shape)?;
        Ok(Self { values, width })
    }

    fn row(&self, index: usize) -> &[f32] {
        &self.values[index * self.width..(index + 1) * self.width]
    }
}

/// The projected text rows every window of a song starts with.
pub struct Conditioning {
    prefix: Vec<f32>,
}

/// What stays fixed while one window is integrated.
pub struct Window<'a> {
    condition: &'a Conditioning,
    /// Projected silence, mask and time-mark columns, `[frames, 3 * hidden]`.
    fixed: Vec<f32>,
    /// Projected music tokens, `[frames, hidden]`.
    music: Vec<f32>,
    frames: usize,
}

pub struct Dit {
    pub config: FlashConfig,
    tower: Tower,
    target_proj: Proj,
    src_proj: Proj,
    proj_in: Proj,
    proj_out: Proj,
    flow_head: Proj,
    prompt_proj: Proj,
    lyric_proj: Proj,
    time_in: Proj,
    time_out: Proj,
    tokens: Table,
    token_proj: Proj,
    /// The "generate this frame" row of `mask_embed`.
    mask: Vec<f32>,
    marks: Table,
    vocal: Vec<f32>,
    silence: Table,
}

impl Dit {
    pub fn load(l: &Loader<'_>, config: FlashConfig, at: &Placement) -> Result<Self> {
        let (h, text) = (config.tower.hidden, config.text_tower.hidden);
        let proj = |name: &str, i, o| linear(l, &format!("model.{name}"), i, o, true);
        let compute = at.compute.as_ref();
        let token_name = "model.embeddings.ace_music_token_embed";
        let token_width = l
            .file(&format!("{token_name}.weight"))?
            .descriptor(&format!("{token_name}.weight"))
            .and_then(|d| d.shape.get(1).copied())
            .unwrap_or(0);
        let silence = {
            let file = l.file("silence_latents")?;
            let shape = file.descriptor("silence_latents").map(|d| d.shape.clone());
            let rows = shape.and_then(|s| s.get(1).copied()).unwrap_or(0).max(1);
            Table {
                values: load_tensor(file, "silence_latents", &[1, rows, LATENT_CHANNELS])?,
                width: LATENT_CHANNELS,
            }
        };
        Ok(Self {
            tower: Tower::backbone(
                l,
                ("model.transformer.layers", "model.final_norm"),
                config.tower,
                at,
            )?,
            target_proj: proj("target_proj", LATENT_CHANNELS, h)?,
            src_proj: proj("src_proj", LATENT_CHANNELS, h)?,
            proj_in: pointwise(l, "model.proj_in", (4 * h, h), false, compute)?,
            proj_out: pointwise(l, "model.proj_out", (h, h), true, compute)?,
            flow_head: proj("flow_head", h, LATENT_CHANNELS)?,
            prompt_proj: proj("prompt_proj", text, h)?,
            lyric_proj: proj("lyric_proj", text, h)?,
            time_in: proj("t_embed.mlp.0", 2 * TIME_PAIRS, h)?,
            time_out: proj("t_embed.mlp.2", h, h)?,
            tokens: Table::load(l, token_name, 1, token_width)?,
            token_proj: linear(
                l,
                "model.embeddings.ace_music_token_proj",
                token_width,
                h,
                false,
            )?,
            mask: Table::load(l, "model.embeddings.mask_embed", 2, h)?
                .row(1)
                .to_vec(),
            marks: Table::load(
                l,
                "model.embeddings.time_embed",
                WINDOW_FRAMES.div_ceil(5) + 1,
                h,
            )?,
            vocal: l.tensor("model.vocal_ref_encoder.null_token", &[1, 1, h])?,
            silence,
            config,
        })
    }

    /// Projects the two [`encode_text`] results into the sequence prefix.
    pub fn condition(&self, caption: &[f32], lyrics: &[f32]) -> Result<Conditioning> {
        let width = self.config.text_tower.hidden;
        let mut prefix = Vec::new();
        for (proj, states) in [(&self.prompt_proj, caption), (&self.lyric_proj, lyrics)] {
            if states.is_empty() || states.len() % width != 0 {
                return Err(input("text states do not match the text width"));
            }
            prefix.extend(proj.forward(states, states.len() / width)?);
        }
        prefix.extend_from_slice(&self.vocal);
        Ok(Conditioning { prefix })
    }

    /// Everything about a window that does not change during sampling.
    pub fn window<'a>(&self, condition: &'a Conditioning, tokens: &[i32]) -> Result<Window<'a>> {
        let (frames, h) = (tokens.len(), self.config.tower.hidden);
        if !(1..=WINDOW_FRAMES).contains(&frames) {
            return Err(input(format!(
                "a window holds 1 to {WINDOW_FRAMES} music tokens, got {frames}"
            )));
        }
        let rows = self.tokens.values.len() / self.tokens.width;
        let mut codes = Vec::with_capacity(frames * self.tokens.width);
        for &token in tokens {
            let row = usize::try_from(token).ok().filter(|&t| t < rows);
            let row = row.ok_or_else(|| input(format!("music token {token} is out of range")))?;
            codes.extend_from_slice(self.tokens.row(row));
        }
        let silent = self.silence.values.len() / LATENT_CHANNELS;
        let source: Vec<f32> = (0..frames)
            .flat_map(|i| self.silence.row(i % silent))
            .copied()
            .collect();
        let source = self.src_proj.forward(&source, frames)?;
        let mut fixed = Vec::with_capacity(3 * frames * h);
        for (i, row) in source.chunks_exact(h).enumerate() {
            fixed.extend_from_slice(row);
            fixed.extend_from_slice(&self.mask);
            // Every fifth frame, 0.2 s, carries its count; the rest row 0.
            let mark = if i % 5 == 0 { i / 5 + 1 } else { 0 };
            fixed.extend_from_slice(self.marks.row(mark));
        }
        Ok(Window {
            condition,
            fixed,
            music: self.token_proj.forward(&codes, frames)?,
            frames,
        })
    }

    /// The flow velocity at `time` for the latent state `x [frames, 128]`.
    pub fn velocity(&self, window: &Window<'_>, x: &[f32], time: f32) -> Result<Vec<f32>> {
        let (frames, h) = (window.frames, self.config.tower.hidden);
        if x.len() != frames * LATENT_CHANNELS {
            return Err(input("latent state does not match the window"));
        }
        let target = self.target_proj.forward(x, frames)?;
        let mut joined = Vec::with_capacity(4 * frames * h);
        for (a, b) in target.chunks_exact(h).zip(window.fixed.chunks_exact(3 * h)) {
            joined.extend_from_slice(a);
            joined.extend_from_slice(b);
        }
        let mut audio = self.proj_in.forward(&joined, frames)?;
        for (a, m) in audio.iter_mut().zip(&window.music) {
            *a += m;
        }
        let angle = |i: usize| {
            let rate = -(10000f32.ln()) * i as f32 / TIME_PAIRS as f32;
            time * rate.exp()
        };
        let wave: Vec<f32> = (0..TIME_PAIRS)
            .map(|i| angle(i).cos())
            .chain((0..TIME_PAIRS).map(|i| angle(i).sin()))
            .collect();
        let mut wave = self.time_in.forward(&wave, 1)?;
        ops::silu(&mut wave);

        let mut sequence = window.condition.prefix.clone();
        sequence.extend(self.time_out.forward(&wave, 1)?);
        let start = sequence.len() / h;
        sequence.extend(audio);
        let hidden = self.tower.forward(sequence, start)?;
        let hidden = self.proj_out.forward(&hidden[start * h..], frames)?;
        self.flow_head.forward(&hidden, frames)
    }

    /// Integrates one window and joins it to the latents it overlaps.
    ///
    /// `reference` holds the previous window's last latents, which the first
    /// rows of this window repeat. All but `redo` of them are held fixed;
    /// the `redo` rows are sampled again and cross-faded in. `noise` is
    /// [`window_noise`] or any `[frames.., 128]` draw. `progress` runs
    /// before each model evaluation and stops the run by failing.
    pub fn sample(
        &self,
        window: &Window<'_>,
        reference: &[f32],
        redo: usize,
        noise: &[f32],
        steps: usize,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<f32>> {
        const C: usize = LATENT_CHANNELS;
        let size = window.frames * C;
        if reference.len() % C != 0
            || reference.len() >= size
            || redo * C > reference.len()
            || noise.len() < size
            || steps == 0
        {
            return Err(input("window, overlap, noise or step count do not fit"));
        }
        let noise = &noise[..size];
        let locked = reference.len() - redo * C;
        let mut calls = 0;
        let mut velocity = |x: &[f32], time: f64| {
            progress(calls, 2 * steps)?;
            calls += 1;
            let mut x = x.to_vec();
            let (keep, add) = ((1.0 - time) as f32, time as f32);
            for ((x, r), n) in x[..locked].iter_mut().zip(reference).zip(noise) {
                *x = keep * r + add * n;
            }
            self.velocity(window, &x, time as f32)
        };
        let step = |x: &[f32], v: &[f32], h: f64| -> Vec<f32> {
            let h = h as f32;
            x.iter().zip(v).map(|(x, v)| x - h * v).collect()
        };
        let grid = time_grid(steps, self.config.shift);
        let mut x = noise.to_vec();
        for pair in grid.windows(2) {
            let (start, h) = (f64::from(pair[0]), f64::from(pair[0]) - f64::from(pair[1]));
            let first = velocity(&x, start)?;
            let middle = step(&x, &first, h / 2.0);
            x = step(&x, &velocity(&middle, start - h / 2.0)?, h);
        }
        x[..locked].copy_from_slice(&reference[..locked]);
        for row in 0..redo {
            // `linspace(0, 1, redo)`: the first row is all reference.
            let new = row as f32 / (redo - 1).max(1) as f32;
            let span = locked + row * C..locked + (row + 1) * C;
            for (x, r) in x[span.clone()].iter_mut().zip(&reference[span]) {
                *x = r * (1.0 - new) + *x * new;
            }
        }
        if let Some(at) = x.iter().position(|v| !v.is_finite()) {
            return Err(input(format!("sampled latent value {at} is not finite")));
        }
        Ok(x)
    }
}

/// The descending times the sampler visits, `steps + 1` from 1 to 0.
fn time_grid(steps: usize, shift: f32) -> Vec<f32> {
    let grid = (0..=steps).map(|i| (steps - i) as f32 / steps as f32);
    grid.map(|g| shift * g / (1.0 + (shift - 1.0) * g))
        .collect()
}

/// The noise of every window of a song: MLX's normal draw for `seed` at the
/// full window size. Shorter windows use its first rows.
pub fn window_noise(seed: u64) -> Vec<f32> {
    let low = -(1.0f32 - f32::EPSILON / 2.0);
    let uniforms: Vec<f32> = uniform01(Key::new(seed), WINDOW_FRAMES * LATENT_CHANNELS)
        .into_iter()
        .map(|u| (1.0 - low) * u + low)
        .collect();
    normal_from_uniform(&uniforms, DType::F32)
}
