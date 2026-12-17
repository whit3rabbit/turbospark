//! Repaint and extend (upstream task `repaint`, balanced mode): regenerate
//! one region of a source song and keep the rest.
//!
//! Reference, upstream at the pinned commit:
//!
//! - `generate_music.py` `_resolve_repaint_config`: one strength sets the
//!   injection ratio, the latent crossfade and the waveform crossfade;
//! - `padding_utils.py`: a region that ends past the source pads the
//!   source with zeros (extend);
//! - `conditioning_masks.py`: the region in latent frames, the source
//!   latents with the region replaced by the silence latent, and a 0/1
//!   chunk mask in the 64 context channels;
//! - `modeling_acestep_v15_turbo.py` `_repaint_step_injection` and
//!   `_repaint_boundary_blend`: outside the region the sampler is pulled
//!   back to the noised source for the first steps, and the result is
//!   blended into the source over a few frames at each edge;
//! - `repaint_waveform_splice.py`: after decode, the source waveform
//!   replaces everything outside the region, with a short crossfade.
//!
//! The ramps reproduce torch's CPU `linspace`, which computes each value
//! with one fused multiply-add.

use super::pipeline::{MAX_DURATION_SECONDS, SAMPLE_RATE};
use crate::{Result, SpeechError};

/// Latent hop of the Oobleck VAE in 48 kHz samples.
const HOP: f64 = 1920.0;

/// One region to regenerate. A region that ends past the source extends
/// the song: the source is padded with silence up to `end_seconds`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repaint {
    /// Seconds from the start of the source, 0 or more.
    pub start_seconds: f64,
    /// Seconds from the start of the source, after `start_seconds`.
    pub end_seconds: f64,
    /// Upstream `repaint_strength` (balanced mode), 0 through 1: 0 keeps
    /// the most of the source at the edges of the region, 1 the least.
    /// Upstream's default is 0.5.
    pub strength: f64,
}

/// Upstream's default `repaint_strength`.
pub const DEFAULT_STRENGTH: f64 = 0.5;

/// What one strength sets (`_resolve_repaint_config("balanced", s)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepaintConfig {
    /// Share of the steps that re-inject the noised source outside the
    /// region.
    pub injection_ratio: f64,
    /// Latent frames blended into the source at each edge of the region.
    pub crossfade_frames: usize,
    /// Seconds of waveform crossfade at each edge of the splice.
    pub wav_crossfade_seconds: f64,
}

impl Repaint {
    /// Checks the region and strength against a source of
    /// `source_seconds`.
    pub fn check(&self, source_seconds: f64) -> Result<()> {
        let (s, e) = (self.start_seconds, self.end_seconds);
        let bad = |why: String| Err(SpeechError::Input { why });
        if !(s.is_finite() && e.is_finite()) || s < 0.0 || e <= s {
            return bad(format!(
                "repaint region {s} through {e} s must start at 0 or later and end after it starts"
            ));
        }
        // Starting at the end is an extend; later would leave a gap.
        if s > source_seconds {
            return bad(format!(
                "repaint region starts at {s} s, past the {source_seconds:.2} s source"
            ));
        }
        if e > MAX_DURATION_SECONDS {
            return bad(format!(
                "repaint region ends at {e} s; a song is at most {MAX_DURATION_SECONDS} s"
            ));
        }
        if !(0.0..=1.0).contains(&self.strength) {
            return bad(format!(
                "repaint strength {} must be 0 through 1",
                self.strength
            ));
        }
        Ok(())
    }

    /// The balanced-mode settings for this strength.
    pub fn config(&self) -> RepaintConfig {
        let inv = 1.0 - self.strength.clamp(0.0, 1.0);
        RepaintConfig {
            injection_ratio: inv,
            // Python's round() rounds a tie to even (12.5 -> 12).
            crossfade_frames: (25.0 * inv).round_ties_even() as usize,
            wav_crossfade_seconds: 0.05 * inv,
        }
    }

    /// Zero samples appended to a source of `samples` 48 kHz frames so it
    /// reaches the end of the region (`padding_utils.py`).
    pub fn right_padding(&self, samples: usize) -> usize {
        let source_seconds = samples as f64 / f64::from(SAMPLE_RATE);
        let pad = (self.end_seconds - source_seconds).max(0.0);
        (pad * f64::from(SAMPLE_RATE)) as usize
    }

    /// The region in latent frames `[start, end)` of a `frames`-long
    /// latent, clamped as `_build_chunk_masks_and_src_latents` does.
    pub fn latent_region(&self, frames: usize) -> (usize, usize) {
        let at = |seconds: f64| py_floordiv(seconds * f64::from(SAMPLE_RATE), HOP) as i64;
        let last = frames as i64 - 1;
        let start = at(self.start_seconds).min(last).max(0);
        let end = at(self.end_seconds).min(frames as i64).max(start + 1);
        (start as usize, end as usize)
    }
}

/// Steps that inject: `round(ratio * steps)`, a tie to even.
pub fn injection_steps(ratio: f64, steps: usize) -> usize {
    (ratio * steps as f64).round_ties_even().max(0.0) as usize
}

/// Python's float `//` (`float_floor_div`) for `a >= 0` and `b > 0`, which
/// can differ from `(a / b).floor()` when the quotient rounds up to a
/// whole number.
fn py_floordiv(a: f64, b: f64) -> f64 {
    let div = (a - a % b) / b;
    let floor = div.floor();
    if div - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// `torch.linspace(start, end, n + 2)[1:-1]` as torch's CPU kernel
/// computes it in float32 (see [`linspace`]).
pub fn linspace_inner(start: f32, end: f32, n: usize) -> Vec<f32> {
    let mut all = linspace(start, end, n + 2);
    all.truncate(n + 1);
    all.remove(0);
    all
}

/// `torch.linspace(start, end, steps)` as torch's CPU kernel computes it
/// in float32: the first half from `start`, the second half from `end`,
/// each one fused multiply-add. `steps` of 0 or 1 give `[]` or `[start]`.
pub fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps < 2 {
        return vec![start; steps];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                step.mul_add(i as f32, start)
            } else {
                (-step).mul_add((steps - i - 1) as f32, end)
            }
        })
        .collect()
}

/// The soft mask of `_repaint_boundary_blend` / the splice mask: 1 in
/// `[start, end)`, ramps of up to `fade` over each side, 0 elsewhere.
fn soft_mask(len: usize, start: usize, end: usize, fade: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; len];
    mask[start..end].fill(1.0);
    if fade == 0 {
        return mask;
    }
    let from = start.saturating_sub(fade);
    mask[from..start].copy_from_slice(&linspace_inner(0.0, 1.0, start - from));
    let to = (end + fade).min(len);
    mask[end..to].copy_from_slice(&linspace_inner(1.0, 0.0, to - end));
    mask
}

/// `_repaint_boundary_blend`: `m * x + (1 - m) * clean` per frame, with a
/// ramp of `crossfade_frames` at each edge of `region`. `x` and `clean`
/// are time-major `[frames, width]`. Upstream skips the blend when the
/// crossfade is 0 and when the region covers every frame.
pub fn boundary_blend(
    x: &mut [f32],
    clean: &[f32],
    width: usize,
    region: (usize, usize),
    crossfade_frames: usize,
) {
    let frames = x.len() / width;
    if crossfade_frames == 0 || (region.0 == 0 && region.1 >= frames) {
        return;
    }
    let soft = soft_mask(frames, region.0, region.1, crossfade_frames);
    for (f, &m) in soft.iter().enumerate() {
        let rows = f * width..(f + 1) * width;
        for (xv, &c) in x[rows.clone()].iter_mut().zip(&clean[rows]) {
            *xv = m * *xv + (1.0 - m) * c;
        }
    }
}

/// `apply_repaint_waveform_splice`: outside the region, the decoded
/// `pred` (channel-major `[channels, pred_samples]`) takes the source
/// `src` (`[channels, src_samples]`), crossfading over
/// `int(wav_crossfade_seconds * 48000)` samples. Only the first
/// `min(pred, src)` samples are spliced; a longer prediction keeps its
/// tail. Skipped when the region covers the whole overlap.
pub fn waveform_splice(
    pred: &mut [f32],
    pred_samples: usize,
    src: &[f32],
    src_samples: usize,
    repaint: &Repaint,
    wav_crossfade_seconds: f64,
) -> Result<()> {
    if pred_samples == 0
        || src_samples == 0
        || pred.len() % pred_samples != 0
        || src.len() % src_samples != 0
        || pred.len() / pred_samples != src.len() / src_samples
    {
        return Err(SpeechError::Input {
            why: "splice needs prediction and source with the same channel count".into(),
        });
    }
    let channels = pred.len() / pred_samples;
    let rate = f64::from(SAMPLE_RATE);
    let len = pred_samples.min(src_samples);
    let start = ((repaint.start_seconds * rate) as usize).min(len);
    let end = ((repaint.end_seconds * rate) as usize).min(len).max(start);
    if start == 0 && end >= len {
        return Ok(());
    }
    let fade = (wav_crossfade_seconds * rate) as usize;
    let mask = soft_mask(len, start, end, fade);
    for c in 0..channels {
        let p = &mut pred[c * pred_samples..c * pred_samples + len];
        let s = &src[c * src_samples..c * src_samples + len];
        for ((pv, &sv), &m) in p.iter_mut().zip(s).zip(&mask) {
            *pv = m * *pv + (1.0 - m) * sv;
        }
    }
    Ok(())
}
