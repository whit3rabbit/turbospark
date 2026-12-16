//! Classifier-free guidance for the non-turbo ACE-Step 1.5 DiTs (SFT and
//! base): their schedule and upstream's APG.
//!
//! Reference, upstream at the pinned commit:
//!
//! - `models/sft/modeling_acestep_v15_base.py` `generate_audio`: the
//!   schedule `linspace(1, 0, steps + 1)` with the shift map, a second
//!   DiT row whose encoder states are all `null_condition_emb`, and the
//!   guided velocity only while `cfg_interval_start <= t <= end` (the
//!   conditional one otherwise);
//! - `models/common/apg_guidance.py` `apg_forward` with its defaults
//!   (`MomentumBuffer(-0.75)`, `norm_threshold=2.5`, `eta=0`) over the
//!   time axis (`dims=[1]`).
//!
//! Not ported: ADG (`use_adg`), the Heun and SDE samplers, velocity norm
//! clamping and EMA. Upstream's defaults leave all of them off.

use super::repaint::linspace;
use crate::{Result, SpeechError};

/// Upstream's guidance default and slider limits (`guidance_scale`).
pub const DEFAULT_SCALE: f32 = 7.0;
pub const MAX_SCALE: f32 = 15.0;
/// Upstream's step defaults: SFT 50, base 32, at most 200.
pub const SFT_STEPS: usize = 50;
pub const BASE_STEPS: usize = 32;
pub const MAX_STEPS: usize = 200;
/// `MomentumBuffer` and `apg_forward` defaults.
const MOMENTUM: f32 = -0.75;
const NORM_THRESHOLD: f32 = 2.5;
/// `torch.nn.functional.normalize`'s default epsilon.
const NORMALIZE_EPS: f64 = 1e-12;

/// How strongly, and over which timesteps, the prompt is followed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Guidance {
    /// `diffusion_guidance_scale`; 1 turns guidance off.
    pub scale: f32,
    /// `cfg_interval_start` / `cfg_interval_end`: guidance applies at
    /// timesteps `t` (1 is pure noise) with `start <= t <= end`.
    pub start: f32,
    pub end: f32,
}

impl Default for Guidance {
    fn default() -> Self {
        Self {
            scale: DEFAULT_SCALE,
            start: 0.0,
            end: 1.0,
        }
    }
}

impl Guidance {
    pub fn check(&self) -> Result<()> {
        let bad = |why: String| Err(SpeechError::Input { why });
        if !(1.0..=MAX_SCALE).contains(&self.scale) {
            return bad(format!(
                "guidance scale {} must be 1 through {MAX_SCALE}",
                self.scale
            ));
        }
        if !(0.0..=1.0).contains(&self.start)
            || !(0.0..=1.0).contains(&self.end)
            || self.start > self.end
        {
            return bad(format!(
                "guidance interval {} through {} must lie in 0 through 1 and not be reversed",
                self.start, self.end
            ));
        }
        Ok(())
    }

    /// `do_cfg_guidance`: whether a second, null-conditioned row runs.
    pub fn is_active(&self) -> bool {
        self.scale > 1.0
    }

    /// `t_curr >= start and t_curr <= end`, compared in f32 as torch
    /// compares a float32 tensor with a Python float.
    pub fn applies(&self, t: f32) -> bool {
        t >= self.start && t <= self.end
    }
}

/// The non-turbo schedule, `steps` timesteps from 1 down, the final 0
/// left out: `t = linspace(1, 0, steps + 1)` in f32, then
/// `shift * t / (1 + (shift - 1) * t)` when `shift != 1`, each operation
/// rounded to f32 as torch does with a Python scalar.
///
/// Upstream's shift is a Python float, so `shift - 1` is taken in f64
/// before torch rounds it. The f32 `shift` here is read back as the
/// decimal it prints as (1.7, not 1.70000005) to get the same f64.
pub fn schedule(steps: usize, shift: f32) -> Vec<f32> {
    let mut t = linspace(1.0, 0.0, steps + 1);
    t.pop();
    if shift != 1.0 {
        let decimal: f64 = shift.to_string().parse().unwrap_or(f64::from(shift));
        let less = (decimal - 1.0) as f32;
        for v in &mut t {
            let num = shift * *v;
            let den = 1.0 + less * *v;
            *v = num / den;
        }
    }
    t
}

/// `MomentumBuffer`: a running sum that decays by -0.75 per update. It
/// lives for one run and updates only on guided steps.
#[derive(Debug, Default, Clone)]
pub struct Momentum {
    running: Option<Vec<f32>>,
}

impl Momentum {
    /// `running = update + momentum * running` (starting from 0).
    fn update(&mut self, update: Vec<f32>) -> &[f32] {
        let next = match self.running.take() {
            None => update,
            Some(prev) => update
                .iter()
                .zip(&prev)
                .map(|(u, p)| u + MOMENTUM * p)
                .collect(),
        };
        self.running.insert(next)
    }
}

/// `apg_forward(cond, uncond, scale, momentum, dims=[1])` for time-major
/// `[frames, channels]` velocities: per channel, over time.
///
/// The difference is accumulated by [`Momentum`], each channel's norm is
/// capped at 2.5, its component parallel to `cond` is dropped (the
/// projection runs in f64, as upstream's), and `cond + (scale - 1) *` the
/// rest is returned.
pub fn apg(
    cond: &[f32],
    uncond: &[f32],
    scale: f32,
    momentum: &mut Momentum,
    frames: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let n = frames * channels;
    if cond.len() != n || uncond.len() != n || n == 0 {
        return Err(SpeechError::Input {
            why: format!(
                "guidance: {} and {} values for {frames} x {channels}",
                cond.len(),
                uncond.len()
            ),
        });
    }
    let diff: Vec<f32> = cond.iter().zip(uncond).map(|(c, u)| c - u).collect();
    let mut diff = momentum.update(diff).to_vec();

    for c in 0..channels {
        let column = (0..frames).map(|f| f * channels + c);
        // diff.norm(dim=1) in f32; accumulated wider than torch's
        // reduction, which differs only in the last bits.
        let sq: f64 = column
            .clone()
            .map(|i| f64::from(diff[i]) * f64::from(diff[i]))
            .sum();
        let norm = sq.sqrt() as f32;
        let factor = (NORM_THRESHOLD / norm).min(1.0);
        for i in column.clone() {
            diff[i] *= factor;
        }

        // project(diff, cond, dims=[1]) in f64.
        let cnorm: f64 = column
            .clone()
            .map(|i| f64::from(cond[i]) * f64::from(cond[i]))
            .sum::<f64>()
            .sqrt()
            .max(NORMALIZE_EPS);
        let dot: f64 = column
            .clone()
            .map(|i| f64::from(diff[i]) * (f64::from(cond[i]) / cnorm))
            .sum();
        for i in column {
            let parallel = dot * (f64::from(cond[i]) / cnorm);
            diff[i] = (f64::from(diff[i]) - parallel) as f32;
        }
    }
    // eta = 0: the orthogonal part alone. (scale - 1) is a Python float
    // times an f32 tensor: rounded to f32, then a separate add.
    let weight = (f64::from(scale) - 1.0) as f32;
    Ok(cond
        .iter()
        .zip(&diff)
        .map(|(c, d)| c + weight * d)
        .collect())
}
