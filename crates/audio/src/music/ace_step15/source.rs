//! Source audio for a restyle (upstream "cover"): its limits and the
//! preparation upstream applies before the VAE sees it.
//!
//! Reference: `IoAudioMixin._normalize_audio_to_stereo_48k` in
//! `acestep/core/generation/handler/io_audio.py` at the pinned commit:
//! mono is duplicated, the first two channels are kept, other rates are
//! resampled with `torchaudio.transforms.Resample` (sinc-Hann, kernel
//! computed in f64, f32 accumulation), then the result is clamped to
//! `[-1, 1]`. The shared resampler agrees within 1.1e-5 of full scale:
//! torchaudio rounds each kernel phase offset through f32, it does not.

use super::pipeline::SAMPLE_RATE;
use crate::resample::{resample_mono_sinc_hann, KernelComputation, SincHannOptions};
use crate::{Result, SpeechError};

/// Shortest source, in 48 kHz frames: 128 latent frames (5.12 s), the
/// shortest latent upstream generates. A shorter source would be padded
/// with silence and come back longer than it went in.
pub const MIN_SOURCE_FRAMES: usize = 128 * 1920;
/// Longest source in seconds: 48 kHz stereo at the audio session's input
/// cap.
pub const MAX_SOURCE_SECONDS: usize = 300;
/// [`MAX_SOURCE_SECONDS`] in 48 kHz frames.
pub const MAX_SOURCE_FRAMES: usize = MAX_SOURCE_SECONDS * SAMPLE_RATE as usize;
/// Channel counts accepted; channels past the second are dropped.
pub const MAX_SOURCE_CHANNELS: usize = 8;
/// Accepted input rates, as for the other audio inputs.
pub const SOURCE_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

/// Frames at 48 kHz for `frames` at `rate`, as the resampler sizes its
/// output (`ceil(frames * 48000 / rate)`).
pub fn frames_at_48k(frames: usize, rate: u32) -> usize {
    let out = (frames as u128 * u128::from(SAMPLE_RATE)).div_ceil(u128::from(rate.max(1)));
    usize::try_from(out).unwrap_or(usize::MAX)
}

/// Checks the shape and length of an interleaved source without reading
/// its samples, and returns its length in 48 kHz frames. Hosts call this
/// before queueing a job.
pub fn check_source(values: usize, sample_rate: u32, channels: usize) -> Result<usize> {
    let bad = |why: String| Err(SpeechError::Input { why });
    if !SOURCE_RATES.contains(&sample_rate) {
        return bad(format!(
            "source sample rate must be {} through {} Hz, got {sample_rate}",
            SOURCE_RATES.start(),
            SOURCE_RATES.end()
        ));
    }
    if !(1..=MAX_SOURCE_CHANNELS).contains(&channels) {
        return bad(format!(
            "source channels must be 1 through {MAX_SOURCE_CHANNELS}, got {channels}"
        ));
    }
    if values % channels != 0 {
        return bad(format!(
            "source has {values} samples, not a whole number of {channels}-channel frames"
        ));
    }
    let frames = frames_at_48k(values / channels, sample_rate);
    if !(MIN_SOURCE_FRAMES..=MAX_SOURCE_FRAMES).contains(&frames) {
        return bad(format!(
            "source is {:.2} s; a restyle needs {:.2} through {MAX_SOURCE_SECONDS} s",
            frames as f64 / f64::from(SAMPLE_RATE),
            MIN_SOURCE_FRAMES as f64 / f64::from(SAMPLE_RATE),
        ));
    }
    Ok(frames)
}

/// Interleaved `pcm` at `sample_rate` to channel-major `[2, frames]` at
/// 48 kHz, plus the frame count. No length limits: [`check_source`] owns
/// those.
pub fn prepare_source(pcm: &[f32], sample_rate: u32, channels: usize) -> Result<(Vec<f32>, usize)> {
    if channels == 0 || pcm.is_empty() || pcm.len() % channels != 0 {
        return Err(SpeechError::Input {
            why: format!(
                "source has {} samples for {channels} channels, expected whole frames",
                pcm.len()
            ),
        });
    }
    if pcm.iter().any(|v| !v.is_finite()) {
        return Err(SpeechError::Input {
            why: "source samples must be finite".into(),
        });
    }
    let options = SincHannOptions {
        computation: KernelComputation::Float64,
        ..SincHannOptions::default()
    };
    let mut out = Vec::new();
    for side in 0..2 {
        let channel = side.min(channels - 1);
        let mono: Vec<f32> = pcm
            .iter()
            .skip(channel)
            .step_by(channels)
            .copied()
            .collect();
        let mut mono = if sample_rate == SAMPLE_RATE {
            mono
        } else {
            resample_mono_sinc_hann(&mono, sample_rate, SAMPLE_RATE, &options).map_err(|e| {
                SpeechError::Input {
                    why: format!("resampling the source from {sample_rate} Hz: {e}"),
                }
            })?
        };
        for v in &mut mono {
            *v = v.clamp(-1.0, 1.0);
        }
        out.extend_from_slice(&mono);
    }
    let frames = out.len() / 2;
    Ok((out, frames))
}
