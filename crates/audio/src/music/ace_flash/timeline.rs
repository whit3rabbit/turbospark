//! How a song is cut into overlapping windows and joined again.
//!
//! Transcribed from upstream `acemusic/timeline.py`, streaming mode: a first
//! window of 256 frames (10.24 s), then windows of up to 768 that repeat the
//! last 256 and add 512. Retakes and saved sessions are not ported.

use super::dit::LATENT_CHANNELS;
use crate::{Result, SpeechError};

pub const FRAME_RATE: usize = 25;
pub const SAMPLE_RATE: u32 = 48_000;
pub const SAMPLES_PER_FRAME: usize = SAMPLE_RATE as usize / FRAME_RATE;

/// Frames a window repeats, and frames it adds.
pub const CONTEXT: usize = 256;
pub const HOP: usize = 512;

/// Repeated frames that are sampled again and cross-faded.
pub const DEFAULT_REDO: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub overlap: usize,
    pub redo: usize,
    pub last: bool,
}

/// Song-level latents and audio across windows.
#[derive(Debug, Clone)]
pub struct Timeline {
    redo: usize,
    latent: Vec<f32>,
    /// Stereo samples already handed out.
    committed: usize,
    /// Decoded audio the next window may still change, interleaved.
    pending: Vec<f32>,
}

impl Timeline {
    pub fn new(redo: usize) -> Result<Self> {
        if ![12, 16, 32].contains(&redo) {
            return Err(fail("redo must be 12, 16 or 32 frames"));
        }
        Ok(Self {
            redo,
            latent: Vec::new(),
            committed: 0,
            pending: Vec::new(),
        })
    }

    fn frames(&self) -> usize {
        self.latent.len() / LATENT_CHANNELS
    }

    /// The next window over `available` music tokens, or `None` until
    /// enough have arrived. `closed` says no more will.
    pub fn next(&self, available: usize, closed: bool) -> Option<Span> {
        let previous = self.frames();
        let target = if previous == 0 {
            CONTEXT
        } else {
            previous + HOP
        };
        if available <= previous || (!closed && available < target) {
            return None;
        }
        let (end, overlap) = (available.min(target), previous.min(CONTEXT));
        Some(Span {
            start: previous - overlap,
            end,
            overlap,
            redo: overlap.min(self.redo),
            last: closed && end == available,
        })
    }

    /// The latents `span` repeats.
    pub fn reference(&self, span: &Span) -> &[f32] {
        &self.latent[span.start * LATENT_CHANNELS..]
    }

    /// The first sample of `span`, from its own start, worth decoding.
    pub fn decode_from(&self, span: &Span) -> usize {
        self.committed - span.start * SAMPLES_PER_FRAME
    }

    /// Takes the window's latents and its audio from [`Self::decode_from`]
    /// on, cross-fades the audio into what is pending, and returns the
    /// interleaved stereo no later window can change.
    pub fn accept(&mut self, span: &Span, latent: &[f32], mut pcm: Vec<f32>) -> Result<Vec<f32>> {
        let frames = span.end - span.start;
        let samples = frames * SAMPLES_PER_FRAME - self.decode_from(span);
        if self.frames() != span.start + span.overlap
            || latent.len() != frames * LATENT_CHANNELS
            || pcm.len() != 2 * samples
        {
            return Err(fail("window does not continue the timeline"));
        }
        let fade = (self.pending.len() / 2).min(samples);
        for i in 0..fade {
            let new = i as f32 / (fade - 1).max(1) as f32;
            for c in 2 * i..2 * i + 2 {
                pcm[c] = (1.0 - new) * self.pending[c] + new * pcm[c];
            }
        }
        // The next window repeats the last `CONTEXT` frames.
        let stable = if span.last {
            span.end
        } else {
            span.end.saturating_sub(CONTEXT)
        };
        let ready = (stable * SAMPLES_PER_FRAME)
            .saturating_sub(self.committed)
            .min(samples);
        self.committed += ready;
        self.pending = pcm.split_off(2 * ready);
        self.latent.truncate(span.start * LATENT_CHANNELS);
        self.latent.extend_from_slice(latent);
        Ok(pcm)
    }

    /// Releases the pending tail when the song ends exactly on a window.
    pub fn finish(&mut self) -> Vec<f32> {
        self.committed += self.pending.len() / 2;
        std::mem::take(&mut self.pending)
    }
}

fn fail(why: &str) -> SpeechError {
    SpeechError::Input {
        why: format!("ace_flash timeline: {why}"),
    }
}
