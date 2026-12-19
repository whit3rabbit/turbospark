//! FP32 reference for `mistral_large5`'s wide residual streams and its
//! clamped squared-ReLU activation. PORT-LOCAL: the Swift engine has no
//! architecture with either, so these functions are the only contract the
//! `mistral5.metal` kernels have.
//!
//! Transcribed from oMLX's pure-MLX fallbacks (`omlx/patches/mistral_large5/
//! kernels.py`: the `mx.*` branches of `wide_read_rms_norm`, `wide_write`
//! and `clamped_relu2_fast`). Streams are `[S][D]` per row (`S = 3`,
//! `D = 3072` on the real checkpoint):
//!
//! ```text
//! read(logit, w):  mix = io(sum_s sigmoid(logit_s) * streams_s)
//!                  out = half(mix * rsqrt(mean(mix^2) + eps) * w)
//! write:           streams_s = io(streams_s * (1 - max_forget * sigmoid(-retention_s))
//!                                 + update * 2 * sigmoid(write_s))
//! crelu2(x):       c = half(clamp * tanh(x / clamp)); out = half(max(c, 0)^2)
//! ```
//!
//! `io` rounds to the stream storage type ([`StreamDtype`]). oMLX rounds the
//! mix to the stream dtype before its RMSNorm; with FP32 streams that
//! rounding is the identity. Deviations from oMLX, all within one rounding:
//! the `sigmoid(read_logit)` factor stays FP32 (oMLX rounds it to the stream
//! dtype first), and the norm output takes one rounding after the weight
//! multiply (this engine's `rmsnorm_bf16w` convention) where `mx.fast.rms_norm`
//! rounds before it as well.

use crate::gdn::sigmoid;
use foundation::LogitValue as F16;

fn h(x: f32) -> f32 {
    F16::from_f32(x).to_f32()
}

/// Storage type of the wide residual streams. FP16 is the engine's default
/// activation type; FP32 is the fallback if the real model's streams near
/// FP16's range (oMLX runs them in BF16, whose range is FP32's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDtype {
    /// `half` storage; every stream write and the read mix round to FP16.
    F16,
    /// `float` storage; no rounding at the stream write or the mix.
    F32,
}

impl StreamDtype {
    /// Rounds `x` to this storage type.
    pub fn round(self, x: f32) -> f32 {
        match self {
            Self::F16 => h(x),
            Self::F32 => x,
        }
    }
}

/// One wide read plus RMSNorm over `rows` rows of `[S][D]` streams:
/// returns `[rows][D]`, FP16-rounded (the GEMV input type).
pub fn wide_read_rms(
    streams: &[f32],
    num_streams: usize,
    read_logit: &[f32],
    weight: &[f32],
    eps: f32,
    io: StreamDtype,
) -> Vec<f32> {
    let d = weight.len();
    assert_eq!(read_logit.len(), num_streams, "read_logit width");
    assert!(d > 0 && num_streams > 0, "empty streams");
    assert_eq!(streams.len() % (num_streams * d), 0, "streams shape");
    let factors: Vec<f32> = read_logit.iter().map(|&l| sigmoid(l)).collect();
    let mut out = Vec::with_capacity(streams.len() / num_streams);
    for row in streams.chunks(num_streams * d) {
        let mix: Vec<f32> = (0..d)
            .map(|i| {
                let sum: f32 = (0..num_streams).map(|s| row[s * d + i] * factors[s]).sum();
                io.round(sum)
            })
            .collect();
        let mean = mix.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        out.extend(mix.iter().zip(weight).map(|(&m, &w)| h(m * inv * w)));
    }
    out
}

/// Two reads of the same streams (the attention read and the MoE shortcut
/// read), as `wide_read2_rms` fuses them. Equal to two [`wide_read_rms`]
/// calls by definition; the GPU test holds the fused kernel to that bit for
/// bit.
#[allow(clippy::too_many_arguments)]
pub fn wide_read2_rms(
    streams: &[f32],
    num_streams: usize,
    read_logit1: &[f32],
    weight1: &[f32],
    read_logit2: &[f32],
    weight2: &[f32],
    eps: f32,
    io: StreamDtype,
) -> (Vec<f32>, Vec<f32>) {
    (
        wide_read_rms(streams, num_streams, read_logit1, weight1, eps, io),
        wide_read_rms(streams, num_streams, read_logit2, weight2, eps, io),
    )
}

/// Retention-discounted write of one `[D]` update per row into `rows` rows
/// of `[S][D]` streams, in place.
#[allow(clippy::too_many_arguments)]
pub fn wide_write(
    streams: &mut [f32],
    num_streams: usize,
    hidden: usize,
    update: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
    io: StreamDtype,
) {
    assert_eq!(write_logit.len(), num_streams, "write_logit width");
    assert_eq!(retention_logit.len(), num_streams, "retention_logit width");
    let d = hidden;
    assert!(d > 0 && update.len() % d == 0, "update shape");
    let rows = update.len() / d;
    assert_eq!(streams.len(), rows * num_streams * d, "streams shape");
    let write_w: Vec<f32> = write_logit.iter().map(|&l| 2.0 * sigmoid(l)).collect();
    let retention: Vec<f32> = retention_logit
        .iter()
        .map(|&l| 1.0 - max_forget * sigmoid(-l))
        .collect();
    for r in 0..rows {
        for s in 0..num_streams {
            for i in 0..d {
                let at = (r * num_streams + s) * d + i;
                streams[at] = io.round(streams[at] * retention[s] + update[r * d + i] * write_w[s]);
            }
        }
    }
}

/// Mistral Large 5's clamped squared ReLU:
/// `c = half(clamp * tanh(x / clamp))`, then `half(max(c, 0)^2)`.
/// `clamp` is `activation_tanh_clamp_scale` (16 on the real checkpoint).
/// The clamp bounds the output by `clamp^2` (256 at 16), inside FP16.
pub fn crelu2(x: f32, clamp: f32) -> f32 {
    let c = h(clamp * (x / clamp).tanh());
    let r = c.max(0.0);
    h(r * r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crelu2_saturates_at_the_clamp_squared() {
        assert_eq!(crelu2(1e6, 16.0), 256.0);
        assert_eq!(crelu2(-1e6, 16.0), 0.0);
        assert_eq!(crelu2(0.0, 16.0), 0.0);
        // Small x: tanh is near-linear, so crelu2 ~ relu(x)^2.
        assert!((crelu2(0.5, 16.0) - 0.25).abs() < 1e-3);
        // The clamp is a parameter, not a constant.
        assert_eq!(crelu2(1e6, 4.0), 16.0);
    }

    #[test]
    fn write_matches_hand_values() {
        // write_logit 0 -> weight 1; retention_logit 0 -> 1 - 0.1 * 0.5.
        let mut streams = vec![2.0f32, 4.0, 6.0];
        wide_write(
            &mut streams,
            3,
            1,
            &[1.0],
            &[0.0; 3],
            &[0.0; 3],
            0.1,
            StreamDtype::F32,
        );
        assert_eq!(
            streams,
            vec![2.0 * 0.95 + 1.0, 4.0 * 0.95 + 1.0, 6.0 * 0.95 + 1.0]
        );
    }
}
