//! FP32 reference for `nemotron_h`'s Mamba-2 mixer: the causal depthwise conv
//! with a bias, and the selective state step. PORT-LOCAL: the Swift engine has
//! no such layer, so these functions are the contract of
//! `shaders/nemotron_h.metal`. The gated output norm is
//! [`crate::rms_norm_gated_group`], unchanged.
//!
//! Transcribed from mlx-lm `nemotron_h.py` / `mamba2.py` and checked against
//! llama.cpp's `ggml_compute_forward_ssm_scan` (`docs/NEMOTRON_H_PHASE0.md`).
//! Per token, with state `S[heads, head_dim, state]` in FP32 and
//! `group = head / (heads / groups)`:
//!
//! ```text
//! [X | B | C] = silu(causal_depthwise_conv(u) + conv_bias)
//! dt = softplus(dt_raw + dt_bias[h])
//! S  = exp(-exp(A_log[h]) * dt) * S + dt * X[h, d] * B[group, :]
//! y  = S @ C[group, :] + D[h] * X[h, d]
//! ```
//!
//! **FP16 rounding points are part of the contract**: the conv output and `y`
//! are stored as `half`; the state is not.

use crate::gdn::{silu, softplus};
use foundation::LogitValue as F16;

fn h(x: f32) -> f32 {
    F16::from_f32(x).to_f32()
}

/// Mamba-2 head geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Dims {
    pub num_heads: usize,
    pub head_dim: usize,
    /// States per inner channel (`ssm_state_size`).
    pub state_size: usize,
    /// `B`/`C` groups (`n_groups`), each serving `num_heads / num_groups`
    /// consecutive heads.
    pub num_groups: usize,
}

impl Mamba2Dims {
    /// `X`'s width, and the output gate's.
    pub fn inner_size(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// The conv's width: `[X | B | C]`.
    pub fn conv_channels(&self) -> usize {
        self.inner_size() + 2 * self.num_groups * self.state_size
    }

    /// State element count.
    pub fn state_len(&self) -> usize {
        self.inner_size() * self.state_size
    }
}

/// One token of the conv. `tail` holds the previous `taps - 1` raw rows,
/// oldest first, and is advanced; `weight` is `[channels, taps]`.
pub fn mamba2_conv_step(tail: &mut [f32], row: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let channels = row.len();
    let taps = weight.len() / channels;
    assert_eq!(weight.len(), channels * taps, "conv weight shape");
    assert_eq!(bias.len(), channels, "conv bias width");
    assert_eq!(tail.len(), (taps - 1) * channels, "conv tail shape");
    let out = (0..channels)
        .map(|c| {
            let history: f32 = (0..taps - 1)
                .map(|j| tail[j * channels + c] * weight[c * taps + j])
                .sum();
            h(silu(
                history + row[c] * weight[c * taps + taps - 1] + bias[c],
            ))
        })
        .collect();
    tail.copy_within(channels.., 0);
    let last = tail.len() - channels;
    tail[last..].copy_from_slice(row);
    out
}

/// One token of the state step. `conv_out` is `[X | B | C]`. Advances `state`
/// and returns `y[heads * head_dim]`, FP16-rounded.
pub fn mamba2_state_step(
    state: &mut [f32],
    conv_out: &[f32],
    dt: &[f32],
    a_log: &[f32],
    d: &[f32],
    dt_bias: &[f32],
    dims: Mamba2Dims,
) -> Vec<f32> {
    let (n, hd, ss) = (dims.num_heads, dims.head_dim, dims.state_size);
    assert_eq!(state.len(), dims.state_len(), "state size");
    assert_eq!(conv_out.len(), dims.conv_channels(), "conv_out width");
    for v in [dt, a_log, d, dt_bias] {
        assert_eq!(v.len(), n, "per-head width");
    }
    let (x, bc) = conv_out.split_at(dims.inner_size());
    let (b, c) = bc.split_at(dims.num_groups * ss);
    let heads_per_group = n / dims.num_groups;
    let mut y = vec![0.0f32; n * hd];
    for head in 0..n {
        let step = softplus(dt[head] + dt_bias[head]);
        let decay = (-a_log[head].exp() * step).exp();
        let group = (head / heads_per_group) * ss;
        for i in head * hd..(head + 1) * hd {
            let mut sum = 0.0f32;
            for (k, s) in state[i * ss..(i + 1) * ss].iter_mut().enumerate() {
                *s = *s * decay + x[i] * step * b[group + k];
                sum += *s * c[group + k];
            }
            y[i] = h(sum + x[i] * d[head]);
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: Mamba2Dims = Mamba2Dims {
        num_heads: 4,
        head_dim: 1,
        state_size: 2,
        num_groups: 2,
    };

    #[test]
    fn widths_match_the_published_checkpoint() {
        let d = Mamba2Dims {
            num_heads: 64,
            head_dim: 64,
            state_size: 128,
            num_groups: 8,
        };
        assert_eq!((d.inner_size(), d.conv_channels()), (4096, 6144));
        assert_eq!(d.state_len() * 4, 2 << 20);
    }

    #[test]
    fn the_conv_reads_oldest_first_and_adds_its_bias() {
        // One channel, three taps, a weight that names its tap.
        let mut tail = vec![1.0, 10.0];
        let out = mamba2_conv_step(&mut tail, &[100.0], &[3.0, 2.0, 1.0], &[0.5]);
        assert_eq!(out, vec![h(silu(3.0 + 20.0 + 100.0 + 0.5))]);
        assert_eq!(tail, vec![10.0, 100.0]);
    }

    /// Consecutive heads share a group: heads 0 and 1 read group 0.
    #[test]
    fn heads_map_to_groups_in_runs() {
        let mut state = vec![0.0; DIMS.state_len()];
        // X = 1 everywhere, B = (1, 0) in group 0 and (0, 1) in group 1, C = 1.
        let conv = [1., 1., 1., 1., 1., 0., 0., 1., 1., 1., 1., 1.];
        // softplus(0) = ln 2 is the step.
        let y = mamba2_state_step(
            &mut state, &conv, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0; 4], DIMS,
        );
        let ln2 = std::f32::consts::LN_2;
        assert_eq!(state, vec![ln2, 0., ln2, 0., 0., ln2, 0., ln2]);
        assert_eq!(y, vec![h(ln2); 4]);
    }

    #[test]
    fn the_state_decays_by_exp_of_minus_exp_a_log() {
        let mut state = vec![1.0; DIMS.state_len()];
        let conv = [0.0; 12];
        mamba2_state_step(
            &mut state, &conv, &[0.0; 4], &[0.0; 4], &[9.0; 4], &[0.0; 4], DIMS,
        );
        // exp(-1 * ln 2) = 1/2, and a zero X writes nothing.
        assert!(state.iter().all(|s| (s - 0.5).abs() < 1e-6), "{state:?}");
    }
}
