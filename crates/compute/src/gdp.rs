//! FP32 reference for `mistral_large5`'s gated DeltaProduct (GDP) linear
//! attention: the q/k L2 norm, the gate computation, the H-step delta
//! recurrence, and the Mamba2-order gated output norm. PORT-LOCAL: the Swift
//! engine has no architecture with this mechanism, so these functions are
//! the only contract the `gdp.metal` kernels have.
//!
//! Transcribed from oMLX's pure-MLX fallbacks (`omlx/patches/mistral_large5/
//! gdp.py`: `gdp_recurrence_ref`, `_gdp_gates`, `RMSNormGated`), not from
//! their fused Metal. Per token and head, with state `S[Dv, Dk]` in FP32:
//!
//! ```text
//! g      = exp(-exp(A_log[h]) * softplus(decay[h] + dt_bias[h]))
//! beta_m = sigmoid(beta_logit[h, m])            for m in 0..H
//! q      = q / sqrt(sum(q^2) + 1e-6) * Dk^-0.5
//! k_m    = k_m / sqrt(sum(k_m^2) + 1e-6)
//! S      = S * g
//! for m in 0..H:
//!     S += beta_m * outer(v_m - S @ k_m, k_m)
//! y      = S @ q
//! out    = rms_norm_group(y * silu(gate)) * w   (groups of Dv, w is [Hv*Dv])
//! ```
//!
//! With `H = 1` this is exactly the GDN delta step ([`crate::GdnReference`]);
//! the GPU test pins that bit for bit against `gdn_delta_step_decode`.
//!
//! **FP16 rounding points are part of the contract.** The kernels store the
//! normed q/k and `y` as `half`; [`gdp_qk_l2_norm`] and [`gdp_delta_step`]
//! round at exactly those places. oMLX keeps the normed q/k in FP32 (a
//! deviation of one half ulp per element; the GDN chain makes the same
//! choice). The gated norm's product and statistics stay FP32 in both.
//!
//! Buffer layouts (one row per token):
//! - `conv_out`: `[q: Hv*Dk][k: Hv*H*Dk][v: Hv*H*Dv]`, each head's `H` key
//!   (and value) vectors contiguous (`k.reshape(Hv, H, Dk)` in the reference).
//! - `decay_beta`: `[decay: Hv][beta_logit: Hv*H]` (`w_decay_beta`'s output).
//! - state: FP32 `[Hv, Dv, Dk]`.

use crate::gdn::{sigmoid, silu, softplus};
use foundation::LogitValue as F16;

/// The L2-norm epsilon `gdp_recurrence_ref` adds to `sum(x^2)`. Not the
/// model's `rms_norm_eps`, and added to the SUM, not the mean (GDN's RMS
/// form adds its 1e-6 to the mean).
pub const GDP_L2_EPS: f32 = 1e-6;

fn h(x: f32) -> f32 {
    F16::from_f32(x).to_f32()
}

/// GDP head geometry. Key and value head counts are equal (no GQA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpDims {
    /// Head count (`linear_num_key_heads == linear_num_value_heads`).
    pub num_heads: usize,
    /// `Dk`, per key vector.
    pub key_head_dim: usize,
    /// `Dv`, per value vector and per output head.
    pub value_head_dim: usize,
    /// `H`, the Householder steps per token (`linear_num_householder`).
    pub householder: usize,
}

impl GdpDims {
    /// `conv_out` row width: `Hv*Dk + Hv*H*Dk + Hv*H*Dv`.
    pub fn qkv_dim(&self) -> usize {
        let (n, dk, dv, hs) = self.parts();
        n * dk + n * hs * dk + n * hs * dv
    }

    /// `decay_beta` row width: `Hv * (1 + H)`.
    pub fn gate_dim(&self) -> usize {
        self.num_heads * (1 + self.householder)
    }

    /// `Hv * Dv`: the `y` width, the output gate width, `o_proj`'s columns.
    pub fn value_dim(&self) -> usize {
        self.num_heads * self.value_head_dim
    }

    /// State element count, `Hv * Dv * Dk`.
    pub fn state_len(&self) -> usize {
        self.num_heads * self.value_head_dim * self.key_head_dim
    }

    fn parts(&self) -> (usize, usize, usize, usize) {
        (
            self.num_heads,
            self.key_head_dim,
            self.value_head_dim,
            self.householder,
        )
    }
}

/// `(g[Hv], beta[Hv*H])` from one `decay_beta` row and the layer's FP32
/// `A_log` / `dt_bias`. No lower bound: the checkpoint's
/// `linear_decay_lower_bound` is `None`, and a family that sets one must be
/// refused until a kernel clamps `log g`.
pub fn gdp_gates(
    decay_beta: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    dims: GdpDims,
) -> (Vec<f32>, Vec<f32>) {
    let n = dims.num_heads;
    assert_eq!(decay_beta.len(), dims.gate_dim(), "decay_beta width");
    assert_eq!(a_log.len(), n, "A_log width");
    assert_eq!(dt_bias.len(), n, "dt_bias width");
    let g = (0..n)
        .map(|i| (-a_log[i].exp() * softplus(decay_beta[i] + dt_bias[i])).exp())
        .collect();
    let beta = decay_beta[n..].iter().map(|&b| sigmoid(b)).collect();
    (g, beta)
}

/// In place on one `conv_out` row: L2-normalizes every q head (then scales
/// by `Dk^-0.5`) and every key vector, rounding each result through FP16.
/// The value slice is untouched.
pub fn gdp_qk_l2_norm(conv_out: &mut [f32], dims: GdpDims) {
    let (n, dk, _, hs) = dims.parts();
    assert_eq!(conv_out.len(), dims.qkv_dim(), "conv_out width");
    let q_scale = 1.0 / (dk as f32).sqrt();
    for vector in 0..n * (1 + hs) {
        let base = vector * dk;
        let is_q = vector < n;
        let sumsq: f32 = conv_out[base..base + dk].iter().map(|x| x * x).sum();
        let inv = 1.0 / (sumsq + GDP_L2_EPS).sqrt();
        for x in &mut conv_out[base..base + dk] {
            *x = if is_q {
                h(*x * inv * q_scale)
            } else {
                h(*x * inv)
            };
        }
    }
}

/// One token of the recurrence. `conv_out` holds the NORMED q/k (as
/// [`gdp_qk_l2_norm`] leaves them) and the raw v; `g`/`beta` come from
/// [`gdp_gates`]. Advances `state` and returns `y[Hv*Dv]`, FP16-rounded.
pub fn gdp_delta_step(
    state: &mut [f32],
    conv_out: &[f32],
    g: &[f32],
    beta: &[f32],
    dims: GdpDims,
) -> Vec<f32> {
    let (n, dk, dv, hs) = dims.parts();
    assert_eq!(state.len(), dims.state_len(), "state size");
    assert_eq!(conv_out.len(), dims.qkv_dim(), "conv_out width");
    assert_eq!(g.len(), n, "g width");
    assert_eq!(beta.len(), n * hs, "beta width");
    let k_off = n * dk;
    let v_off = k_off + n * hs * dk;
    let mut y = vec![0.0f32; n * dv];
    for head in 0..n {
        let q = &conv_out[head * dk..(head + 1) * dk];
        for row in 0..dv {
            let s = &mut state[(head * dv + row) * dk..(head * dv + row + 1) * dk];
            for x in s.iter_mut() {
                *x *= g[head];
            }
            for m in 0..hs {
                let kb = k_off + (head * hs + m) * dk;
                let k = &conv_out[kb..kb + dk];
                let pred: f32 = s.iter().zip(k).map(|(a, b)| a * b).sum();
                let v = conv_out[v_off + (head * hs + m) * dv + row];
                let delta = beta[head * hs + m] * (v - pred);
                for (x, &kk) in s.iter_mut().zip(k) {
                    *x += delta * kk;
                }
            }
            y[head * dv + row] = h(s.iter().zip(q).map(|(a, b)| a * b).sum());
        }
    }
    y
}

/// Mamba2-order gated output norm (`RMSNormGated`):
/// `out = rms_norm_group(x * silu(gate)) * weight`, statistics over each
/// `group` consecutive elements, `weight` spanning the whole row (the
/// checkpoint's `o_norm.weight` is `[Hv*Dv]`, not `[Dv]`).
///
/// **The gate goes in BEFORE the norm.** Qwen's GDN norm is
/// `rms(x) * w * silu(gate)` ([`crate::GdnReference`]); swapping the order
/// changes every output, and the GPU test asserts that it does.
pub fn rms_norm_gated_group(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    group: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), gate.len(), "gate width");
    assert_eq!(x.len(), weight.len(), "weight width");
    assert!(
        group > 0 && x.len() % group == 0,
        "group must divide the row"
    );
    let gated: Vec<f32> = x.iter().zip(gate).map(|(&a, &z)| a * silu(z)).collect();
    let mut out = vec![0.0f32; x.len()];
    for (gi, chunk) in gated.chunks(group).enumerate() {
        let mean = chunk.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        for (i, &v) in chunk.iter().enumerate() {
            let at = gi * group + i;
            out[at] = v * inv * weight[at];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(hs: usize) -> GdpDims {
        GdpDims {
            num_heads: 2,
            key_head_dim: 4,
            value_head_dim: 2,
            householder: hs,
        }
    }

    #[test]
    fn widths_follow_the_householder_count() {
        let d = GdpDims {
            num_heads: 24,
            key_head_dim: 128,
            value_head_dim: 64,
            householder: 3,
        };
        // The real checkpoint: conv_dim 16896, w_decay_beta 96 rows.
        assert_eq!(d.qkv_dim(), 16896);
        assert_eq!(d.gate_dim(), 96);
        assert_eq!(d.value_dim(), 1536);
    }

    #[test]
    fn a_unit_key_with_beta_one_writes_v_exactly() {
        // beta = 1 and a unit key make the delta rule an exact overwrite of
        // the key's direction: S k = v after the step, whatever S was.
        let d = dims(1);
        let mut state: Vec<f32> = (0..d.state_len()).map(|i| i as f32 * 0.1).collect();
        let mut conv = vec![0.0f32; d.qkv_dim()];
        let k_off = d.num_heads * d.key_head_dim;
        let v_off = k_off + d.num_heads * d.key_head_dim;
        for head in 0..2 {
            conv[head * 4] = 1.0; // q = e0
            conv[k_off + head * 4] = 1.0; // k = e0
            conv[v_off + head * 2] = 0.5;
            conv[v_off + head * 2 + 1] = -0.25;
        }
        let y = gdp_delta_step(&mut state, &conv, &[1.0, 1.0], &[1.0, 1.0], d);
        assert_eq!(y, vec![0.5, -0.25, 0.5, -0.25]);
    }

    #[test]
    fn every_householder_step_moves_the_state() {
        // Dropping the last step must change y: the second step writes a
        // different key direction.
        let d = dims(2);
        let conv: Vec<f32> = (0..d.qkv_dim())
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1)
            .collect();
        let mut normed = conv.clone();
        gdp_qk_l2_norm(&mut normed, d);
        let mut s2 = vec![0.0f32; d.state_len()];
        let y2 = gdp_delta_step(&mut s2, &normed, &[0.9, 0.8], &[0.5, 0.6, 0.7, 0.4], d);
        let mut s1 = vec![0.0f32; d.state_len()];
        let y1 = gdp_delta_step(&mut s1, &normed, &[0.9, 0.8], &[0.5, 0.0, 0.7, 0.0], d);
        assert_ne!(y1, y2);
    }

    #[test]
    fn q_is_unit_norm_times_dk_inverse_sqrt() {
        let d = dims(1);
        let mut conv = vec![3.0f32; d.qkv_dim()];
        gdp_qk_l2_norm(&mut conv, d);
        // q = 3 / sqrt(36) * 0.5 = 0.25; k = 0.5; v untouched.
        assert!((conv[0] - 0.25).abs() < 1e-3);
        assert!((conv[8] - 0.5).abs() < 1e-3);
        assert_eq!(conv[d.qkv_dim() - 1], 3.0);
    }

    #[test]
    fn gates_match_the_formula() {
        let d = dims(1);
        let (g, beta) = gdp_gates(&[0.0, 30.0, 0.0, 2.0], &[0.0, 0.0], &[0.0, 0.0], d);
        assert!((g[0] - 0.5).abs() < 1e-6); // exp(-ln 2)
        assert!(g[1] < 1e-12); // softplus(30) = 30
        assert_eq!(beta[0], 0.5);
        assert!((beta[1] - 0.880_797).abs() < 1e-5);
    }

    #[test]
    fn gated_norm_applies_the_gate_before_the_statistic() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let gate = [5.0f32, -1.0, 0.5, 2.0];
        let w = [1.0f32; 4];
        let mamba2 = rms_norm_gated_group(&x, &gate, &w, 4, 1e-5);
        let gated: Vec<f32> = x.iter().zip(&gate).map(|(a, z)| a * silu(*z)).collect();
        let ms = gated.iter().map(|v| v * v).sum::<f32>() / 4.0;
        for i in 0..4 {
            assert!((mamba2[i] - gated[i] / (ms + 1e-5).sqrt()).abs() < 1e-6);
        }
        // Qwen's order (norm, then gate) gives a different vector.
        let xs = x.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let qwen: Vec<f32> = (0..4)
            .map(|i| x[i] / (xs + 1e-5).sqrt() * silu(gate[i]))
            .collect();
        assert!(mamba2.iter().zip(&qwen).any(|(a, b)| (a - b).abs() > 0.1));
    }
}
