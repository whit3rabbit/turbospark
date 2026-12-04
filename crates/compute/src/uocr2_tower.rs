//! CPU references and host arithmetic for Unlimited-OCR-2's SAM and CLIP
//! towers. `conv2d` and `relpos_attention` are the contracts of the kernels in
//! `crates/gpu/src/shaders/vision.metal`. The two table builders run live: a
//! position table is built once per view size, not per token.

/// CLIP's activation (upstream `quick_gelu`). NOT either GELU the qwen tower
/// uses: `x * sigmoid(1.702 x)` differs from them by up to about 2e-2.
pub fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// `[h, w, c_in]` to `[h', w', c_out]`, with `weight` `[out, kh, kw, in]`
/// (MLX layout) and zero padding.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    x: &[f32],
    (h, w, c_in): (usize, usize, usize),
    weight: &[f32],
    (c_out, kh, kw): (usize, usize, usize),
    stride: usize,
    pad: usize,
    bias: Option<&[f32]>,
) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 * pad - kh) / stride + 1;
    let ow = (w + 2 * pad - kw) / stride + 1;
    let mut out = vec![0.0f32; oh * ow * c_out];
    for oy in 0..oh {
        for ox in 0..ow {
            for c in 0..c_out {
                let mut sum = 0.0f32;
                for ky in 0..kh {
                    for kx in 0..kw {
                        let (sy, sx) = (oy * stride + ky, ox * stride + kx);
                        if sy < pad || sx < pad || sy - pad >= h || sx - pad >= w {
                            continue;
                        }
                        let src = ((sy - pad) * w + (sx - pad)) * c_in;
                        let wgt = ((c * kh + ky) * kw + kx) * c_in;
                        for i in 0..c_in {
                            sum += x[src + i] * weight[wgt + i];
                        }
                    }
                }
                out[(oy * ow + ox) * c_out + c] = sum + bias.map_or(0.0, |b| b[c]);
            }
        }
    }
    (out, oh, ow)
}

/// A relative-position table of `rel.len() / dim` entries resampled to `want`
/// entries, linear and half-pixel centred (`F.interpolate(mode="linear")`,
/// upstream's `get_rel_pos`). Returned unchanged when the length already fits.
/// Shrinking is what a 640 view does to a global block's 127 entries; growing is
/// what a 2048 view does (127 to 255).
pub fn rel_pos_resample(rel: &[f32], dim: usize, want: usize) -> Vec<f32> {
    let have = rel.len() / dim;
    if have == want {
        return rel.to_vec();
    }
    let scale = have as f32 / want as f32;
    let mut out = Vec::with_capacity(want * dim);
    for i in 0..want {
        let at = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
        let lo = (at.floor() as usize).min(have - 1);
        let hi = (lo + 1).min(have - 1);
        let t = at - lo as f32;
        for d in 0..dim {
            out.push(rel[lo * dim + d] * (1.0 - t) + rel[hi * dim + d] * t);
        }
    }
    out
}

/// SAM's decomposed relative-position table for one axis of `size`:
/// `[size, size, dim]`, indexed by `(query, key)`, from the table
/// [`rel_pos_resample`] fits to `2 * size - 1` entries.
pub fn rel_pos_table(rel: &[f32], dim: usize, size: usize) -> Vec<f32> {
    let resampled = rel_pos_resample(rel, dim, 2 * size - 1);
    let mut table = Vec::with_capacity(size * size * dim);
    for q in 0..size {
        for k in 0..size {
            let at = q + size - 1 - k;
            table.extend_from_slice(&resampled[at * dim..(at + 1) * dim]);
        }
    }
    table
}

fn cubic(x: f32) -> f32 {
    const A: f32 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn axis_weights(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f32 / to as f32;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    (0..to)
        .map(|i| {
            let center = (i as f32 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(from);
            let mut w: Vec<f32> = (lo..hi)
                .map(|k| cubic((k as f32 + 0.5 - center) / fs))
                .collect();
            let total: f32 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= total);
            (lo, w)
        })
        .collect()
}

/// Antialiased bicubic of a `[side, side, dim]` position table, Pillow's kernel
/// (`a = -0.5`), which is `F.interpolate(..., antialias=True)` and upstream's
/// `bicubic_interpolate`. Width, then height, as Pillow runs them.
pub fn bicubic_resize_antialias(src: &[f32], side: usize, dim: usize, to: usize) -> Vec<f32> {
    if side == to {
        return src.to_vec();
    }
    let weights = axis_weights(side, to);
    let mut horizontal = vec![0.0f32; side * to * dim];
    for y in 0..side {
        for (x, (lo, w)) in weights.iter().enumerate() {
            for (j, wt) in w.iter().enumerate() {
                let at = (y * side + lo + j) * dim;
                for d in 0..dim {
                    horizontal[(y * to + x) * dim + d] += wt * src[at + d];
                }
            }
        }
    }
    let mut out = vec![0.0f32; to * to * dim];
    for (y, (lo, w)) in weights.iter().enumerate() {
        for x in 0..to {
            for (j, wt) in w.iter().enumerate() {
                let at = ((lo + j) * to + x) * dim;
                for d in 0..dim {
                    out[(y * to + x) * dim + d] += wt * horizontal[at + d];
                }
            }
        }
    }
    out
}

/// Windowed attention with SAM's decomposed bias, each window `side * side`
/// tokens, `q`/`k`/`v`/`out` `[seq, heads, head_dim]`, and `rel_h`/`rel_w` from
/// [`rel_pos_table`]. The bias is `q` dotted with the table, NOT scaled, added
/// to the scaled score.
#[allow(clippy::too_many_arguments)]
pub fn relpos_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rel_h: &[f32],
    rel_w: &[f32],
    side: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let window = side * side;
    let seq = q.len() / (heads * head_dim);
    let mut out = vec![0.0f32; q.len()];
    let row = |t: usize, head: usize| (t * heads + head) * head_dim;
    for t in 0..seq {
        let (win, local) = (t / window, t % window);
        let (qh, qw) = (local / side, local % side);
        for head in 0..heads {
            let qr = &q[row(t, head)..row(t, head) + head_dim];
            let scores: Vec<f32> = (0..window)
                .map(|j| {
                    let (kh, kw) = (j / side, j % side);
                    let kr = row(win * window + j, head);
                    let rh = (qh * side + kh) * head_dim;
                    let rw = (qw * side + kw) * head_dim;
                    let (mut dot, mut bias) = (0.0f32, 0.0f32);
                    for d in 0..head_dim {
                        dot += qr[d] * k[kr + d];
                        bias += qr[d] * (rel_h[rh + d] + rel_w[rw + d]);
                    }
                    dot * scale + bias
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = weights.iter().sum();
            for (j, wgt) in weights.iter().enumerate() {
                let vr = row(win * window + j, head);
                for d in 0..head_dim {
                    out[row(t, head) + d] += (wgt / total) * v[vr + d];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod resample_tests {
    use super::*;

    /// Upscaling a ramp lands each output on the ramp at its half-pixel source
    /// coordinate, clamped at the ends: the convention `F.interpolate` uses with
    /// `align_corners=False`. A corner-aligned or unshifted resample misses this.
    #[test]
    fn rel_pos_resample_upscales_a_ramp_half_pixel_centred() {
        let (have, want, dim) = (127usize, 255usize, 2usize);
        let rel: Vec<f32> = (0..have)
            .flat_map(|i| [i as f32, -2.0 * i as f32])
            .collect();
        let out = rel_pos_resample(&rel, dim, want);
        assert_eq!(out.len(), want * dim);
        for i in 0..want {
            let at = ((i as f32 + 0.5) * have as f32 / want as f32 - 0.5).clamp(0.0, 126.0);
            assert!(
                (out[i * dim] - at).abs() < 1e-4,
                "entry {i}: {} vs {at}",
                out[i * dim]
            );
            assert!((out[i * dim + 1] + 2.0 * at).abs() < 2e-4, "entry {i}");
        }
        assert_eq!(rel_pos_resample(&rel, dim, have), rel);
    }

    /// The bicubic kernel (`a = -0.5`) reproduces a linear field exactly where
    /// its four taps are all inside the source, so an interior output equals the
    /// field at its half-pixel source coordinate. Checks the 16 -> 32 and the
    /// 64 -> 128 upscales a 2048 view uses.
    #[test]
    fn bicubic_upscale_reproduces_a_linear_field_inside() {
        for (side, to) in [(16usize, 32usize), (64, 128)] {
            let dim = 2;
            let field = |y: f32, x: f32| [0.5 + 0.25 * x - 0.125 * y, 3.0 * y];
            let src: Vec<f32> = (0..side * side)
                .flat_map(|t| field((t / side) as f32, (t % side) as f32))
                .collect();
            let out = bicubic_resize_antialias(&src, side, dim, to);
            assert_eq!(out.len(), to * to * dim);
            let scale = side as f32 / to as f32;
            let source = |i: usize| (i as f32 + 0.5) * scale - 0.5;
            // Taps reach two source pixels each side of the coordinate.
            let inside = |i: usize| source(i) >= 2.0 && source(i) <= side as f32 - 3.0;
            let mut checked = 0;
            for y in (0..to).filter(|&y| inside(y)) {
                for x in (0..to).filter(|&x| inside(x)) {
                    let want = field(source(y), source(x));
                    for d in 0..dim {
                        let got = out[(y * to + x) * dim + d];
                        assert!(
                            (got - want[d]).abs() < 1e-3,
                            "{side}->{to} ({y},{x},{d}): {got} vs {}",
                            want[d]
                        );
                    }
                    checked += 1;
                }
            }
            assert!(
                checked > (to / 2) * (to / 2),
                "{side}->{to}: only {checked} interior points"
            );
        }
    }
}
