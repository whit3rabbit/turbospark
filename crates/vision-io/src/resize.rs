//! PIL's `Image.resize(..., Image.BICUBIC)`, reproduced bit for bit on RGB8.
//!
//! Adapted from the sconce vision crate's PIL variant (see `NOTICE` at the repository root). Only the
//! PIL spelling is ported. sconce carries a second one for torchvision, which
//! differs solely in the fixed-point coefficient precision, and a third
//! unclamped f64 path for resampling learned parameters; neither is reachable
//! from this family. The reference processor's resize is
//! `PIL.Image.resize(resample=Image.BICUBIC)` (mlx-vlm
//! `_resize_video_frames`), and `preprocessor_config.json` declares
//! `resample: 3`, which is `Image.BICUBIC`.
//!
//! The reason the fixed-point path is reproduced rather than accumulated in
//! f64 and rounded at the end is that the two disagree by whole 8-bit levels.
//! After this family's `2*(px/255) - 1` normalization one level is `2/255`,
//! i.e. `0.0078` on a signal in `[-1, 1]` -- four orders of magnitude over the
//! 1e-6 bar the parity tests hold, so it is not a tolerance question.
//!
//! PIL has no separate "antialias" switch here: its downscale path widens the
//! filter support in proportion to the scale factor, which IS the antialiasing,
//! and its upscale path leaves the support at the plain bicubic radius.

/// The Keys cubic-convolution filter support radius.
const CUBIC_SUPPORT: f64 = 2.0;

/// PIL's flat coefficient precision: `PRECISION_BITS` in `Resample.c`, spelled
/// there as `32 - 8 - 2` -- an `int32` accumulator, less 8 bits of `uint8`
/// pixel, less 2 bits of headroom for the cubic kernel's negative lobes. PIL
/// applies it to every axis regardless of the weights.
const PRECISION_BITS: u32 = 22;

/// Keys cubic-convolution kernel with `a = -0.5`, PIL's "bicubic" filter.
fn cubic_kernel(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Which PIL resampling filter. Both run the identical fixed-point
/// two-pass path below; they differ only in kernel and support radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilFilter {
    /// `Image.BICUBIC`: Keys cubic convolution, a = -0.5, support 2.
    Bicubic,
    /// `Image.LANCZOS`: `sinc(x) * sinc(x / 3)`, support 3. Muse-Glimmer's
    /// processor resamples with it (`Image.Resampling.LANCZOS`).
    Lanczos,
}

impl PilFilter {
    fn support(self) -> f64 {
        match self {
            PilFilter::Bicubic => CUBIC_SUPPORT,
            PilFilter::Lanczos => LANCZOS_SUPPORT,
        }
    }

    fn kernel(self, x: f64) -> f64 {
        match self {
            PilFilter::Bicubic => cubic_kernel(x),
            PilFilter::Lanczos => lanczos_kernel(x),
        }
    }
}

/// PIL's Lanczos support radius: three lobes each side.
const LANCZOS_SUPPORT: f64 = 3.0;

/// PIL's `sinc_filter`: 1 at zero, otherwise `sin(pi x) / (pi x)`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// PIL's `lanczos_filter` with a = 3: `sinc(x) * sinc(x / 3)` inside the
/// support and zero outside it.
fn lanczos_kernel(x: f64) -> f64 {
    if (-LANCZOS_SUPPORT..LANCZOS_SUPPORT).contains(&x) {
        sinc(x) * sinc(x / LANCZOS_SUPPORT)
    } else {
        0.0
    }
}

/// One output index's resample window: the input range `[start, start + n)` it
/// blends, and the fixed-point weights, already normalized to sum to one before
/// quantization.
struct AxisFilter {
    start: usize,
    fixed: Vec<i32>,
}

/// `w * 2^PRECISION_BITS`, rounded half away from zero -- PIL's
/// `(int)(0.5 + w * (1 << p))` with the sign handled explicitly, since Rust's
/// `as i32` truncates toward zero the way the C cast does.
fn round_away(w: f64) -> i32 {
    let v = w * (1u64 << PRECISION_BITS) as f64;
    (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
}

/// Arithmetic-shift the accumulator down, then clamp. The shift happens BEFORE
/// the clamp, which is why the accumulator is seeded with `1 << (bits - 1)`
/// rather than rounded afterwards. The accumulator is `i32`, as in PIL; the
/// weights sum to one, which leaves room for either kernel's overshoot
/// (`a_filter_never_leaves_the_int32_accumulator`).
fn clip8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Every output index's filter for one axis.
///
/// The window is clamped to the input range and the weights are renormalized
/// AFTER that clamp, which is PIL's edge handling: an output sample near the
/// border blends fewer inputs but its weights still sum to one, so the border
/// does not darken. Renormalizing before the clamp instead (or padding the
/// input) is the ordinary way to get this subtly wrong.
fn precompute_filters(filter: PilFilter, in_size: usize, out_size: usize) -> Vec<AxisFilter> {
    if in_size == 0 || out_size == 0 {
        return Vec::new();
    }
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let inv_filterscale = 1.0 / filterscale;

    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor().max(0.0)) as usize;
            let xmax =
                (((center + support + 0.5).floor()) as i64).clamp(0, in_size as i64) as usize;
            let xmax = xmax.max(xmin);
            let mut weights: Vec<f64> = (xmin..xmax)
                .map(|x| filter.kernel((x as f64 - center + 0.5) * inv_filterscale))
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum != 0.0 {
                for w in &mut weights {
                    *w /= sum;
                }
            }
            AxisFilter {
                start: xmin,
                fixed: weights.iter().map(|&w| round_away(w)).collect(),
            }
        })
        .collect()
}

/// Resize interleaved RGB8 pixels to `new_h x new_w`.
///
/// Separable: the horizontal pass runs first into a full-height intermediate,
/// then the vertical pass, with a shift-and-clamp to `0..255` after each. That
/// intermediate rounding is part of the reference and not an implementation
/// choice -- carrying full precision between the passes lands different bytes.
///
/// Returns the input untouched when the size already matches, matching the
/// reference's early-out. This is PURELY a speed path, which was checked
/// rather than assumed: at `scale == 1` the half-pixel centre puts every
/// sample on an integer offset, the Keys kernel is zero at every nonzero
/// integer, and the weights collapse to `[0, 1, 0, 0]` -- so the general path
/// returns the same bytes. `an_identity_resize_is_the_identity_either_way`
/// pins that, and it is why a mutation deleting this branch survives the
/// parity suite.
pub fn resize_bicubic_pil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    new_w: usize,
    new_h: usize,
) -> Vec<u8> {
    if new_w == src_w && new_h == src_h {
        return src.to_vec();
    }
    resample_pil(src, src_w, src_h, new_w, new_h)
}

/// [`resize_bicubic_pil`] without the equal-size early-out.
///
/// Exists so a test can assert the two agree at equal size. Not a separate
/// implementation: the early-out calls straight into this, so the pair cannot
/// drift the way two copies of a filter loop would.
pub fn resample_pil(src: &[u8], src_w: usize, src_h: usize, new_w: usize, new_h: usize) -> Vec<u8> {
    resample_pil_with(PilFilter::Bicubic, src, src_w, src_h, new_w, new_h)
}

/// `Image.resize(..., Image.LANCZOS)` on RGB8: the same fixed-point path as
/// [`resize_bicubic_pil`] with the Lanczos kernel. Returns the input untouched
/// at equal size, PIL's early-out and, as for bicubic, a pure speed path: the
/// Lanczos kernel is zero at every nonzero integer.
pub fn resize_lanczos_pil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    new_w: usize,
    new_h: usize,
) -> Vec<u8> {
    if new_w == src_w && new_h == src_h {
        return src.to_vec();
    }
    resample_pil_with(PilFilter::Lanczos, src, src_w, src_h, new_w, new_h)
}

/// The shared two-pass resample for either [`PilFilter`].
pub fn resample_pil_with(
    filter: PilFilter,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    new_w: usize,
    new_h: usize,
) -> Vec<u8> {
    const CHANNELS: usize = 3;
    let col = precompute_filters(filter, src_w, new_w);
    let row = precompute_filters(filter, src_h, new_h);
    let seed = 1i32 << (PRECISION_BITS - 1);
    let (src_stride, stride) = (src_w * CHANNELS, new_w * CHANNELS);

    // Horizontal pass: src_h rows of new_w pixels.
    let mut horiz = vec![0u8; src_h * stride];
    for y in 0..src_h {
        let src_row = &src[y * src_stride..][..src_stride];
        let out_row = &mut horiz[y * stride..][..stride];
        for (pixel, filt) in out_row.chunks_exact_mut(CHANNELS).zip(&col) {
            let taps = src_row[filt.start * CHANNELS..].chunks_exact(CHANNELS);
            let mut acc = [seed; CHANNELS];
            for (tap, &wgt) in taps.zip(&filt.fixed) {
                for (a, &s) in acc.iter_mut().zip(tap) {
                    *a += i32::from(s) * wgt;
                }
            }
            for (o, &a) in pixel.iter_mut().zip(&acc) {
                *o = clip8(a);
            }
        }
    }

    // Vertical pass: new_h rows of new_w pixels. One accumulator ROW, a whole
    // source row per tap: walking a column would stride a full row on every
    // tap, which costs about twice the time on a photo.
    let mut out = vec![0u8; new_h * stride];
    let mut acc = vec![seed; stride];
    for (oy, filt) in row.iter().enumerate() {
        acc.fill(seed);
        for (k, &wgt) in filt.fixed.iter().enumerate() {
            let src_row = &horiz[(filt.start + k) * stride..][..stride];
            for (a, &s) in acc.iter_mut().zip(src_row) {
                *a += i32::from(s) * wgt;
            }
        }
        for (o, &a) in out[oy * stride..][..stride].iter_mut().zip(&acc) {
            *o = clip8(a);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sample-at-a-time spelling of `Resample.c`, with a wide accumulator.
    /// Slow, and the reference the row-wise passes are held to byte for byte.
    fn reference(
        filter: PilFilter,
        src: &[u8],
        (src_w, src_h): (usize, usize),
        (new_w, new_h): (usize, usize),
    ) -> Vec<u8> {
        let col = precompute_filters(filter, src_w, new_w);
        let row = precompute_filters(filter, src_h, new_h);
        let blend = |filt: &AxisFilter, at: &dyn Fn(usize) -> u8| {
            let mut acc = 1i64 << (PRECISION_BITS - 1);
            for (k, &w) in filt.fixed.iter().enumerate() {
                acc += i64::from(at(filt.start + k)) * i64::from(w);
            }
            (acc >> PRECISION_BITS).clamp(0, 255) as u8
        };
        let mut horiz = Vec::with_capacity(src_h * new_w * 3);
        for y in 0..src_h {
            for filt in &col {
                for c in 0..3 {
                    horiz.push(blend(filt, &|x| src[(y * src_w + x) * 3 + c]));
                }
            }
        }
        let mut out = Vec::with_capacity(new_h * new_w * 3);
        for filt in &row {
            for i in 0..new_w * 3 {
                out.push(blend(filt, &|y| horiz[y * new_w * 3 + i]));
            }
        }
        out
    }

    #[test]
    fn the_row_wise_passes_match_the_reference_byte_for_byte() {
        let mut s = 7u32;
        let mut next = |n: usize| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as usize % n
        };
        let mut sizes = vec![
            ((1, 1), (5, 3)),
            ((1, 40), (9, 1)),
            ((40, 1), (1, 9)),
            ((64, 48), (17, 90)),
            ((3, 200), (3, 7)),
        ];
        for _ in 0..60 {
            sizes.push(((1 + next(48), 1 + next(48)), (1 + next(48), 1 + next(48))));
        }
        for (from, to) in sizes {
            // Mostly extremes, so the negative lobes overshoot and clamp.
            let src: Vec<u8> = (0..from.0 * from.1 * 3)
                .map(|_| [0, 255, 0, 255, next(256) as u8][next(5)])
                .collect();
            for filter in [PilFilter::Bicubic, PilFilter::Lanczos] {
                assert_eq!(
                    resample_pil_with(filter, &src, from.0, from.1, to.0, to.1),
                    reference(filter, &src, from, to),
                    "{filter:?} {from:?} -> {to:?}"
                );
            }
        }
    }

    /// PIL accumulates in int32. No partial sum may leave it: a 255 under every
    /// positive weight, or under every negative one, is the worst case.
    #[test]
    fn a_filter_never_leaves_the_int32_accumulator() {
        let sizes = [1, 2, 3, 5, 7, 16, 28, 31, 100, 336, 1023, 4096];
        for filter in [PilFilter::Bicubic, PilFilter::Lanczos] {
            for from in sizes {
                for to in sizes {
                    for filt in precompute_filters(filter, from, to) {
                        let sum = |keep: fn(i64) -> bool| -> i64 {
                            let w = filt.fixed.iter().map(|&w| i64::from(w));
                            w.filter(|&w| keep(w)).sum::<i64>() * 255
                        };
                        let seed = 1i64 << (PRECISION_BITS - 1);
                        assert!(
                            seed + sum(|w| w > 0) <= i64::from(i32::MAX)
                                && sum(|w| w < 0) >= i64::from(i32::MIN),
                            "{filter:?} {from} -> {to}"
                        );
                    }
                }
            }
        }
    }
}
