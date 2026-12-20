//! The constants of the ACE Music V1 Flash language model's loop. The network
//! itself is `turbospark-runtime`'s `AceFlashLm`; `stages` turns its scores
//! into a plan and music tokens.
//!
//! Transcribed from upstream `acemusic/lm/flash_loop.py`.

use crate::music::minimax_music3::precision::DType;
use crate::music::minimax_music3::rng::{erfinv, random_word, uniform_word, Key, ABOVE_MINUS_ONE};

/// The starting state of every position: `mx.random.normal([positions,
/// width], bfloat16, key(seed)) / sqrt(width)`.
///
/// The checkpoint does not ship this table and upstream's PyTorch backend
/// draws a different one; MLX's is the reference. A row is computed when it
/// is asked for, since a 100 MB table would serve a few thousand reads.
#[derive(Debug, Clone)]
pub struct InitialState {
    key: Key,
    positions: usize,
    width: usize,
    divisor: f32,
}

impl InitialState {
    /// The table for `positions` positions of `width` values.
    pub fn new(seed: u64, positions: usize, width: usize) -> Self {
        InitialState {
            key: Key::new(seed),
            positions,
            width,
            // MLX takes the Python scalar in the array's own dtype.
            divisor: DType::Bf16.round((width as f64).sqrt() as f32),
        }
    }

    /// Rows in the table.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// The starting state of `position`, which must be inside the table.
    ///
    /// Every rounding step is MLX's: erfinv in float32, then bf16, then a
    /// bf16 product and a bf16 quotient.
    pub fn row(&self, position: usize) -> Vec<f32> {
        assert!(position < self.positions, "position {position} has no row");
        let words = self.positions * self.width;
        let start = position * self.width;
        let bf16 = |v: f32| DType::Bf16.round(v);
        let sqrt2 = bf16(std::f32::consts::SQRT_2);
        (start..start + self.width)
            .map(|index| {
                let u = uniform_word(random_word(self.key, words, index));
                let x = (1.0 - ABOVE_MINUS_ONE) * u + ABOVE_MINUS_ONE;
                bf16(bf16(bf16(erfinv(x)) * sqrt2) / self.divisor)
            })
            .collect()
    }
}

/// `(scale, decay)` of the loop boundary from the checkpoint's `dt_bias` and
/// `log_a`: computed in float32 and rounded to bf16, as upstream does.
pub fn boundary_constants(dt_bias: &[f32], log_a: &[f32]) -> (Vec<f32>, Vec<f32>) {
    // MLX's softplus is logaddexp(x, 0).
    let step = |b: f32| b.max(0.0) + (-b.abs()).exp().ln_1p();
    let scale = dt_bias.iter().map(|&b| DType::Bf16.round(step(b)));
    let decay = dt_bias
        .iter()
        .zip(log_a)
        .map(|(&b, &a)| DType::Bf16.round((-step(b) * a.exp()).exp()));
    (scale.collect(), decay.collect())
}
