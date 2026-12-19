//! FP32 reference for `mistral_large5`'s sparse-attention indexer: one score
//! per cached key, then the top `k` keys. PORT-LOCAL, transcribed from oMLX's
//! `MistralLarge5Indexer._score_chunk` (`omlx/patches/mistral_large5/
//! sparse_mqa.py`):
//!
//! ```text
//! scores[t] = sum_h relu(q[h] . k[t]) * w[h] * scale
//! scale     = head_dim^-0.5 * heads^-0.5
//! ```
//!
//! `q` is `wq_b(q_input_norm(x))`, `k` is `k_norm(wk(x))` (both LayerNorms,
//! [`crate::vision::layer_norm`]) and `w` is `weights_proj(x)` on the RAW `x`.
//! There is no RoPE. The caller runs this only when more than `k` keys are
//! cached; at or below that every key is selected and dense attention is the
//! reference result.

use crate::qsa_indexer::select_blocks;

/// Scores every `head_dim`-wide row of `k` against one query row. `w` carries
/// one unscaled weight per head and may be negative.
pub fn dsa_score_keys(q: &[f32], k: &[f32], w: &[f32], head_dim: usize, scale: f32) -> Vec<f32> {
    assert!(head_dim > 0, "head_dim must be positive");
    assert_eq!(q.len(), w.len() * head_dim, "q must be heads * head_dim");
    assert_eq!(k.len() % head_dim, 0, "k must be whole rows");
    k.chunks(head_dim)
        .map(|key| {
            let total: f32 = q
                .chunks(head_dim)
                .zip(w)
                .map(|(qh, &wh)| {
                    let dot: f32 = qh.iter().zip(key).map(|(a, b)| a * b).sum();
                    dot.max(0.0) * wh
                })
                .sum();
            total * scale
        })
        .collect()
}

/// The `top_k` best-scoring positions in ascending order; equal scores keep
/// the lower position. This is QSA's block selection with one-token blocks.
pub fn dsa_select(scores: &[f32], top_k: usize) -> Vec<usize> {
    select_blocks(scores, scores.len(), 1, top_k)
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relu_applies_per_head_before_the_weight() {
        // Head 0 dots are [2, -2]; head 1 dots are [-1, 3].
        let q = [1.0, 0.0, 0.0, 1.0];
        let k = [2.0, -1.0, -2.0, 3.0];
        // A negative weight must give a negative score, not a clamped zero,
        // and the clamped head must add nothing.
        assert_eq!(dsa_score_keys(&q, &k, &[1.0, -2.0], 2, 0.5), [1.0, -3.0]);
    }

    #[test]
    fn selection_is_ascending_and_breaks_ties_low() {
        assert_eq!(dsa_select(&[1.0, 3.0, 1.0, 2.0, 1.0], 3), [0, 1, 3]);
        assert_eq!(dsa_select(&[0.5, 0.5], 8), [0, 1]);
    }
}
