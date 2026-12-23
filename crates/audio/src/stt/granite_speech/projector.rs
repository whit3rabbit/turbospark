//! Granite Speech 1B QFormer audio projector.
//!
//! Reference: `mlx_audio/stt/models/granite_speech/granite_speech.py`
//! (`EncoderProjector`, `QFormerModel`, `QFormerLayer`,
//! `QFormerAttention`, `QFormerSelfOutput`, `QFormerIntermediate`,
//! `QFormerOutput`) at mlx-audio 0.5.7, commit
//! `e1b19b9054bf163f5d812221a54fcc346f1890e9`.
//!
//! The projector windows the encoder output into `window_size` rows, and
//! for every window a fixed learned query of `num_queries` rows runs two
//! QFormer layers (full self-attention over the queries, cross-attention
//! over the window, GELU MLP) before a final linear into the text width.
//! Every QFormer LayerNorm uses eps 1e-12 and the dense output norms add
//! the attention branch back before normalizing.

use turbospark_model_io::safetensors::SafetensorsFile;

use crate::nn::{LayerNorm, Linear};
use crate::ops;
use crate::{Result, SpeechError};

fn missing(name: &str) -> SpeechError {
    SpeechError::Tensor {
        name: name.to_owned(),
        why: "missing from the checkpoint shards".to_owned(),
    }
}

fn shard_of<'a>(files: &'a [SafetensorsFile], name: &str) -> Result<&'a SafetensorsFile> {
    files
        .iter()
        .find(|file| file.contains_tensor(name))
        .ok_or_else(|| missing(name))
}

fn load_vector(files: &[SafetensorsFile], name: &str, len: usize) -> Result<Vec<f32>> {
    let values = shard_of(files, name)?.load_as_f32(name)?;
    if values.len() != len {
        return Err(SpeechError::Tensor {
            name: name.to_owned(),
            why: format!("expected {len} values, got {}", values.len()),
        });
    }
    Ok(values)
}

fn load_linear(
    files: &[SafetensorsFile],
    base: &str,
    input: usize,
    output: usize,
) -> Result<Linear> {
    Ok(Linear::new(
        load_vector(files, &format!("{base}.weight"), input * output)?,
        Some(load_vector(files, &format!("{base}.bias"), output)?),
        input,
        output,
    ))
}

fn load_layer_norm(
    files: &[SafetensorsFile],
    base: &str,
    width: usize,
    epsilon: f32,
) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        load_vector(files, &format!("{base}.weight"), width)?,
        Some(load_vector(files, &format!("{base}.bias"), width)?),
        epsilon,
    ))
}

/// Dense projection plus residual LayerNorm (`QFormerSelfOutput` /
/// `QFormerOutput`).
struct DenseResidualNorm {
    dense: Linear,
    norm: LayerNorm,
}

impl DenseResidualNorm {
    fn load(
        files: &[SafetensorsFile],
        dense_base: &str,
        norm_base: &str,
        input: usize,
        output: usize,
        epsilon: f32,
    ) -> Result<Self> {
        Ok(Self {
            dense: load_linear(files, dense_base, input, output)?,
            norm: load_layer_norm(files, norm_base, output, epsilon)?,
        })
    }

    fn forward(&self, hidden: &[f32], input_tensor: &[f32], rows: usize) -> Vec<f32> {
        let projected = self.dense.forward(hidden, rows);
        let mut out = projected
            .iter()
            .zip(input_tensor)
            .map(|(p, r)| p + r)
            .collect::<Vec<f32>>();
        self.norm.apply(&mut out, rows);
        out
    }
}

/// One attention block: q from the hidden states, k/v from the same states
/// (self) or the encoder window (cross), then dense-plus-norm.
struct QFormerAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: DenseResidualNorm,
    heads: usize,
    head_dim: usize,
}

impl QFormerAttention {
    fn load(
        files: &[SafetensorsFile],
        base: &str,
        hidden_size: usize,
        kv_dim: usize,
        heads: usize,
        epsilon: f32,
    ) -> Result<Self> {
        Ok(Self {
            query: load_linear(
                files,
                &format!("{base}.attention.query"),
                hidden_size,
                hidden_size,
            )?,
            key: load_linear(files, &format!("{base}.attention.key"), kv_dim, hidden_size)?,
            value: load_linear(
                files,
                &format!("{base}.attention.value"),
                kv_dim,
                hidden_size,
            )?,
            output: DenseResidualNorm::load(
                files,
                &format!("{base}.output.dense"),
                &format!("{base}.output.LayerNorm"),
                hidden_size,
                hidden_size,
                epsilon,
            )?,
            heads,
            head_dim: hidden_size / heads,
        })
    }

    /// hidden: `[q_rows, hidden]`; kv: `[kv_rows, kv_dim]`. Returns
    /// `[q_rows, hidden]`.
    fn forward(&self, hidden: &[f32], kv: &[f32], q_rows: usize, kv_rows: usize) -> Vec<f32> {
        let q = self.query.forward(hidden, q_rows);
        let k = self.key.forward(kv, kv_rows);
        let v = self.value.forward(kv, kv_rows);
        let scale = (self.head_dim as f32).recip().sqrt();
        // Projected q, k, and v rows all have this width, whatever `kv_dim` is.
        let width = self.heads * self.head_dim;
        let mut attended = vec![0.0f32; q_rows * width];
        for head in 0..self.heads {
            let offset = head * self.head_dim;
            for row in 0..q_rows {
                let query = &q[row * width + offset..row * width + offset + self.head_dim];
                let mut scores = vec![0.0f32; kv_rows];
                for j in 0..kv_rows {
                    let key = &k[j * width + offset..j * width + offset + self.head_dim];
                    scores[j] = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                ops::softmax_row(&mut scores);
                let target = row * width + offset;
                for j in 0..kv_rows {
                    let weight = scores[j];
                    if weight == 0.0 {
                        continue;
                    }
                    let value = &v[j * width + offset..j * width + offset + self.head_dim];
                    for (o, val) in attended[target..target + self.head_dim]
                        .iter_mut()
                        .zip(value)
                    {
                        *o += weight * val;
                    }
                }
            }
        }
        self.output.forward(&attended, hidden, q_rows)
    }
}

/// One QFormer layer: self-attention, cross-attention, GELU MLP, each
/// wrapped in dense-plus-norm.
struct QFormerLayer {
    attention: QFormerAttention,
    crossattention: QFormerAttention,
    intermediate: Linear,
    output_query: DenseResidualNorm,
}

impl QFormerLayer {
    fn load(
        files: &[SafetensorsFile],
        base: &str,
        config: &super::config::ProjectorConfig,
    ) -> Result<Self> {
        Ok(Self {
            attention: QFormerAttention::load(
                files,
                &format!("{base}.attention"),
                config.hidden_size,
                config.hidden_size,
                config.num_attention_heads,
                config.layer_norm_eps,
            )?,
            crossattention: QFormerAttention::load(
                files,
                &format!("{base}.crossattention"),
                config.hidden_size,
                config.encoder_hidden_size,
                config.num_attention_heads,
                config.layer_norm_eps,
            )?,
            intermediate: load_linear(
                files,
                &format!("{base}.intermediate_query.dense"),
                config.hidden_size,
                config.intermediate_size,
            )?,
            output_query: DenseResidualNorm::load(
                files,
                &format!("{base}.output_query.dense"),
                &format!("{base}.output_query.LayerNorm"),
                config.intermediate_size,
                config.hidden_size,
                config.layer_norm_eps,
            )?,
        })
    }

    fn forward(&self, hidden: &[f32], encoder: &[f32], queries: usize, window: usize) -> Vec<f32> {
        let hidden = self.attention.forward(hidden, hidden, queries, queries);
        let hidden = self
            .crossattention
            .forward(&hidden, encoder, queries, window);
        let mut wide = self.intermediate.forward(&hidden, queries);
        ops::gelu_erf(&mut wide);
        self.output_query.forward(&wide, &hidden, queries)
    }
}

/// The windowed QFormer projector: learned query, input LayerNorm, two
/// layers, output linear into the text width.
pub struct EncoderProjector {
    query: Vec<f32>,
    query_norm: LayerNorm,
    layers: Vec<QFormerLayer>,
    linear: Linear,
    encoder_hidden_size: usize,
    window_size: usize,
    num_queries: usize,
    text_hidden: usize,
}

impl EncoderProjector {
    pub(crate) fn load(
        files: &[SafetensorsFile],
        config: &super::config::ProjectorConfig,
        window_size: usize,
        num_queries: usize,
        text_hidden: usize,
    ) -> Result<Self> {
        Ok(Self {
            query: load_vector(files, "projector.query", num_queries * config.hidden_size)?,
            query_norm: load_layer_norm(
                files,
                "projector.qformer.layernorm",
                config.hidden_size,
                config.layer_norm_eps,
            )?,
            layers: (0..config.num_hidden_layers)
                .map(|index| {
                    QFormerLayer::load(
                        files,
                        &format!("projector.qformer.encoder.layer.{index}"),
                        config,
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            linear: load_linear(files, "projector.linear", config.hidden_size, text_hidden)?,
            encoder_hidden_size: config.encoder_hidden_size,
            window_size,
            num_queries,
            text_hidden,
        })
    }

    /// Projects the encoder plane `[rows, encoder_hidden]` into
    /// `[nblocks * num_queries, text_hidden]`, padding the tail window.
    pub fn forward(&self, encoded: &[f32], rows: usize) -> Result<Vec<f32>> {
        let width = self.window_size;
        let nblocks = rows.div_ceil(width);
        let mut query = self.query.clone();
        self.query_norm.apply(&mut query, self.num_queries);
        let mut out = Vec::with_capacity(nblocks * self.num_queries * self.text_hidden);
        for block in 0..nblocks {
            let start = block * width;
            let stop = (start + width).min(rows);
            let mut window = vec![0.0f32; width * self.encoder_hidden_size];
            window[..(stop - start) * self.encoder_hidden_size].copy_from_slice(
                &encoded[start * self.encoder_hidden_size..stop * self.encoder_hidden_size],
            );
            let mut hidden = query.clone();
            for layer in &self.layers {
                hidden = layer.forward(&hidden, &window, self.num_queries, width);
            }
            out.extend(self.linear.forward(&hidden, self.num_queries));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{DenseResidualNorm, QFormerAttention};
    use crate::nn::{LayerNorm, Linear};

    /// Goldens from `scripts/generate_stt_tiny_parity.py`: an encoder wider
    /// than the QFormer (the Plus layout), two heads, and a padded tail window.
    #[test]
    fn wide_encoder_projection_matches_the_pinned_reference() {
        use crate::stt::granite_speech::config::ProjectorConfig;
        use crate::stt::ramp_checkpoint::{assert_close, ramp, ramp_checkpoint};
        let config = ProjectorConfig {
            hidden_size: 4,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 6,
            layer_norm_eps: 1e-12,
            encoder_hidden_size: 8,
        };
        let mut tensors = vec![("projector.query".to_owned(), vec![1, 2, 4])];
        let mut affine = |name: String, input: usize, output: usize| {
            tensors.push((format!("{name}.weight"), vec![output, input]));
            tensors.push((format!("{name}.bias"), vec![output]));
        };
        affine("projector.linear".into(), 4, 3);
        for layer in 0..2 {
            let prefix = format!("projector.qformer.encoder.layer.{layer}");
            for (block, kv) in [("attention", 4), ("crossattention", 8)] {
                affine(format!("{prefix}.{block}.attention.query"), 4, 4);
                affine(format!("{prefix}.{block}.attention.key"), kv, 4);
                affine(format!("{prefix}.{block}.attention.value"), kv, 4);
                affine(format!("{prefix}.{block}.output.dense"), 4, 4);
            }
            affine(format!("{prefix}.intermediate_query.dense"), 4, 6);
            affine(format!("{prefix}.output_query.dense"), 6, 4);
        }
        let mut norm = |name: String| {
            tensors.push((format!("{name}.weight"), vec![4]));
            tensors.push((format!("{name}.bias"), vec![4]));
        };
        norm("projector.qformer.layernorm".into());
        for layer in 0..2 {
            let prefix = format!("projector.qformer.encoder.layer.{layer}");
            for block in ["attention.output", "crossattention.output", "output_query"] {
                norm(format!("{prefix}.{block}.LayerNorm"));
            }
        }
        let files = [ramp_checkpoint(&tensors)];
        let projector = super::EncoderProjector::load(&files, &config, 4, 2, 3).unwrap();
        let actual = projector.forward(&ramp("input", 6 * 8), 6).unwrap();
        let expected = [
            [-0.127_580_8, -0.767_203_9, -0.677_678_8],
            [-0.134_417_6, -0.765_023_7, -0.670_446_7],
            [-0.130_978_5, -0.767_083_6, -0.674_259_4],
            [-0.137_701_7, -0.764_791_5, -0.667_120_5],
        ];
        assert_close(&actual, expected.as_flattened(), 1e-5, "audio_embeddings");
    }

    /// A one-head 2-dim attention with identity q/k/v projections and an
    /// identity output dense: hidden rows [1, 0] and [0, 1] attend
    /// bidirectionally over three window rows. Hand-derived expectation:
    /// softmax weights [0.4458, 0.4458, 0.1084] (row 0) and
    /// [0.4458, 0.1084, 0.4458] (row 1) give attention outputs whose sum
    /// with the residual normalizes to [-1, 1] / [1, -1] pairs, proving
    /// the cross path reads the encoder window, not the hidden states.
    #[test]
    fn cross_attention_attends_over_the_window_then_applies_dense_norm() {
        let linear = |input: usize, output: usize| {
            Linear::new(
                (0..output * input)
                    .map(|i| (i % (input + 1) == 0) as i32 as f32)
                    .collect(),
                Some(vec![0.0; output]),
                input,
                output,
            )
        };
        let norm = DenseResidualNorm {
            dense: linear(2, 2),
            norm: LayerNorm::new(vec![1.0, 1.0], Some(vec![0.0, 0.0]), 1e-12),
        };
        let attention = QFormerAttention {
            query: linear(2, 2),
            key: linear(2, 2),
            value: linear(2, 2),
            output: norm,
            heads: 1,
            head_dim: 2,
        };
        let hidden = [1.0, 0.0, 0.0, 1.0];
        let window = [1.0, 1.0, 1.0, -1.0, -1.0, 1.0];
        let out = attention.forward(&hidden, &window, 2, 3);
        for (row, expected) in out.chunks_exact(2).zip([[1.0, -1.0], [-1.0, 1.0]]) {
            for (actual, want) in row.iter().zip(expected) {
                assert!((actual - want).abs() < 1e-5, "{:?} vs {expected:?}", row);
            }
        }
    }
}
