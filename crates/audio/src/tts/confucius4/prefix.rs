//! T2S prefix encoders (`prefix.py`): the text projector (embedding ->
//! two-linears with SiLU -> learned positions) and the ECAPA-TDNN
//! speaker encoder over the w2v condition vector (reflect-padded 'same'
//! convs, Res2Net chains, squeeze-excite, attentive statistics
//! pooling). The prefix tensors live in `t2s_model.safetensors`.

use std::path::Path;

use turbospark_model_io::safetensors::SafetensorsFile;

use crate::nn::load_tensor;
use crate::{Result, SpeechError};

/// `hidden`, `text_embed_dim` and `cond_dim` are checked against the
/// checkpoint. The two table lengths come from its tensors, as in the
/// reference, because the released `config.json` states no geometry.
#[derive(Debug, Clone)]
pub struct PrefixConfig {
    pub text_vocab: usize,
    pub text_embed_dim: usize,
    pub hidden: usize,
    /// The w2v condition vector width (1024).
    pub cond_dim: usize,
    pub max_positions: usize,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        PrefixConfig {
            text_vocab: 32000,
            text_embed_dim: 4096,
            hidden: 1280,
            cond_dim: 1024,
            max_positions: 520,
        }
    }
}

/// A 'same' 1D conv over `[frames, in_ch]` with reflect padding, torch
/// weight `[out, in, k]`.
#[allow(clippy::too_many_arguments)]
pub fn conv_same(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    frames: usize,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    dilation: usize,
) -> Vec<f32> {
    let pad = dilation * (kernel - 1) / 2;
    let mut out = vec![0.0f32; frames * out_ch];
    for t in 0..frames {
        for oc in 0..out_ch {
            let mut acc = b.map_or(0.0, |b| b[oc]);
            for k in 0..kernel {
                // Reflect index: pad copies x[p - i] on the left and
                // x[T - 2 - i] on the right.
                let raw = t as i64 + (k as i64 * dilation as i64 - pad as i64);
                let src: usize = if raw < 0 {
                    (-raw) as usize
                } else if raw as usize >= frames {
                    // torch 'reflect' right edge: x[T-2-(raw-T)].
                    let over = raw as usize - frames;
                    if frames >= 2 {
                        (frames as i64 - 2 - over as i64).max(0) as usize
                    } else {
                        0usize
                    }
                } else {
                    raw as usize
                };
                for ic in 0..in_ch {
                    acc += x[src * in_ch + ic] * w[(oc * in_ch + ic) * kernel + k];
                }
            }
            out[t * out_ch + oc] = acc;
        }
    }
    out
}

fn relu(x: &mut [f32]) {
    for value in x.iter_mut() {
        *value = value.max(0.0);
    }
}

pub struct Prefix {
    pub config: PrefixConfig,
    text_embed: Vec<f32>,
    text_fc1: (Vec<f32>, Vec<f32>),
    text_fc2: (Vec<f32>, Vec<f32>),
    text_position: Vec<f32>,
    speaker: SpeakerEncoder,
}

/// One speaker conv, with its geometry read from the tensor.
struct Conv {
    weight: Vec<f32>,
    bias: Vec<f32>,
    input: usize,
    output: usize,
    kernel: usize,
}

impl Conv {
    /// `[frames, input]` -> `[frames, output]`.
    fn forward(&self, x: &[f32], frames: usize, dilation: usize) -> Vec<f32> {
        conv_same(
            x,
            &self.weight,
            Some(&self.bias),
            frames,
            self.input,
            self.output,
            self.kernel,
            dilation,
        )
    }

    /// `_tdnn`: the conv and a relu.
    fn tdnn(&self, x: &[f32], frames: usize, dilation: usize) -> Vec<f32> {
        let mut out = self.forward(x, frames, dilation);
        relu(&mut out);
        out
    }
}

/// The ECAPA-TDNN speaker branch (`speaker_encoder.*`).
struct SpeakerEncoder {
    blocks0: Conv,
    blocks: Vec<SeRes2NetBlock>,
    mfa: Conv,
    asp_tdnn: Conv,
    asp_conv: Conv,
    fc: Conv,
    /// The shortest input every reflect pad fits in.
    min_frames: usize,
}

struct SeRes2NetBlock {
    tdnn1: Conv,
    res2net: Vec<Conv>,
    tdnn2: Conv,
    se_conv1: Conv,
    se_conv2: Conv,
    dilation: usize,
}

/// Res2Net chunks per block (`_res2net` `scale`).
const RES2NET_SCALE: usize = 8;

impl Prefix {
    pub fn open(path: &Path, config: PrefixConfig) -> Result<Self> {
        let file = SafetensorsFile::open(path).map_err(SpeechError::from)?;
        Self::load(&file, config)
    }

    pub fn load(file: &SafetensorsFile, mut config: PrefixConfig) -> Result<Self> {
        let embed = "text_projector.embed.weight";
        let positions = "text_position_embedding.embedding.weight";
        config.text_vocab = table_rows(file, embed)?;
        config.max_positions = table_rows(file, positions)?;
        let speaker = SpeakerEncoder::load(file, config.cond_dim, config.hidden)?;
        Ok(Prefix {
            text_embed: load_tensor(file, embed, &[config.text_vocab, config.text_embed_dim])?,
            // The projector linears are plain [out, in] matrices.
            text_fc1: (
                load_tensor(
                    file,
                    "text_projector.text_projection_fc1.weight",
                    &[config.text_embed_dim, config.text_embed_dim],
                )?,
                load_tensor(
                    file,
                    "text_projector.text_projection_fc1.bias",
                    &[config.text_embed_dim],
                )?,
            ),
            text_fc2: (
                load_tensor(
                    file,
                    "text_projector.text_projection_fc2.weight",
                    &[config.hidden, config.text_embed_dim],
                )?,
                load_tensor(
                    file,
                    "text_projector.text_projection_fc2.bias",
                    &[config.hidden],
                )?,
            ),
            text_position: load_tensor(file, positions, &[config.max_positions, config.hidden])?,
            config,
            speaker,
        })
    }

    /// `text_emb`: ids -> `[T, hidden]` (`silu(fc1(embed))` -> fc2 ->
    /// learned positions).
    pub fn text_emb(&self, ids: &[i32]) -> Result<Vec<f32>> {
        let hidden = self.config.hidden;
        let width = self.config.text_embed_dim;
        if ids.len() > self.config.max_positions {
            return Err(SpeechError::Input {
                why: format!(
                    "{} text tokens exceed the {} text positions",
                    ids.len(),
                    self.config.max_positions
                ),
            });
        }
        let mut out = Vec::with_capacity(ids.len() * hidden);
        for (position, &id) in ids.iter().enumerate() {
            let row = usize::try_from(id).map_err(|_| SpeechError::Input {
                why: format!("negative text token id {id}"),
            })?;
            if row >= self.config.text_vocab {
                return Err(SpeechError::Input {
                    why: format!("text id {id} outside vocab {}", self.config.text_vocab),
                });
            }
            let e = self.text_embed[row * width..(row + 1) * width].to_vec();
            let mut projected = crate::ops::linear(
                &e,
                &self.text_fc1.0,
                Some(&self.text_fc1.1),
                1,
                width,
                width,
            );
            // The reference wraps the FIRST projection in silu.
            for value in &mut projected {
                *value *= sigmoid(*value);
            }
            let mut projected = crate::ops::linear(
                &projected,
                &self.text_fc2.0,
                Some(&self.text_fc2.1),
                1,
                width,
                hidden,
            );
            for (col, value) in projected.iter_mut().enumerate() {
                *value += self.text_position[position * hidden + col];
            }
            out.extend_from_slice(&projected);
        }
        Ok(out)
    }

    /// `cond_emb`: the w2v condition vector `[frames, cond_dim]` ->
    /// `[1, hidden]`.
    pub fn cond_emb(&self, cond: &[f32], frames: usize) -> Result<Vec<f32>> {
        let least = self.speaker.min_frames;
        if frames < least || cond.len() != frames * self.config.cond_dim {
            return Err(SpeechError::Input {
                why: format!(
                    "the speaker encoder needs at least {least} frames of {} values, got {frames} frames and {} values",
                    self.config.cond_dim,
                    cond.len()
                ),
            });
        }
        Ok(self.speaker.forward(cond, frames))
    }
}

/// Row count of a `[rows, width]` table. [`load_tensor`] still checks the
/// full shape.
pub(super) fn table_rows(file: &SafetensorsFile, name: &str) -> Result<usize> {
    let shape = shape_of(file, name)?;
    shape.first().copied().ok_or_else(|| SpeechError::Tensor {
        name: name.to_owned(),
        why: "expected a table, got a scalar".into(),
    })
}

pub(super) fn shape_of<'a>(file: &'a SafetensorsFile, name: &str) -> Result<&'a [usize]> {
    let descriptor = file.descriptor(name).ok_or_else(|| SpeechError::Tensor {
        name: name.to_owned(),
        why: "tensor is missing".into(),
    })?;
    Ok(&descriptor.shape)
}

/// Loads `{name}.weight [output, input, kernel]` and its bias. `input` and
/// `output` are what the surrounding layers require; `None` takes the
/// output width from the file.
fn conv(file: &SafetensorsFile, name: &str, input: usize, output: Option<usize>) -> Result<Conv> {
    let weight = format!("{name}.weight");
    let (rows, kernel) = match *shape_of(file, &weight)? {
        [rows, _, kernel] => (rows, kernel),
        ref shape => {
            return Err(SpeechError::Tensor {
                name: weight,
                why: format!("expected [out, in, kernel], got {shape:?}"),
            })
        }
    };
    // An even kernel has no symmetric 'same' padding.
    if rows == 0 || kernel % 2 == 0 {
        return Err(SpeechError::Tensor {
            name: weight,
            why: format!("unsupported conv geometry: {rows} outputs, kernel {kernel}"),
        });
    }
    let output = output.unwrap_or(rows);
    Ok(Conv {
        weight: load_tensor(file, &weight, &[output, input, kernel])?,
        bias: load_tensor(file, &format!("{name}.bias"), &[output])?,
        input,
        output,
        kernel,
    })
}

/// [`conv`] for a layer that sees one time step, where only kernel 1 is
/// defined.
fn conv_k1(
    file: &SafetensorsFile,
    name: &str,
    input: usize,
    output: Option<usize>,
) -> Result<Conv> {
    let conv = conv(file, name, input, output)?;
    if conv.kernel != 1 {
        return Err(SpeechError::Tensor {
            name: format!("{name}.weight"),
            why: format!("expected kernel 1, got {}", conv.kernel),
        });
    }
    Ok(conv)
}

fn load_se_res2net(
    file: &SafetensorsFile,
    prefix: &str,
    channels: usize,
    dilation: usize,
) -> Result<SeRes2NetBlock> {
    let chunk = channels / RES2NET_SCALE;
    let wide = Some(channels);
    // The SE convs keep their weights without the inner `.conv.` segment
    // (reference `g(p + ".conv1.weight")`).
    let se_conv1 = conv_k1(file, &format!("{prefix}.se_block.conv1"), channels, None)?;
    Ok(SeRes2NetBlock {
        tdnn1: conv(file, &format!("{prefix}.tdnn1.conv"), channels, wide)?,
        res2net: (0..RES2NET_SCALE - 1)
            .map(|i| {
                let name = format!("{prefix}.res2net_block.blocks.{i}.conv");
                conv(file, &name, chunk, Some(chunk))
            })
            .collect::<Result<Vec<_>>>()?,
        tdnn2: conv(file, &format!("{prefix}.tdnn2.conv"), channels, wide)?,
        se_conv2: conv_k1(
            file,
            &format!("{prefix}.se_block.conv2"),
            se_conv1.output,
            wide,
        )?,
        se_conv1,
        dilation,
    })
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl SpeakerEncoder {
    fn load(file: &SafetensorsFile, cond_dim: usize, hidden: usize) -> Result<Self> {
        let blocks0 = conv(file, "speaker_encoder.blocks.0.conv", cond_dim, None)?;
        let channels = blocks0.output;
        if channels % RES2NET_SCALE != 0 {
            return Err(SpeechError::Tensor {
                name: "speaker_encoder.blocks.0.conv.weight".into(),
                why: format!("{channels} channels do not split into {RES2NET_SCALE} chunks"),
            });
        }
        let blocks = (1..4)
            .map(|i| {
                let prefix = format!("speaker_encoder.blocks.{i}");
                load_se_res2net(file, &prefix, channels, i + 1)
            })
            .collect::<Result<Vec<_>>>()?;
        let mfa = conv(file, "speaker_encoder.mfa.conv", channels * 3, None)?;
        let pooled = mfa.output;
        let asp_tdnn = conv(file, "speaker_encoder.asp.tdnn.conv", pooled * 3, None)?;
        // `asp.conv` and `fc` also have no inner `.conv.` segment. One
        // attention row per channel, or a single row shared by all, which
        // the reference broadcasts.
        let asp_conv = conv(file, "speaker_encoder.asp.conv", asp_tdnn.output, None)?;
        if asp_conv.output != pooled && asp_conv.output != 1 {
            return Err(SpeechError::Tensor {
                name: "speaker_encoder.asp.conv.weight".into(),
                why: format!("{} attention rows for {pooled} channels", asp_conv.output),
            });
        }
        let fc = conv_k1(file, "speaker_encoder.fc", pooled * 2, Some(hidden))?;

        // A reflect pad needs more frames than its own width.
        let mut pad = 0;
        for (conv, dilation) in [(&blocks0, 1), (&mfa, 1), (&asp_tdnn, 1), (&asp_conv, 1)]
            .into_iter()
            .chain(blocks.iter().flat_map(|block| {
                let chain = block.res2net.iter().map(|conv| (conv, block.dilation));
                chain.chain([(&block.tdnn1, 1), (&block.tdnn2, 1)])
            }))
        {
            pad = pad.max(dilation * (conv.kernel - 1) / 2);
        }
        Ok(SpeakerEncoder {
            blocks0,
            blocks,
            mfa,
            asp_tdnn,
            asp_conv,
            fc,
            min_frames: pad + 1,
        })
    }

    /// `[frames, cond]` -> `[1, hidden]`: block-0 TDNN, three
    /// SE-Res2Net blocks, MFA, attentive statistics pooling, fc.
    fn forward(&self, cond: &[f32], frames: usize) -> Vec<f32> {
        let pooled = self.attentive_pool(&self.mfa_stage(cond, frames), frames);
        self.fc.forward(&pooled, 1, 1)
    }

    fn mfa_stage(&self, cond: &[f32], frames: usize) -> Vec<f32> {
        let c = self.blocks0.output;
        let mut x = self.blocks0.tdnn(cond, frames, 1);
        let mut feats: Vec<Vec<f32>> = Vec::new();
        for block in &self.blocks {
            x = se_res2net_forward(block, &x, frames);
            feats.push(x.clone());
        }
        // mx.concatenate(feats, axis=2): per-frame channel concat
        // [block1 | block2 | block3], not whole-tensor blocks.
        let mut concat = vec![0.0f32; frames * c * 3];
        for t in 0..frames {
            for (index, feat) in feats.iter().enumerate() {
                concat[t * c * 3 + index * c..t * c * 3 + (index + 1) * c]
                    .copy_from_slice(&feat[t * c..(t + 1) * c]);
            }
        }
        self.mfa.tdnn(&concat, frames, 1)
    }

    /// `_asp` + the fc input: attentive statistics pooling over time.
    fn attentive_pool(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let c = self.mfa.output;
        // First-pass mean/std with uniform weights.
        let mut means = vec![0.0f32; c];
        for t in 0..frames {
            for d in 0..c {
                means[d] += x[t * c + d] / frames as f32;
            }
        }
        let mut stds = vec![0.0f32; c];
        for t in 0..frames {
            for d in 0..c {
                let diff = x[t * c + d] - means[d];
                stds[d] += diff * diff / frames as f32;
            }
        }
        for value in stds.iter_mut() {
            *value = value.max(1e-12).sqrt();
        }
        // Attention over the [x, mean, std] features.
        let mut att_in = vec![0.0f32; frames * c * 3];
        for t in 0..frames {
            for d in 0..c {
                att_in[t * c * 3 + d] = x[t * c + d];
                att_in[t * c * 3 + c + d] = means[d];
                att_in[t * c * 3 + 2 * c + d] = stds[d];
            }
        }
        // `_tdnn` ends in relu; the reference then takes the tanh.
        let mut att = self.asp_tdnn.tdnn(&att_in, frames, 1);
        for value in &mut att {
            *value = value.tanh();
        }
        let mut att = self.asp_conv.forward(&att, frames, 1);
        // Softmax over time, one row of `width` attention channels at a
        // time.
        let width = self.asp_conv.output;
        for a in 0..width {
            let column = || (0..frames).map(move |t| t * width + a);
            let max = column().fold(f32::NEG_INFINITY, |max, i| max.max(att[i]));
            let mut sum = 0.0f32;
            for i in column() {
                att[i] = (att[i] - max).exp();
                sum += att[i];
            }
            for i in column() {
                att[i] /= sum;
            }
        }
        // A single attention row serves every channel.
        let weight = |t: usize, d: usize| att[t * width + d % width];
        let mut mean = vec![0.0f32; c];
        let mut std = vec![0.0f32; c];
        for t in 0..frames {
            for d in 0..c {
                mean[d] += weight(t, d) * x[t * c + d];
            }
        }
        for d in 0..c {
            let mut var = 0.0f32;
            for t in 0..frames {
                let diff = x[t * c + d] - mean[d];
                var += weight(t, d) * diff * diff;
            }
            std[d] = var.max(1e-12).sqrt();
        }
        let mut stats = Vec::with_capacity(c * 2);
        stats.extend_from_slice(&mean);
        stats.extend_from_slice(&std);
        stats
    }
}

/// The Res2Net chunk chain over the post-tdnn1 state
/// (`_res2net`): chunk 0 passes through, chunk 1 runs the first conv
/// without the running add, chunks 2+ add the previous output before
/// their conv.
fn res2net_chain(block: &SeRes2NetBlock, h: &[f32], frames: usize) -> Vec<f32> {
    let c = block.tdnn1.output;
    let scale = RES2NET_SCALE;
    let sc = c / scale;
    let chunks: Vec<Vec<f32>> = (0..scale)
        .map(|i| {
            let mut out = vec![0.0f32; frames * sc];
            for t in 0..frames {
                out[t * sc..(t + 1) * sc].copy_from_slice(&h[t * c + i * sc..t * c + (i + 1) * sc]);
            }
            out
        })
        .collect();
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(scale);
    let mut prev: Option<Vec<f32>> = None;
    for i in 0..scale {
        let out = if i == 0 {
            chunks[0].clone()
        } else {
            let mut input = chunks[i].clone();
            if i > 1 {
                if let Some(prev) = &prev {
                    for (v, p) in input.iter_mut().zip(prev) {
                        *v += p;
                    }
                }
            }
            block.res2net[i - 1].tdnn(&input, frames, block.dilation)
        };
        prev = Some(out.clone());
        outs.push(out);
    }
    let mut out = vec![0.0f32; frames * c];
    for (i, o) in outs.iter().enumerate() {
        for t in 0..frames {
            out[t * c + i * sc..t * c + (i + 1) * sc].copy_from_slice(&o[t * sc..(t + 1) * sc]);
        }
    }
    out
}

fn se_res2net_forward(block: &SeRes2NetBlock, x: &[f32], frames: usize) -> Vec<f32> {
    let c = block.tdnn2.output;
    let h = block.tdnn1.tdnn(x, frames, 1);
    let h = res2net_chain(block, &h, frames);
    let mut h = block.tdnn2.tdnn(&h, frames, 1);
    // SE block over time-mean context.
    let mut context = vec![0.0f32; c];
    for t in 0..frames {
        for d in 0..c {
            context[d] += h[t * c + d] / frames as f32;
        }
    }
    let s = block.se_conv1.tdnn(&context, 1, 1);
    let s = block.se_conv2.forward(&s, 1, 1);
    for (d, value) in s.iter().enumerate() {
        let gate = sigmoid(*value);
        for t in 0..frames {
            h[t * c + d] *= gate;
        }
    }
    for (value, r) in h.iter_mut().zip(x) {
        *value += r;
    }
    h
}
