//! A CPU forward pass of `mistral_large5`, read from a written install and
//! transcribed from jundot/omlx#6567 (`language.py`, `gdp.py`, `moe.py`,
//! `sparse_mqa.py`), NOT from `families/mistral5/`: it exists to disagree with
//! that flow when the flow is wrong. It keeps every intermediate in FP32
//! where the `turbospark_compute` references allow it.
//!
//! What it cannot catch: a misreading of the oMLX source that both sides
//! share, and a repack error, since it reads the repacked bytes.

use std::collections::HashMap;
use std::path::Path;

use compute::{StreamDtype, StreamDtype::F32 as IO};
use model_io::{ArchConfig, PackedExpertsLayout, ResidentIndex};

const RMS_EPS: f32 = 1e-5;
const INDEXER_EPS: f32 = 1e-6;

/// A dequantized `[rows, cols]` matrix.
struct Matrix {
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "matrix width");
        self.data
            .chunks(self.cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

#[derive(Default, Clone)]
struct LayerState {
    /// Raw conv inputs of every past token, oldest first.
    conv_inputs: Vec<Vec<f32>>,
    gdp: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    index_keys: Vec<f32>,
}

pub struct Reference {
    arch: ArchConfig,
    matrices: HashMap<String, Matrix>,
    vectors: HashMap<String, Vec<f32>>,
    /// `[blob position][expert]` whole blobs.
    experts: Vec<Vec<Vec<u8>>>,
    layout: PackedExpertsLayout,
    /// The trunk's, then the MTP head's one.
    layers: Vec<LayerState>,
    /// The last token's hidden row after the final norm, which the head reads.
    pub hidden: Vec<f32>,
    /// Every sparse selection made, so a test can prove the sparse path ran
    /// and dropped keys.
    pub selections: Vec<Vec<usize>>,
    /// The closest any expert or key selection of the last token came to
    /// going the other way: the last pick's ranking key less the best
    /// rejected one's, over the spread of the keys. Exact ties do not count:
    /// both sides break them by index.
    pub margin: f32,
}

/// See [`Reference::margin`].
fn selection_margin(keys: &[f32], top_k: usize) -> f32 {
    let mut sorted = keys.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let gap = sorted[top_k - 1] - sorted[top_k];
    if gap == 0.0 {
        return f32::INFINITY;
    }
    gap / (sorted[0] - sorted[sorted.len() - 1])
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn load_residents(
    index: &ResidentIndex,
    file: &[u8],
) -> (HashMap<String, Matrix>, HashMap<String, Vec<f32>>) {
    let (mut matrices, mut vectors) = (HashMap::new(), HashMap::new());
    for (name, e) in &index.entries {
        let slice = |off: u64, len: u64| &file[off as usize..(off + len) as usize];
        let bytes = slice(e.file_offset, e.size_bytes);
        let data = match e.dtype {
            5 => {
                let (rows, cols) = (e.shape.0 as usize, e.shape.1 as usize);
                let scales = u16s(slice(e.scale_offset, e.scale_size));
                let biases = u16s(slice(e.bias_offset, e.bias_size));
                let groups = cols / 64;
                (0..rows)
                    .flat_map(|r| {
                        compute::dequantize_int8_affine(
                            &compute::Int8AffineRow {
                                packed: bytes[r * cols..(r + 1) * cols].to_vec(),
                                scales: scales[r * groups..(r + 1) * groups].to_vec(),
                                biases: biases[r * groups..(r + 1) * groups].to_vec(),
                            },
                            cols,
                        )
                    })
                    .collect::<Vec<f32>>()
            }
            3 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            1 => u16s(bytes).into_iter().map(compute::bf16_to_f32).collect(),
            other => panic!("{name}: the reference has no reader for dtype {other}"),
        };
        if e.shape.1 > 1 {
            let cols = data.len() / e.shape.0 as usize;
            matrices.insert(name.clone(), Matrix { cols, data });
        } else {
            vectors.insert(name.clone(), data);
        }
    }
    (matrices, vectors)
}

impl Reference {
    pub fn load(dir: &Path, arch: &ArchConfig) -> Self {
        let path = dir.join("model_weights.bin");
        let index = model_io::load_resident_index(&path).expect("index");
        let (matrices, vectors) = load_residents(&index, &std::fs::read(&path).unwrap());
        let mut layout = model_io::load_packed_experts_layout(dir, model_io::DEFAULT_MAX_BYTES)
            .expect("expert layout");
        layout.layers.extend(
            model_io::load_packed_experts_mtp_layers(dir, model_io::DEFAULT_MAX_BYTES)
                .expect("head expert layout"),
        );
        let experts = layout
            .layers
            .iter()
            .map(|l| {
                let file = std::fs::read(dir.join("packed_experts").join(&l.file)).unwrap();
                l.experts
                    .iter()
                    .map(|e| file[e.offset as usize..(e.offset + e.size) as usize].to_vec())
                    .collect()
            })
            .collect();
        Self {
            layers: vec![LayerState::default(); arch.num_layers as usize + 1],
            hidden: Vec::new(),
            arch: arch.clone(),
            matrices,
            vectors,
            experts,
            layout,
            selections: Vec::new(),
            margin: f32::INFINITY,
        }
    }

    fn m(&self, name: &str) -> &Matrix {
        self.matrices
            .get(name)
            .unwrap_or_else(|| panic!("no matrix {name}"))
    }

    fn v(&self, name: &str) -> &[f32] {
        self.vectors
            .get(name)
            .unwrap_or_else(|| panic!("no vector {name}"))
    }

    fn read(&self, streams: &[f32], logit: &str, norm: &str) -> Vec<f32> {
        compute::wide_read_rms(
            streams,
            self.arch.mistral5.num_residual_streams as usize,
            self.v(logit),
            self.v(norm),
            RMS_EPS,
            IO,
        )
    }

    fn write(&self, streams: &mut [f32], site: &str, update: &[f32]) {
        compute::wide_write(
            streams,
            self.arch.mistral5.num_residual_streams as usize,
            self.arch.hidden_size as usize,
            update,
            self.v(&format!("{site}.write_logit")),
            self.v(&format!("{site}.retention_logit")),
            self.arch.mistral5.wide_residual_max_forget as f32,
            StreamDtype::F32,
        );
    }

    fn relu2(&self, x: Vec<f32>) -> Vec<f32> {
        let clamp = self.arch.mistral5.activation_clamp as f32;
        x.into_iter().map(|v| compute::crelu2(v, clamp)).collect()
    }

    fn mlp(&self, prefix: &str, x: &[f32]) -> Vec<f32> {
        let h = self.relu2(self.m(&format!("{prefix}.w1.weight")).mul(x));
        self.m(&format!("{prefix}.w2.weight")).mul(&h)
    }

    fn gdp(&mut self, layer: usize, p: &str, x: &[f32]) -> Vec<f32> {
        let la = &self.arch.linear_attention;
        let dims = compute::GdpDims {
            num_heads: la.num_v_heads as usize,
            key_head_dim: la.key_head_dim as usize,
            value_head_dim: la.value_head_dim as usize,
            householder: self.arch.mistral5.num_householder as usize,
        };
        let taps = la.conv_kernel_size as usize;
        let channels = dims.qkv_dim();
        let projected = self.m(&format!("{p}.wqkv_gate.weight")).mul(x);
        let (qkv, gate) = projected.split_at(channels);
        let decay_beta = self.m(&format!("{p}.w_decay_beta.weight")).mul(x);

        let conv = &self.m(&format!("{p}.conv1d.weight")).data;
        let past = &self.layers[layer].conv_inputs;
        let mut mixed: Vec<f32> = (0..channels)
            .map(|c| {
                let sum: f32 = (0..taps)
                    .map(|t| {
                        // Tap `taps - 1` is this token, tap 0 the oldest.
                        let back = taps - 1 - t;
                        let input = match back {
                            0 => qkv[c],
                            b if b <= past.len() => past[past.len() - b][c],
                            _ => 0.0,
                        };
                        input * conv[c * taps + t]
                    })
                    .sum();
                sum / (1.0 + (-sum).exp())
            })
            .collect();
        compute::gdp_qk_l2_norm(&mut mixed, dims);
        let (g, beta) = compute::gdp_gates(
            &decay_beta,
            self.v(&format!("{p}.A_log")),
            self.v(&format!("{p}.dt_bias")),
            dims,
        );
        let mut s = std::mem::take(&mut self.layers[layer].gdp);
        s.resize(dims.state_len(), 0.0);
        let y = compute::gdp_delta_step(&mut s, &mixed, &g, &beta, dims);
        let normed = compute::rms_norm_gated_group(
            &y,
            gate,
            self.v(&format!("{p}.o_norm.weight")),
            dims.value_head_dim,
            RMS_EPS,
        );
        let out = self.m(&format!("{p}.o_proj.weight")).mul(&normed);
        self.layers[layer].gdp = s;
        self.layers[layer].conv_inputs.push(qkv.to_vec());
        out
    }

    fn mqa(&mut self, layer: usize, p: &str, x: &[f32]) -> Vec<f32> {
        let a = &self.arch;
        let (heads, dim) = (a.num_heads as usize, a.full_head_dim as usize);
        let scale = a.attention_scale as f32;
        let qkv = self.m(&format!("{p}.qkv_proj.weight")).mul(x);
        let (q, rest) = qkv.split_at(heads * dim);
        let (k, v) = rest.split_at(dim);

        // The indexer, which caches its key whether or not it selects.
        let ix = format!("{p}.indexer");
        let (top_k, index_dim) = (
            a.mistral5.index_top_k as usize,
            a.mistral5.index_head_dim as usize,
        );
        let norm = |x: &[f32], n: &str| {
            compute::vision::layer_norm(
                x,
                self.v(&format!("{ix}.{n}.weight")),
                self.v(&format!("{ix}.{n}.bias")),
                INDEXER_EPS,
            )
        };
        let index_q = self
            .m(&format!("{ix}.wq_b.weight"))
            .mul(&norm(x, "q_input_norm"));
        let index_k = norm(&self.m(&format!("{ix}.wk.weight")).mul(x), "k_norm");
        let index_w = self.m(&format!("{ix}.weights_proj.weight")).mul(x);
        let index_scale = ((index_dim * index_w.len()) as f32).powf(-0.5);

        let st = &mut self.layers[layer];
        st.keys.extend_from_slice(k);
        st.values.extend_from_slice(v);
        st.index_keys.extend_from_slice(&index_k);
        let kv_len = st.keys.len() / dim;
        let positions: Vec<usize> = if top_k >= kv_len {
            (0..kv_len).collect()
        } else {
            let scores =
                compute::dsa_score_keys(&index_q, &st.index_keys, &index_w, index_dim, index_scale);
            self.margin = self.margin.min(selection_margin(&scores, top_k));
            let picked = compute::dsa_select(&scores, top_k);
            self.selections.push(picked.clone());
            picked
        };
        let st = &self.layers[layer];
        let out = compute::indexed_attention(
            q,
            &st.keys,
            &st.values,
            &positions,
            dim,
            heads,
            1,
            Some(scale),
        );
        self.m(&format!("{p}.o_proj.weight")).mul(&out)
    }

    fn moe(&mut self, blob: usize, p: &str, ffn_x: &[f32], shortcut: &[f32]) -> Vec<f32> {
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let scores: Vec<f32> = self
            .m(&format!("{p}.gate.weight"))
            .mul(shortcut)
            .into_iter()
            .map(sigmoid)
            .collect();
        let bias = self.v(&format!("{p}.router_biases"));
        let keys: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
        let top_k = self.arch.top_k_experts as usize;
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&i, &j| keys[j].total_cmp(&keys[i]));
        order.truncate(top_k);
        self.margin = self.margin.min(selection_margin(&keys, top_k));
        let a = &self.arch;
        let total: f32 = order.iter().map(|&i| scores[i]).sum();

        let latent = a.mistral5.moe_latent_size as usize;
        let inter = a.moe_intermediate_size as usize;
        let x = self
            .m(&format!("{p}.routed_expert_down_proj.weight"))
            .mul(shortcut);
        let mut routed = vec![0.0f32; latent];
        for &e in &order {
            let blob_bytes = &self.experts[blob][e];
            let plane = |role: &str| {
                let s = &self.layout.layers[blob].experts[e].sub_tensors[role];
                &blob_bytes[s.offset as usize..(s.offset + s.size) as usize]
            };
            let gemv = |bytes: &[u8], rows: usize, x: &[f32]| {
                let rows: Vec<&[u8]> = bytes.chunks(bytes.len() / rows).collect();
                compute::dequant_mxfp4_gemv(&rows, x, x.len())
            };
            let h = self.relu2(gemv(plane("up"), inter, &x));
            let w = scores[e] / total * a.routed_scaling_factor as f32;
            for (r, y) in routed.iter_mut().zip(gemv(plane("down"), latent, &h)) {
                *r += w * y;
            }
        }
        let mean = routed.iter().map(|v| v * v).sum::<f32>() / latent as f32;
        let inv = 1.0 / (mean + RMS_EPS).sqrt();
        for (r, w) in routed
            .iter_mut()
            .zip(self.v(&format!("{p}.routed_expert_norm.weight")))
        {
            *r *= inv * w;
        }
        let routed = self
            .m(&format!("{p}.routed_expert_up_proj.weight"))
            .mul(&routed);
        let shared = self.mlp(&format!("{p}.shared_experts"), ffn_x);
        routed.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// One token; returns its logits.
    pub fn step(&mut self, token: usize) -> Vec<f32> {
        self.margin = f32::INFINITY;
        let lm = "language_model.model";
        let hidden = self.arch.hidden_size as usize;
        let embed = &self.m(&format!("{lm}.embed_tokens.weight")).data;
        let x = embed[token * hidden..(token + 1) * hidden].to_vec();
        let mut streams = x.repeat(self.arch.mistral5.num_residual_streams as usize);
        let mut blob = 0;
        for l in 0..self.arch.num_layers as usize {
            let p = format!("{lm}.layers.{l}");
            let kind = self.arch.mistral5.ffn_layer_kinds[l];
            // Both reads see the streams as they were BEFORE the mixer.
            let shortcut = (kind == model_io::ML5_FFN_MOE).then(|| {
                self.read(
                    &streams,
                    &format!("{p}.mlp.shortcut_wide_residual.read_logit"),
                    &format!("{p}.mlp.shortcut_norm.weight"),
                )
            });
            let xa = self.read(
                &streams,
                &format!("{p}.attention_wide_residual.read_logit"),
                &format!("{p}.input_layernorm.weight"),
            );
            let mixer = format!("{p}.self_attn");
            let y = if self.arch.full_attention_layer_mask[l] == 7 {
                self.gdp(l, &mixer, &xa)
            } else {
                self.mqa(l, &mixer, &xa)
            };
            self.write(&mut streams, &format!("{p}.attention_wide_residual"), &y);
            if kind == model_io::ML5_FFN_NONE {
                continue;
            }
            let f = self.read(
                &streams,
                &format!("{p}.ffn_wide_residual.read_logit"),
                &format!("{p}.post_attention_layernorm.weight"),
            );
            let y = match shortcut {
                Some(s) => {
                    blob += 1;
                    self.moe(blob - 1, &format!("{p}.mlp"), &f, &s)
                }
                None => self.mlp(&format!("{p}.mlp"), &f),
            };
            self.write(&mut streams, &format!("{p}.ffn_wide_residual"), &y);
        }
        let h = self.read(
            &streams,
            &format!("{lm}.wide_residual_readout.read_logit"),
            &format!("{lm}.norm.weight"),
        );
        let logits = self.m("language_model.lm_head.weight").mul(&h);
        self.hidden = h;
        logits
    }

    fn rms(&self, x: &[f32], norm: &str) -> Vec<f32> {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean + RMS_EPS).sqrt();
        let weight = self.v(&format!("language_model.mtp.{norm}.weight"));
        x.iter().zip(weight).map(|(x, w)| x * inv * w).collect()
    }

    /// One step of the MTP head (`mtp.py`), appending a row to its caches:
    /// the logits of the token after `next`, and the row a second draft reads
    /// in place of the trunk's.
    pub fn draft(&mut self, hidden: &[f32], next: usize) -> (Vec<f32>, Vec<f32>) {
        self.margin = f32::INFINITY;
        let width = hidden.len();
        let embed = &self.m("language_model.model.embed_tokens.weight").data;
        let embedded = embed[next * width..(next + 1) * width].to_vec();
        let mut pair = self.rms(&embedded, "norm_e");
        pair.extend(self.rms(hidden, "norm_h"));
        let x = self.m("language_model.mtp.eagle_linear.weight").mul(&pair);

        let layer = "language_model.mtp.layers.0";
        let head = self.arch.num_layers as usize;
        let blob = self.arch.routed_layers().len();
        let attn_in = self.rms(&x, "layers.0.input_layernorm");
        let attn = self.mqa(head, &format!("{layer}.self_attn"), &attn_in);
        let residual: Vec<f32> = x.iter().zip(&attn).map(|(a, b)| a + b).collect();
        let ffn_in = self.rms(&residual, "layers.0.post_attention_layernorm");
        let shortcut = self.rms(&x, "layers.0.mlp.shortcut_norm");
        let ffn = self.moe(blob, &format!("{layer}.mlp"), &ffn_in, &shortcut);
        let sum: Vec<f32> = residual.iter().zip(&ffn).map(|(a, b)| a + b).collect();
        let out = self.rms(&sum, "norm");
        (self.m("language_model.lm_head.weight").mul(&out), out)
    }

    /// Keeps the head's first `rows` cached rows.
    pub fn truncate_head(&mut self, rows: usize) {
        let dim = self.arch.full_head_dim as usize;
        let index_dim = self.arch.mistral5.index_head_dim as usize;
        let head = self.layers.last_mut().expect("the head's layer");
        head.keys.truncate(rows * dim);
        head.values.truncate(rows * dim);
        head.index_keys.truncate(rows * index_dim);
    }
}
