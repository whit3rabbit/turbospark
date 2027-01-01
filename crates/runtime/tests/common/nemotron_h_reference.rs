//! A CPU forward pass of `nemotron_h`, read from a written install and
//! transcribed from mlx-lm's `models/nemotron_h`, NOT from
//! `families/nemotron_h/`: it exists to disagree with that flow when the flow
//! is wrong. It keeps every intermediate in FP32.
//!
//! What it cannot catch: a misreading of the source that both sides share,
//! and a repack error, since it reads the repacked bytes.

use std::collections::HashMap;
use std::path::Path;

use model_io::{ArchConfig, PackedExpertsLayout, ResidentIndex};

const RMS_EPS: f32 = 1e-5;

/// A `[rows, cols]` matrix.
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
    /// Conv inputs of every past token, oldest first.
    conv_inputs: Vec<Vec<f32>>,
    ssm: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct Reference {
    arch: ArchConfig,
    matrices: HashMap<String, Matrix>,
    vectors: HashMap<String, Vec<f32>>,
    /// `[blob position][expert]` up and down matrices.
    experts: Vec<Vec<[Matrix; 2]>>,
    layers: Vec<LayerState>,
    /// The closest any expert selection of the last token came to going the
    /// other way: the last pick's ranking key less the best rejected one's,
    /// over the spread of the keys.
    pub margin: f32,
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn int4(packed: &[u8], scales: &[u8], biases: &[u8], cols: usize) -> Matrix {
    let (scales, biases) = (u16s(scales), u16s(biases));
    let groups = cols / 64;
    let data = packed
        .chunks(cols / 2)
        .enumerate()
        .flat_map(|(r, row)| {
            let at = r * groups..(r + 1) * groups;
            compute::dequantize_int4_affine(
                &compute::Int4AffineRow {
                    packed: row.to_vec(),
                    scales: scales[at.clone()].to_vec(),
                    biases: biases[at].to_vec(),
                },
                cols,
            )
        })
        .collect();
    Matrix { cols, data }
}

/// Rows of GGUF blocks, by the install's own dtype name.
fn blocks(dtype: &str, bytes: &[u8], cols: usize) -> Matrix {
    let (block_bytes, decode): (usize, fn(&[u8], usize) -> Vec<f32>) = match dtype {
        "q8_0" => (34, compute::dequantize_q8_0),
        "q5_0" => (22, compute::dequantize_q5_0),
        "q4_1" => (20, compute::dequantize_q4_1),
        other => panic!("the reference has no reader for {other}"),
    };
    let data = decode(bytes, bytes.len() / block_bytes * 32);
    Matrix { cols, data }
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
            4 => {
                let scales = slice(e.scale_offset, e.scale_size);
                let biases = slice(e.bias_offset, e.bias_size);
                let m = int4(bytes, scales, biases, e.shape.1 as usize);
                matrices.insert(name.clone(), m);
                continue;
            }
            ty @ (6 | 26 | 27) => {
                let dtype = match ty {
                    6 => "q8_0",
                    26 => "q5_0",
                    _ => "q4_1",
                };
                matrices.insert(name.clone(), blocks(dtype, bytes, e.shape.1 as usize));
                continue;
            }
            3 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            1 => u16s(bytes).into_iter().map(compute::bf16_to_f32).collect(),
            other => panic!("{name}: the reference has no reader for dtype {other}"),
        };
        vectors.insert(name.clone(), data);
    }
    (matrices, vectors)
}

fn load_experts(
    dir: &Path,
    layout: &PackedExpertsLayout,
    arch: &ArchConfig,
) -> Vec<Vec<[Matrix; 2]>> {
    let hidden = arch.hidden_size as usize;
    let inter = arch.moe_intermediate_size as usize;
    layout
        .layers
        .iter()
        .map(|l| {
            let file = std::fs::read(dir.join("packed_experts").join(&l.file)).unwrap();
            l.experts
                .iter()
                .map(|e| {
                    let plane = |role: String| {
                        let s = &e.sub_tensors[&role];
                        let at = (e.offset + s.offset) as usize;
                        &file[at..at + s.size as usize]
                    };
                    [("up", hidden), ("down", inter)].map(|(role, cols)| {
                        let dtype = e.sub_tensors[role].dtype.as_str();
                        if dtype != "u32" {
                            return blocks(dtype, plane(role.to_string()), cols);
                        }
                        int4(
                            plane(role.to_string()),
                            plane(format!("{role}_scales")),
                            plane(format!("{role}_biases")),
                            cols,
                        )
                    })
                })
                .collect()
        })
        .collect()
}

fn softplus(x: f32) -> f32 {
    (1.0 + x.exp()).ln()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn relu2(x: Vec<f32>) -> Vec<f32> {
    x.into_iter().map(|v| v.max(0.0) * v.max(0.0)).collect()
}

fn rms_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + RMS_EPS).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * inv * w).collect()
}

impl Reference {
    pub fn load(dir: &Path, arch: &ArchConfig) -> Self {
        let path = dir.join("model_weights.bin");
        let index = model_io::load_resident_index(&path).expect("index");
        let (matrices, vectors) = load_residents(&index, &std::fs::read(&path).unwrap());
        let layout = model_io::load_packed_experts_layout(dir, model_io::DEFAULT_MAX_BYTES)
            .expect("expert layout");
        Self {
            experts: load_experts(dir, &layout, arch),
            layers: vec![LayerState::default(); arch.num_layers as usize],
            arch: arch.clone(),
            matrices,
            vectors,
            margin: f32::INFINITY,
        }
    }

    pub fn reset(&mut self) {
        self.layers.fill(LayerState::default());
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

    fn mamba(&mut self, layer: usize, p: &str, x: &[f32]) -> Vec<f32> {
        let m = &self.arch.mamba2;
        let (heads, head_dim) = (m.num_heads as usize, m.head_dim as usize);
        let (states, groups) = (m.state_size as usize, m.num_groups as usize);
        let taps = m.conv_kernel_size as usize;
        let inner = heads * head_dim;
        let channels = inner + 2 * groups * states;

        let projected = self.m(&format!("{p}.in_proj.weight")).mul(x);
        let (gate, rest) = projected.split_at(inner);
        let (u, dt) = rest.split_at(channels);

        let kernel = self.v(&format!("{p}.conv1d.weight"));
        let bias = self.v(&format!("{p}.conv1d.bias"));
        let past = &self.layers[layer].conv_inputs;
        let mixed: Vec<f32> = (0..channels)
            .map(|c| {
                // Tap `taps - 1` is this token, tap 0 the oldest.
                let sum: f32 = (0..taps)
                    .map(|t| {
                        let input = match taps - 1 - t {
                            0 => u[c],
                            b if b <= past.len() => past[past.len() - b][c],
                            _ => 0.0,
                        };
                        input * kernel[c * taps + t]
                    })
                    .sum();
                silu(sum + bias[c])
            })
            .collect();
        let (xs, bc) = mixed.split_at(inner);
        let (bs, cs) = bc.split_at(groups * states);

        let a_log = self.v(&format!("{p}.A_log"));
        let d = self.v(&format!("{p}.D"));
        let dt_bias = self.v(&format!("{p}.dt_bias"));
        let mut ssm = self.layers[layer].ssm.clone();
        ssm.resize(inner * states, 0.0);
        let mut y = vec![0.0f32; inner];
        for h in 0..heads {
            let g = h / (heads / groups);
            let step = softplus(dt[h] + dt_bias[h]);
            let keep = (-a_log[h].exp() * step).exp();
            for i in 0..head_dim {
                let at = h * head_dim + i;
                let mut read = 0.0;
                for n in 0..states {
                    let s = &mut ssm[at * states + n];
                    *s = keep * *s + step * bs[g * states + n] * xs[at];
                    read += *s * cs[g * states + n];
                }
                y[at] = read + d[h] * xs[at];
            }
        }
        for (y, g) in y.iter_mut().zip(gate) {
            *y *= silu(*g);
        }
        let group = inner / groups;
        let normed: Vec<f32> = y
            .chunks(group)
            .zip(self.v(&format!("{p}.norm.weight")).chunks(group))
            .flat_map(|(y, w)| rms_norm(y, w))
            .collect();
        let out = self.m(&format!("{p}.out_proj.weight")).mul(&normed);
        let u = u.to_vec();
        self.layers[layer].ssm = ssm;
        self.layers[layer].conv_inputs.push(u);
        out
    }

    fn attention(&mut self, layer: usize, p: &str, x: &[f32]) -> Vec<f32> {
        let (heads, dim) = (
            self.arch.num_heads as usize,
            self.arch.full_head_dim as usize,
        );
        let kv_heads = self.arch.num_full_kv_heads as usize;
        let scale = self.arch.attention_scale as f32;
        let q = self.m(&format!("{p}.q_proj.weight")).mul(x);
        let k = self.m(&format!("{p}.k_proj.weight")).mul(x);
        let v = self.m(&format!("{p}.v_proj.weight")).mul(x);
        let st = &mut self.layers[layer];
        st.keys.extend(k);
        st.values.extend(v);
        let row = kv_heads * dim;
        let mut out = vec![0.0f32; heads * dim];
        for h in 0..heads {
            let kv = h / (heads / kv_heads) * dim;
            let query = &q[h * dim..(h + 1) * dim];
            let scores: Vec<f32> = st
                .keys
                .chunks(row)
                .map(|k| {
                    let key = &k[kv..kv + dim];
                    scale * query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>()
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
            let total: f32 = exps.iter().sum();
            for (w, v) in exps.iter().zip(st.values.chunks(row)) {
                for (o, v) in out[h * dim..].iter_mut().zip(&v[kv..kv + dim]) {
                    *o += w / total * v;
                }
            }
        }
        self.m(&format!("{p}.o_proj.weight")).mul(&out)
    }

    fn moe(&mut self, blob: usize, p: &str, x: &[f32]) -> Vec<f32> {
        let top_k = self.arch.top_k_experts as usize;
        let bias = self.v(&format!("{p}.e_score_correction_bias"));
        let gate = self.v(&format!("{p}.gate.weight"));
        let scores: Vec<f32> = gate
            .chunks(x.len())
            .map(|row| {
                let logit: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + (-logit).exp())
            })
            .collect();
        let keys: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&i, &j| keys[j].total_cmp(&keys[i]));
        let spread = keys[order[0]] - keys[order[keys.len() - 1]];
        let margin = (keys[order[top_k - 1]] - keys[order[top_k]]) / spread;
        order.truncate(top_k);
        let total: f32 = order.iter().map(|&i| scores[i]).sum();

        let shared = format!("{p}.shared_expert");
        let h = relu2(self.m(&format!("{shared}.up_proj.weight")).mul(x));
        let mut out = self.m(&format!("{shared}.down_proj.weight")).mul(&h);
        for &e in &order {
            let w = scores[e] / total * self.arch.routed_scaling_factor as f32;
            let [up, down] = &self.experts[blob][e];
            for (o, y) in out.iter_mut().zip(down.mul(&relu2(up.mul(x)))) {
                *o += w * y;
            }
        }
        self.margin = self.margin.min(margin);
        out
    }

    /// One token; returns its logits.
    pub fn step(&mut self, token: usize) -> Vec<f32> {
        self.margin = f32::INFINITY;
        let lm = "language_model.model";
        let hidden = self.arch.hidden_size as usize;
        let embed = &self.m(&format!("{lm}.embed_tokens.weight")).data;
        let mut x = embed[token * hidden..(token + 1) * hidden].to_vec();
        let mut blob = 0;
        for l in 0..self.arch.num_layers as usize {
            let p = format!("{lm}.layers.{l}");
            let normed = rms_norm(&x, self.v(&format!("{p}.input_layernorm.weight")));
            let y = match self.arch.full_attention_layer_mask[l] {
                8 => self.mamba(l, &format!("{p}.mamba"), &normed),
                1 => self.attention(l, &format!("{p}.self_attn"), &normed),
                _ => {
                    blob += 1;
                    self.moe(blob - 1, &format!("{p}.mlp"), &normed)
                }
            };
            for (x, y) in x.iter_mut().zip(y) {
                *x += y;
            }
        }
        let normed = rms_norm(&x, self.v(&format!("{lm}.norm.weight")));
        self.m("language_model.lm_head.weight").mul(&normed)
    }
}
