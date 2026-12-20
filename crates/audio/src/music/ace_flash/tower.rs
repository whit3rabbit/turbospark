//! The Qwen3.5-style tower of the diffusion transformer and its two text
//! encoders: three gated-delta layers, then one attention layer, repeated.
//!
//! Transcribed from upstream `acemusic/backend/mlx/dit.py` (`Tower`, `_gdn`,
//! `_apply_refiner`) and the mlx-lm layers it calls. The text encoders are
//! causal. The backbone attends in both directions, scans every odd layer
//! backwards, and reads a 16-vector "refiner" at the audio rows of its last
//! six layers.
//!
//! One sequence, no padding: upstream pads a window to 768 frames and masks
//! the padding out of every mixer, so the valid rows do not depend on it.

use std::rc::Rc;

use rayon::prelude::*;
use serde_json::Value;

use crate::music::ace_step15::transformer::{linear, rms, Loader, Proj};
use crate::music::minimax_music3::backend::{AttentionShape, ComputeBackend};
use crate::music::minimax_music3::precision::DType;
use crate::nn::RmsNorm;
use crate::ops;
use crate::{Result, SpeechError};

/// Every fourth layer attends; the others run the gated-delta recurrence.
const ATTENTION_INTERVAL: usize = 4;

/// Backbone layers that carry a refiner, and the vectors each one holds.
const REFINER_LAYERS: std::ops::Range<usize> = 18..24;
const REFINER_VECTORS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TowerConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub linear_heads: usize,
    pub linear_dim: usize,
    pub conv_taps: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

impl TowerConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let size = |name: &str| {
            let n = v.get(name).and_then(Value::as_u64).map(|n| n as usize);
            n.filter(|n| (1..=1 << 20).contains(n))
                .ok_or_else(|| bad(name, "missing or out of range"))
        };
        let rope = |name: &str| {
            let n = v.get("rope_parameters").and_then(|r| r.get(name));
            n.and_then(Value::as_f64)
                .ok_or_else(|| bad(name, "missing from rope_parameters"))
        };
        let head_dim = size("head_dim")?;
        let c = Self {
            hidden: size("hidden_size")?,
            intermediate: size("intermediate_size")?,
            layers: size("num_hidden_layers")?,
            heads: size("num_attention_heads")?,
            kv_heads: size("num_key_value_heads")?,
            head_dim,
            linear_heads: size("linear_num_key_heads")?,
            linear_dim: size("linear_key_head_dim")?,
            conv_taps: size("linear_conv_kernel_dim")?,
            rotary_dim: (head_dim as f64 * rope("partial_rotary_factor")?) as usize,
            rope_theta: rope("rope_theta")? as f32,
            eps: v
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .ok_or_else(|| bad("rms_norm_eps", "missing"))? as f32,
        };
        if size("linear_num_value_heads")? != c.linear_heads
            || size("linear_value_head_dim")? != c.linear_dim
        {
            return Err(bad("linear_num_value_heads", "must match the key heads"));
        }
        if c.heads % c.kv_heads != 0 {
            return Err(bad("num_key_value_heads", "must divide the query heads"));
        }
        if c.rotary_dim < 2 || c.rotary_dim % 2 != 0 || c.rotary_dim > head_dim {
            return Err(bad("partial_rotary_factor", "gives no even rotary width"));
        }
        if let Some(n) = v.get("full_attention_interval") {
            if n.as_u64() != Some(ATTENTION_INTERVAL as u64) {
                return Err(bad("full_attention_interval", "only 4 is supported"));
            }
        }
        if let Some(types) = v.get("layer_types").and_then(Value::as_array) {
            let same = |(i, t): (usize, &Value)| {
                t.as_str()
                    == Some(if is_attention(i) {
                        "full_attention"
                    } else {
                        "linear_attention"
                    })
            };
            if types.len() != c.layers || !types.iter().enumerate().all(same) {
                return Err(bad("layer_types", "expected every fourth layer to attend"));
            }
        }
        Ok(c)
    }
}

fn is_attention(layer: usize) -> bool {
    (layer + 1) % ATTENTION_INTERVAL == 0
}

pub(super) fn bad(field: &str, why: &str) -> SpeechError {
    SpeechError::BadConfig {
        field: format!("ace_flash {field}"),
        why: why.into(),
    }
}

/// One gated-delta recurrence from a zero state. `q`, `k` and `v` are
/// `[rows, heads, dim]`; `decay` and `beta` are `[rows, heads]`.
#[derive(Debug, Clone, Copy)]
pub struct Scan<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay: &'a [f32],
    pub beta: &'a [f32],
    pub rows: usize,
    pub heads: usize,
    pub dim: usize,
}

/// Runs the recurrence: for each head and row, `S *= decay`,
/// `S += beta * (v - S k) k^T`, `y = S q`. Returns `[rows, heads, dim]`.
pub trait GatedDelta {
    fn scan(&self, scan: Scan<'_>) -> Result<Vec<f32>>;
}

/// The CPU recurrence.
pub struct HostScan;

impl GatedDelta for HostScan {
    fn scan(&self, s: Scan<'_>) -> Result<Vec<f32>> {
        let (rows, heads, dim) = (s.rows, s.heads, s.dim);
        // One `[rows, dim]` plane per head.
        let planes = ops::par_map(heads, |head| {
            let mut state = vec![0.0f32; dim * dim];
            let mut out = vec![0.0f32; rows * dim];
            for (row, y) in out.chunks_exact_mut(dim).enumerate() {
                let at = row * heads + head;
                let span = at * dim..(at + 1) * dim;
                let (q, k, v) = (&s.q[span.clone()], &s.k[span.clone()], &s.v[span]);
                let (decay, beta) = (s.decay[at], s.beta[at]);
                for ((state, &v), y) in state.chunks_exact_mut(dim).zip(v).zip(y) {
                    let mut read = 0.0f32;
                    for (s, &k) in state.iter_mut().zip(k) {
                        *s *= decay;
                        read += *s * k;
                    }
                    let delta = (v - read) * beta;
                    let mut sum = 0.0f32;
                    for ((s, &k), &q) in state.iter_mut().zip(k).zip(q) {
                        *s += delta * k;
                        sum += *s * q;
                    }
                    *y = sum;
                }
            }
            out
        });
        let mut out = vec![0.0f32; rows * heads * dim];
        for (at, cell) in out.chunks_exact_mut(dim).enumerate() {
            let (row, head) = (at / heads, at % heads);
            cell.copy_from_slice(&planes[head][row * dim..(row + 1) * dim]);
        }
        Ok(out)
    }
}

/// Where a tower runs: the host, or a device for the projections and
/// attention plus one for the recurrence.
#[derive(Clone)]
pub struct Placement {
    pub compute: Option<Rc<dyn ComputeBackend>>,
    pub scan: Rc<dyn GatedDelta>,
}

impl Placement {
    pub fn host() -> Self {
        Self {
            compute: None,
            scan: Rc::new(HostScan),
        }
    }
}

/// `RmsNorm::apply` over all rows, split across the worker pool.
fn normalize(norm: &RmsNorm, x: &mut [f32]) {
    let chunk = 64 * norm.width();
    x.par_chunks_mut(chunk)
        .for_each(|c| norm.apply(c, c.len() / norm.width()));
}

fn each(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    x.par_chunks_mut(1 << 14)
        .for_each(|c| c.iter_mut().for_each(|v| *v = f(*v)));
}

fn silu(v: f32) -> f32 {
    v * ops::sigmoid(v)
}

/// Qwen's RMSNorm, whose stored weight is an offset from one.
fn offset_norm(l: &Loader<'_>, name: &str, width: usize, eps: f32) -> Result<RmsNorm> {
    let mut norm = rms(l, name, width, eps)?;
    norm.weight.iter_mut().for_each(|w| *w += 1.0);
    Ok(norm)
}

/// Rows of `x` in the opposite order.
fn reversed(x: &[f32], width: usize) -> Vec<f32> {
    x.rchunks_exact(width).flatten().copied().collect()
}

/// The refiner's query, `[rows, heads, dim]`.
struct Query {
    values: Vec<f32>,
    heads: usize,
    dim: usize,
}

struct Gdn {
    qkv: Proj,
    z: Proj,
    a: Proj,
    b: Proj,
    out: Proj,
    /// Depthwise taps, `[3 * heads * dim, taps]`.
    conv: Vec<f32>,
    /// `exp(A_log)`.
    rate: Vec<f32>,
    rate_bias: Vec<f32>,
    /// Scales directly, without the offset of the other norms.
    norm: RmsNorm,
    heads: usize,
    dim: usize,
    taps: usize,
    scan: Rc<dyn GatedDelta>,
}

impl Gdn {
    fn load(l: &Loader<'_>, prefix: &str, c: &TowerConfig, at: &Placement) -> Result<Self> {
        let (d, heads) = (c.hidden, c.linear_heads);
        let wide = heads * c.linear_dim;
        let proj = |name: &str, i, o| linear(l, &format!("{prefix}.{name}"), i, o, false);
        let host = |name: &str, shape: &[usize]| l.tensor(&format!("{prefix}.{name}"), shape);
        Ok(Self {
            qkv: proj("in_proj_qkv", d, 3 * wide)?,
            z: proj("in_proj_z", d, wide)?,
            a: proj("in_proj_a", d, heads)?,
            b: proj("in_proj_b", d, heads)?,
            out: proj("out_proj", wide, d)?,
            conv: host("conv1d.weight", &[3 * wide, 1, c.conv_taps])?,
            rate: host("A_log", &[heads])?.iter().map(|a| a.exp()).collect(),
            rate_bias: host("dt_bias", &[heads])?,
            norm: rms(l, &format!("{prefix}.norm"), c.linear_dim, c.eps)?,
            heads,
            dim: c.linear_dim,
            taps: c.conv_taps,
            scan: at.scan.clone(),
        })
    }

    /// `x [rows, hidden]` in scan order to the update and the query, which
    /// is taken after the convolution and before its L2 normalization.
    fn forward(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, Query)> {
        let (heads, dim, wide) = (self.heads, self.dim, self.heads * self.dim);
        let projected = self.qkv.forward(x, rows)?;
        let mut mixed = vec![0.0f32; projected.len()];
        // The closure must not capture `self`, whose device handles are `Rc`.
        let (conv, taps) = (&self.conv, self.taps);
        let cells = mixed.par_chunks_exact_mut(3 * wide).enumerate();
        cells.for_each(|(row, out)| {
            for tap in 0..taps {
                // Causal: the last tap reads this row.
                let Some(from) = (row + tap + 1).checked_sub(taps) else {
                    continue;
                };
                let source = &projected[from * 3 * wide..(from + 1) * 3 * wide];
                for ((o, &x), w) in out.iter_mut().zip(source).zip(conv.chunks_exact(taps)) {
                    *o += x * w[tap];
                }
            }
            out.iter_mut().for_each(|v| *v = silu(*v));
        });
        drop(projected);

        let third = |part: usize| -> Vec<f32> {
            let rows = mixed.chunks_exact(3 * wide);
            rows.flat_map(|r| &r[part * wide..(part + 1) * wide])
                .copied()
                .collect()
        };
        let (query, mut k, v) = (third(0), third(1), third(2));
        let mut q = query.clone();
        let unit = |x: &mut [f32], scale: f32| {
            x.par_chunks_exact_mut(dim).for_each(|cell| {
                let sum: f32 = cell.iter().map(|v| v * v).sum();
                let gain = (sum + 1e-6).sqrt().recip() * scale;
                cell.iter_mut().for_each(|v| *v *= gain);
            });
        };
        unit(&mut q, (dim as f32).powf(-0.5));
        unit(&mut k, 1.0);

        let mut decay = self.a.forward(x, rows)?;
        for row in decay.chunks_exact_mut(heads) {
            for ((v, bias), rate) in row.iter_mut().zip(&self.rate_bias).zip(&self.rate) {
                let a = *v + bias;
                let softplus = a.max(0.0) + (-a.abs()).exp().ln_1p();
                *v = (-rate * softplus).exp();
            }
        }
        let mut beta = self.b.forward(x, rows)?;
        each(&mut beta, ops::sigmoid);

        let mut y = self.scan.scan(Scan {
            q: &q,
            k: &k,
            v: &v,
            decay: &decay,
            beta: &beta,
            rows,
            heads,
            dim,
        })?;
        normalize(&self.norm, &mut y);
        let gate = self.z.forward(x, rows)?;
        y.par_iter_mut()
            .zip(&gate)
            .for_each(|(y, &z)| *y *= silu(z));
        let query = Query {
            values: query,
            heads,
            dim,
        };
        Ok((self.out.forward(&y, rows)?, query))
    }
}

struct Attention {
    /// Query and output gate, interleaved per head.
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    causal: bool,
    compute: Option<Rc<dyn ComputeBackend>>,
}

/// Rotates `[rows, heads, dim]` in place.
fn rotate(x: &mut [f32], heads: usize, dim: usize, (cos, sin): (&[f32], &[f32]), half: usize) {
    let rows = x.par_chunks_exact_mut(heads * dim).enumerate();
    rows.for_each(|(row, x)| {
        let table = row * half..(row + 1) * half;
        for head in x.chunks_exact_mut(dim) {
            // One row of one head, so the shared kernel sees a 1x1 layout.
            let (cos, sin) = (&cos[table.clone()], &sin[table.clone()]);
            ops::rope_neox(head, 1, 1, 2 * half, cos, sin);
        }
    });
}

impl Attention {
    fn load(
        l: &Loader<'_>,
        prefix: &str,
        c: &TowerConfig,
        at: &Placement,
        causal: bool,
    ) -> Result<Self> {
        let (d, dim) = (c.hidden, c.head_dim);
        let proj = |name: &str, i, o| linear(l, &format!("{prefix}.{name}"), i, o, false);
        Ok(Self {
            q: proj("q_proj", d, 2 * c.heads * dim)?,
            k: proj("k_proj", d, c.kv_heads * dim)?,
            v: proj("v_proj", d, c.kv_heads * dim)?,
            o: proj("o_proj", c.heads * dim, d)?,
            q_norm: offset_norm(l, &format!("{prefix}.q_norm"), dim, c.eps)?,
            k_norm: offset_norm(l, &format!("{prefix}.k_norm"), dim, c.eps)?,
            heads: c.heads,
            kv_heads: c.kv_heads,
            dim,
            causal,
            compute: at.compute.clone(),
        })
    }

    /// The update and the normalized, rotated query.
    fn forward(
        &self,
        x: &[f32],
        rows: usize,
        rope: (&[f32], &[f32]),
        half: usize,
    ) -> Result<(Vec<f32>, Query)> {
        let (heads, kv, dim) = (self.heads, self.kv_heads, self.dim);
        let both = self.q.forward(x, rows)?;
        let mut q = Vec::with_capacity(both.len() / 2);
        let mut gate = Vec::with_capacity(both.len() / 2);
        for cell in both.chunks_exact(2 * dim) {
            q.extend_from_slice(&cell[..dim]);
            gate.extend_from_slice(&cell[dim..]);
        }
        let mut k = self.k.forward(x, rows)?;
        let v = self.v.forward(x, rows)?;
        normalize(&self.q_norm, &mut q);
        normalize(&self.k_norm, &mut k);
        rotate(&mut q, heads, dim, rope, half);
        rotate(&mut k, kv, dim, rope, half);
        let mut y = match &self.compute {
            Some(device) => device.attention(
                &q,
                &k,
                &v,
                AttentionShape {
                    batch: 1,
                    queries: rows,
                    keys: rows,
                    heads,
                    kv_heads: kv,
                    dim,
                    kv_time_major: false,
                    causal: self.causal,
                    offset: 0,
                },
                DType::F32,
            )?,
            None => self.on_host(&q, &k, &v, rows),
        };
        y.par_iter_mut()
            .zip(&gate)
            .for_each(|(y, &g)| *y *= ops::sigmoid(g));
        let query = Query {
            values: q,
            heads,
            dim,
        };
        Ok((self.o.forward(&y, rows)?, query))
    }

    fn on_host(&self, q: &[f32], k: &[f32], v: &[f32], rows: usize) -> Vec<f32> {
        let (heads, kv, dim) = (self.heads, self.kv_heads, self.dim);
        let spread = |x: &[f32]| {
            let planes = ops::split_heads(x, rows, kv, dim);
            ops::repeat_kv(&planes, kv, rows, dim, heads)
        };
        let mask = self.causal.then(|| {
            let mut mask = vec![0.0f32; rows * rows];
            for (row, cells) in mask.chunks_exact_mut(rows).enumerate() {
                cells[row + 1..].fill(f32::NEG_INFINITY);
            }
            mask
        });
        let out = ops::mha(
            &ops::split_heads(q, rows, heads, dim),
            &spread(k),
            &spread(v),
            mask.as_deref(),
            heads,
            rows,
            rows,
            dim,
            (dim as f32).powf(-0.5),
        );
        ops::merge_heads(&out, rows, heads, dim)
    }
}

/// 16 learned key and value vectors read by the audio rows of one layer.
struct Refiner {
    /// `[16, hidden]`, split into the mixer's heads when read.
    key: Vec<f32>,
    value: Vec<f32>,
    scale: f32,
}

impl Refiner {
    fn load(l: &Loader<'_>, prefix: &str, hidden: usize) -> Result<Self> {
        let rows = |name: &str| l.tensor(&format!("{prefix}.{name}"), &[REFINER_VECTORS, hidden]);
        Ok(Self {
            key: rows("refiner_key")?,
            value: rows("refiner_value")?,
            scale: l.tensor(&format!("{prefix}.refiner_scale"), &[])?[0],
        })
    }

    /// Adds the attention read to `update` from `audio_start` on.
    fn apply(&self, update: &mut [f32], query: &Query, audio_start: usize) {
        let (heads, dim) = (query.heads, query.dim);
        let width = heads * dim;
        let q = &query.values[audio_start * width..];
        let rows = q.len() / width;
        let delta = ops::mha(
            &ops::split_heads(q, rows, heads, dim),
            &ops::split_heads(&self.key, REFINER_VECTORS, heads, dim),
            &ops::split_heads(&self.value, REFINER_VECTORS, heads, dim),
            None,
            heads,
            rows,
            REFINER_VECTORS,
            dim,
            (dim as f32).powf(-0.5),
        );
        let delta = ops::merge_heads(&delta, rows, heads, dim);
        for (u, d) in update[audio_start * width..].iter_mut().zip(&delta) {
            *u += d * self.scale;
        }
    }
}

enum Mixer {
    Gdn(Gdn),
    Attention(Attention),
}

struct Layer {
    input_norm: RmsNorm,
    mixer: Mixer,
    /// Scans the sequence from its end.
    backwards: bool,
    refiner: Option<Refiner>,
    mlp_norm: RmsNorm,
    gate: Proj,
    up: Proj,
    down: Proj,
}

/// The layer stack and its final norm.
pub struct Tower {
    pub config: TowerConfig,
    layers: Vec<Layer>,
    norm: RmsNorm,
}

impl Tower {
    /// A causal tower: layers under `layers`, final norm `norm`.
    pub fn text(
        l: &Loader<'_>,
        (layers, norm): (&str, &str),
        config: TowerConfig,
        at: &Placement,
    ) -> Result<Self> {
        Self::load(l, layers, norm, config, at, false)
    }

    /// The bidirectional tower with refiners.
    pub fn backbone(
        l: &Loader<'_>,
        (layers, norm): (&str, &str),
        config: TowerConfig,
        at: &Placement,
    ) -> Result<Self> {
        if config.layers != REFINER_LAYERS.end {
            return Err(bad("num_hidden_layers", "the refiner needs 24 layers"));
        }
        // The refiner's read is added to the mixer output head by head.
        if config.hidden != config.heads * config.head_dim
            || config.hidden != config.linear_heads * config.linear_dim
        {
            return Err(bad("hidden_size", "the heads must fill the hidden size"));
        }
        Self::load(l, layers, norm, config, at, true)
    }

    fn load(
        l: &Loader<'_>,
        layers: &str,
        norm: &str,
        config: TowerConfig,
        at: &Placement,
        both_ways: bool,
    ) -> Result<Self> {
        let c = &config;
        let layer = |i: usize| -> Result<Layer> {
            let p = format!("{layers}.{i}");
            let proj = |name: &str, i, o| linear(l, &format!("{p}.mlp.{name}"), i, o, false);
            let mixer = if is_attention(i) {
                let name = format!("{p}.self_attn");
                Mixer::Attention(Attention::load(l, &name, c, at, !both_ways)?)
            } else {
                Mixer::Gdn(Gdn::load(l, &format!("{p}.linear_attn"), c, at)?)
            };
            let refined = both_ways && REFINER_LAYERS.contains(&i);
            Ok(Layer {
                input_norm: offset_norm(l, &format!("{p}.input_layernorm"), c.hidden, c.eps)?,
                mixer,
                backwards: both_ways && i % 2 == 1,
                refiner: if refined {
                    Some(Refiner::load(l, &p, c.hidden)?)
                } else {
                    None
                },
                mlp_norm: offset_norm(
                    l,
                    &format!("{p}.post_attention_layernorm"),
                    c.hidden,
                    c.eps,
                )?,
                gate: proj("gate_proj", c.hidden, c.intermediate)?,
                up: proj("up_proj", c.hidden, c.intermediate)?,
                down: proj("down_proj", c.intermediate, c.hidden)?,
            })
        };
        Ok(Self {
            layers: (0..c.layers).map(layer).collect::<Result<_>>()?,
            norm: offset_norm(l, norm, c.hidden, c.eps)?,
            config,
        })
    }

    /// `x [rows, hidden]` through every layer and the final norm. Rows from
    /// `audio_start` on read the refiners, where the tower has them.
    pub fn forward(&self, mut x: Vec<f32>, audio_start: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        let rows = x.len() / c.hidden;
        if rows == 0 || x.len() != rows * c.hidden || audio_start > rows {
            return Err(SpeechError::Input {
                why: format!(
                    "tower input holds {} values for width {} and audio row {audio_start}",
                    x.len(),
                    c.hidden
                ),
            });
        }
        let (cos, sin) = ops::rope_tables(rows, c.rotary_dim, c.rope_theta);
        let add = |x: &mut [f32], y: &[f32]| {
            x.par_iter_mut().zip(y).for_each(|(x, y)| *x += y);
        };
        for layer in &self.layers {
            let mut h = x.clone();
            normalize(&layer.input_norm, &mut h);
            let (mut update, query) = match &layer.mixer {
                Mixer::Attention(m) => m.forward(&h, rows, (&cos, &sin), c.rotary_dim / 2)?,
                Mixer::Gdn(m) if layer.backwards => {
                    let (y, mut query) = m.forward(&reversed(&h, c.hidden), rows)?;
                    query.values = reversed(&query.values, query.heads * query.dim);
                    (reversed(&y, c.hidden), query)
                }
                Mixer::Gdn(m) => m.forward(&h, rows)?,
            };
            if let Some(refiner) = &layer.refiner {
                refiner.apply(&mut update, &query, audio_start);
            }
            add(&mut x, &update);

            let mut h = x.clone();
            normalize(&layer.mlp_norm, &mut h);
            let mut gate = layer.gate.forward(&h, rows)?;
            let up = layer.up.forward(&h, rows)?;
            gate.par_iter_mut()
                .zip(&up)
                .for_each(|(g, u)| *g = silu(*g) * u);
            add(&mut x, &layer.down.forward(&gate, rows)?);
        }
        normalize(&self.norm, &mut x);
        Ok(x)
    }
}
