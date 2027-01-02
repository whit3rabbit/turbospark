//! The action heads: they read one GUI action from the prefix's hidden
//! states, in FP32 on the CPU (upstream `UnifiedHeads` over `SkyCUAHeads`,
//! pointer mode `attn_fused_v2`, offset mode `subpatch_local`).
//!
//! Every decision is an argmax. Nothing here samples, and nothing normalizes
//! a score the caller then treats as a logit.

use super::actions::{Action, Argument, Domain, Op, Support, DIRECTIONS, HOTKEYS, KEYS};
use super::policy::TensorReader;
use crate::real_forward_types::RealForwardError;

const LAYER_NORM_EPS: f64 = 1e-5;
const OFFSET_WIDTH: usize = 256;
const SUBPATCH_WIDTH: usize = 128;
/// Patches the vision tower merges into one image token.
const SUBPATCHES: usize = 4;
const OFFSET_CELLS: usize = 64;

/// What the heads read, row-major FP32.
pub(crate) struct HeadInput<'a> {
    /// The action row's final-normed hidden state.
    pub(crate) h: &'a [f32],
    /// `[patches, hidden]`, the current screenshot's rows of the same states.
    pub(crate) visual: &'a [f32],
    /// Image tokens down and across.
    pub(crate) grid: (usize, usize),
    /// `[layers * heads, patches]` raw attention scores of the action row.
    pub(crate) maps: &'a [f32],
    /// `[patches, 4, vision hidden]` from before the vision tower's merger.
    pub(crate) pre_merger: &'a [f32],
}

/// The action and how uncertain the heads were.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Decision {
    /// `text` and `name` are still empty where the writer fills them in.
    pub(crate) action: Action,
    /// The operator distribution's entropy, nats.
    pub(crate) entropy: f32,
    /// 0 is certain and 1 is a guess. Dual mode escalates on it.
    pub(crate) uncertainty: f32,
}

/// Called with each decision's name and scores, in order.
pub(crate) type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

pub(crate) struct Heads {
    hidden: usize,
    /// Attention heads in one prefix, over all full-attention layers.
    map_count: usize,
    op_norm: LayerNorm,
    op: Linear,
    arguments: Vec<Linear>,
    /// One row per operator, then the drag's end point.
    point_embedding: Vec<f32>,
    pointer_query: (LayerNorm, Linear),
    pointer_key: (LayerNorm, Linear),
    pointer_scale: f32,
    router_norm: LayerNorm,
    router: Linear,
    router_prior: Vec<f32>,
    router_scale: f32,
    start: (LayerNorm, Linear, Linear),
    offset: Offset,
}

struct Offset {
    vision: usize,
    action: (LayerNorm, Linear),
    visual: (LayerNorm, Linear),
    subpatch: (LayerNorm, Linear),
    attention: (LayerNorm, Linear),
    fuse: Linear,
    ox: Linear,
    oy: Linear,
    joint: Linear,
}

impl Heads {
    pub(crate) fn load(
        tensors: &mut TensorReader<'_>,
        hidden: usize,
        width: usize,
        map_count: usize,
        vision: usize,
    ) -> Result<Self, RealForwardError> {
        let t = tensors;
        let projection = |t: &mut TensorReader<'_>, name: &str, cols: usize, rows: usize| {
            Ok::<_, RealForwardError>((
                LayerNorm::load(t, &format!("heads.{name}.0"), cols)?,
                Linear::load(t, &format!("heads.{name}.1"), rows, cols, true)?,
            ))
        };
        let plain = |t: &mut TensorReader<'_>, name: &str| {
            Ok::<_, RealForwardError>((
                LayerNorm::load(t, &format!("heads.{name}.0"), hidden)?,
                Linear::load(t, &format!("heads.{name}.1"), width, hidden, false)?,
            ))
        };
        let (op_norm, op) = projection(t, "op_head", hidden, Op::ALL.len())?;
        let arguments = Argument::ALL
            .iter()
            .map(|a| {
                let name = format!("heads.arguments.{}_head", a.name());
                Linear::load(t, &name, a.choices(), hidden, true)
            })
            .collect::<Result<_, _>>()?;
        let start = plain(t, "start_projection")?;
        let fused = 3 * OFFSET_WIDTH + SUBPATCHES * SUBPATCH_WIDTH + 9;
        let out = |t: &mut TensorReader<'_>, name: &str, rows: usize| {
            Linear::load(t, &format!("heads.offset.{name}"), rows, OFFSET_WIDTH, true)
        };
        Ok(Self {
            hidden,
            map_count,
            op_norm,
            op,
            arguments,
            point_embedding: t
                .take("heads.point_embedding.weight", &[Op::ALL.len() + 1, hidden])?,
            pointer_query: plain(t, "pointer.query")?,
            pointer_key: plain(t, "pointer.key")?,
            pointer_scale: t.take("heads.pointer_scale", &[])?[0],
            router_norm: LayerNorm::load(t, "heads.router.norm", hidden)?,
            router: Linear::load(t, "heads.router.route", map_count, hidden, false)?,
            router_prior: t.take("heads.router.prior", &[map_count])?,
            router_scale: t.take("heads.router.cond_scale", &[])?[0],
            start: (
                start.0,
                start.1,
                Linear::load(t, "heads.start_projection.2", hidden, width, false)?,
            ),
            offset: Offset {
                vision,
                action: projection(t, "offset.action", hidden, OFFSET_WIDTH)?,
                visual: projection(t, "offset.visual", hidden, OFFSET_WIDTH)?,
                subpatch: projection(t, "offset.subpatch", vision, SUBPATCH_WIDTH)?,
                attention: projection(t, "offset.attention", map_count * 9, OFFSET_WIDTH)?,
                fuse: Linear::load(t, "heads.offset.fuse.0", OFFSET_WIDTH, fused, true)?,
                ox: out(t, "ox", 8)?,
                oy: out(t, "oy", 8)?,
                joint: out(t, "res64", OFFSET_CELLS)?,
            },
        })
    }

    /// The best action among `support`, decided factor by factor.
    pub(crate) fn decide(
        &self,
        input: &HeadInput<'_>,
        domain: Domain,
        support: &Support,
        trace: Trace<'_>,
    ) -> Result<Decision, RealForwardError> {
        let patches = input.grid.0 * input.grid.1;
        let sizes = [
            (input.h.len(), self.hidden),
            (input.visual.len(), patches * self.hidden),
            (input.maps.len(), patches * self.map_count),
            (
                input.pre_merger.len(),
                patches * SUBPATCHES * self.offset.vision,
            ),
        ];
        if patches == 0 || support.is_empty() || sizes.iter().any(|(got, want)| got != want) {
            return Err(RealForwardError::Unsupported(format!(
                "the action heads got {sizes:?} (actual, expected) values for {patches} patches"
            )));
        }
        let mut choose = |name: &str, scores: &[f32]| {
            trace(name, scores);
            argmax(scores)
        };

        let mut op_scores = self.op.apply(&self.op_norm.apply(input.h));
        for (op, score) in Op::ALL.into_iter().zip(&mut op_scores) {
            if !support.contains(op) {
                *score = f32::NEG_INFINITY;
            }
        }
        let op = Op::ALL[choose("op", &op_scores)];
        let mut action = Action::new(op);
        let mut argument = |argument: Argument| {
            let mut scores = self.arguments[argument as usize].apply(input.h);
            if let Some(forced) = domain.forced(argument) {
                for (i, score) in scores.iter_mut().enumerate() {
                    if i != forced {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }
            choose(argument.name(), &scores)
        };
        let mut points = usize::from(domain.is_spatial(op));
        match op {
            Op::Type => {
                action.clear = argument(Argument::Clear) == 1;
                action.enter = argument(Argument::Enter) == 1;
                // Always refused (`Domain::forced`), but still a decision.
                argument(Argument::Select);
                points = argument(Argument::Grounded);
            }
            Op::Key => action.key = Some(KEYS[argument(Argument::Key)]),
            Op::Hotkey => action.combo = Some(HOTKEYS[argument(Argument::Combo)]),
            Op::Scroll => {
                action.direction = Some(DIRECTIONS[argument(Argument::Direction)]);
                action.amount = argument(Argument::Amount) as u8 + 1;
            }
            Op::Drag => points = 2,
            _ => {}
        }

        let mut spread = 0.0f32;
        if points > 0 {
            let screen = Screen::new(self, input);
            let mut first = None;
            for i in 0..points {
                let scores = self.point_scores(&screen, op, first);
                let patch = choose(&format!("patch_{i}"), &scores.patches);
                let offsets = self.offset_scores(&screen, &scores, patch);
                let cell = choose(&format!("offset_{i}"), &offsets);
                action.push_cell(patch, cell, input.grid);
                first.get_or_insert(patch);
                if op.needs_precision() {
                    spread = spread.max(entropy(&scores.patches) / (patches.max(2) as f32).ln());
                }
            }
        }
        let op_entropy = entropy(&op_scores);
        Ok(Decision {
            action,
            entropy: op_entropy,
            uncertainty: op_uncertainty(&op_scores, op_entropy)
                .max(spread)
                .clamp(0.0, 1.0),
        })
    }

    /// One point's patch scores. `start` is the drag's first patch, which
    /// replaces the attention maps as the evidence for its second point.
    fn point_scores(&self, screen: &Screen<'_>, op: Op, start: Option<usize>) -> PointScores {
        let row = match start {
            None => op as usize,
            Some(_) => Op::ALL.len(),
        };
        let mut query: Vec<f32> = screen
            .input
            .h
            .iter()
            .zip(&self.point_embedding[row * self.hidden..])
            .map(|(a, b)| a + b)
            .collect();
        if let Some(patch) = start {
            let (norm, down, up) = &self.start;
            let delta = up.apply(&down.apply(&norm.apply(screen.visual(patch))));
            query.iter_mut().zip(delta).for_each(|(q, d)| *q += d);
        }
        let width = self.pointer_key.1.rows;
        let q = self
            .pointer_query
            .1
            .apply(&self.pointer_query.0.apply(&query));
        let mut patches: Vec<f32> = screen
            .keys
            .chunks_exact(width)
            .map(|k| dot(k, &q) / (width as f32).sqrt())
            .collect();
        let maps = start.is_none();
        if maps {
            let route = self.router.apply(&self.router_norm.apply(&query));
            patches.iter_mut().for_each(|s| *s *= self.pointer_scale);
            for ((map, route), prior) in screen
                .maps
                .chunks_exact(patches.len())
                .zip(route)
                .zip(&self.router_prior)
            {
                let weight = prior + self.router_scale * route;
                for (score, z) in patches.iter_mut().zip(map) {
                    *score += weight * z;
                }
            }
        }
        PointScores {
            query,
            patches,
            maps,
        }
    }

    /// Scores of the 8 x 8 cells inside `patch`, rows first.
    fn offset_scores(&self, screen: &Screen<'_>, scores: &PointScores, patch: usize) -> Vec<f32> {
        let o = &self.offset;
        let (rows, cols) = screen.input.grid;
        let mut relative = [0.0f32; 9];
        let mut local = vec![0.0f32; self.map_count * 9];
        for (i, relative) in relative.iter_mut().enumerate() {
            let (r, c) = (patch / cols + i / 3, patch % cols + i % 3);
            if r == 0 || c == 0 || r > rows || c > cols {
                continue;
            }
            let at = (r - 1) * cols + c - 1;
            *relative = (scores.patches[at] - scores.patches[patch]).clamp(-10.0, 10.0);
            if scores.maps {
                for head in 0..self.map_count {
                    local[head * 9 + i] = screen.maps[head * rows * cols + at];
                }
            }
        }
        let run = |(norm, linear): &(LayerNorm, Linear), x: &[f32]| linear.apply(&norm.apply(x));
        let mut features = run(&o.action, &scores.query);
        features.extend(run(&o.visual, screen.visual(patch)));
        let sub = SUBPATCHES * o.vision;
        for row in screen.input.pre_merger[patch * sub..][..sub].chunks_exact(o.vision) {
            features.extend(run(&o.subpatch, row));
        }
        features.extend(run(&o.attention, &local));
        features.extend(relative);
        let mut fused = o.fuse.apply(&features);
        fused.iter_mut().for_each(|x| *x = gelu(*x));
        let (ox, oy) = (o.ox.apply(&fused), o.oy.apply(&fused));
        let mut out = o.joint.apply(&fused);
        for (i, x) in out.iter_mut().enumerate() {
            *x += oy[i / 8] + ox[i % 8];
        }
        out
    }
}

struct PointScores {
    query: Vec<f32>,
    patches: Vec<f32>,
    /// Whether the attention maps took part.
    maps: bool,
}

/// What every point on one screen shares.
struct Screen<'a> {
    input: &'a HeadInput<'a>,
    /// `[patches, width]`.
    keys: Vec<f32>,
    /// The maps, standardized per head.
    maps: Vec<f32>,
}

impl<'a> Screen<'a> {
    fn new(heads: &Heads, input: &'a HeadInput<'a>) -> Self {
        let (norm, project) = &heads.pointer_key;
        let patches = input.visual.len() / heads.hidden;
        let mut keys = vec![0.0f32; patches * project.rows];
        // About 5 GFLOP on a full-size screen, so the rows go over the cores.
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = patches.div_ceil(workers);
        std::thread::scope(|scope| {
            for (rows, keys) in input
                .visual
                .chunks(share * heads.hidden)
                .zip(keys.chunks_mut(share * project.rows))
            {
                scope.spawn(move || {
                    for (row, key) in rows
                        .chunks_exact(heads.hidden)
                        .zip(keys.chunks_exact_mut(project.rows))
                    {
                        key.copy_from_slice(&project.apply(&norm.apply(row)));
                    }
                });
            }
        });
        let mut maps = input.maps.to_vec();
        maps.chunks_exact_mut(patches).for_each(standardize);
        Self { input, keys, maps }
    }

    fn visual(&self, patch: usize) -> &[f32] {
        let hidden = self.input.h.len();
        &self.input.visual[patch * hidden..][..hidden]
    }
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn load(t: &mut TensorReader<'_>, name: &str, size: usize) -> Result<Self, RealForwardError> {
        Ok(Self {
            weight: t.take(&format!("{name}.weight"), &[size])?,
            bias: t.take(&format!("{name}.bias"), &[size])?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let (mean, variance) = moments(x);
        let scale = (variance + LAYER_NORM_EPS).sqrt().recip() as f32;
        let mean = mean as f32;
        x.iter()
            .zip(&self.weight)
            .zip(&self.bias)
            .map(|((x, w), b)| (x - mean) * scale * w + b)
            .collect()
    }
}

struct Linear {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    rows: usize,
}

impl Linear {
    fn load(
        t: &mut TensorReader<'_>,
        name: &str,
        rows: usize,
        cols: usize,
        bias: bool,
    ) -> Result<Self, RealForwardError> {
        Ok(Self {
            weight: t.take(&format!("{name}.weight"), &[rows, cols])?,
            bias: bias
                .then(|| t.take(&format!("{name}.bias"), &[rows]))
                .transpose()?,
            rows,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self
            .weight
            .chunks_exact(x.len())
            .map(|row| dot(row, x))
            .collect();
        if let Some(bias) = &self.bias {
            out.iter_mut().zip(bias).for_each(|(y, b)| *y += b);
        }
        out
    }
}

/// Sixteen running sums, which the compiler turns into vector registers.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let (a, b) = (&a[..a.len().min(b.len())], &b[..a.len().min(b.len())]);
    let mut sums = [0.0f32; LANES];
    let (wide_a, wide_b) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let tail: f32 = wide_a
        .remainder()
        .iter()
        .zip(wide_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in wide_a.zip(wide_b) {
        for i in 0..LANES {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + tail
}

/// The population mean and variance.
fn moments(x: &[f32]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let square: f64 = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum();
    (mean, square / n)
}

/// A head's z-scores. The variance floor keeps a nearly flat head quiet.
fn standardize(map: &mut [f32]) {
    let (mean, variance) = moments(map);
    let scale = variance.max(1e-2).sqrt().recip();
    for x in map {
        *x = ((f64::from(*x) - mean) * scale) as f32;
    }
}

fn argmax(scores: &[f32]) -> usize {
    let mut best = 0;
    for (i, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = i;
        }
    }
    best
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|e| e / sum).collect()
}

/// Nats. A masked score contributes nothing.
fn entropy(scores: &[f32]) -> f32 {
    softmax(scores)
        .iter()
        .filter(|p| **p > 0.0)
        .map(|p| -p * p.ln())
        .sum()
}

/// The larger of the normalized entropy and one minus the top-two margin.
fn op_uncertainty(scores: &[f32], entropy: f32) -> f32 {
    let mut p = softmax(scores);
    p.sort_unstable_by(|a, b| b.total_cmp(a));
    let finite = scores.iter().filter(|s| s.is_finite()).count().max(2);
    (1.0 - (p[0] - p[1])).max(entropy / (finite as f32).ln())
}

/// The exact GELU, `x * Phi(x)`.
fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    (x * 0.5 * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// The all-positive Kummer series, so nothing cancels.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    let (mut term, mut sum, mut n) = (x, x, 0.0);
    while term.abs() > sum.abs() * 1e-17 {
        n += 1.0;
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_tabulated_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.1, 0.112_462_916_018_284_9),
            (1.0, 0.842_700_792_949_714_9),
            (-2.0, -0.995_322_265_018_952_7),
            (3.5, 0.999_999_256_901_627_7),
            (7.0, 1.0),
        ] {
            assert!((erf(x) - want).abs() < 1e-14, "erf({x}) = {}", erf(x));
        }
    }
}
