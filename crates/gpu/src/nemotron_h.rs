//! Host-side dispatch for `shaders/nemotron_h.metal`: `nemotron_h`'s Mamba-2
//! conv and state step, and its gateless routed experts. PORT-LOCAL; the
//! mixer's contract is `turbospark_compute::mamba2`.
//!
//! Every entry point takes a row count, and decode passes 1. No function
//! constants, so every pipeline key is empty and nothing can be reused at the
//! wrong shape.

use metal::FunctionConstantValues;

use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::moe_decode::MoeExpertOffsets;
use crate::moe_prefill_batch::MoePrefillRoute;
use crate::moe_prefill_grouped_gguf::{group_routes_with, MoeGroupChunk, RoutedBlobsGroupedBuffer};

static SOURCE: &str = include_str!("shaders/nemotron_h.metal");

/// The widest pair count a compiled expert kernel carries.
pub const NEMOTRON_H_EXPERT_PAIRS: usize = 16;
const ROWS_PER_THREADGROUP: u64 = 8;
const EXPERT_THREADS: (u64, u64, u64) = (256, 1, 1);

fn pipeline(
    context: &mut MetalContext,
    name: &'static str,
) -> Result<metal::ComputePipelineState, GpuError> {
    context.pipeline(SOURCE, name, &FunctionConstantValues::new(), b"")
}

fn invalid(detail: String) -> GpuError {
    GpuError::InvalidInput(detail)
}

/// Mamba-2 geometry, the dispatch-side mirror of
/// `turbospark_compute::Mamba2Dims` plus the conv.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Shape {
    pub num_heads: u32,
    pub head_dim: u32,
    pub state_size: u32,
    pub num_groups: u32,
    /// Conv kernel length.
    pub taps: u32,
}

impl Mamba2Shape {
    /// `X`'s width, and the output gate's.
    pub fn inner_size(&self) -> u32 {
        self.num_heads * self.head_dim
    }

    /// The conv's width, `[X | B | C]`.
    pub fn conv_channels(&self) -> u32 {
        self.inner_size() + 2 * self.num_groups * self.state_size
    }

    /// The input projection's width, `[gate | conv input | dt]`.
    pub fn in_proj_rows(&self) -> u32 {
        self.inner_size() + self.conv_channels() + self.num_heads
    }

    /// The state kernel's structural preconditions, each a silent wrong
    /// answer rather than a crash: it tiles the states into 32 lanes of
    /// `float s[8]`, and its channel grid steps by 4.
    pub fn validate(&self) -> Result<(), GpuError> {
        let s = self.state_size;
        if s == 0 || s % 32 != 0 || s > 256 {
            return Err(invalid(format!(
                "Mamba-2 state size {s} must be a multiple of 32, at most 256"
            )));
        }
        if self.head_dim == 0 || self.head_dim % 4 != 0 {
            return Err(invalid(format!(
                "Mamba-2 head dim {} must be a positive multiple of 4",
                self.head_dim
            )));
        }
        if self.num_groups == 0 || self.num_heads == 0 || self.num_heads % self.num_groups != 0 {
            return Err(invalid(format!(
                "{} Mamba-2 heads do not divide into {} groups",
                self.num_heads, self.num_groups
            )));
        }
        if self.taps < 2 {
            return Err(invalid(format!(
                "conv taps {} must be 2 or more",
                self.taps
            )));
        }
        Ok(())
    }
}

/// `rows` tokens of the depthwise conv plus bias plus SiLU. `u` is the conv
/// slice of `[rows, in_proj_rows]` halfs; `tail` is FP16
/// `[taps - 1, conv_channels]`, advanced past all of them; `weight` is BF16
/// `[conv_channels, taps]` and `bias` BF16 `[conv_channels]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mamba2_conv(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: Mamba2Shape,
    tail: (&metal::Buffer, u64),
    u: (&metal::Buffer, u64),
    weight: (&metal::Buffer, u64),
    bias: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "mamba2_conv")?;
    let channels = shape.conv_channels();
    pass.encode_threads_3d(
        &p,
        &[
            (tail.0, 0, tail.1),
            (u.0, 1, u.1),
            (weight.0, 2, weight.1),
            (bias.0, 3, bias.1),
            (out.0, 4, out.1),
        ],
        &[
            (u32_bytes(&channels), 5),
            (u32_bytes(&shape.taps), 6),
            (u32_bytes(&shape.in_proj_rows()), 7),
            (u32_bytes(&rows), 8),
        ],
        (u64::from(channels), 1, 1),
        (256, 1, 1),
    );
    Ok(())
}

/// `rows` tokens of the state step. `conv_out` is [`encode_mamba2_conv`]'s
/// output; `dt` is the dt slice of `[rows, in_proj_rows]` halfs; `a_log`, `d`
/// and `dt_bias` are FP32 `[num_heads]`; `state` is FP32
/// `[num_heads, head_dim, state_size]`, advanced in place; `y` receives
/// `[rows, inner_size]` halfs, each times `y_scale`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mamba2_state_step(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: Mamba2Shape,
    conv_out: (&metal::Buffer, u64),
    dt: (&metal::Buffer, u64),
    a_log: (&metal::Buffer, u64),
    d: (&metal::Buffer, u64),
    dt_bias: (&metal::Buffer, u64),
    state: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    y_scale: f32,
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "mamba2_state_step")?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (conv_out.0, 0, conv_out.1),
            (dt.0, 1, dt.1),
            (a_log.0, 2, a_log.1),
            (d.0, 3, d.1),
            (dt_bias.0, 4, dt_bias.1),
            (state.0, 5, state.1),
            (y.0, 6, y.1),
        ],
        &[
            (u32_bytes(&shape.num_heads), 7),
            (u32_bytes(&shape.head_dim), 8),
            (u32_bytes(&shape.state_size), 9),
            (u32_bytes(&shape.num_groups), 10),
            (u32_bytes(&shape.in_proj_rows()), 11),
            (u32_bytes(&rows), 12),
            (f32_bytes(&y_scale), 13),
        ],
        (u64::from(shape.num_heads), u64::from(shape.head_dim / 4), 1),
        (32, 4, 1),
    );
    Ok(())
}

/// In place on `len` halfs: `x = (max(x, 0) * scale)^2`.
pub fn encode_nemotron_h_relu2(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    len: u32,
    scale: f32,
) -> Result<(), GpuError> {
    let p = pipeline(context, "nemotron_h_relu2")?;
    pass.encode_threads_3d(
        &p,
        &[(x.0, 0, x.1)],
        &[(f32_bytes(&scale), 1)],
        (u64::from(len), 1, 1),
        (256, 1, 1),
    );
    Ok(())
}

/// A weight format the gateless expert kernels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatelessExpertFormat {
    /// MLX affine 4-bit, group 64, BF16 scales and biases.
    Affine4,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Iq4Nl,
}

impl GatelessExpertFormat {
    /// Elements one block (or affine group) holds: a row's width must be a
    /// multiple.
    pub fn block_elems(self) -> u32 {
        match self {
            Self::Affine4 => 64,
            _ => 32,
        }
    }
}

/// `(pairs, up kernel, down kernel)` at every compiled width.
type Widths = [(u32, &'static str, &'static str); 5];

macro_rules! widths {
    ($tag:literal) => {
        [
            (
                1,
                concat!("nemotron_h_expert_up_", $tag, "_n1"),
                concat!("nemotron_h_expert_down_", $tag, "_n1"),
            ),
            (
                2,
                concat!("nemotron_h_expert_up_", $tag, "_n2"),
                concat!("nemotron_h_expert_down_", $tag, "_n2"),
            ),
            (
                4,
                concat!("nemotron_h_expert_up_", $tag, "_n4"),
                concat!("nemotron_h_expert_down_", $tag, "_n4"),
            ),
            (
                8,
                concat!("nemotron_h_expert_up_", $tag, "_n8"),
                concat!("nemotron_h_expert_down_", $tag, "_n8"),
            ),
            (
                16,
                concat!("nemotron_h_expert_up_", $tag, "_n16"),
                concat!("nemotron_h_expert_down_", $tag, "_n16"),
            ),
        ]
    };
}

fn widths(format: GatelessExpertFormat) -> Widths {
    match format {
        GatelessExpertFormat::Affine4 => widths!("affine4"),
        GatelessExpertFormat::Q4_0 => widths!("q4_0"),
        GatelessExpertFormat::Q4_1 => widths!("q4_1"),
        GatelessExpertFormat::Q5_0 => widths!("q5_0"),
        GatelessExpertFormat::Q5_1 => widths!("q5_1"),
        GatelessExpertFormat::Q8_0 => widths!("q8_0"),
        GatelessExpertFormat::Iq4Nl => widths!("iq4_nl"),
    }
}

/// [`group_routes_with`] for this pair: chunks ordered by the compiled width
/// they run at, which is what lets one dispatch cover each width.
pub fn group_gateless_routes(
    routes: &[MoePrefillRoute],
    top_k: u32,
) -> (Vec<MoeGroupChunk>, Vec<u32>) {
    let (mut chunks, pairs) = group_routes_with(routes, top_k, NEMOTRON_H_EXPERT_PAIRS);
    chunks.sort_by_key(|c| c.count.next_power_of_two());
    (chunks, pairs)
}

/// The routed pairs one expert dispatch covers. `pairs[i]` is
/// `row * top_k + rank`, and `chunks` is what [`group_gateless_routes`]
/// returned, whose bytes are already in `chunk_buffer`. Every chunk's
/// `binding` must be bound in `routed`.
#[derive(Clone, Copy)]
pub struct GatelessGroups<'a> {
    pub routed: &'a RoutedBlobsGroupedBuffer,
    pub chunks: &'a [MoeGroupChunk],
    pub chunk_buffer: (&'a metal::Buffer, u64),
    pub pairs: (&'a metal::Buffer, u64),
    pub top_k: u32,
}

/// One expert projection: its format, and where its planes start in a blob.
#[derive(Debug, Clone, Copy)]
struct Plane {
    format: GatelessExpertFormat,
    offsets: [u32; 3],
}

impl Plane {
    fn check(&self, what: &str, width: u32) -> Result<(), GpuError> {
        let elems = self.format.block_elems();
        if width == 0 || width % elems != 0 {
            return Err(invalid(format!(
                "gateless expert {what}: width {width} is not a multiple of {elems}"
            )));
        }
        // The affine walk loads 32-bit words; every other load is a half.
        let affine = self.format == GatelessExpertFormat::Affine4;
        let [w, s, b] = self.offsets;
        if w % if affine { 4 } else { 2 } != 0 || (affine && (s % 2 != 0 || b % 2 != 0)) {
            return Err(invalid(format!(
                "gateless expert {what}: plane offsets {w}/{s}/{b} are not aligned"
            )));
        }
        Ok(())
    }

    fn bytes(&self) -> [u8; 12] {
        let mut out = [0u8; 12];
        for (at, v) in out.chunks_exact_mut(4).zip(self.offsets) {
            at.copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// The dispatch both phases share: one per compiled width in use.
#[allow(clippy::too_many_arguments)]
fn encode_expert_phase(
    context: &mut MetalContext,
    pass: &PassEncoder,
    groups: GatelessGroups<'_>,
    plane: Plane,
    up: bool,
    buffers: &[(&metal::Buffer, u64, u64)],
    (d_dim, f_dim): (u32, u32),
) -> Result<(), GpuError> {
    let (what, width, out_rows) = if up {
        ("up", d_dim, f_dim)
    } else {
        ("down", f_dim, d_dim)
    };
    plane.check(what, width)?;
    if groups.top_k == 0 {
        return Err(invalid("gateless experts need a positive top_k".into()));
    }
    let mut first = 0usize;
    for (pairs, up_kernel, down_kernel) in widths(plane.format) {
        let count = groups.chunks[first..]
            .iter()
            .take_while(|c| c.count.next_power_of_two() == pairs)
            .count();
        if count == 0 {
            continue;
        }
        let p = pipeline(context, if up { up_kernel } else { down_kernel })?;
        let chunk_at = groups.chunk_buffer.1 + (first * MoeGroupChunk::STRIDE_BYTES) as u64;
        let mut bound = vec![
            (groups.routed.buffer(), 0, 0),
            (groups.chunk_buffer.0, 7, chunk_at),
            (groups.pairs.0, 8, groups.pairs.1),
        ];
        bound.extend_from_slice(buffers);
        let plane_bytes = plane.bytes();
        let mut args: Vec<(&[u8], u64)> = vec![
            (&plane_bytes, 1),
            (u32_bytes(&d_dim), 4),
            (u32_bytes(&f_dim), 5),
        ];
        if up {
            args.push((u32_bytes(&groups.top_k), 6));
        }
        pass.encode_threadgroups_3d(
            &p,
            &bound,
            &args,
            (
                u64::from(out_rows).div_ceil(ROWS_PER_THREADGROUP),
                count as u64,
                1,
            ),
            EXPERT_THREADS,
        );
        first += count;
    }
    if first != groups.chunks.len() {
        return Err(invalid(format!(
            "gateless expert chunk {first} holds {} pairs: chunks must be ordered by width, \
             1..={NEMOTRON_H_EXPERT_PAIRS} pairs each",
            groups.chunks[first].count
        )));
    }
    Ok(())
}

/// `acts[i * f_dim + f] = relu(up_f(x[pairs[i] / top_k]))^2`, FP32, by
/// position `i` in the pair list. `x` holds `[rows, d_dim]` halfs.
#[allow(clippy::too_many_arguments)]
pub fn encode_gateless_expert_up(
    context: &mut MetalContext,
    pass: &PassEncoder,
    groups: GatelessGroups<'_>,
    format: GatelessExpertFormat,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    dims: (u32, u32),
) -> Result<(), GpuError> {
    let plane = Plane {
        format,
        offsets: [offsets.up_w, offsets.up_s, offsets.up_b],
    };
    let buffers = [(x.0, 2, x.1), (acts.0, 3, acts.1)];
    encode_expert_phase(context, pass, groups, plane, true, &buffers, dims)
}

/// `terms[pair * d_dim + d] = route_w[pair] * down_d(acts[i])`, FP32, from
/// [`encode_gateless_expert_up`]'s `acts` for the same `groups`. `route_w` is
/// FP32 `[rows * top_k]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gateless_expert_down(
    context: &mut MetalContext,
    pass: &PassEncoder,
    groups: GatelessGroups<'_>,
    format: GatelessExpertFormat,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    route_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    dims: (u32, u32),
) -> Result<(), GpuError> {
    let plane = Plane {
        format,
        offsets: [offsets.down_w, offsets.down_s, offsets.down_b],
    };
    let buffers = [
        (acts.0, 2, acts.1),
        (terms.0, 3, terms.1),
        (route_w.0, 6, route_w.1),
    ];
    encode_expert_phase(context, pass, groups, plane, false, &buffers, dims)
}

/// `x[t] += sum_k terms[t * top_k + k] + shared[t] * shared_scale`, in rank
/// order, over `rows` rows. Every pair it reads must have gone through
/// [`encode_gateless_expert_down`].
#[allow(clippy::too_many_arguments)]
pub fn encode_nemotron_h_moe_close(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    shared: (&metal::Buffer, u64),
    d_dim: u32,
    top_k: u32,
    shared_scale: f32,
    rows: u32,
) -> Result<(), GpuError> {
    let p = pipeline(context, "nemotron_h_moe_close")?;
    pass.encode_threads_3d(
        &p,
        &[
            (x.0, 0, x.1),
            (terms.0, 1, terms.1),
            (shared.0, 2, shared.1),
        ],
        &[
            (u32_bytes(&d_dim), 3),
            (u32_bytes(&top_k), 4),
            (f32_bytes(&shared_scale), 5),
        ],
        (u64::from(d_dim), u64::from(rows), 1),
        (256, 1, 1),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_prefill_grouped_gguf::MAX_GROUPED_BINDINGS;

    /// The argument buffer is encoded for another shader's struct, so the two
    /// array lengths must agree.
    #[test]
    fn the_binding_table_matches_the_shader() {
        assert!(SOURCE.contains(&format!(
            "constant constexpr uint kNhMaxBindings = {MAX_GROUPED_BINDINGS};"
        )));
    }
}
