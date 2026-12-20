//! Resident Music 3 matrices and typed tensor operations in f32 storage. Quantized matrices
//! remain in checkpoint packing and decode inside the projection kernel.
use crate::{autorelease_pool, read_f32_buffer, GpuError, MetalBuffer, MetalContext, PassEncoder};
use half::{bf16, f16};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

pub(crate) static SOURCE: &str = include_str!("shaders/music3.metal");
// Native MLX arithmetic needs precise division; the FP32 diagnostic keeps its
// established compiler policy. Both sources are bundled and cache separately.
/// MLX's `steel_gemm_splitk_axpby` rule: for a small `M x N` output with a long
/// `K` it runs the K range as several partitions, each a float32 chain from zero,
/// then sums the partials in order and rounds once. Returns the partition count,
/// or `None` when MLX uses a single K chain (or the partitions would be ragged,
/// which this does not model). The Max and Ultra GPUs take larger shapes.
fn mlx_splitk_partitions(device_name: &str, m: usize, n: usize, k: usize) -> Option<usize> {
    let threshold = if device_name.contains("Max") || device_name.contains("Ultra") {
        2048
    } else {
        1024
    };
    if m.div_ceil(16) * n.div_ceil(16) > threshold || k / 16 < 8 || k < m.max(n) {
        return None;
    }
    let tiles = m.div_ceil(32) * n.div_ceil(32);
    let parts = ((k / 16) / tiles).next_power_of_two().clamp(2, 32);
    (k % (parts * 16) == 0).then_some(parts)
}

static KOKORO_SOURCE: &str = concat!(
    "// turbospark: precise-math\n#define KOKORO_CONTRACTS\n",
    include_str!("shaders/music3.metal"),
    include_str!("shaders/kokoro.metal")
);
static NATIVE_SOURCE: &str = concat!(
    "// turbospark: precise-math\n",
    include_str!("shaders/music3.metal"),
    include_str!("shaders/music3_attention_fallback.metal")
);
// The same kernels with affine scales and offsets stored as 16-bit values
// (`MUSIC3_SCALES_BF16`); see `Music3Weight::scales_bf16`.
static SCALES_BF16_SOURCE: &str = concat!(
    "#define MUSIC3_SCALES_BF16\n",
    include_str!("shaders/music3.metal")
);
static NATIVE_SCALES_BF16_SOURCE: &str = concat!(
    "// turbospark: precise-math\n",
    "#define MUSIC3_SCALES_BF16\n",
    include_str!("shaders/music3.metal"),
    include_str!("shaders/music3_attention_fallback.metal")
);
// Elementwise steps of a `Music3Sequence` (residual add, SwiGLU, non-finite
// scan) with the shared helpers; precise math like the other native sources.
static SEQUENCE_SOURCE: &str = concat!(
    "// turbospark: precise-math\n",
    include_str!("shaders/music3.metal"),
    include_str!("shaders/music3_sequence.metal")
);
// The Mamba1 selective scan for the voice isolator, precise exp and division.
static SCAN_SOURCE: &str = concat!(
    "// turbospark: precise-math\n",
    include_str!("shaders/selective_scan.metal")
);
mod sequence;
pub use sequence::{Music3Buffer, Music3Sequence, Music3Slot, Music3Table};
/// Source for a kernel that reads a weight's scales and offsets.
fn weight_source(dtype: Music3DType, scales_bf16: bool) -> &'static str {
    match (dtype == Music3DType::F32, scales_bf16) {
        (true, false) => SOURCE,
        (true, true) => SCALES_BF16_SOURCE,
        (false, false) => NATIVE_SOURCE,
        (false, true) => NATIVE_SCALES_BF16_SOURCE,
    }
}
fn source(dtype: Music3DType) -> &'static str {
    if dtype == Music3DType::F32 {
        SOURCE
    } else {
        NATIVE_SOURCE
    }
}

/// Logical activation dtype. Storage stays f32; every operation rounds its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Music3DType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Music3Encoding {
    F32,
    F16,
    Bf16,
    Affine { bits: u32, group_size: usize },
    MxFp4,
    MxFp8,
    NvFp4,
}
impl Music3Encoding {
    fn parameters(self) -> (u32, u32, usize) {
        match self {
            Self::F32 => (0, 32, 1),
            Self::F16 => (1, 16, 1),
            Self::Bf16 => (2, 16, 1),
            Self::Affine { bits, group_size } => (3, bits, group_size),
            Self::MxFp4 => (4, 4, 32),
            Self::MxFp8 => (5, 8, 32),
            Self::NvFp4 => (6, 4, 16),
        }
    }
}

struct State {
    context: RefCell<MetalContext>,
    resident: Cell<usize>,
    /// Plan kernels as if on this chip (see [`Music3Device::with_device_name`]).
    name_override: Option<String>,
}
impl State {
    /// The chip name the MLX-matching plans key on.
    fn device_name(&self) -> String {
        self.name_override
            .clone()
            .unwrap_or_else(|| self.context.borrow().device().name().to_owned())
    }
}
#[derive(Clone)]
pub struct Music3Device {
    state: Rc<State>,
}
pub struct Music3Weight {
    state: Rc<State>,
    bytes: MetalBuffer,
    scales: MetalBuffer,
    offsets: MetalBuffer,
    block_scales: MetalBuffer,
    shape: Vec<usize>,
    encoding: Music3Encoding,
    resident: usize,
    /// Scales and offsets are stored as bf16 (bit-identical widening).
    scales_bf16: bool,
    /// Output rows of the matrix this weight is a row window of, when it is
    /// one. MLX picks a dense projection's split-K from the whole matrix, so
    /// a window plans from this width to reproduce the full head's columns.
    plan_rows: Option<usize>,
    /// F32 stages over this dense 16-bit weight may take the tiled MMA
    /// kernels. Off by default: the scalar chain is the float32 reference.
    tiled_f32: bool,
    /// F32 stages over this dense BF16 weight may take the Steel GEMM
    /// (`dense_bf16_steel`). Off by default; see [`Music3Weight::steel_for_f32`].
    steel_f32: bool,
}
/// Planned projection: kernel, packed parameters, and threadgroup count.
struct LinearPlan {
    source: &'static str,
    kernel: &'static str,
    params: Vec<u8>,
    groups: u64,
    count: usize,
    /// Set when the projection runs on the Steel GEMM instead:
    /// `(tile, rows, input_dim, output_dim)`.
    steel: Option<(crate::DenseTile, usize, usize, usize)>,
}
/// Planned convolution: kernel, packed parameters, and dispatch size.
struct ConvPlan {
    source: &'static str,
    kernel: &'static str,
    params: Vec<u8>,
    groups: u64,
    threads: u64,
    count: usize,
}
impl Drop for Music3Weight {
    fn drop(&mut self) {
        self.state
            .resident
            .set(self.state.resident.get() - self.resident);
    }
}
fn to_bf16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn bad(message: impl Into<String>) -> GpuError {
    GpuError::InvalidInput(message.into())
}
fn product(values: &[usize]) -> Result<usize, GpuError> {
    values.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(|| bad("Music 3 shape exceeds device indexing"))
    })
}
fn params(values: &[usize]) -> Result<Vec<u32>, GpuError> {
    values
        .iter()
        .map(|&v| u32::try_from(v).map_err(|_| bad("Music 3 dimension overflows u32")))
        .collect()
}
fn bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn e4m3(c: u8) -> f32 {
    let e = (c >> 3) & 15;
    let m = c & 7;
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        m as f32 * 2f32.powi(-9)
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    if c & 128 != 0 {
        -v
    } else {
        v
    }
}

impl Music3Device {
    pub fn new() -> Result<Self, GpuError> {
        Ok(Self {
            state: Rc::new(State {
                context: RefCell::new(MetalContext::new()?),
                resident: Cell::new(0),
                name_override: None,
            }),
        })
    }
    /// A device that plans its kernels as if the GPU were named `name`.
    ///
    /// Several choices that reproduce MLX depend on the chip (the split-K
    /// limits and `mlx_splitk_partitions`). This runs those choices for
    /// another chip on the real GPU, so a test on one machine can cover the
    /// plans of the others. The kernels themselves still run on this GPU.
    pub fn with_device_name(name: &str) -> Result<Self, GpuError> {
        let mut device = Self::new()?;
        Rc::get_mut(&mut device.state)
            .expect("a new device has one owner")
            .name_override = Some(name.to_owned());
        Ok(device)
    }
    pub fn resident_weight_bytes(&self) -> usize {
        self.state.resident.get()
    }
    /// The Metal device's name, which the split-K heuristics key on (so the
    /// output bits can differ between GPU models).
    pub fn device_name(&self) -> String {
        self.state.context.borrow().device().name().to_owned()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_weight(
        &self,
        shape: &[usize],
        data: &[u8],
        encoding: Music3Encoding,
        scales: &[f32],
        offsets: &[f32],
        block_scales: &[u8],
    ) -> Result<Music3Weight, GpuError> {
        let elements = product(shape)?;
        if shape.len() < 2 || shape.len() > 3 || shape.contains(&0) {
            return Err(bad(
                "Music 3 weights need non-empty matrices or convolution tensors",
            ));
        }
        let (mode, bits, group) = encoding.parameters();
        let expected = if mode <= 2 {
            elements * (bits as usize / 8)
        } else {
            if shape.len() != 2
                || group == 0
                || shape[1] % group != 0
                || !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
            {
                return Err(bad("Music 3 invalid quantized geometry"));
            }
            shape[0] * (shape[1] * bits as usize).div_ceil(32) * 4
        };
        if data.len() != expected {
            return Err(bad("Music 3 weight byte count differs from its shape"));
        }
        if mode == 3 {
            let groups = elements / group;
            if scales.len() != groups
                || offsets.len() != groups
                || !block_scales.is_empty()
                || scales.iter().chain(offsets).any(|v| !v.is_finite())
            {
                return Err(bad("Music 3 affine companions do not match weights"));
            }
        } else if mode >= 4 {
            if block_scales.len() != elements / group || !scales.is_empty() || !offsets.is_empty() {
                return Err(bad("Music 3 block scales do not match weights"));
            }
            for &s in block_scales {
                let v = if mode == 6 {
                    e4m3(s)
                } else {
                    2f32.powi(s as i32 - 127)
                };
                if (mode != 6 && s == 255) || !v.is_finite() {
                    return Err(bad("Music 3 non-finite block scale"));
                }
            }
            if mode == 5 && data.iter().any(|&c| c & 127 == 127) {
                return Err(bad("Music 3 MXFP8 NaN weight"));
            }
        } else {
            if !scales.is_empty() || !offsets.is_empty() || !block_scales.is_empty() {
                return Err(bad("Music 3 dense weights carry packed companions"));
            }
            let finite = match encoding {
                Music3Encoding::F32 => data
                    .chunks_exact(4)
                    .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
                Music3Encoding::F16 => data
                    .chunks_exact(2)
                    .all(|v| f16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).is_finite()),
                _ => data.chunks_exact(2).all(|v| {
                    bf16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).is_finite()
                }),
            };
            if !finite {
                return Err(bad("Music 3 non-finite dense weight"));
            }
        }
        // Checkpoint scales and offsets are bf16 values held as f32; storing
        // them at 16 bits halves their footprint and widening is exact. Any
        // value that is not exactly bf16 keeps the whole weight on f32.
        let scales_bf16 = mode == 3
            && !scales.is_empty()
            && scales
                .iter()
                .chain(offsets)
                .all(|v| v.to_bits() & 0xffff == 0);
        autorelease_pool(|| {
            let c = self.state.context.borrow();
            // Metal refuses zero-length buffers; unused companions bind a single zero.
            let weight = c.new_buffer_with_data(data);
            let sc = if scales_bf16 {
                c.new_buffer_with_data(&to_bf16_bits(scales))
            } else {
                c.new_buffer_with_data(if scales.is_empty() { &[0.0] } else { scales })
            };
            let off = if scales_bf16 {
                c.new_buffer_with_data(&to_bf16_bits(offsets))
            } else {
                c.new_buffer_with_data(if offsets.is_empty() { &[0.0] } else { offsets })
            };
            let bs = c.new_buffer_with_data(if block_scales.is_empty() {
                &[0u8]
            } else {
                block_scales
            });
            let resident = weight.length() as usize
                + sc.length() as usize
                + off.length() as usize
                + bs.length() as usize;
            self.state
                .resident
                .set(self.state.resident.get() + resident);
            Ok(Music3Weight {
                state: self.state.clone(),
                bytes: weight,
                scales: sc,
                offsets: off,
                block_scales: bs,
                shape: shape.to_vec(),
                encoding,
                resident,
                scales_bf16,
                plan_rows: None,
                tiled_f32: false,
                steel_f32: false,
            })
        })
    }

    /// Batched row-major SDPA, with a time-major KV option for AR decode.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        queries: usize,
        keys: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        time_major: bool,
        causal: bool,
        offset: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.attention_typed(
            q,
            k,
            v,
            batch,
            queries,
            keys,
            heads,
            kv_heads,
            dim,
            time_major,
            causal,
            offset,
            Music3DType::F32,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention_typed(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        queries: usize,
        keys: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        time_major: bool,
        causal: bool,
        offset: usize,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        let plan = attention_plan(
            [q.len(), k.len(), v.len()],
            batch,
            queries,
            keys,
            heads,
            kv_heads,
            dim,
            time_major,
            causal,
            offset,
            dtype,
        )?;
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let qb = c.new_buffer_with_data(q);
            let kb = c.new_buffer_with_data(k);
            let vb = c.new_buffer_with_data(v);
            let out = c.new_output_buffer((plan.count * 4) as u64);
            let pass = c.begin_pass();
            let _scratch =
                encode_attention(&mut c, &pass, &plan, (&qb, 0), (&kb, 0), (&vb, 0), &out)?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, plan.count)
        })
    }
    /// F32 attention over one batch of row-major `q [queries, heads, dim]`
    /// and `k`, `v [keys, kv_heads, dim]` as two Steel GEMMs and a row
    /// softmax (`encode_attention_f32`), with causal masking from offset 0.
    /// Float32 like `attention_typed`'s F32 kernel, in another summation
    /// order. Refuses shapes the GEMMs do not run (`HeadsShape::supported`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gemm_f32(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        queries: usize,
        keys: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        causal: bool,
    ) -> Result<Vec<f32>, GpuError> {
        let shape = crate::HeadsShape {
            queries,
            keys,
            heads,
            kv_heads,
            dim,
            causal,
        };
        let (qn, kn) = (
            product(&[queries, heads, dim])?,
            product(&[keys, kv_heads, dim])?,
        );
        if !shape.supported() || q.len() != qn || k.len() != kn || v.len() != kn {
            return Err(bad("Music 3 GEMM attention geometry mismatch"));
        }
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let qb = c.new_buffer_with_data(q);
            let kb = c.new_buffer_with_data(k);
            let vb = c.new_buffer_with_data(v);
            let scratch = c.new_output_buffer(shape.scratch_bytes());
            let out = c.new_output_buffer((qn * 4) as u64);
            let pass = c.begin_pass();
            crate::encode_attention_f32(
                &mut c,
                &pass,
                (&qb, 0),
                (&kb, 0),
                (&vb, 0),
                &scratch,
                (&out, 0),
                shape,
            )?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, qn)
        })
    }
    pub fn rms_norm(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        self.norm(x, w, None, rows, cols, eps, dtype, false, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        cols: usize,
        eps: f32,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        self.norm(x, w, bias, rows, cols, eps, dtype, true, false)
    }
    /// Kokoro materializes scores before scaling and row softmax.
    pub fn kokoro_attention_f32(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let count = product(&[seq, dim])?;
        if seq == 0
            || seq > 512
            || dim == 0
            || dim > 256
            || q.len() != count
            || k.len() != count
            || v.len() != count
        {
            return Err(bad("Kokoro attention geometry mismatch"));
        }
        let threads = seq.div_ceil(4).div_ceil(32) * 32;
        let p = bytes(&params(&[
            1,
            seq,
            seq,
            1,
            1,
            dim,
            0,
            0,
            0,
            threads,
            0,
            (dim as f32).sqrt().to_bits() as usize,
        ])?);
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let constants = crate::rms_norm::unused_function_constants();
            let qk = c.pipeline(KOKORO_SOURCE, "audio_bert_qk", &constants, b"")?;
            let softmax = c.pipeline(KOKORO_SOURCE, "audio_bert_softmax", &constants, b"")?;
            let pv = c.pipeline(KOKORO_SOURCE, "audio_bert_pv", &constants, b"")?;
            let qb = c.new_buffer_with_data(q);
            let kb = c.new_buffer_with_data(k);
            let vb = c.new_buffer_with_data(v);
            let output = c.new_output_buffer((count * 4) as u64);
            let scores = c.new_output_buffer((product(&[seq, seq])? * 4) as u64);
            let probabilities = c.new_output_buffer((product(&[seq, seq])? * 4) as u64);
            let pass = c.begin_pass();
            pass.encode_threadgroups(
                &qk,
                &[(&qb, 0, 0), (&kb, 1, 0), (&scores, 2, 0)],
                &[(&p, 3)],
                (seq.div_ceil(8) * seq.div_ceil(8)) as u64,
                32,
            );
            pass.encode_threadgroups(
                &softmax,
                &[(&scores, 0, 0), (&probabilities, 1, 0)],
                &[(&p, 2)],
                seq as u64,
                threads as u64,
            );
            pass.encode_threadgroups(
                &pv,
                &[(&probabilities, 0, 0), (&vb, 1, 0), (&output, 2, 0)],
                &[(&p, 3)],
                (seq.div_ceil(8) * dim.div_ceil(8)) as u64,
                32,
            );
            pass.commit_and_wait_checked()?;
            finite_output(&output, count)
        })
    }
    /// The Mamba1 selective scan (`shaders/selective_scan.metal`) over `seqs`
    /// sequences of `len` steps and `channels` channels with `states <= 16`.
    /// `u`, `delta` are `[seqs * len, channels]`; `a` is `[channels,
    /// states]`; `d` is `[channels]`. `bc` rows (`bc_stride` floats each)
    /// hold b at `b_offset` and c at `c_offset`; `z` rows (`z_stride`) hold
    /// the gate at `z_offset`. `carried` is `[seqs, channels, states]`, or
    /// zeros when `None`. Returns `y [seqs * len, channels]` and the last
    /// state `[seqs, channels, states]`.
    #[allow(clippy::too_many_arguments)]
    pub fn selective_scan_f32(
        &self,
        u: &[f32],
        delta: &[f32],
        a: &[f32],
        bc: &[f32],
        d: &[f32],
        z: &[f32],
        carried: Option<&[f32]>,
        seqs: usize,
        len: usize,
        channels: usize,
        states: usize,
        bc_layout: (usize, usize, usize),
        z_layout: (usize, usize),
    ) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let rows = product(&[seqs, len])?;
        let elements = product(&[rows, channels])?;
        let state_count = product(&[seqs, channels, states])?;
        let (bc_stride, b_offset, c_offset) = bc_layout;
        let (z_stride, z_offset) = z_layout;
        if states == 0
            || states > 16
            || elements == 0
            || u.len() != elements
            || delta.len() != elements
            || a.len() != channels * states
            || d.len() != channels
            || b_offset + states > bc_stride
            || c_offset + states > bc_stride
            || bc.len() != rows * bc_stride
            || z_offset + channels > z_stride
            || z.len() != rows * z_stride
            || carried.is_some_and(|c| c.len() != state_count)
        {
            return Err(bad("selective scan geometry mismatch"));
        }
        let to_u32 =
            |v: usize| u32::try_from(v).map_err(|_| bad("selective scan dimension exceeds u32"));
        let p: Vec<u8> = [
            to_u32(seqs)?,
            to_u32(len)?,
            to_u32(channels)?,
            to_u32(states)?,
            to_u32(bc_stride)?,
            to_u32(b_offset)?,
            to_u32(c_offset)?,
            to_u32(z_stride)?,
            to_u32(z_offset)?,
            u32::from(carried.is_some()),
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let constants = crate::rms_norm::unused_function_constants();
            let pipeline = c.pipeline(SCAN_SOURCE, "selective_scan_f32", &constants, b"")?;
            let ub = c.new_buffer_with_data(u);
            let db = c.new_buffer_with_data(delta);
            let ab = c.new_buffer_with_data(a);
            let bcb = c.new_buffer_with_data(bc);
            let skip = c.new_buffer_with_data(d);
            let zb = c.new_buffer_with_data(z);
            let cb = c.new_buffer_with_data(carried.unwrap_or(&[0.0]));
            let y = c.new_output_buffer((elements * 4) as u64);
            let last = c.new_output_buffer((state_count * 4) as u64);
            let pass = c.begin_pass();
            let threads = 256u64;
            pass.encode_threadgroups(
                &pipeline,
                &[
                    (&y, 0, 0),
                    (&last, 1, 0),
                    (&ub, 2, 0),
                    (&db, 3, 0),
                    (&ab, 4, 0),
                    (&bcb, 5, 0),
                    (&skip, 6, 0),
                    (&zb, 7, 0),
                    (&cb, 8, 0),
                ],
                &[(&p, 9)],
                ((seqs * channels) as u64).div_ceil(threads),
                threads,
            );
            pass.commit_and_wait_checked()?;
            Ok((
                finite_output(&y, elements)?,
                finite_output(&last, state_count)?,
            ))
        })
    }
    /// Rows are stored contiguously; `columns` retains the pre-materialization mean layout.
    pub fn kokoro_normalize_f32(
        &self,
        x: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        columns: bool,
    ) -> Result<Vec<f32>, GpuError> {
        let count = product(&[rows, cols])?;
        if rows == 0
            || cols == 0
            || x.len() != count
            || !eps.is_finite()
            || eps < 0.0
            || x.iter().any(|v| !v.is_finite())
        {
            return Err(bad(
                "Kokoro normalization requires finite matching geometry",
            ));
        }
        let threads = if cols <= 512 {
            32
        } else if cols <= 1024 {
            128
        } else {
            cols.div_ceil(4).div_ceil(32).min(32) * 32
        };
        let long = columns && rows < 32 && cols >= 1024;
        let parts = if long && cols >= 32768 {
            128
        } else if columns && cols > 256 && rows < 32768 {
            32
        } else {
            1
        };
        let mean_width = if long {
            cols.div_ceil(parts).min(32)
        } else {
            32
        };
        let p = bytes(&params(&[
            rows,
            cols,
            eps.to_bits() as usize,
            columns as usize,
            threads,
            parts,
            mean_width,
            long as usize,
        ])?);
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let constants = crate::rms_norm::unused_function_constants();
            let mean = c.pipeline(KOKORO_SOURCE, "audio_normalization_mean", &constants, b"")?;
            let normalize =
                c.pipeline(KOKORO_SOURCE, "audio_normalization_output", &constants, b"")?;
            let input = c.new_buffer_with_data(x);
            let scratch = c.new_output_buffer((product(&[rows, parts])? * 4) as u64);
            let out = c.new_output_buffer((count * 4) as u64);
            let pass = c.begin_pass();
            pass.encode_threadgroups(
                &mean,
                &[(&input, 0, 0), (&scratch, 1, 0)],
                &[(&p, 2)],
                (rows * parts) as u64,
                if columns { 32 } else { threads } as u64,
            );
            pass.encode_threadgroups(
                &normalize,
                &[(&input, 0, 0), (&scratch, 1, 0), (&out, 2, 0)],
                &[(&p, 3)],
                rows as u64,
                threads as u64,
            );
            pass.commit_and_wait_checked()?;
            finite_output(&out, count)
        })
    }
    pub fn kokoro_layer_norm_f32(
        &self,
        x: &[f32],
        w: &[f32],
        b: Option<&[f32]>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>, GpuError> {
        self.norm(x, w, b, rows, cols, eps, Music3DType::F32, true, true)
    }
    pub fn kokoro_unary_f32(&self, x: &[f32], sine: bool) -> Result<Vec<f32>, GpuError> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err(bad("Kokoro unary requires finite nonempty values"));
        }
        self.kokoro_tensor(
            "audio_source_unary",
            x,
            None,
            &bytes(&params(&[x.len(), usize::from(!sine)])?),
            x.len(),
            x.len().div_ceil(128),
            128,
        )
    }
    pub fn kokoro_normal_from_uniform_f32(&self, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite() || *v <= -1.0 || *v >= 1.0) {
            return Err(bad("Kokoro normal transform expects uniforms in (-1,1)"));
        }
        self.kokoro_tensor(
            "audio_source_normal",
            x,
            None,
            &bytes(&params(&[x.len()])?),
            x.len(),
            x.len().div_ceil(128),
            128,
        )
    }
    pub fn kokoro_gelu_f32(&self, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err(bad("Kokoro GELU requires finite nonempty values"));
        }
        self.kokoro_tensor(
            "audio_gelu",
            x,
            None,
            &bytes(&params(&[x.len()])?),
            x.len(),
            x.len().div_ceil(128),
            128,
        )
    }
    /// Input and output retain checkpoint [channel, input, kernel] layout.
    pub fn kokoro_weight_norm_f32(
        &self,
        x: &[f32],
        g: &[f32],
        rows: usize,
        input: usize,
        kernel: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let width = product(&[input, kernel])?;
        if rows == 0 || width == 0 || x.len() != product(&[rows, width])? || g.len() != rows {
            return Err(bad("Kokoro weight normalization geometry mismatch"));
        }
        if x.iter().chain(g).any(|v| !v.is_finite()) {
            return Err(bad("Kokoro normalization requires finite weights"));
        }
        let threads = if width <= 512 {
            32
        } else if width <= 1024 {
            128
        } else {
            width.div_ceil(4).div_ceil(32).min(32) * 32
        };
        self.kokoro_tensor(
            "audio_weight_norm",
            x,
            Some(g),
            &bytes(&params(&[input, kernel, threads])?),
            x.len(),
            rows,
            threads,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        cols: usize,
        eps: f32,
        dtype: Music3DType,
        layer: bool,
        kokoro: bool,
    ) -> Result<Vec<f32>, GpuError> {
        let plan = norm_plan(
            x.len(),
            w.len(),
            bias.map(<[f32]>::len),
            rows,
            cols,
            eps,
            dtype,
            layer,
            kokoro,
        )?;
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let xb = c.new_buffer_with_data(x);
            let wb = c.new_buffer_with_data(w);
            let bb = c.new_buffer_with_data(bias.unwrap_or(&[0.0]));
            let out = c.new_output_buffer((plan.count * 4) as u64);
            let pass = c.begin_pass();
            encode_norm(&mut c, &pass, &plan, (&xb, 0), &wb, &bb, &out)?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, plan.count)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &[f32],
        batch: usize,
        seq: usize,
        heads: usize,
        dim: usize,
        offset: usize,
        theta: f32,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        let (p, threads) = rope_params(x.len(), batch, seq, heads, dim, offset, theta, dtype)?;
        self.unary("music3_rope", x, &p, threads, dtype)
    }
    pub fn normal_from_uniform(&self, x: &[f32], dtype: Music3DType) -> Result<Vec<f32>, GpuError> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite() || *v <= -1.0 || *v >= 1.0) {
            return Err(bad("Music 3 normal transform expects uniforms in (-1,1)"));
        }
        self.unary(
            "music3_normal",
            x,
            &bytes(&[x.len() as u32, dtype as u32]),
            x.len(),
            dtype,
        )
    }
    /// SineGen scans each physically contiguous harmonic with four reads per lane.
    pub fn cumulative_sum_f32(
        &self,
        x: &[f32],
        rows: usize,
        columns: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let count = product(&[rows, columns])?;
        if count == 0 || x.len() != count || x.iter().any(|v| !v.is_finite()) {
            return Err(bad("audio scan geometry or values"));
        }
        let threads = if rows <= 4096 {
            rows.div_ceil(128) * 32
        } else if rows <= 8192 {
            (rows / 2).div_ceil(128) * 32
        } else {
            1024
        };
        self.kokoro_tensor(
            "audio_cumsum",
            x,
            None,
            &bytes(&params(&[rows, columns, threads])?),
            count,
            columns,
            threads,
        )
    }
    /// Only the pinned Kokoro FFT20/hop5 geometry is supported. Pairing adjacent
    /// real frames preserves MLX's signed zeros before atan2, which affects phase.
    pub fn stft20_magnitude_phase(
        &self,
        x: &[f32],
        window: &[f32],
        hop: usize,
    ) -> Result<Vec<f32>, GpuError> {
        if x.len() < 20
            || window.len() != 20
            || hop != 5
            || x.iter().chain(window).any(|v| !v.is_finite())
        {
            return Err(bad("audio STFT requires FFT20, hop5 and finite values"));
        }
        let frames = 1 + x.len() / hop;
        let count = product(&[frames, 22])?;
        self.kokoro_tensor(
            "audio_stft20",
            x,
            Some(window),
            &bytes(&params(&[x.len(), frames, hop])?),
            count,
            frames.div_ceil(2),
            32,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn kokoro_tensor(
        &self,
        name: &'static str,
        x: &[f32],
        aux: Option<&[f32]>,
        p: &[u8],
        count: usize,
        groups: usize,
        threads: usize,
    ) -> Result<Vec<f32>, GpuError> {
        autorelease_pool(|| {
            let mut context = self.state.context.borrow_mut();
            let pipeline = context.pipeline(
                KOKORO_SOURCE,
                name,
                &crate::rms_norm::unused_function_constants(),
                b"",
            )?;
            let input = context.new_buffer_with_data(x);
            let auxiliary = context.new_buffer_with_data(aux.unwrap_or(&[0.0]));
            let output = context.new_output_buffer((count * 4) as u64);
            let pass = context.begin_pass();
            pass.encode_threadgroups(
                &pipeline,
                &[(&input, 0, 0), (&auxiliary, 1, 0), (&output, 2, 0)],
                &[(p, 3)],
                groups as u64,
                threads as u64,
            );
            pass.commit_and_wait_checked()?;
            finite_output(&output, count)
        })
    }
    /// DiT computes tables in FP32 using inverse positive powers before
    /// casting them at the separate partial-rotary multiplication boundary.
    pub fn rotary_tables(
        &self,
        seq: usize,
        dim: usize,
        theta: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let total = product(&[seq, dim])?;
        if total == 0 || dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
            return Err(bad("Music 3 rotary table geometry mismatch"));
        }
        let mut values = self.unary(
            "music3_rotary_tables",
            &vec![0.0; total],
            &bytes(&[seq as u32, dim as u32, theta.to_bits()]),
            total / 2,
            Music3DType::Bf16,
        )?;
        let sin = values.split_off(total / 2);
        Ok((values, sin))
    }
    pub fn snake(
        &self,
        x: &[f32],
        alpha: &[f32],
        channels: usize,
        frames: usize,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        let count = product(&[channels, frames])?;
        if count == 0 || x.len() != count || alpha.len() != channels {
            return Err(bad("Music 3 Snake geometry mismatch"));
        }
        let p = bytes(&[frames as u32, dtype as u32, count as u32, 2.0f32.to_bits()]);
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let pipeline = c.pipeline(
                source(dtype),
                "music3_snake",
                &crate::rms_norm::unused_function_constants(),
                b"",
            )?;
            let xb = c.new_buffer_with_data(x);
            let ab = c.new_buffer_with_data(alpha);
            let out = c.new_output_buffer((count * 4) as u64);
            let pass = c.begin_pass();
            pass.encode_threads_3d(
                &pipeline,
                &[(&xb, 0, 0), (&ab, 1, 0), (&out, 2, 0)],
                &[(&p, 3)],
                (count as u64, 1, 1),
                (128, 1, 1),
            );
            pass.commit_and_wait_checked()?;
            finite_output(&out, count)
        })
    }
    fn unary(
        &self,
        name: &'static str,
        x: &[f32],
        p: &[u8],
        threads: usize,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let xb = c.new_buffer_with_data(x);
            let out = c.new_output_buffer((x.len() * 4) as u64);
            let pass = c.begin_pass();
            encode_unary(&mut c, &pass, name, dtype, p, threads, (&xb, 0), &out)?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, x.len())
        })
    }
}
/// Parameters and thread count of `music3_rope` over `len` values, shared by
/// the synchronous path and `Music3Sequence`.
#[allow(clippy::too_many_arguments)]
fn rope_params(
    len: usize,
    batch: usize,
    seq: usize,
    heads: usize,
    dim: usize,
    offset: usize,
    theta: f32,
    dtype: Music3DType,
) -> Result<(Vec<u8>, usize), GpuError> {
    let count = product(&[batch, seq, heads, dim])?;
    if count == 0
        || dim % 2 != 0
        || len != count
        || !theta.is_finite()
        || theta <= 0.0
        || offset.checked_add(seq).is_none()
    {
        return Err(bad("Music 3 rotary geometry mismatch"));
    }
    // Kernel positions are u32; reject truncation before encoding.
    if u32::try_from(offset + seq).is_err() {
        return Err(bad("Music 3 rotary positions exceed Metal indexing"));
    }
    let p = bytes(&[
        seq as u32,
        heads as u32,
        dim as u32,
        offset as u32,
        theta.log2().to_bits(),
        dtype as u32,
    ]);
    Ok((p, count / 2))
}
/// Append one `(x, out, params)` unary kernel to `pass`.
#[allow(clippy::too_many_arguments)]
fn encode_unary(
    c: &mut MetalContext,
    pass: &PassEncoder,
    name: &'static str,
    dtype: Music3DType,
    p: &[u8],
    threads: usize,
    x: (&MetalBuffer, u64),
    out: &MetalBuffer,
) -> Result<(), GpuError> {
    let pipeline = c.pipeline(
        source(dtype),
        name,
        &crate::rms_norm::unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[(x.0, 0, x.1), (out, 1, 0)],
        &[(p, 2)],
        (threads as u64, 1, 1),
        (128, 1, 1),
    );
    Ok(())
}
/// Planned RMS or layer norm (`music3_norm`).
struct NormPlan {
    source: &'static str,
    params: Vec<u8>,
    rows: u64,
    threads: u64,
    count: usize,
}
/// Validation and parameters of one norm, shared by the synchronous path
/// and `Music3Sequence`.
#[allow(clippy::too_many_arguments)]
fn norm_plan(
    x_len: usize,
    w_len: usize,
    bias_len: Option<usize>,
    rows: usize,
    cols: usize,
    eps: f32,
    dtype: Music3DType,
    layer: bool,
    kokoro: bool,
) -> Result<NormPlan, GpuError> {
    let count = product(&[rows, cols])?;
    if rows == 0
        || cols == 0
        || cols > 8192
        || x_len != count
        || w_len != cols
        || bias_len.is_some_and(|b| b != cols)
        || !eps.is_finite()
        || eps < 0.0
    {
        return Err(bad("Music 3 norm geometry mismatch"));
    }
    let reads = if layer { 8 } else { 4 };
    let threads = cols.div_ceil(reads).div_ceil(32).clamp(1, 32) * 32;
    let p = bytes(&[
        cols as u32,
        dtype as u32,
        layer as u32,
        bias_len.is_some() as u32,
        reads as u32,
        threads as u32,
        eps.to_bits(),
    ]);
    Ok(NormPlan {
        source: if kokoro { KOKORO_SOURCE } else { source(dtype) },
        params: p,
        rows: rows as u64,
        threads: threads as u64,
        count,
    })
}
#[allow(clippy::too_many_arguments)]
fn encode_norm(
    c: &mut MetalContext,
    pass: &PassEncoder,
    plan: &NormPlan,
    x: (&MetalBuffer, u64),
    w: &MetalBuffer,
    bias: &MetalBuffer,
    out: &MetalBuffer,
) -> Result<(), GpuError> {
    let pipeline = c.pipeline(
        plan.source,
        "music3_norm",
        &crate::rms_norm::unused_function_constants(),
        b"",
    )?;
    pass.encode_threadgroups(
        &pipeline,
        &[(x.0, 0, x.1), (w, 1, 0), (bias, 2, 0), (out, 3, 0)],
        &[(&plan.params, 4)],
        plan.rows,
        plan.threads,
    );
    Ok(())
}

/// Planned attention: one kernel, or the three-pass fallback.
struct AttentionPlan {
    source: &'static str,
    kernel: &'static str,
    fallback: bool,
    params: Vec<u8>,
    /// Threadgroup counts in dispatch order (one entry unless fallback).
    groups: Vec<u64>,
    threads: u64,
    /// Bytes of the scratch row, or of each fallback score matrix.
    scratch_bytes: u64,
    count: usize,
}
/// Validation, parameters, and kernel choice of batched attention, shared by
/// the synchronous path and `Music3Sequence`.
#[allow(clippy::too_many_arguments)]
fn attention_plan(
    lengths: [usize; 3],
    batch: usize,
    queries: usize,
    keys: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    time_major: bool,
    causal: bool,
    offset: usize,
    dtype: Music3DType,
) -> Result<AttentionPlan, GpuError> {
    let qcount = product(&[batch, queries, heads, dim])?;
    let kcount = product(&[batch, keys, kv_heads, dim])?;
    if batch == 0
        || queries == 0
        || keys == 0
        || kv_heads == 0
        || heads == 0
        || heads % kv_heads != 0
        || dim == 0
        || dim > 256
        || lengths[0] != qcount
        || lengths[1] != kcount
        || lengths[2] != kcount
        || offset.checked_add(queries).is_none()
    {
        return Err(bad("Music 3 attention geometry mismatch"));
    }
    let vector = dtype != Music3DType::F32 && queries <= 8 && matches!(dim, 64 | 96 | 128 | 256);
    let mma = dtype != Music3DType::F32 && queries > 8 && matches!(dim, 64 | 128);
    let fallback = dtype != Music3DType::F32 && !vector && !mma;
    let threads = if vector {
        1024
    } else if mma {
        32
    } else {
        dim.next_power_of_two().max(32)
    };
    let p = bytes(&params(&[
        batch,
        queries,
        keys,
        heads,
        kv_heads,
        dim,
        time_major as usize,
        causal as usize,
        offset,
        threads,
        dtype as usize,
        ((1.0 / (dim as f64).sqrt()) as f32).to_bits() as usize,
    ])?);
    if fallback {
        let threads = keys.div_ceil(4).div_ceil(32).min(32) * 32;
        let mut fp = p.clone();
        fp[36..40].copy_from_slice(&(threads as u32).to_le_bytes());
        return Ok(AttentionPlan {
            source: NATIVE_SOURCE,
            kernel: "",
            fallback,
            params: fp,
            groups: vec![
                (batch * heads * queries.div_ceil(8) * keys.div_ceil(8)) as u64,
                (batch * heads * queries) as u64,
                (batch * heads * queries.div_ceil(8) * dim.div_ceil(8)) as u64,
            ],
            threads: threads as u64,
            scratch_bytes: (product(&[batch, heads, queries, keys])? * 4) as u64,
            count: qcount,
        });
    }
    Ok(AttentionPlan {
        source: source(dtype),
        kernel: if vector {
            "music3_attention_vector"
        } else if mma {
            "music3_attention_mma"
        } else {
            "music3_attention"
        },
        fallback,
        params: p,
        groups: vec![if mma {
            (batch * queries.div_ceil(8) * heads) as u64
        } else {
            (batch * queries * heads) as u64
        }],
        threads: threads as u64,
        // The kernel writes scratch only for its non-F32 rounding fallback.
        // An F32 plan would otherwise allocate a never-used
        // batch*queries*heads*keys buffer on every call (3.2 GB for a
        // MegaTTS3 step at 4096 frames).
        scratch_bytes: if dtype == Music3DType::F32 {
            4
        } else {
            (product(&[batch, queries, heads, keys])? * 4) as u64
        },
        count: qcount,
    })
}
/// Append planned attention to `pass`. Returns the scratch buffers, which the
/// caller keeps until the pass completes.
#[allow(clippy::too_many_arguments)]
fn encode_attention(
    c: &mut MetalContext,
    pass: &PassEncoder,
    plan: &AttentionPlan,
    q: (&MetalBuffer, u64),
    k: (&MetalBuffer, u64),
    v: (&MetalBuffer, u64),
    out: &MetalBuffer,
) -> Result<Vec<MetalBuffer>, GpuError> {
    let constants = crate::rms_norm::unused_function_constants();
    if plan.fallback {
        let qk = c.pipeline(plan.source, "music3_attention_fallback_qk", &constants, b"")?;
        let softmax = c.pipeline(
            plan.source,
            "music3_attention_fallback_softmax",
            &constants,
            b"",
        )?;
        let pv = c.pipeline(plan.source, "music3_attention_fallback_pv", &constants, b"")?;
        let scores = c.new_output_buffer(plan.scratch_bytes);
        let probabilities = c.new_output_buffer(plan.scratch_bytes);
        pass.encode_threadgroups(
            &qk,
            &[(q.0, 0, q.1), (k.0, 1, k.1), (&scores, 2, 0)],
            &[(&plan.params, 3)],
            plan.groups[0],
            32,
        );
        pass.encode_threadgroups(
            &softmax,
            &[(&scores, 0, 0), (&probabilities, 1, 0)],
            &[(&plan.params, 2)],
            plan.groups[1],
            plan.threads,
        );
        pass.encode_threadgroups(
            &pv,
            &[(&probabilities, 0, 0), (v.0, 1, v.1), (out, 2, 0)],
            &[(&plan.params, 3)],
            plan.groups[2],
            32,
        );
        return Ok(vec![scores, probabilities]);
    }
    let pipeline = c.pipeline(plan.source, plan.kernel, &constants, b"")?;
    let scratch = c.new_output_buffer(plan.scratch_bytes);
    pass.encode_threadgroups(
        &pipeline,
        &[
            (q.0, 0, q.1),
            (k.0, 1, k.1),
            (v.0, 2, v.1),
            (out, 3, 0),
            (&scratch, 5, 0),
        ],
        &[(&plan.params, 4)],
        plan.groups[0],
        plan.threads,
    );
    Ok(vec![scratch])
}
fn finite_output(out: &MetalBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
    let values = read_f32_buffer(out, count);
    if values.iter().any(|v| !v.is_finite()) {
        return Err(bad("Music 3 device produced non-finite values"));
    }
    Ok(values)
}
impl Music3Weight {
    /// Marks this weight as a window of `rows` output rows of a larger
    /// matrix, so kernel choices that depend on the output width (the dense
    /// split-K) are made for the whole matrix. Exact only while the window
    /// is 64-aligned, as the LM head's is.
    pub fn planned_as_rows(mut self, rows: usize) -> Self {
        self.plan_rows = Some(rows);
        self
    }
    /// Lets F32 stages over this weight use the tiled MMA kernels when it is
    /// dense F16 or BF16; other encodings ignore it. The tiles accumulate in
    /// float32 in a different order than the per-element `music3_linear`
    /// chain, so outputs move by float32 rounding (no MLX bit parity). A
    /// caller sets it only where that chain is not a reference to match.
    pub fn tiled_for_f32(mut self) -> Self {
        self.tiled_f32 = matches!(self.encoding, Music3Encoding::F16 | Music3Encoding::Bf16);
        self
    }
    /// Lets F32 stages over this weight, when it is dense BF16, run on the
    /// Steel GEMM (`dense_bf16_steel`): FP32 activations, BF16 weights
    /// widened exactly as they are staged, FP32 accumulation and output.
    /// About 3.7x the tiled kernel at the ACE Flash DiT's shapes. Only
    /// projections without a bias, with more than 16 rows and a reduction
    /// depth that is a multiple of 16 take it; the rest keep the planned
    /// kernel. Like `tiled_for_f32`, outputs move by float32 summation
    /// order, so a caller sets it only where no bit parity is promised.
    pub fn steel_for_f32(mut self) -> Self {
        self.steel_f32 = self.encoding == Music3Encoding::Bf16;
        self
    }
    /// The kernel `linear_typed` would dispatch for this geometry. For tests
    /// that pin a kernel choice; it validates the geometry like a dispatch.
    #[doc(hidden)]
    pub fn linear_kernel(
        &self,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
        dtype: Music3DType,
    ) -> Result<&'static str, GpuError> {
        let plan = self.linear_plan(
            rows * input_dim,
            None,
            rows,
            input_dim,
            output_dim,
            dtype,
            false,
        )?;
        Ok(plan.kernel)
    }
    fn parameters(&self) -> Vec<u32> {
        let (mode, bits, group) = self.encoding.parameters();
        vec![mode, self.shape[1] as u32, bits, group as u32]
    }
    pub fn linear(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.linear_typed(input, bias, rows, input_dim, output_dim, Music3DType::F32)
    }
    pub fn linear_typed(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        self.linear_impl(input, bias, rows, input_dim, output_dim, dtype, false)
    }
    /// Kokoro's F32 checkpoint uses full float tiles, without operand narrowing.
    pub fn linear_f32(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        if self.encoding != Music3Encoding::F32 {
            return Err(bad("Kokoro Metal requires verified F32 weights"));
        }
        self.linear_impl(
            input,
            bias,
            rows,
            input_dim,
            output_dim,
            Music3DType::F32,
            true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn linear_impl(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
        dtype: Music3DType,
        kokoro: bool,
    ) -> Result<Vec<f32>, GpuError> {
        let plan = self.linear_plan(
            input.len(),
            bias.map(<[f32]>::len),
            rows,
            input_dim,
            output_dim,
            dtype,
            kokoro,
        )?;
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let x = c.new_buffer_with_data(input);
            let b = c.new_buffer_with_data(bias.unwrap_or(&[0.0]));
            let out = c.new_output_buffer((plan.count * 4) as u64);
            let pass = c.begin_pass();
            self.encode_linear(&mut c, &pass, &plan, (&x, 0), &b, &out)?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, plan.count)
        })
    }
    /// Validation, parameters, and kernel choice of one projection. The
    /// synchronous path and `Music3Sequence` share it, so both dispatch the
    /// same kernel with the same parameters.
    #[allow(clippy::too_many_arguments)]
    fn linear_plan(
        &self,
        input_len: usize,
        bias_len: Option<usize>,
        rows: usize,
        input_dim: usize,
        output_dim: usize,
        dtype: Music3DType,
        kokoro: bool,
    ) -> Result<LinearPlan, GpuError> {
        let count = product(&[rows, output_dim])?;
        if self.shape != [output_dim, input_dim]
            || input_len != product(&[rows, input_dim])?
            || rows == 0
            || bias_len.is_some_and(|b| b != output_dim)
        {
            return Err(bad("Music 3 linear geometry mismatch"));
        }
        let mut p = self.parameters();
        p.extend([
            output_dim as u32,
            bias_len.is_some() as u32,
            dtype as u32,
            rows as u32,
        ]);
        // MLX stores split-K partials in the activation dtype before reduction.
        let name = self.state.device_name();
        let medium = input_dim <= 4096 && output_dim <= 4096;
        let small = input_dim <= 2048 && output_dim <= 2048;
        let limit = if name.contains("Ultra") {
            if small {
                32
            } else if medium {
                18
            } else {
                12
            }
        } else if name.contains("M5") {
            if small {
                33
            } else if medium {
                25
            } else {
                13
            }
        } else if name.contains("M3") || name.contains("M4") {
            if small {
                13
            } else if medium {
                15
            } else {
                13
            }
        } else {
            if small {
                14
            } else if medium {
                10
            } else {
                6
            }
        };
        let mut split = 1;
        if dtype != Music3DType::F32 && self.encoding.parameters().0 >= 3 && rows >= limit {
            let align = self.encoding.parameters().2.max(32);
            split = (512 / (rows.div_ceil(32) * output_dim.div_ceil(32)))
                .max(1)
                .min(input_dim / align);
            while split > 1 && input_dim % (split * align) != 0 {
                split -= 1;
            }
        }
        // MLX multiplies a small dense bf16/f16 matrix by a tall-K weight with a
        // split-K GEMM (`steel_gemm_splitk_axpby`): each K partition accumulates in
        // its own float32 chain, the partials are summed in float32 in partition
        // order, and the sum is rounded once. A single K chain differs in the last
        // bit for a few outputs, which is enough to flip a sampled code downstream.
        // M == 1 is a GEMV and keeps its own kernel. The depth projection and audio
        // heads hit this with both CFG rows batched (M = 2).
        let mut dense_split = false;
        if dtype != Music3DType::F32 && self.encoding.parameters().0 < 3 && !kokoro && rows > 1 {
            if let Some(parts) =
                mlx_splitk_partitions(&name, rows, self.plan_rows.unwrap_or(output_dim), input_dim)
            {
                split = parts;
                dense_split = true;
            }
        }
        if kokoro && rows > 1 {
            // MLX 0.31.2 uses the larger threshold on Max/Ultra devices.
            let threshold = if name.contains("Max") || name.contains("Ultra") {
                2048
            } else {
                1024
            };
            if rows.div_ceil(16) * output_dim.div_ceil(16) <= threshold
                && input_dim / 16 >= 8
                && input_dim >= rows.max(output_dim)
            {
                let ratio = (input_dim / 16) / (rows.div_ceil(32) * output_dim.div_ceil(32));
                split = ratio.max(1).next_power_of_two().clamp(2, 32);
            }
        }
        p.push(split as u32);
        p.push((rows >= limit) as u32);
        // MLX's wide vector kernel dequantizes in FP32. Its small-K quad
        // kernel instead uses typed four-element input sums.
        let quad = matches!(input_dim, 64 | 128) && self.encoding.parameters().1.is_power_of_two();
        let wide = self.encoding.parameters().0 >= 3
            && rows >= 2
            && !quad
            && (self.encoding.parameters().0 >= 4
                || ["M3", "M4", "M5"]
                    .iter()
                    .any(|generation| name.contains(generation)));
        p.push(wide as u32);
        let values_per_lane = if self.encoding.parameters().0 >= 4 && !quad {
            let pack = 32 / self.encoding.parameters().1;
            if output_dim % 8 == 0 && input_dim % (2 * pack as usize * 32) == 0 {
                2 * pack
            } else {
                pack
            }
        } else {
            0
        };
        p.push(values_per_lane);
        let vector = kokoro && output_dim == 1;
        // Without the tiled kernels an F32 stage runs one threadgroup per
        // output element, about 6x slower on the Turbo DiT's dense F16 blocks.
        let mma = !vector
            && (kokoro || dtype != Music3DType::F32 || self.tiled_f32)
            && rows > 1
            && (self.encoding.parameters().0 < 3 || rows >= limit);
        // The affine wide branch of `music3_linear`, repacked sixteen pairs
        // per threadgroup. Same conditions as that branch, plus the group
        // geometry the packed kernel assumes.
        let (mode, _, group) = self.encoding.parameters();
        let packed_wide = mode == 3
            && dtype != Music3DType::F32
            && rows < limit
            && wide
            && group % 8 == 0
            && input_dim % group == 0;
        // The two float-packed GEMV branches of `music3_linear`, packed several
        // pairs per threadgroup (same conditions as those branches).
        let fp_gemv = mode >= 4 && dtype != Music3DType::F32 && rows < limit && !kokoro;
        let fp_wide = fp_gemv && wide;
        let fp_vector = fp_gemv && !wide && values_per_lane != 0;
        p.push((kokoro) as u32);
        // 1: sum the K partitions in float32 without rounding each one first.
        p.push(dense_split as u32);
        // MLX's wide GEMV for 2 to 15 vectors against a dense bf16/f16 matrix on M3
        // and later (`gemv_wide`): up to five vectors per pass, at most three passes,
        // 32 lanes per row for one pass or a tiny output, otherwise 16.
        let dense_wide = dtype != Music3DType::F32
            && matches!(self.encoding.parameters().0, 1 | 2)
            && !kokoro
            && bias_len.is_none()
            && (2..=15).contains(&rows)
            && output_dim > 1
            && input_dim % 4 == 0
            && ["M3", "M4", "M5"]
                .iter()
                .any(|generation| name.contains(generation));
        let wide_lanes = if rows.div_ceil(5) == 1 || output_dim <= 64 {
            32
        } else {
            16
        };
        p.push(wide_lanes as u32);
        let p = bytes(&p);
        let steel_tile = crate::DenseTile::M64N64;
        let steel = (self.steel_f32
            && dtype == Music3DType::F32
            && !kokoro
            && bias_len.is_none()
            && rows > 16
            && steel_tile.supports(input_dim)
            && i32::try_from(rows).is_ok()
            && i32::try_from(output_dim).is_ok())
        .then_some((steel_tile, rows, input_dim, output_dim));
        // The Music 3 LM head window (`logit_window` in the audio crate)
        // is exact only while every output tile is at most 64 wide and
        // divides 64: a 64-aligned window then reproduces each tile.
        Ok(LinearPlan {
            source: if kokoro {
                KOKORO_SOURCE
            } else {
                weight_source(dtype, self.scales_bf16)
            },
            kernel: if steel.is_some() {
                "dense_mixed_steel_64_64_16"
            } else if dense_wide {
                "music3_gemv_wide"
            } else if mma && rows <= 16 {
                "music3_linear_tiled_16x64"
            } else if mma {
                "music3_linear_tiled_32x32"
            } else if packed_wide {
                "music3_linear_wide"
            } else if fp_wide {
                "music3_linear_fp_wide"
            } else if fp_vector {
                "music3_linear_fp_vector"
            } else if vector {
                "audio_vector_linear"
            } else {
                "music3_linear"
            },
            params: p,
            groups: if dense_wide {
                output_dim.div_ceil(4 * (32 / wide_lanes)) as u64
            } else if mma && rows <= 16 {
                (rows.div_ceil(16) * output_dim.div_ceil(64)) as u64
            } else if mma {
                (rows.div_ceil(32) * output_dim.div_ceil(32)) as u64
            } else if packed_wide {
                count.div_ceil(16) as u64
            } else if fp_wide {
                count.div_ceil(8) as u64
            } else if fp_vector {
                count.div_ceil(4) as u64
            } else {
                count as u64
            },
            count,
            steel,
        })
    }
    /// Append one planned projection to `pass`. `x` is `(buffer, byte offset)`.
    fn encode_linear(
        &self,
        c: &mut MetalContext,
        pass: &PassEncoder,
        plan: &LinearPlan,
        x: (&MetalBuffer, u64),
        bias: &MetalBuffer,
        out: &MetalBuffer,
    ) -> Result<(), GpuError> {
        if let Some((tile, rows, input_dim, output_dim)) = plan.steel {
            return crate::encode_dense_bf16_steel(
                c,
                pass,
                (&self.bytes, 0),
                x,
                (out, 0),
                rows,
                output_dim,
                input_dim,
                tile,
            );
        }
        let pipeline = c.pipeline(
            plan.source,
            plan.kernel,
            &crate::rms_norm::unused_function_constants(),
            b"",
        )?;
        pass.encode_threadgroups(
            &pipeline,
            &[
                (&self.bytes, 0, 0),
                (&self.scales, 1, 0),
                (&self.offsets, 2, 0),
                (&self.block_scales, 3, 0),
                (x.0, 4, x.1),
                (bias, 5, 0),
                (out, 6, 0),
            ],
            &[(&plan.params, 7)],
            plan.groups,
            128,
        );
        Ok(())
    }
    pub fn embedding(&self, ids: &[i32], width: usize) -> Result<Vec<f32>, GpuError> {
        if self.shape.len() != 2
            || self.shape[1] != width
            || ids.is_empty()
            || ids.iter().any(|&i| i < 0 || i as usize >= self.shape[0])
        {
            return Err(bad("Music 3 embedding geometry mismatch"));
        }
        let count = product(&[ids.len(), width])?;
        let p = bytes(&self.parameters());
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let pipeline = c.pipeline(
                weight_source(Music3DType::F32, self.scales_bf16),
                "music3_embedding",
                &crate::rms_norm::unused_function_constants(),
                b"",
            )?;
            let ib = c.new_buffer_with_data(ids);
            let out = c.new_output_buffer((count * 4) as u64);
            let pass = c.begin_pass();
            pass.encode_threads_3d(
                &pipeline,
                &[
                    (&self.bytes, 0, 0),
                    (&self.scales, 1, 0),
                    (&self.offsets, 2, 0),
                    (&self.block_scales, 3, 0),
                    (&ib, 4, 0),
                    (&out, 5, 0),
                ],
                &[(&p, 6)],
                (count as u64, 1, 1),
                (128, 1, 1),
            );
            pass.commit_and_wait_checked()?;
            finite_output(&out, count)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn convolution(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
    ) -> Result<Vec<f32>, GpuError> {
        self.convolution_typed(
            input,
            bias,
            ic,
            oc,
            kernel,
            stride,
            pad,
            dilation,
            transpose,
            Music3DType::F32,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn convolution_typed(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
        dtype: Music3DType,
    ) -> Result<Vec<f32>, GpuError> {
        self.convolution_batched_typed(
            input, bias, ic, oc, kernel, stride, pad, dilation, transpose, dtype, 1,
        )
    }
    /// [`Self::convolution_typed`] for one element of a batch of `batch`
    /// independent inputs that MLX would run as a single call. Each element's
    /// output depends only on its own input; `batch` changes only how MLX splits
    /// K (its split-K rule sees `batch * outlen` rows), which changes rounding.
    #[allow(clippy::too_many_arguments)]
    pub fn convolution_batched_typed(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
        dtype: Music3DType,
        batch: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.convolution_impl(
            input, bias, ic, oc, kernel, stride, pad, dilation, transpose, dtype, 1, false, batch,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn convolution_f32_grouped(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
        groups: usize,
    ) -> Result<Vec<f32>, GpuError> {
        if self.encoding != Music3Encoding::F32 {
            return Err(bad("Kokoro Metal requires verified F32 weights"));
        }
        self.convolution_impl(
            input,
            bias,
            ic,
            oc,
            kernel,
            stride,
            pad,
            dilation,
            transpose,
            Music3DType::F32,
            groups,
            true,
            1,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn conv_plan(
        &self,
        input_len: usize,
        bias_len: Option<usize>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
        dtype: Music3DType,
        groups: usize,
        kokoro: bool,
        batch: usize,
    ) -> Result<ConvPlan, GpuError> {
        if groups == 0 || ic % groups != 0 || oc % groups != 0 {
            return Err(bad("audio convolution groups do not divide channels"));
        }
        let expected = if transpose {
            vec![ic, oc / groups, kernel]
        } else {
            vec![oc, ic / groups, kernel]
        };
        if !matches!(
            self.encoding,
            Music3Encoding::F32 | Music3Encoding::F16 | Music3Encoding::Bf16
        ) || self.shape != expected
            || ic == 0
            || stride == 0
            || dilation == 0
            || (transpose && dilation != 1)
            || input_len == 0
            || input_len % ic != 0
            || bias_len.is_some_and(|b| b != oc)
        {
            return Err(bad("Music 3 convolution geometry mismatch"));
        }
        let len = input_len / ic;
        let padding = pad
            .checked_mul(2)
            .ok_or_else(|| bad("Music 3 padding overflows"))?;
        let reach = kernel
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| bad("Music 3 kernel reach overflows"))?;
        let outlen = if transpose {
            (len - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(kernel))
                .and_then(|n| n.checked_sub(padding))
        } else {
            len.checked_add(padding)
                .and_then(|n| n.checked_sub(reach))
                .map(|n| n / stride + 1)
        }
        .filter(|&n| n > 0)
        .ok_or_else(|| bad("Music 3 convolution collapsed or overflowed"))?;
        let count = product(&[oc, outlen])?;
        let mma = groups == 1 && (kokoro || dtype != Music3DType::F32);
        // MLX runs a stride-any, non-transposed single-group convolution with
        // 16-aligned channels through its implicit-GEMM kernel, whose K order
        // visits the taps inside each 16-channel chunk. Match that order.
        let implicit_order =
            !kokoro && mma && !transpose && ic % 16 == 0 && (oc <= 16 || oc % 16 == 0);
        let depth = kokoro && transpose && groups == ic && ic == oc;
        // A transposed convolution is an input-dilated conv, which MLX runs as an
        // unfold followed by `steel_matmul(M = output positions, N = oc,
        // K = taps * ic)`: the same split-K rule as the dense matmul. K is
        // tap-major, as ours already is.
        let conv_split = if mma && !kokoro && transpose && groups == 1 {
            let name = self.state.device_name();
            mlx_splitk_partitions(&name, outlen * batch.max(1), oc, kernel * ic).unwrap_or(1)
        } else {
            1
        };
        let p = bytes(&params(&[
            ic,
            oc,
            kernel,
            stride,
            pad,
            dilation,
            transpose as usize,
            len,
            outlen,
            bias_len.is_some() as usize,
            dtype as usize,
            self.encoding.parameters().0 as usize,
            groups,
            (kokoro || implicit_order) as usize,
            conv_split,
        ])?);
        // Taps of a transposed conv that miss the input are exact zero blocks, so
        // a single-partition stride > 1 conv with 8-aligned channels runs only
        // the taps each output phase can see (see `music3_convt_phase`).
        let phase = mma
            && !kokoro
            && transpose
            && groups == 1
            && conv_split == 1
            && stride > 1
            && ic % 8 == 0;
        let kernel_name = if depth {
            "audio_depthwise_transpose"
        } else if groups != 1 {
            "audio_conv_grouped"
        } else if phase {
            "music3_convt_phase_32x32"
        } else if mma {
            "music3_conv_tiled_32x32"
        } else {
            "music3_conv"
        };
        Ok(ConvPlan {
            source: if kokoro { KOKORO_SOURCE } else { source(dtype) },
            kernel: kernel_name,
            params: p,
            groups: if depth {
                (outlen.div_ceil(8) * oc) as u64
            } else if phase {
                (stride * outlen.div_ceil(stride).div_ceil(32) * oc.div_ceil(32)) as u64
            } else if mma {
                (outlen.div_ceil(32) * oc.div_ceil(32)) as u64
            } else {
                count as u64
            },
            threads: if depth { 32 } else { 128 },
            count,
        })
    }
    /// Append one planned convolution to `pass`. `x` is `(buffer, byte offset)`.
    fn encode_conv(
        &self,
        c: &mut MetalContext,
        pass: &PassEncoder,
        plan: &ConvPlan,
        x: (&MetalBuffer, u64),
        bias: &MetalBuffer,
        out: &MetalBuffer,
    ) -> Result<(), GpuError> {
        let pipeline = c.pipeline(
            plan.source,
            plan.kernel,
            &crate::rms_norm::unused_function_constants(),
            b"",
        )?;
        pass.encode_threadgroups(
            &pipeline,
            &[
                (&self.bytes, 0, 0),
                (x.0, 1, x.1),
                (bias, 2, 0),
                (out, 3, 0),
            ],
            &[(&plan.params, 4)],
            plan.groups,
            plan.threads,
        );
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn convolution_impl(
        &self,
        input: &[f32],
        bias: Option<&[f32]>,
        ic: usize,
        oc: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        transpose: bool,
        dtype: Music3DType,
        groups: usize,
        kokoro: bool,
        batch: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let plan = self.conv_plan(
            input.len(),
            bias.map(<[f32]>::len),
            ic,
            oc,
            kernel,
            stride,
            pad,
            dilation,
            transpose,
            dtype,
            groups,
            kokoro,
            batch,
        )?;
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let x = c.new_buffer_with_data(input);
            let b = c.new_buffer_with_data(bias.unwrap_or(&[0.0]));
            let out = c.new_output_buffer((plan.count * 4) as u64);
            let pass = c.begin_pass();
            self.encode_conv(&mut c, &pass, &plan, (&x, 0), &b, &out)?;
            pass.commit_and_wait_checked()?;
            finite_output(&out, plan.count)
        })
    }
    /// One threadgroup owns recurrence state; no host round-trip per timestep.
    pub fn lstm_recurrence(
        &self,
        projection: &[f32],
        hidden: usize,
        backward: bool,
    ) -> Result<Vec<f32>, GpuError> {
        if hidden == 0
            || hidden > 512
            || self.encoding != Music3Encoding::F32
            || self.shape != [4 * hidden, hidden]
            || projection.is_empty()
            || projection.len() % (4 * hidden) != 0
        {
            return Err(bad("audio LSTM geometry mismatch"));
        }
        let seq = projection.len() / (4 * hidden);
        let count = product(&[seq, hidden])?;
        let p = bytes(&params(&[seq, hidden, backward as usize])?);
        autorelease_pool(|| {
            let mut c = self.state.context.borrow_mut();
            let pipeline = c.pipeline(
                KOKORO_SOURCE,
                "audio_lstm_recurrence",
                &crate::rms_norm::unused_function_constants(),
                b"",
            )?;
            let x = c.new_buffer_with_data(projection);
            let out = c.new_output_buffer((count * 4) as u64);
            let pass = c.begin_pass();
            pass.encode_threadgroups(
                &pipeline,
                &[(&self.bytes, 0, 0), (&x, 1, 0), (&out, 2, 0)],
                &[(&p, 3)],
                1,
                hidden.next_power_of_two().max(32) as u64,
            );
            pass.commit_and_wait_checked()?;
            finite_output(&out, count)
        })
    }
}
