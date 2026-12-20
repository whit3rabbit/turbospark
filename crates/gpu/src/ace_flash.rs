//! Host side of `shaders/ace_flash.metal`: the gated-delta recurrence of
//! ACE Music V1 Flash's transformer, and its audio decoder's convolution
//! stack with every feature map resident on the device.
//!
//! The CPU reference is `turbospark-audio`'s `music::ace_flash`;
//! `crates/runtime/tests/ace_flash_metal.rs` holds both to the same arrays.

use std::cell::RefCell;

use crate::bytes::read_f32_buffer;
use crate::context::{autorelease_pool, GpuError, MetalContext, PassEncoder};
use crate::MetalBuffer;

pub(crate) static SOURCE: &str = include_str!("shaders/ace_flash.metal");

/// Head dimensions and tile sizes fixed by the shader.
const SCAN_DIM: usize = 256;
const TILE: usize = 32;

fn bad(why: impl Into<String>) -> GpuError {
    GpuError::InvalidInput(format!("ace_flash: {}", why.into()))
}

/// A checked element count.
fn count(dims: &[usize]) -> Result<usize, GpuError> {
    let total = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    total
        .filter(|&n| n > 0 && n <= 1 << 33)
        .ok_or_else(|| bad(format!("shape {dims:?} is empty or too large")))
}

fn words(values: &[usize]) -> Result<Vec<u8>, GpuError> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let v = u32::try_from(v).map_err(|_| bad("a dimension exceeds 32 bits"))?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// A kernel `[output, taps.0, taps.1, input]` and how it lands in its output
/// map. An ordinary convolution has stride `(1, 1)` and phase `(0, 0)`; each
/// phase of a transposed one is its own entry.
#[derive(Clone, Copy, Debug)]
pub struct AceFlashKernel<'a> {
    pub weight: &'a [f32],
    pub output: usize,
    pub input: usize,
    pub taps: (usize, usize),
    /// Zeros before the first row and bin.
    pub low: (usize, usize),
    pub stride: (usize, usize),
    pub phase: (usize, usize),
}

/// One residual upsampling block.
pub struct AceFlashBlock<'a> {
    /// Per frequency bin, used before and after `conv`.
    pub alpha: &'a [f32],
    pub inverse_beta: &'a [f32],
    pub conv: AceFlashKernel<'a>,
    pub conv_bias: &'a [f32],
    /// Every phase of the transposed convolution.
    pub phases: Vec<AceFlashKernel<'a>>,
    /// A 1x1 kernel, and its bias with the transposed convolution's.
    pub projection: AceFlashKernel<'a>,
    pub projection_bias: &'a [f32],
}

struct Conv {
    weight: MetalBuffer,
    input: usize,
    output: usize,
    taps: (usize, usize),
    low: (usize, usize),
    stride: (usize, usize),
    phase: (usize, usize),
}

struct Block {
    alpha: MetalBuffer,
    inverse_beta: MetalBuffer,
    bins: usize,
    conv: Conv,
    conv_bias: MetalBuffer,
    phases: Vec<Conv>,
    projection: Conv,
    projection_bias: MetalBuffer,
}

/// A feature map `[time, bins, channels]` on the device.
struct Map {
    data: MetalBuffer,
    time: usize,
    bins: usize,
    channels: usize,
}

enum Add<'a> {
    Bias(&'a MetalBuffer),
    Shortcut(&'a MetalBuffer),
}

/// The Flash kernels on one Metal device.
pub struct AceFlashDevice {
    context: RefCell<MetalContext>,
}

impl AceFlashDevice {
    pub fn new() -> Result<Self, GpuError> {
        Ok(Self {
            context: RefCell::new(MetalContext::new()?),
        })
    }

    /// The recurrence from a zero state: `q`, `k`, `v` are `[rows, heads,
    /// dim]`, `decay` and `beta` `[rows, heads]`. Returns `[rows, heads,
    /// dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay: &[f32],
        beta: &[f32],
        rows: usize,
        heads: usize,
        dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let total = count(&[rows, heads, dim])?;
        if dim > SCAN_DIM
            || u32::try_from(total).is_err()
            || [q, k, v].iter().any(|x| x.len() != total)
            || [decay, beta].iter().any(|x| x.len() != rows * heads)
        {
            return Err(bad("recurrence shapes do not fit"));
        }
        let p = words(&[rows, heads, dim])?;
        autorelease_pool(|| {
            let mut context = self.context.borrow_mut();
            let pipeline = pipeline(&mut context, "ace_flash_gdn_scan")?;
            // The state layout assumes the 32 lanes every Apple GPU has.
            if pipeline.thread_execution_width() != 32 {
                return Err(bad("the recurrence needs 32-lane SIMD groups"));
            }
            let inputs = [q, k, v, decay, beta].map(|x| context.new_buffer_with_data(x));
            let y = context.new_output_buffer((total * 4) as u64);
            let pass = context.begin_pass();
            let mut buffers: Vec<_> = inputs.iter().zip(0u64..).map(|(b, i)| (b, i, 0)).collect();
            buffers.push((&y, 5, 0));
            pass.encode_threadgroups(
                &pipeline,
                &buffers,
                &[(&p, 6)],
                ((heads * dim) as u64).div_ceil(8),
                256,
            );
            pass.commit_and_wait_checked()?;
            finite(&y, total)
        })
    }

    /// Uploads a decoder's blocks. `pre` runs once; the others run once per
    /// half of its output channels.
    pub fn decoder(
        self,
        pre: AceFlashBlock<'_>,
        stream: Vec<AceFlashBlock<'_>>,
        output: AceFlashKernel<'_>,
        output_bias: &[f32],
    ) -> Result<AceFlashDecoder, GpuError> {
        let context = self.context.borrow();
        let pre = load_block(&context, &pre)?;
        let stream: Vec<_> = stream
            .iter()
            .map(|b| load_block(&context, b))
            .collect::<Result<_, _>>()?;
        let output = load_conv(&context, &output, output_bias.len())?;
        // Every stage must take exactly what the one before it makes.
        let (mut bins, mut channels) = after(&pre);
        if channels % 2 != 0 {
            return Err(bad("the shared block needs an even channel count"));
        }
        channels /= 2;
        for block in &stream {
            if (block.bins, block.conv.input) != (bins, channels) {
                return Err(bad("decoder blocks do not chain"));
            }
            (bins, channels) = after(block);
        }
        if output.input != channels {
            return Err(bad("the output convolution does not chain"));
        }
        let output_bias = context.new_buffer_with_data(output_bias);
        drop(context);
        Ok(AceFlashDecoder {
            device: self,
            pre,
            stream,
            output,
            output_bias,
        })
    }
}

/// Bins and channels a block makes.
fn after(block: &Block) -> (usize, usize) {
    let stride = block.phases[0].stride;
    (block.bins * stride.1, block.conv.output)
}

fn pipeline(
    context: &mut MetalContext,
    name: &'static str,
) -> Result<metal::ComputePipelineState, GpuError> {
    let constants = crate::rms_norm::unused_function_constants();
    context.pipeline(SOURCE, name, &constants, b"")
}

fn finite(buffer: &MetalBuffer, count: usize) -> Result<Vec<f32>, GpuError> {
    let values = read_f32_buffer(buffer, count);
    if values.iter().any(|v| !v.is_finite()) {
        return Err(bad("the device produced non-finite values"));
    }
    Ok(values)
}

fn load_conv(
    context: &MetalContext,
    k: &AceFlashKernel<'_>,
    bias: usize,
) -> Result<Conv, GpuError> {
    let total = count(&[k.output, k.taps.0, k.taps.1, k.input])?;
    if k.weight.len() != total || bias != k.output {
        return Err(bad("a kernel does not match its shape"));
    }
    if k.low.0 >= k.taps.0
        || k.low.1 >= k.taps.1
        || k.phase.0 >= k.stride.0
        || k.phase.1 >= k.stride.1
    {
        return Err(bad("a kernel's padding or phase is out of range"));
    }
    Ok(Conv {
        weight: context.new_buffer_with_data(k.weight),
        input: k.input,
        output: k.output,
        taps: k.taps,
        low: k.low,
        stride: k.stride,
        phase: k.phase,
    })
}

fn load_block(context: &MetalContext, b: &AceFlashBlock<'_>) -> Result<Block, GpuError> {
    let channels = b.conv.output;
    let phases: Vec<_> = b
        .phases
        .iter()
        .map(|k| load_conv(context, k, channels))
        .collect::<Result<_, _>>()?;
    let stride = phases.first().ok_or_else(|| bad("a block has no phases"))?;
    let stride = stride.stride;
    // The phases have to cover every output position exactly once.
    let mut seen = vec![false; stride.0 * stride.1];
    for c in &phases {
        if c.stride != stride || c.input != channels {
            return Err(bad("a block's phases disagree"));
        }
        seen[c.phase.0 * stride.1 + c.phase.1] = true;
    }
    if phases.len() != seen.len() || seen.contains(&false) {
        return Err(bad("a block's phases leave gaps"));
    }
    let conv = load_conv(context, &b.conv, b.conv_bias.len())?;
    let projection = load_conv(context, &b.projection, b.projection_bias.len())?;
    if b.alpha.is_empty()
        || b.alpha.len() != b.inverse_beta.len()
        || (projection.input, projection.output) != (conv.input, conv.output)
        || conv.stride != (1, 1)
        || projection.stride != (1, 1)
    {
        return Err(bad("a block's parts disagree"));
    }
    Ok(Block {
        alpha: context.new_buffer_with_data(b.alpha),
        inverse_beta: context.new_buffer_with_data(b.inverse_beta),
        bins: b.alpha.len(),
        conv,
        conv_bias: context.new_buffer_with_data(b.conv_bias),
        phases,
        projection,
        projection_bias: context.new_buffer_with_data(b.projection_bias),
    })
}

/// A Flash audio decoder's 2-D stack with resident weights.
pub struct AceFlashDecoder {
    device: AceFlashDevice,
    pre: Block,
    stream: Vec<Block>,
    output: Conv,
    output_bias: MetalBuffer,
}

impl AceFlashDecoder {
    /// `x [frames, bins, channels]` to the left then right output maps.
    /// The sides run one after the other, which halves the peak memory.
    pub fn run(&self, x: &[f32], frames: usize) -> Result<Vec<f32>, GpuError> {
        let context = &mut *self.device.context.borrow_mut();
        let (bins, channels) = (self.pre.bins, self.pre.conv.input);
        if x.len() != count(&[frames, bins, channels])? {
            return Err(bad("decoder input does not match its frame count"));
        }
        let x = Map {
            data: context.new_buffer_with_data(x),
            time: frames,
            bins,
            channels,
        };
        let shared = self.pre.run(context, x)?;
        let mut out = Vec::new();
        for side in 0..2 {
            let mut x = half(context, &shared, side)?;
            for block in &self.stream {
                x = block.run(context, x)?;
            }
            out.extend(autorelease_pool(|| {
                let pass = context.begin_pass();
                let bias = Add::Bias(&self.output_bias);
                let y = self.output.map(context, &x)?;
                self.output.encode(context, &pass, &x, bias, &y)?;
                pass.commit_and_wait_checked()?;
                finite(&y.data, y.time * y.bins * y.channels)
            })?);
        }
        Ok(out)
    }
}

/// Channel half `side` of a map.
fn half(context: &mut MetalContext, x: &Map, side: usize) -> Result<Map, GpuError> {
    let (cells, width) = (x.time * x.bins, x.channels / 2);
    let y = Map {
        data: context.new_output_buffer((cells * width * 4) as u64),
        time: x.time,
        bins: x.bins,
        channels: width,
    };
    autorelease_pool(|| {
        let pipeline = pipeline(context, "ace_flash_split")?;
        let p = words(&[width, side])?;
        let pass = context.begin_pass();
        pass.encode_threads_3d(
            &pipeline,
            &[(&x.data, 0, 0), (&y.data, 1, 0)],
            &[(&p, 2)],
            (width as u64, cells as u64, 1),
            (width.min(256) as u64, 1, 1),
        );
        pass.commit_and_wait_checked()
    })?;
    Ok(y)
}

impl Conv {
    /// The map this kernel (with its sibling phases) writes.
    fn map(&self, context: &MetalContext, x: &Map) -> Result<Map, GpuError> {
        let (time, bins) = (x.time * self.stride.0, x.bins * self.stride.1);
        let size = count(&[time, bins, self.output])?;
        Ok(Map {
            data: context.new_output_buffer((size * 4) as u64),
            time,
            bins,
            channels: self.output,
        })
    }

    fn encode(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        x: &Map,
        add: Add<'_>,
        y: &Map,
    ) -> Result<(), GpuError> {
        let pipeline = pipeline(context, "ace_flash_conv2d")?;
        let (add, shortcut) = match add {
            Add::Bias(b) => (b, 0),
            Add::Shortcut(b) => (b, 1),
        };
        let p = words(&[
            x.time,
            x.bins,
            self.input,
            self.output,
            self.taps.0,
            self.taps.1,
            self.low.0,
            self.low.1,
            self.stride.0,
            self.stride.1,
            self.phase.0,
            self.phase.1,
            shortcut,
        ])?;
        pass.encode_threadgroups_3d(
            &pipeline,
            &[
                (&x.data, 0, 0),
                (&self.weight, 1, 0),
                (add, 2, 0),
                (&y.data, 3, 0),
            ],
            &[(&p, 4)],
            (
                self.output.div_ceil(TILE) as u64,
                x.bins.div_ceil(TILE) as u64,
                x.time as u64,
            ),
            (128, 1, 1),
        );
        Ok(())
    }
}

impl Block {
    /// Snake on `x` in place.
    fn activate(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        x: &Map,
    ) -> Result<(), GpuError> {
        let pipeline = pipeline(context, "ace_flash_snake")?;
        // A `uint3` constant occupies 16 bytes.
        let p = words(&[x.time, x.bins, x.channels, 0])?;
        pass.encode_threads_3d(
            &pipeline,
            &[
                (&x.data, 0, 0),
                (&self.alpha, 1, 0),
                (&self.inverse_beta, 2, 0),
            ],
            &[(&p, 3)],
            (x.channels as u64, x.bins as u64, x.time as u64),
            (x.channels.min(256) as u64, 1, 1),
        );
        Ok(())
    }

    /// Consumes `x`: its buffer is free once this block's work is done.
    fn run(&self, context: &mut MetalContext, x: Map) -> Result<Map, GpuError> {
        autorelease_pool(|| {
            let shortcut = self.projection.map(context, &x)?;
            let middle = self.conv.map(context, &x)?;
            let pass = context.begin_pass();
            let bias = Add::Bias(&self.projection_bias);
            self.projection
                .encode(context, &pass, &x, bias, &shortcut)?;
            self.activate(context, &pass, &x)?;
            let bias = Add::Bias(&self.conv_bias);
            self.conv.encode(context, &pass, &x, bias, &middle)?;
            self.activate(context, &pass, &middle)?;
            let y = self.phases[0].map(context, &middle)?;
            for phase in &self.phases {
                let add = Add::Shortcut(&shortcut.data);
                phase.encode(context, &pass, &middle, add, &y)?;
            }
            pass.commit_and_wait_checked()?;
            Ok(y)
        })
    }
}
