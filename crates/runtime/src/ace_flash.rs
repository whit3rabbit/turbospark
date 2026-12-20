//! ACE Music V1 Flash on Metal: where the transformer and audio decoder of
//! `audio::music::ace_flash` run when they do not run on the host.
//!
//! Projections and attention go through `gpu::Music3Device` in float32
//! (bf16 checkpoint weights stay bf16 on the device); the gated-delta
//! recurrence and the decoder's convolutions have their own kernels in
//! `gpu::AceFlashDevice`. Norms, rotary embeddings and gates stay on the
//! host. The language model that writes the music tokens is
//! `crate::ace_flash_lm`. No runner joins them yet: only
//! `tests/ace_flash_song.rs` does.

use std::rc::Rc;

use audio::backend::{
    AttentionShape, ComputeBackend, ConvShape, DType, DeviceWeight, WeightData, WeightEncoding,
};
use audio::music::ace_flash::decoder::{Block, ConvStack, Kernel2d, SpectrumStack};
use audio::music::ace_flash::tower::{GatedDelta, Scan};
use audio::music::ace_flash::{Decoder, DecoderConfig, Placement};
use audio::{Result as AudioResult, SpeechError};
use gpu::{
    AceFlashBlock, AceFlashDecoder, AceFlashDevice, AceFlashKernel, Music3DType, Music3Device,
    Music3Encoding, Music3Weight,
};
use model_io::safetensors::SafetensorsFile;

fn refuse(why: impl std::fmt::Display) -> SpeechError {
    SpeechError::Unsupported {
        why: format!("ACE Music Flash on Metal: {why}"),
    }
}

/// Dense BF16 projections on the Steel GEMM (about 3.7x the tiled kernel
/// at the DiT's shapes), and F32 attention as two Steel GEMMs and a row
/// softmax instead of the per-query kernel. `TURBOSPARK_ACE_FLASH_STEEL=0`
/// restores both; read once.
fn steel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TURBOSPARK_ACE_FLASH_STEEL").map_or(true, |v| v != "0"))
}

struct Projections {
    device: Music3Device,
}
struct Matrix(Music3Weight);

impl ComputeBackend for Projections {
    fn load_weight(&self, data: WeightData<'_>) -> AudioResult<Rc<dyn DeviceWeight>> {
        let encoding = match data.encoding {
            WeightEncoding::Bf16 => Music3Encoding::Bf16,
            WeightEncoding::F16 => Music3Encoding::F16,
            WeightEncoding::F32 => Music3Encoding::F32,
            other => return Err(refuse(format!("only dense weights load, not {other:?}"))),
        };
        if data.dtype != DType::F32 {
            return Err(refuse("weights compute in F32"));
        }
        let w = self
            .device
            .load_weight(data.shape, data.bytes, encoding, &[], &[], &[])
            .map_err(refuse)?;
        let w = match (data.tiled_f32, steel()) {
            (true, true) => w.tiled_for_f32().steel_for_f32(),
            (true, false) => w.tiled_for_f32(),
            _ => w,
        };
        Ok(Rc::new(Matrix(w)))
    }

    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s: AttentionShape,
        d: DType,
    ) -> AudioResult<Vec<f32>> {
        if d != DType::F32 || s.kv_time_major || s.offset != 0 {
            return Err(refuse("attention is F32 over a whole sequence"));
        }
        // The GEMM form needs one batch and a head dimension in steps of 16.
        if steel() && s.batch == 1 && s.dim % 16 == 0 {
            return self
                .device
                .attention_gemm_f32(
                    q, k, v, s.queries, s.keys, s.heads, s.kv_heads, s.dim, s.causal,
                )
                .map_err(refuse);
        }
        self.device
            .attention_typed(
                q,
                k,
                v,
                s.batch,
                s.queries,
                s.keys,
                s.heads,
                s.kv_heads,
                s.dim,
                false,
                s.causal,
                0,
                Music3DType::F32,
            )
            .map_err(refuse)
    }
}

impl DeviceWeight for Matrix {
    fn linear(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input: usize,
        output: usize,
        d: DType,
    ) -> AudioResult<Vec<f32>> {
        if d != DType::F32 {
            return Err(refuse("projections are F32"));
        }
        self.0
            .linear_typed(x, bias, rows, input, output, Music3DType::F32)
            .map_err(refuse)
    }
    fn embedding(&self, _ids: &[i32], _width: usize) -> AudioResult<Vec<f32>> {
        Err(refuse("embeddings stay on the host"))
    }
    fn convolution(
        &self,
        _x: &[f32],
        _bias: Option<&[f32]>,
        _s: ConvShape,
        _d: DType,
    ) -> AudioResult<Vec<f32>> {
        Err(refuse("the decoder has its own convolutions"))
    }
}

struct Recurrence(AceFlashDevice);

impl GatedDelta for Recurrence {
    fn scan(&self, s: Scan<'_>) -> AudioResult<Vec<f32>> {
        self.0
            .gdn_scan(s.q, s.k, s.v, s.decay, s.beta, s.rows, s.heads, s.dim)
            .map_err(refuse)
    }
}

/// Places a tower on the default Metal device.
pub fn placement() -> AudioResult<Placement> {
    Ok(Placement {
        compute: Some(Rc::new(Projections {
            device: Music3Device::new().map_err(refuse)?,
        })),
        scan: Rc::new(Recurrence(AceFlashDevice::new().map_err(refuse)?)),
    })
}

/// The decoder's 2-D stack with resident weights and feature maps.
pub struct MetalStack(AceFlashDecoder);

impl MetalStack {
    pub fn new(stack: &ConvStack) -> AudioResult<Self> {
        let device = AceFlashDevice::new().map_err(refuse)?;
        let parts = |b: &Block| -> Vec<(Kernel2d, [(usize, usize); 2])> {
            let (st, sf) = b.stride;
            let phases = (0..st * sf).map(|i| (i / sf, i % sf));
            let split = phases.map(|phase| {
                let (kernel, low) = b.up.phase(b.stride, phase);
                (kernel, [low, phase])
            });
            split.collect()
        };
        let pre = parts(&stack.pre);
        let stream: Vec<_> = stack.stream.iter().map(parts).collect();
        let blocks = stack.stream.iter().zip(&stream);
        device
            .decoder(
                block(&stack.pre, &pre),
                blocks.map(|(b, phases)| block(b, phases)).collect(),
                plain(&stack.output, (3, 3)),
                &stack.output_bias,
            )
            .map(Self)
            .map_err(refuse)
    }
}

/// An ordinary convolution with `low` zeros before each axis.
fn plain(k: &Kernel2d, low: (usize, usize)) -> AceFlashKernel<'_> {
    AceFlashKernel {
        weight: &k.weight,
        output: k.output,
        input: k.input,
        taps: k.taps,
        low,
        stride: (1, 1),
        phase: (0, 0),
    }
}

fn block<'a>(b: &'a Block, phases: &'a [(Kernel2d, [(usize, usize); 2])]) -> AceFlashBlock<'a> {
    let phases = phases.iter().map(|(kernel, [low, phase])| AceFlashKernel {
        stride: b.stride,
        phase: *phase,
        ..plain(kernel, *low)
    });
    AceFlashBlock {
        alpha: &b.act.alpha,
        inverse_beta: &b.act.inverse_beta,
        conv: plain(&b.conv, (1, 1)),
        conv_bias: &b.conv_bias,
        phases: phases.collect(),
        projection: AceFlashKernel {
            weight: &b.projection.weight,
            output: b.projection.output,
            input: b.projection.input,
            taps: (1, 1),
            low: (0, 0),
            stride: (1, 1),
            phase: (0, 0),
        },
        projection_bias: &b.shortcut_bias,
    }
}

impl SpectrumStack for MetalStack {
    fn spectrum(&self, x: Vec<f32>, frames: usize) -> AudioResult<Vec<f32>> {
        self.0.run(&x, frames).map_err(refuse)
    }
}

/// Loads an audio decoder whose 2-D stack runs on the default Metal device.
pub fn load_decoder(config: DecoderConfig, file: &SafetensorsFile) -> AudioResult<Decoder> {
    Decoder::load_with(config, file, |stack| Ok(Box::new(MetalStack::new(&stack)?)))
}
