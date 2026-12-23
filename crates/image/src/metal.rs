//! Native Metal backend for bounded-size Z-Image-Turbo generation.
//!
//! The backend owns one queue and maps only the component currently being
//! executed. Packed tensor rows stay in their verified `tensors.bin` mapping;
//! the image shaders decode FP32, BF16, and the image-specific interleaved
//! legacy INT4 and MLX affine representations at the point of use. There is
//! no CPU fallback in this type. The opt-in parity and resource gates remain separate from this
//! device implementation because no source checkpoint is copied into tests.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::{atomic::Ordering, Arc},
};

use tokenizer::MfTokenizer;

use crate::conditioning::{frame_prompt, tokenize_prompt};
use crate::install::ImageManifest;
use crate::metal_ops::{self, Component, StreamMetrics};
use crate::patchify::{
    create_coordinate_grid, patchify_image, unpatchify, DEFAULT_F_PATCH_SIZE, DEFAULT_PATCH_SIZE,
    LATENT_CHANNELS, SEQ_MULTI_OF,
};
use crate::pipeline::{
    padded_image_ids, timestep_embedding, Z_IMAGE_CAP_DIM, Z_IMAGE_DIM, Z_IMAGE_FFN_DIM,
    Z_IMAGE_HEADS, Z_IMAGE_HEAD_DIM, Z_IMAGE_TIME_DIM,
};
use crate::rope::RopeEmbedder;
use crate::runtime::{
    CancellationToken, ImageBackend, ImageMemoryPlan, ImageRequest, ImageWorkTracker,
};
use crate::scheduler::FlowMatchEulerScheduler;

use super::text_encoder::{EXTRACT_LAYER_COUNT, HEAD_DIM, HIDDEN_SIZE, NUM_KV_HEADS, NUM_Q_HEADS};

const TEXT_COMPONENT: &str = "components/text_encoder";
const TRANSFORMER_COMPONENT: &str = "components/transformer";
const VAE_COMPONENT: &str = "components/vae_decoder";
const IMAGE_CANCELLED: &str = "image generation cancelled";
const ROPE_THETA: f32 = 1_000_000.0;
const TRANSFORMER_EPS: f32 = 1e-5;
const VAE_SPATIAL_DIVISOR: usize = 8;
const FIRST_STEP_MAIN_TRACE_BLOCKS: [usize; 7] = [0, 15, 16, 20, 24, 28, 29];

fn max_stream_block_span(store: &crate::packed::PackedTensorStore) -> Result<u64, String> {
    let mut prefixes = BTreeSet::new();
    for name in store.tensor_names() {
        let parts: Vec<&str> = name.split('.').collect();
        let prefix_len = if parts.starts_with(&["model", "layers"]) {
            (parts.len() >= 3).then_some(3)
        } else if parts.starts_with(&["layers"])
            || parts.starts_with(&["noise_refiner"])
            || parts.starts_with(&["context_refiner"])
        {
            (parts.len() >= 2).then_some(2)
        } else if parts.starts_with(&["decoder", "mid_block", "resnets"])
            || parts.starts_with(&["decoder", "mid_block", "attentions"])
        {
            (parts.len() >= 4).then_some(4)
        } else if parts.starts_with(&["decoder", "up_blocks"]) {
            if parts.get(3) == Some(&"resnets") {
                (parts.len() >= 5).then_some(5)
            } else if parts.get(3) == Some(&"upsamplers") {
                (parts.len() >= 6).then_some(6)
            } else {
                None
            }
        } else if parts.starts_with(&["all_x_embedder"])
            || parts.starts_with(&["cap_embedder"])
            || parts.starts_with(&["t_embedder"])
            || parts.starts_with(&["all_final_layer"])
            || parts.starts_with(&["decoder", "conv_in"])
            || parts.starts_with(&["decoder", "conv_norm_out"])
            || parts.starts_with(&["decoder", "conv_out"])
        {
            (parts.len() >= 2).then_some(2)
        } else {
            None
        };
        if let Some(prefix_len) = prefix_len {
            prefixes.insert(parts[..prefix_len].join("."));
        }
    }
    prefixes
        .iter()
        .filter_map(|prefix| store.prefix_span(prefix).map(|(_, end)| (prefix, end)))
        .map(|(prefix, end)| {
            let (start, _) = store
                .prefix_span(prefix)
                .expect("prefix span was present in the preceding filter");
            end.checked_sub(start)
                .ok_or_else(|| format!("image prefix {prefix} range underflows"))
        })
        .try_fold(0u64, |largest, span| Ok(largest.max(span?)))
}

/// Selects whether packed component weights remain resident or are loaded
/// through the bounded synchronous two-slot streamer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageResidency {
    Resident,
    Streamed,
}

/// Synchronous streamed-weight counters, kept separate from process-wide
/// `phys_footprint` because the driver may retain released Metal capacity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageStreamMetrics {
    pub peak_slot_bytes: u64,
    pub read_count: u64,
    pub read_bytes: u64,
    pub slot_reuse_waits: u64,
}

/// A bounded diagnostic boundary in the first packed denoising step.
///
/// These values are read only when the opt-in trace API is used. Normal image
/// generation keeps the existing asynchronous path and does not copy them
/// back to the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFirstStepBoundary {
    Patchification,
    NoiseRefiner,
    MainTransformerBlock(usize),
    MainTransformer,
    Velocity,
    SchedulerLatent,
}

/// CPU copies of the first packed denoising step's stage boundaries.
///
/// The fields intentionally use flat row-major storage matching the existing
/// fixture readers. The trace is diagnostic evidence, not a production data
/// path, so it is kept behind the explicit `denoise_first_step_trace` call.
#[derive(Debug)]
pub struct ImageFirstStepTrace {
    pub conditioning: Vec<f32>,
    pub patchification: Vec<f32>,
    pub noise_refiner: Vec<f32>,
    pub main_transformer: Vec<f32>,
    pub main_transformer_checkpoints: Vec<(usize, Vec<f32>)>,
    pub velocity: Vec<f32>,
    pub scheduler_latent: Vec<f32>,
}

/// Operation-level snapshots for one isolated main-transformer block.
///
/// This is intentionally a diagnostic API. It accepts a captured block input
/// so the experiment does not rerun the preceding denoising recurrence.
#[derive(Debug)]
pub struct ImageIntraBlockTrace {
    pub block: usize,
    pub round_bf16: bool,
    pub operations: Vec<(String, Vec<f32>)>,
}

/// Diagnostic knobs for one native denoise pass.
///
/// Production generation uses native seeded noise and reads nothing back.
/// The packed parity gates seed the captured reference noise, and the
/// first-step trace observes the stage boundaries.
type BoundaryObserver<'a> = &'a mut dyn FnMut(ImageFirstStepBoundary, &[f32]);

struct IntraBlockProbe<'a> {
    round_bf16: bool,
    observe: &'a mut dyn FnMut(&str, &[f32]),
}

impl IntraBlockProbe<'_> {
    fn capture(
        &mut self,
        context: &mut metal_ops::ImageGpu,
        tensor: metal_ops::GpuTensor,
        label: &str,
    ) -> Result<metal_ops::GpuTensor, String> {
        let tensor = if self.round_bf16 {
            metal_ops::round_bf16(context, &tensor)?
        } else {
            tensor
        };
        let values = metal_ops::read(context, &tensor)?;
        (self.observe)(label, &values);
        Ok(tensor)
    }
}

struct DenoiseOptions<'a> {
    initial_noise: Option<&'a [f32]>,
    /// The scheduler step the supplied latent is the input of. 0 for every
    /// rollout; only [`MetalImageBackend::denoise_one_step`] starts later.
    start_step: usize,
    stop_after_first_step: bool,
    on_step: &'a mut dyn FnMut(usize, &[f32]),
    trace: Option<BoundaryObserver<'a>>,
}

/// Native Metal implementation of [`ImageBackend`].
///
/// `open` verifies the complete image receipt before creating a resident
/// mapping. Each stage then opens and drops its own packed payload, keeping
/// the lifetime contract explicit instead of retaining all three heavy
/// components for the duration of a request.
pub struct MetalImageBackend {
    context: metal_ops::ImageGpu,
    root: PathBuf,
    tokenizer: MfTokenizer,
    manifest: ImageManifest,
    residency: ImageResidency,
    stream_metrics: Arc<StreamMetrics>,
    work: ImageWorkTracker,
}

impl std::fmt::Debug for MetalImageBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalImageBackend")
            .field("root", &self.root)
            .field("model_id", &self.manifest.source)
            .finish_non_exhaustive()
    }
}

impl MetalImageBackend {
    /// Open and verify a packed image install on a Metal-capable macOS host.
    pub fn open(root: &Path) -> Result<Self, String> {
        Self::open_with_residency(root, ImageResidency::Resident)
    }

    /// Open and verify an install with an explicit component residency mode.
    pub fn open_with_residency(root: &Path, residency: ImageResidency) -> Result<Self, String> {
        let context = metal_ops::ImageGpu::new().map_err(|e| {
            format!(
                "native image generation requires a Metal device: {e}; use the explicit reference backend for diagnostics"
            )
        })?;
        let manifest = ImageManifest::load(root)?;
        manifest.validate()?;
        manifest.verify_files(root)?;
        let tokenizer = crate::conditioning::load_tokenizer(&root.join("components/tokenizer"))
            .map_err(|e| format!("failed to load image tokenizer: {e}"))?;
        let stream_metrics = Arc::new(StreamMetrics::default());
        Ok(Self {
            context,
            root: root.to_path_buf(),
            tokenizer,
            manifest,
            residency,
            stream_metrics,
            work: ImageWorkTracker::default(),
        })
    }

    /// Number of Metal allocations made by this backend, for the IG2 memory
    /// oracle. Resident mapped payloads are intentionally not counted as
    /// copied buffers by `MetalContext`.
    pub fn buffer_allocation_count(&self) -> u64 {
        self.context.buffer_allocation_count()
    }

    /// Return the exact capacity and synchronous payload-read counters for
    /// this backend's streamed components. Zeroes are expected in resident
    /// mode. This does not reinterpret driver-retained capacity as scratch.
    pub fn stream_metrics(&self) -> ImageStreamMetrics {
        ImageStreamMetrics {
            peak_slot_bytes: self.stream_metrics.peak_slot_bytes.load(Ordering::Relaxed),
            read_count: self.stream_metrics.read_count.load(Ordering::Relaxed),
            read_bytes: self.stream_metrics.read_bytes.load(Ordering::Relaxed),
            slot_reuse_waits: self.stream_metrics.slot_reuse_waits.load(Ordering::Relaxed),
        }
    }

    /// Build the bounded image memory plan from the verified packed indexes.
    /// The plan is a component/request lower bound, not a claim about total
    /// machine RAM or driver-retained capacity.
    pub fn memory_plan(&self) -> Result<ImageMemoryPlan, String> {
        let component_roots = [TEXT_COMPONENT, TRANSFORMER_COMPONENT, VAE_COMPONENT];
        let mut component_weights = 0u64;
        let mut largest_block = 0u64;
        for relative in component_roots {
            let store = crate::packed::PackedTensorStore::open(&self.root.join(relative))?;
            component_weights = component_weights
                .checked_add(store.payload_bytes()?)
                .ok_or_else(|| "image component weight bytes overflow".to_string())?;
            largest_block = largest_block.max(max_stream_block_span(&store)?);
        }
        let streamed_component_weights = largest_block
            .checked_mul(2)
            .ok_or_else(|| "image streamed slot bytes overflow".to_string())?;
        let conditioning = (crate::install::IMAGE_PROMPT_MAX_TOKENS as u64)
            .checked_mul(Z_IMAGE_CAP_DIM as u64)
            .and_then(|bytes| bytes.checked_mul(4))
            .ok_or_else(|| "image conditioning bytes overflow".to_string())?;
        let latent_values = (LATENT_CHANNELS * 128 * 128) as u64;
        let latents = latent_values
            .checked_mul(3)
            .and_then(|bytes| bytes.checked_mul(4))
            .ok_or_else(|| "image latent bytes overflow".to_string())?;
        let transformer_activation = (4096u64 + 512)
            .checked_mul(Z_IMAGE_DIM as u64)
            .and_then(|values| values.checked_mul(4))
            .ok_or_else(|| "image activation bytes overflow".to_string())?;
        let vae_activation = 512u64 * 256 * 256 * 4;
        let activations = transformer_activation.max(vae_activation).saturating_mul(4);
        let block_workspace = transformer_activation.max(vae_activation).saturating_mul(2);
        Ok(ImageMemoryPlan {
            component_weights,
            streamed_component_weights,
            conditioning,
            latents,
            activations,
            scratch: 0,
            staging: largest_block,
            in_flight_gpu: block_workspace,
            allocator_retention: 0,
            largest_block,
            block_workspace,
        })
    }

    fn component(&self, relative: &str) -> Result<Component, String> {
        Component::open_with_metrics(
            &self.context,
            &self.root.join(relative),
            self.residency == ImageResidency::Streamed,
            Some(Arc::clone(&self.stream_metrics)),
            self.work.clone(),
        )
    }

    fn cancelled(cancellation: &CancellationToken) -> Result<(), String> {
        if cancellation.is_cancelled() {
            Err(IMAGE_CANCELLED.to_string())
        } else {
            Ok(())
        }
    }

    fn freqs(&self, rows: usize) -> metal::Buffer {
        let values = metal_ops::frequencies(rows, HEAD_DIM, ROPE_THETA);
        self.context.new_buffer_with_data(&values)
    }

    fn cis_freqs(&self, ids: &[[i32; 3]]) -> Result<metal::Buffer, String> {
        let pairs = RopeEmbedder::default().embed_ids(ids)?;
        let values: Vec<f32> = pairs
            .into_iter()
            .flat_map(|(cos, sin)| [cos, sin])
            .collect();
        Ok(self.context.new_buffer_with_data(&values))
    }

    fn text_weight(
        component: &Component,
        name: &str,
        shape: &[usize],
    ) -> Result<metal_ops::WeightRef, String> {
        component.weight(name, shape)
    }

    fn text_layer(
        &mut self,
        component: &Component,
        x: metal_ops::GpuTensor,
        layer: usize,
        seq_len: usize,
        freqs: &metal::Buffer,
    ) -> Result<metal_ops::GpuTensor, String> {
        let prefix = format!("model.layers.{layer}");
        component.load_prefix(&self.context, &prefix)?;
        let input_norm = Self::text_weight(
            component,
            &format!("{prefix}.input_layernorm.weight"),
            &[HIDDEN_SIZE],
        )?;
        let q_proj = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.q_proj.weight"),
            &[NUM_Q_HEADS * HEAD_DIM, HIDDEN_SIZE],
        )?;
        let k_proj = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.k_proj.weight"),
            &[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE],
        )?;
        let v_proj = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.v_proj.weight"),
            &[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE],
        )?;
        let q_norm = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.q_norm.weight"),
            &[HEAD_DIM],
        )?;
        let k_norm = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.k_norm.weight"),
            &[HEAD_DIM],
        )?;
        let o_proj = Self::text_weight(
            component,
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM],
        )?;
        let post_norm = Self::text_weight(
            component,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[HIDDEN_SIZE],
        )?;
        let gate_proj = Self::text_weight(
            component,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[crate::text_encoder::INTERMEDIATE_SIZE, HIDDEN_SIZE],
        )?;
        let up_proj = Self::text_weight(
            component,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[crate::text_encoder::INTERMEDIATE_SIZE, HIDDEN_SIZE],
        )?;
        let down_proj = Self::text_weight(
            component,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[HIDDEN_SIZE, crate::text_encoder::INTERMEDIATE_SIZE],
        )?;

        let normed = metal_ops::rms_norm(
            &mut self.context,
            component,
            input_norm,
            &x,
            seq_len,
            HIDDEN_SIZE,
            crate::text_encoder::RMS_NORM_EPS,
        )?;
        let q = metal_ops::linear(
            &mut self.context,
            component,
            q_proj,
            None,
            &normed,
            seq_len,
            HIDDEN_SIZE,
            NUM_Q_HEADS * HEAD_DIM,
        )?;
        let k = metal_ops::linear(
            &mut self.context,
            component,
            k_proj,
            None,
            &normed,
            seq_len,
            HIDDEN_SIZE,
            NUM_KV_HEADS * HEAD_DIM,
        )?;
        let v = metal_ops::linear(
            &mut self.context,
            component,
            v_proj,
            None,
            &normed,
            seq_len,
            HIDDEN_SIZE,
            NUM_KV_HEADS * HEAD_DIM,
        )?;
        let q = metal_ops::rope(
            &mut self.context,
            component,
            q_norm,
            &q,
            freqs,
            seq_len,
            NUM_Q_HEADS,
            HEAD_DIM,
            crate::text_encoder::RMS_NORM_EPS,
        )?;
        let k = metal_ops::rope(
            &mut self.context,
            component,
            k_norm,
            &k,
            freqs,
            seq_len,
            NUM_KV_HEADS,
            HEAD_DIM,
            crate::text_encoder::RMS_NORM_EPS,
        )?;
        let attention = metal_ops::attention(
            &mut self.context,
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            true,
        )?;
        let attention = metal_ops::linear(
            &mut self.context,
            component,
            o_proj,
            None,
            &attention,
            seq_len,
            NUM_Q_HEADS * HEAD_DIM,
            HIDDEN_SIZE,
        )?;
        let x = metal_ops::add(&mut self.context, &x, &attention)?;
        let post = metal_ops::rms_norm(
            &mut self.context,
            component,
            post_norm,
            &x,
            seq_len,
            HIDDEN_SIZE,
            crate::text_encoder::RMS_NORM_EPS,
        )?;
        let gate = metal_ops::linear(
            &mut self.context,
            component,
            gate_proj,
            None,
            &post,
            seq_len,
            HIDDEN_SIZE,
            crate::text_encoder::INTERMEDIATE_SIZE,
        )?;
        let up = metal_ops::linear(
            &mut self.context,
            component,
            up_proj,
            None,
            &post,
            seq_len,
            HIDDEN_SIZE,
            crate::text_encoder::INTERMEDIATE_SIZE,
        )?;
        let activation = metal_ops::silu_mul(&mut self.context, &gate, &up)?;
        let down = metal_ops::linear(
            &mut self.context,
            component,
            down_proj,
            None,
            &activation,
            seq_len,
            crate::text_encoder::INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
        )?;
        let output = metal_ops::add(&mut self.context, &x, &down)?;
        component.wait_for_latest();
        Ok(output)
    }

    fn time_embedding(
        &mut self,
        component: &Component,
        scaled_timestep: f32,
    ) -> Result<metal_ops::GpuTensor, String> {
        let frequencies = timestep_embedding(scaled_timestep, Z_IMAGE_TIME_DIM);
        let input = metal_ops::upload(&self.context, &frequencies);
        component.load_prefix(&self.context, "t_embedder.mlp.0")?;
        let first_weight =
            component.weight("t_embedder.mlp.0.weight", &[1024, Z_IMAGE_TIME_DIM])?;
        let first_bias = component.weight("t_embedder.mlp.0.bias", &[1024])?;
        let first = metal_ops::linear(
            &mut self.context,
            component,
            first_weight,
            Some(first_bias),
            &input,
            1,
            Z_IMAGE_TIME_DIM,
            1024,
        )?;
        let first_values = metal_ops::read(&self.context, &first)?
            .into_iter()
            .map(crate::transformer::silu)
            .collect::<Vec<_>>();
        let activated = metal_ops::upload(&self.context, &first_values);
        component.load_prefix(&self.context, "t_embedder.mlp.2")?;
        let second_weight =
            component.weight("t_embedder.mlp.2.weight", &[Z_IMAGE_TIME_DIM, 1024])?;
        let second_bias = component.weight("t_embedder.mlp.2.bias", &[Z_IMAGE_TIME_DIM])?;
        metal_ops::linear(
            &mut self.context,
            component,
            second_weight,
            Some(second_bias),
            &activated,
            1,
            1024,
            Z_IMAGE_TIME_DIM,
        )
    }

    fn modulation(
        &mut self,
        component: &Component,
        prefix: &str,
        timestep: &metal_ops::GpuTensor,
    ) -> Result<
        (
            metal_ops::GpuTensor,
            metal_ops::GpuTensor,
            metal_ops::GpuTensor,
            metal_ops::GpuTensor,
        ),
        String,
    > {
        let weight = component.weight(
            &format!("{prefix}.adaLN_modulation.0.weight"),
            &[4 * Z_IMAGE_DIM, Z_IMAGE_TIME_DIM],
        )?;
        let bias = component.weight(
            &format!("{prefix}.adaLN_modulation.0.bias"),
            &[4 * Z_IMAGE_DIM],
        )?;
        let raw = metal_ops::linear(
            &mut self.context,
            component,
            weight,
            Some(bias),
            timestep,
            1,
            Z_IMAGE_TIME_DIM,
            4 * Z_IMAGE_DIM,
        )?;
        let values = metal_ops::read(&self.context, &raw)?;
        let scale_msa = metal_ops::upload(&self.context, &values[..Z_IMAGE_DIM]);
        let gate_msa = metal_ops::upload(
            &self.context,
            &values[Z_IMAGE_DIM..2 * Z_IMAGE_DIM]
                .iter()
                .map(|value| value.tanh())
                .collect::<Vec<_>>(),
        );
        let scale_mlp = metal_ops::upload(&self.context, &values[2 * Z_IMAGE_DIM..3 * Z_IMAGE_DIM]);
        let gate_mlp = metal_ops::upload(
            &self.context,
            &values[3 * Z_IMAGE_DIM..]
                .iter()
                .map(|value| value.tanh())
                .collect::<Vec<_>>(),
        );
        Ok((scale_msa, gate_msa, scale_mlp, gate_mlp))
    }

    #[allow(clippy::too_many_arguments)]
    fn transformer_block(
        &mut self,
        component: &Component,
        mut x: metal_ops::GpuTensor,
        prefix: &str,
        rows: usize,
        freqs: &metal::Buffer,
        timestep: Option<&metal_ops::GpuTensor>,
        mut intra_probe: Option<&mut IntraBlockProbe<'_>>,
    ) -> Result<metal_ops::GpuTensor, String> {
        component.load_prefix(&self.context, prefix)?;
        if let Some(probe) = intra_probe.as_deref_mut() {
            x = probe.capture(&mut self.context, x, "input")?;
        }
        let modulation = match timestep {
            Some(timestep) => Some(self.modulation(component, prefix, timestep)?),
            None => None,
        };
        let modulation = match modulation {
            Some((scale_msa, gate_msa, scale_mlp, gate_mlp)) => {
                if let Some(probe) = intra_probe.as_deref_mut() {
                    Some((
                        probe.capture(&mut self.context, scale_msa, "modulation.scale_msa")?,
                        probe.capture(&mut self.context, gate_msa, "modulation.gate_msa")?,
                        probe.capture(&mut self.context, scale_mlp, "modulation.scale_mlp")?,
                        probe.capture(&mut self.context, gate_mlp, "modulation.gate_mlp")?,
                    ))
                } else {
                    Some((scale_msa, gate_msa, scale_mlp, gate_mlp))
                }
            }
            None => None,
        };
        let weight =
            |suffix: &str, shape: &[usize]| component.weight(&format!("{prefix}.{suffix}"), shape);
        let attention_norm1 = weight("attention_norm1.weight", &[Z_IMAGE_DIM])?;
        let to_q = weight("attention.to_q.weight", &[Z_IMAGE_DIM, Z_IMAGE_DIM])?;
        let to_k = weight("attention.to_k.weight", &[Z_IMAGE_DIM, Z_IMAGE_DIM])?;
        let to_v = weight("attention.to_v.weight", &[Z_IMAGE_DIM, Z_IMAGE_DIM])?;
        let norm_q = weight("attention.norm_q.weight", &[Z_IMAGE_HEAD_DIM])?;
        let norm_k = weight("attention.norm_k.weight", &[Z_IMAGE_HEAD_DIM])?;
        let to_out = weight("attention.to_out.0.weight", &[Z_IMAGE_DIM, Z_IMAGE_DIM])?;
        let attention_norm2 = weight("attention_norm2.weight", &[Z_IMAGE_DIM])?;
        let ffn_norm1 = weight("ffn_norm1.weight", &[Z_IMAGE_DIM])?;
        let w1 = weight("feed_forward.w1.weight", &[Z_IMAGE_FFN_DIM, Z_IMAGE_DIM])?;
        let w2 = weight("feed_forward.w2.weight", &[Z_IMAGE_DIM, Z_IMAGE_FFN_DIM])?;
        let w3 = weight("feed_forward.w3.weight", &[Z_IMAGE_FFN_DIM, Z_IMAGE_DIM])?;
        let ffn_norm2 = weight("ffn_norm2.weight", &[Z_IMAGE_DIM])?;

        let normalized = metal_ops::rms_norm(
            &mut self.context,
            component,
            attention_norm1,
            &x,
            rows,
            Z_IMAGE_DIM,
            TRANSFORMER_EPS,
        )?;
        let normalized = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, normalized, "attention.rms_norm")?
        } else {
            normalized
        };
        let normalized = match &modulation {
            Some((scale, _, _, _)) => {
                metal_ops::scale_rows(&mut self.context, &normalized, scale, rows, Z_IMAGE_DIM)?
            }
            None => normalized,
        };
        let normalized = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, normalized, "attention.modulation")?
        } else {
            normalized
        };
        let q = metal_ops::linear(
            &mut self.context,
            component,
            to_q,
            None,
            &normalized,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_DIM,
        )?;
        let q = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, q, "attention.q_projection")?
        } else {
            q
        };
        let k = metal_ops::linear(
            &mut self.context,
            component,
            to_k,
            None,
            &normalized,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_DIM,
        )?;
        let k = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, k, "attention.k_projection")?
        } else {
            k
        };
        let v = metal_ops::linear(
            &mut self.context,
            component,
            to_v,
            None,
            &normalized,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_DIM,
        )?;
        let v = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, v, "attention.v_projection")?
        } else {
            v
        };
        let q = metal_ops::adjacent_rope(
            &mut self.context,
            component,
            norm_q,
            &q,
            freqs,
            rows,
            Z_IMAGE_HEADS,
            Z_IMAGE_HEAD_DIM,
            TRANSFORMER_EPS,
        )?;
        let q = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, q, "attention.q_rope")?
        } else {
            q
        };
        let k = metal_ops::adjacent_rope(
            &mut self.context,
            component,
            norm_k,
            &k,
            freqs,
            rows,
            Z_IMAGE_HEADS,
            Z_IMAGE_HEAD_DIM,
            TRANSFORMER_EPS,
        )?;
        let k = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, k, "attention.k_rope")?
        } else {
            k
        };
        let attention = metal_ops::attention(
            &mut self.context,
            &q,
            &k,
            &v,
            rows,
            rows,
            Z_IMAGE_HEADS,
            Z_IMAGE_HEADS,
            Z_IMAGE_HEAD_DIM,
            false,
        )?;
        let attention = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, attention, "attention.output")?
        } else {
            attention
        };
        let projected = metal_ops::linear(
            &mut self.context,
            component,
            to_out,
            None,
            &attention,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_DIM,
        )?;
        let projected = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, projected, "attention.output_projection")?
        } else {
            projected
        };
        let projected = metal_ops::rms_norm(
            &mut self.context,
            component,
            attention_norm2,
            &projected,
            rows,
            Z_IMAGE_DIM,
            TRANSFORMER_EPS,
        )?;
        let projected = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, projected, "attention.output_norm")?
        } else {
            projected
        };
        x = match &modulation {
            Some((_, gate, _, _)) => {
                metal_ops::gate_add(&mut self.context, &x, &projected, gate, rows, Z_IMAGE_DIM)?
            }
            None => metal_ops::add(&mut self.context, &x, &projected)?,
        };
        x = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, x, "attention.residual")?
        } else {
            x
        };

        let ffn_input = metal_ops::rms_norm(
            &mut self.context,
            component,
            ffn_norm1,
            &x,
            rows,
            Z_IMAGE_DIM,
            TRANSFORMER_EPS,
        )?;
        let ffn_input = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, ffn_input, "ffn.input_norm")?
        } else {
            ffn_input
        };
        let ffn_input = match &modulation {
            Some((_, _, scale, _)) => {
                metal_ops::scale_rows(&mut self.context, &ffn_input, scale, rows, Z_IMAGE_DIM)?
            }
            None => ffn_input,
        };
        let ffn_input = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, ffn_input, "ffn.modulation")?
        } else {
            ffn_input
        };
        let left = metal_ops::linear(
            &mut self.context,
            component,
            w1,
            None,
            &ffn_input,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_FFN_DIM,
        )?;
        let left = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, left, "ffn.w1")?
        } else {
            left
        };
        let right = metal_ops::linear(
            &mut self.context,
            component,
            w3,
            None,
            &ffn_input,
            rows,
            Z_IMAGE_DIM,
            Z_IMAGE_FFN_DIM,
        )?;
        let right = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, right, "ffn.w3")?
        } else {
            right
        };
        let activation = metal_ops::silu_mul(&mut self.context, &left, &right)?;
        let activation = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, activation, "ffn.silu_mul")?
        } else {
            activation
        };
        let ffn_output = metal_ops::linear(
            &mut self.context,
            component,
            w2,
            None,
            &activation,
            rows,
            Z_IMAGE_FFN_DIM,
            Z_IMAGE_DIM,
        )?;
        let ffn_output = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, ffn_output, "ffn.w2")?
        } else {
            ffn_output
        };
        let ffn_output = metal_ops::rms_norm(
            &mut self.context,
            component,
            ffn_norm2,
            &ffn_output,
            rows,
            Z_IMAGE_DIM,
            TRANSFORMER_EPS,
        )?;
        let ffn_output = if let Some(probe) = intra_probe.as_deref_mut() {
            probe.capture(&mut self.context, ffn_output, "ffn.output_norm")?
        } else {
            ffn_output
        };
        let output = match &modulation {
            Some((_, _, _, gate)) => {
                metal_ops::gate_add(&mut self.context, &x, &ffn_output, gate, rows, Z_IMAGE_DIM)
            }
            None => metal_ops::add(&mut self.context, &x, &ffn_output),
        }?;
        let output = if let Some(probe) = intra_probe {
            probe.capture(&mut self.context, output, "ffn.residual")?
        } else {
            output
        };
        // Bound resident command-buffer retention at the same seam where a
        // streamed block can be safely replaced. The next block remains
        // numerically identical, but cannot accumulate the whole denoise
        // pass's in-flight GPU work.
        component.wait_for_latest();
        Ok(output)
    }

    // These arguments mirror the VAE block's separate convolution, norm, and
    // spatial contracts; a config struct would make the kernel shapes less
    // visible at the call site.
    #[allow(clippy::too_many_arguments)]
    fn vae_resnet(
        &mut self,
        component: &Component,
        x: metal_ops::GpuTensor,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        height: usize,
        width: usize,
    ) -> Result<metal_ops::GpuTensor, String> {
        component.load_prefix(&self.context, prefix)?;
        let weight =
            |suffix: &str, shape: &[usize]| component.weight(&format!("{prefix}.{suffix}"), shape);
        let norm1_weight = weight("norm1.weight", &[in_channels])?;
        let norm1_bias = weight("norm1.bias", &[in_channels])?;
        let conv1_weight = weight("conv1.weight", &[out_channels, in_channels, 3, 3])?;
        let conv1_bias = weight("conv1.bias", &[out_channels])?;
        let norm2_weight = weight("norm2.weight", &[out_channels])?;
        let norm2_bias = weight("norm2.bias", &[out_channels])?;
        let conv2_weight = weight("conv2.weight", &[out_channels, out_channels, 3, 3])?;
        let conv2_bias = weight("conv2.bias", &[out_channels])?;
        let normalized = metal_ops::group_norm(
            &mut self.context,
            component,
            norm1_weight,
            norm1_bias,
            &x,
            in_channels,
            height,
            width,
            crate::vae::GROUP_NORM_GROUPS,
            crate::vae::GROUP_NORM_EPS,
        )?;
        let activated = metal_ops::silu(&mut self.context, component, &normalized)?;
        let conv1 = metal_ops::conv2d(
            &mut self.context,
            component,
            conv1_weight,
            Some(conv1_bias),
            &activated,
            in_channels,
            height,
            width,
            out_channels,
            3,
            1,
            1,
        )?;
        let normalized = metal_ops::group_norm(
            &mut self.context,
            component,
            norm2_weight,
            norm2_bias,
            &conv1,
            out_channels,
            height,
            width,
            crate::vae::GROUP_NORM_GROUPS,
            crate::vae::GROUP_NORM_EPS,
        )?;
        let activated = metal_ops::silu(&mut self.context, component, &normalized)?;
        let conv2 = metal_ops::conv2d(
            &mut self.context,
            component,
            conv2_weight,
            Some(conv2_bias),
            &activated,
            out_channels,
            height,
            width,
            out_channels,
            3,
            1,
            1,
        )?;
        let shortcut = if component
            .store
            .contains_tensor(&format!("{prefix}.conv_shortcut.weight"))
        {
            let shortcut_weight =
                weight("conv_shortcut.weight", &[out_channels, in_channels, 1, 1])?;
            let shortcut_bias = weight("conv_shortcut.bias", &[out_channels])?;
            metal_ops::conv2d(
                &mut self.context,
                component,
                shortcut_weight,
                Some(shortcut_bias),
                &x,
                in_channels,
                height,
                width,
                out_channels,
                1,
                1,
                0,
            )?
        } else {
            if in_channels != out_channels {
                return Err(format!(
                    "VAE resnet {prefix} needs a shortcut for {in_channels}->{out_channels}"
                ));
            }
            x
        };
        let output = metal_ops::add(&mut self.context, &shortcut, &conv2)?;
        component.wait_for_latest();
        Ok(output)
    }

    fn vae_attention(
        &mut self,
        component: &Component,
        x: metal_ops::GpuTensor,
        height: usize,
        width: usize,
    ) -> Result<metal_ops::GpuTensor, String> {
        let channels = 512;
        component.load_prefix(&self.context, "decoder.mid_block.attentions.0")?;
        let norm = metal_ops::group_norm(
            &mut self.context,
            component,
            component.weight(
                "decoder.mid_block.attentions.0.group_norm.weight",
                &[channels],
            )?,
            component.weight(
                "decoder.mid_block.attentions.0.group_norm.bias",
                &[channels],
            )?,
            &x,
            channels,
            height,
            width,
            crate::vae::GROUP_NORM_GROUPS,
            crate::vae::GROUP_NORM_EPS,
        )?;
        let projection =
            |name: &str| -> Result<(metal_ops::WeightRef, metal_ops::WeightRef), String> {
                Ok((
                    // The Diffusers attention projections are nn.Linear
                    // modules, so the packer records them as 2-D [out, in]
                    // tensors. The 1x1 conv kernel indexes a weight as
                    // oc * in_channels + ic, which is the same row-major
                    // layout, and the CPU reference applies the same bytes as
                    // a Linear.
                    component.weight(
                        &format!("decoder.mid_block.attentions.0.{name}.weight"),
                        &[channels, channels],
                    )?,
                    component.weight(
                        &format!("decoder.mid_block.attentions.0.{name}.bias"),
                        &[channels],
                    )?,
                ))
            };
        let (q_weight, q_bias) = projection("to_q")?;
        let (k_weight, k_bias) = projection("to_k")?;
        let (v_weight, v_bias) = projection("to_v")?;
        let q = metal_ops::conv2d(
            &mut self.context,
            component,
            q_weight,
            Some(q_bias),
            &norm,
            channels,
            height,
            width,
            channels,
            1,
            1,
            0,
        )?;
        let k = metal_ops::conv2d(
            &mut self.context,
            component,
            k_weight,
            Some(k_bias),
            &norm,
            channels,
            height,
            width,
            channels,
            1,
            1,
            0,
        )?;
        let v = metal_ops::conv2d(
            &mut self.context,
            component,
            v_weight,
            Some(v_bias),
            &norm,
            channels,
            height,
            width,
            channels,
            1,
            1,
            0,
        )?;
        let attended =
            metal_ops::vae_attention(&mut self.context, &q, &k, &v, channels, height, width)?;
        let out = metal_ops::conv2d(
            &mut self.context,
            component,
            component.weight(
                "decoder.mid_block.attentions.0.to_out.0.weight",
                &[channels, channels],
            )?,
            Some(component.weight("decoder.mid_block.attentions.0.to_out.0.bias", &[channels])?),
            &attended,
            channels,
            height,
            width,
            channels,
            1,
            1,
            0,
        )?;
        let output = metal_ops::add(&mut self.context, &x, &out)?;
        component.wait_for_latest();
        Ok(output)
    }

    /// Run native denoising from this backend's own seeded noise while
    /// retaining each scheduler output. The production `ImageBackend`
    /// call uses the same path with a no-op observer, so this cannot create a
    /// second implementation of the update order. Parity gates against the
    /// captured fixtures need [`MetalImageBackend::denoise_steps_from_noise`]
    /// instead.
    pub fn denoise_steps(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.denoise_steps_impl(conditioning, request, scheduler, cancellation, None)
    }

    /// Run native denoising from a caller-supplied initial latent while
    /// retaining each scheduler output. The packed quality envelope is a
    /// matched-noise bound against the captured reference rollout: this
    /// backend's native seeded noise is an independent realization and reads
    /// about sqrt(2) relative L2 against the captured `initial_noise` array
    /// before any weight is touched. Parity gates against those fixtures must
    /// pass the captured array here; production generation keeps
    /// [`MetalImageBackend::denoise_steps`].
    pub fn denoise_steps_from_noise(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
        initial_noise: &[f32],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.denoise_steps_impl(
            conditioning,
            request,
            scheduler,
            cancellation,
            Some(initial_noise),
        )
    }

    fn denoise_steps_impl(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
        initial_noise: Option<&[f32]>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if scheduler.timesteps.len() != request.scheduler_steps as usize
            || scheduler.sigmas.len() != request.scheduler_steps as usize + 1
        {
            return Err("native image scheduler shape does not match the request".to_string());
        }
        let mut steps = Vec::with_capacity(request.scheduler_steps as usize);
        let mut collect = |_: usize, latent: &[f32]| steps.push(latent.to_vec());
        self.denoise_impl(
            conditioning,
            request,
            scheduler,
            cancellation,
            DenoiseOptions {
                initial_noise,
                start_step: 0,
                stop_after_first_step: false,
                on_step: &mut collect,
                trace: None,
            },
            &mut |_, _| {},
        )?;
        Ok(steps)
    }

    /// Run exactly one scheduler step from a caller-supplied latent: the
    /// latent a reference rollout held BEFORE step `step`. For the lab's
    /// teacher-forced stage gate, where each step is compared on its own so a
    /// small error cannot hide inside a free-running rollout.
    pub fn denoise_one_step(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        step: usize,
        latent: &[f32],
        cancellation: &CancellationToken,
    ) -> Result<Vec<f32>, String> {
        if scheduler.timesteps.len() != request.scheduler_steps as usize
            || scheduler.sigmas.len() != request.scheduler_steps as usize + 1
        {
            return Err("native image scheduler shape does not match the request".to_string());
        }
        if step >= request.scheduler_steps as usize {
            return Err(format!(
                "step {step} is outside the {}-step schedule",
                request.scheduler_steps
            ));
        }
        let mut on_step = |_: usize, _: &[f32]| {};
        self.denoise_impl(
            conditioning,
            request,
            scheduler,
            cancellation,
            DenoiseOptions {
                initial_noise: Some(latent),
                start_step: step,
                stop_after_first_step: true,
                on_step: &mut on_step,
                trace: None,
            },
            &mut |_, _| {},
        )
    }

    /// Capture the first packed denoising step at the boundaries needed to
    /// localize a rollout divergence. This reads back only one step and never
    /// changes the production `ImageBackend` path.
    ///
    /// `initial_noise` seeds the rollout from a caller-supplied latent. The
    /// frozen reference fixtures were captured from the reference pipeline's
    /// own noise, and this backend's native seeded noise is an independent
    /// realization, so a like-for-like boundary comparison must pass the
    /// captured `initial_noise` array. `None` keeps the native seeded noise.
    pub fn denoise_first_step_trace(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
        initial_noise: Option<&[f32]>,
    ) -> Result<ImageFirstStepTrace, String> {
        if scheduler.timesteps.len() != request.scheduler_steps as usize
            || scheduler.sigmas.len() != request.scheduler_steps as usize + 1
        {
            return Err("native image scheduler shape does not match the request".to_string());
        }
        let mut trace = ImageFirstStepTrace {
            conditioning: conditioning.to_vec(),
            patchification: Vec::new(),
            noise_refiner: Vec::new(),
            main_transformer: Vec::new(),
            main_transformer_checkpoints: Vec::new(),
            velocity: Vec::new(),
            scheduler_latent: Vec::new(),
        };
        let mut observe = |boundary: ImageFirstStepBoundary, values: &[f32]| match boundary {
            ImageFirstStepBoundary::Patchification => trace.patchification = values.to_vec(),
            ImageFirstStepBoundary::NoiseRefiner => trace.noise_refiner = values.to_vec(),
            ImageFirstStepBoundary::MainTransformerBlock(index) => {
                trace
                    .main_transformer_checkpoints
                    .push((index, values.to_vec()));
            }
            ImageFirstStepBoundary::MainTransformer => trace.main_transformer = values.to_vec(),
            ImageFirstStepBoundary::Velocity => trace.velocity = values.to_vec(),
            ImageFirstStepBoundary::SchedulerLatent => trace.scheduler_latent = values.to_vec(),
        };
        let mut on_step = |_: usize, _: &[f32]| {};
        self.denoise_impl(
            conditioning,
            request,
            scheduler,
            cancellation,
            DenoiseOptions {
                initial_noise,
                start_step: 0,
                stop_after_first_step: true,
                on_step: &mut on_step,
                trace: Some(&mut observe),
            },
            &mut |_, _| {},
        )?;
        if trace.patchification.is_empty()
            || trace.noise_refiner.is_empty()
            || trace.main_transformer.is_empty()
            || trace.main_transformer_checkpoints.len() != FIRST_STEP_MAIN_TRACE_BLOCKS.len()
            || trace.velocity.is_empty()
            || trace.scheduler_latent.is_empty()
        {
            return Err("native first-step trace did not observe every boundary".to_string());
        }
        Ok(trace)
    }

    /// Run one captured 1024x1024 main-transformer block with labeled
    /// operation snapshots.
    ///
    /// `input` and `timestep` are the captured block input and AdaLN input,
    /// respectively. When `round_bf16` is true, each labeled output is
    /// materialized through BF16 round-to-nearest-even before the next native
    /// operation. This is a bounded precision experiment, not a production
    /// setting or a quality gate.
    pub fn intra_block_trace(
        &mut self,
        block: usize,
        input: &[f32],
        timestep: &[f32],
        round_bf16: bool,
    ) -> Result<ImageIntraBlockTrace, String> {
        const IMAGE_TOKENS: usize = 4096;
        if block >= 30 {
            return Err(format!("main-transformer block {block} is outside 0..30"));
        }
        if input.len() != (IMAGE_TOKENS + 32) * Z_IMAGE_DIM {
            return Err("intra-block input must be the padded 1024x1024 main sequence".to_string());
        }
        if timestep.len() != Z_IMAGE_TIME_DIM {
            return Err(format!(
                "intra-block timestep has {}, expected {Z_IMAGE_TIME_DIM} values",
                timestep.len()
            ));
        }
        self.context.begin_stage();
        let rows = input.len() / Z_IMAGE_DIM;
        let cap_padded_len = rows - IMAGE_TOKENS;
        let image_ids = create_coordinate_grid((1, 64, 64), (cap_padded_len + 1, 0, 0));
        let caption_ids = create_coordinate_grid((cap_padded_len, 1, 1), (1, 0, 0));
        let mut unified_ids = image_ids;
        unified_ids.extend_from_slice(&caption_ids);
        let freqs = self.cis_freqs(&unified_ids)?;
        let component = self.component(TRANSFORMER_COMPONENT)?;
        let mut operations = Vec::new();
        let mut observe = |label: &str, values: &[f32]| {
            operations.push((label.to_string(), values.to_vec()));
        };
        let mut probe = IntraBlockProbe {
            round_bf16,
            observe: &mut observe,
        };
        let timestep = metal_ops::upload(&self.context, timestep);
        let _output = self.transformer_block(
            &component,
            metal_ops::upload(&self.context, input),
            &format!("layers.{block}"),
            rows,
            &freqs,
            Some(&timestep),
            Some(&mut probe),
        )?;
        if operations.is_empty() {
            return Err("intra-block trace did not observe any operation".to_string());
        }
        Ok(ImageIntraBlockTrace {
            block,
            round_bf16,
            operations,
        })
    }

    fn final_velocity(
        &mut self,
        component: &Component,
        unified: &metal_ops::GpuTensor,
        image_padded_len: usize,
        image_len: usize,
        token_size: (usize, usize, usize),
        timestep: &metal_ops::GpuTensor,
    ) -> Result<metal_ops::GpuTensor, String> {
        component.load_prefix(&self.context, "all_final_layer.2-1")?;
        let values = metal_ops::read(&self.context, unified)?;
        let image = metal_ops::upload(&self.context, &values[..image_padded_len * Z_IMAGE_DIM]);
        let timestep_values = metal_ops::read(&self.context, timestep)?
            .into_iter()
            .map(crate::transformer::silu)
            .collect::<Vec<_>>();
        let timestep_values = metal_ops::upload(&self.context, &timestep_values);
        let final_scale = metal_ops::linear(
            &mut self.context,
            component,
            component.weight(
                "all_final_layer.2-1.adaLN_modulation.1.weight",
                &[Z_IMAGE_DIM, Z_IMAGE_TIME_DIM],
            )?,
            Some(component.weight(
                "all_final_layer.2-1.adaLN_modulation.1.bias",
                &[Z_IMAGE_DIM],
            )?),
            &timestep_values,
            1,
            Z_IMAGE_TIME_DIM,
            Z_IMAGE_DIM,
        )?;
        let mut scale_values = metal_ops::read(&self.context, &final_scale)?;
        for value in &mut scale_values {
            *value += 1.0;
        }
        let final_scale = metal_ops::upload(&self.context, &scale_values);
        let normalized = metal_ops::layer_norm(
            &mut self.context,
            &image,
            &final_scale,
            image_padded_len,
            Z_IMAGE_DIM,
            1e-6,
        )?;
        let projected = metal_ops::linear(
            &mut self.context,
            component,
            component.weight("all_final_layer.2-1.linear.weight", &[64, Z_IMAGE_DIM])?,
            Some(component.weight("all_final_layer.2-1.linear.bias", &[64])?),
            &normalized,
            image_padded_len,
            Z_IMAGE_DIM,
            64,
        )?;
        let projected = metal_ops::read(&self.context, &projected)?;
        let mut output = unpatchify(
            &projected[..image_len * 64],
            token_size.0,
            token_size.1,
            token_size.2,
            DEFAULT_F_PATCH_SIZE,
            DEFAULT_PATCH_SIZE,
            LATENT_CHANNELS,
        )?;
        for value in &mut output {
            *value = -*value;
        }
        Ok(metal_ops::upload(&self.context, &output))
    }
}

impl ImageBackend for MetalImageBackend {
    fn encode_conditioning(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        cancellation: &CancellationToken,
        progress: &mut dyn FnMut(u32, u32),
    ) -> Result<Vec<f32>, String> {
        Self::cancelled(cancellation)?;
        let framed = frame_prompt(prompt, &self.tokenizer)
            .map_err(|e| format!("failed to frame image prompt: {e}"))?;
        let (padded_ids, mask) = tokenize_prompt(&framed, &self.tokenizer, max_tokens);
        // A hostile tokenizer.json can emit negative or oversized ids; `as u32`
        // would alias them onto other rows, so refuse instead.
        let ids: Vec<u32> = padded_ids
            .into_iter()
            .zip(mask)
            .filter(|&(_, active)| active != 0)
            .map(|(id, _)| {
                u32::try_from(id).map_err(|_| format!("image prompt token id {id} out of range"))
            })
            .collect::<Result<_, _>>()?;
        if ids.is_empty() {
            return Err("image prompt produced no active tokens".to_string());
        }
        let seq_len = ids.len();
        self.context.begin_stage();
        let component = self.component(TEXT_COMPONENT)?;
        let embedding_shape = component
            .store
            .shape("model.embed_tokens.weight")
            .ok_or_else(|| "image text encoder is missing model.embed_tokens.weight".to_string())?
            .to_vec();
        if embedding_shape.len() != 2 || embedding_shape[1] != HIDDEN_SIZE {
            return Err(format!(
                "image embedding has shape {embedding_shape:?}, expected [vocab, {HIDDEN_SIZE}]"
            ));
        }
        let mut x = if component.is_streamed() {
            let mut values = Vec::with_capacity(ids.len() * HIDDEN_SIZE);
            for &id in &ids {
                values.extend_from_slice(
                    &component
                        .store
                        .load_row("model.embed_tokens.weight", id as usize)?,
                );
            }
            metal_ops::upload(&self.context, &values)
        } else {
            let embedding =
                Self::text_weight(&component, "model.embed_tokens.weight", &embedding_shape)?;
            metal_ops::lookup(
                &mut self.context,
                &component,
                embedding,
                &ids,
                embedding_shape[0],
                HIDDEN_SIZE,
            )?
        };
        let freqs = self.freqs(seq_len);
        let total = EXTRACT_LAYER_COUNT as u32;
        for layer in 0..EXTRACT_LAYER_COUNT {
            Self::cancelled(cancellation)?;
            x = self.text_layer(&component, x, layer, seq_len, &freqs)?;
            progress((layer + 1) as u32, total);
        }
        Self::cancelled(cancellation)?;
        metal_ops::read(&self.context, &x)
    }

    fn denoise(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
        progress: &mut dyn FnMut(u32, u32),
    ) -> Result<Vec<f32>, String> {
        // Same guard as denoise_steps_impl: denoise_impl indexes timesteps and
        // sigmas by request.scheduler_steps, so a mismatched direct trait call
        // would panic instead of returning an error.
        if scheduler.timesteps.len() != request.scheduler_steps as usize
            || scheduler.sigmas.len() != request.scheduler_steps as usize + 1
        {
            return Err("native image scheduler shape does not match the request".to_string());
        }
        let mut step_observer = |_: usize, _: &[f32]| {};
        self.denoise_impl(
            conditioning,
            request,
            scheduler,
            cancellation,
            DenoiseOptions {
                initial_noise: None,
                start_step: 0,
                stop_after_first_step: false,
                on_step: &mut step_observer,
                trace: None,
            },
            progress,
        )
    }

    fn decode(
        &mut self,
        latents: &[f32],
        width: u32,
        height: u32,
        cancellation: &CancellationToken,
        progress: &mut dyn FnMut(u32, u32),
    ) -> Result<Vec<f32>, String> {
        self.decode_impl(latents, width, height, cancellation, progress)
    }

    fn wait_for_idle(&mut self) {
        self.work.wait_for_idle();
    }
}

impl MetalImageBackend {
    fn denoise_impl(
        &mut self,
        conditioning: &[f32],
        request: &ImageRequest,
        scheduler: &FlowMatchEulerScheduler,
        cancellation: &CancellationToken,
        mut options: DenoiseOptions<'_>,
        progress: &mut dyn FnMut(u32, u32),
    ) -> Result<Vec<f32>, String> {
        if conditioning.is_empty() || conditioning.len() % Z_IMAGE_CAP_DIM != 0 {
            return Err("image conditioning is not a nonzero whole-token sequence".to_string());
        }
        self.context.begin_stage();
        let component = self.component(TRANSFORMER_COMPONENT)?;
        let cap_len = conditioning.len() / Z_IMAGE_CAP_DIM;
        let cap_padded_len = round_up(cap_len, SEQ_MULTI_OF)?;
        let latent_height = request.height as usize / VAE_SPATIAL_DIVISOR;
        let latent_width = request.width as usize / VAE_SPATIAL_DIVISOR;
        let latent_count = LATENT_CHANNELS * latent_height * latent_width;
        let mut latent = match options.initial_noise {
            Some(noise) => {
                if noise.len() != latent_count {
                    return Err(format!(
                        "supplied initial noise carries {} values, expected {latent_count}",
                        noise.len()
                    ));
                }
                noise.to_vec()
            }
            None => seeded_noise(request.seed, latent_count),
        };
        let (patches, _, token_size) = patchify_image(
            &latent,
            LATENT_CHANNELS,
            1,
            latent_height,
            latent_width,
            DEFAULT_PATCH_SIZE,
            DEFAULT_F_PATCH_SIZE,
        )?;
        if let Some(observer) = options.trace.as_deref_mut() {
            observer(ImageFirstStepBoundary::Patchification, &patches);
        }
        let image_len = token_size.0 * token_size.1 * token_size.2;
        let image_padded_len = round_up(image_len, SEQ_MULTI_OF)?;
        let image_patch_buffer = metal_ops::upload(&self.context, &patches);
        component.load_prefix(&self.context, "all_x_embedder.2-1")?;
        let image_embed_weight =
            component.weight("all_x_embedder.2-1.weight", &[Z_IMAGE_DIM, 64])?;
        let image_embed_bias = component.weight("all_x_embedder.2-1.bias", &[Z_IMAGE_DIM])?;
        let image_embed = metal_ops::linear(
            &mut self.context,
            &component,
            image_embed_weight,
            Some(image_embed_bias),
            &image_patch_buffer,
            image_len,
            64,
            Z_IMAGE_DIM,
        )?;
        let mut image_values = metal_ops::read(&self.context, &image_embed)?;
        if image_padded_len > image_len {
            let pad = component.store.load_tensor("x_pad_token")?;
            if pad.len() != Z_IMAGE_DIM {
                return Err("x_pad_token has an unexpected shape".to_string());
            }
            for _ in image_len..image_padded_len {
                image_values.extend_from_slice(&pad);
            }
        }
        let image = metal_ops::upload(&self.context, &image_values);

        let cap_input = metal_ops::upload(&self.context, conditioning);
        component.load_prefix(&self.context, "cap_embedder.0")?;
        let cap_norm = component.weight("cap_embedder.0.weight", &[Z_IMAGE_CAP_DIM])?;
        component.load_prefix(&self.context, "cap_embedder.1")?;
        let cap_weight =
            component.weight("cap_embedder.1.weight", &[Z_IMAGE_DIM, Z_IMAGE_CAP_DIM])?;
        let cap_bias = component.weight("cap_embedder.1.bias", &[Z_IMAGE_DIM])?;
        let cap_input = metal_ops::rms_norm(
            &mut self.context,
            &component,
            cap_norm,
            &cap_input,
            cap_len,
            Z_IMAGE_CAP_DIM,
            TRANSFORMER_EPS,
        )?;
        let caption_embed = metal_ops::linear(
            &mut self.context,
            &component,
            cap_weight,
            Some(cap_bias),
            &cap_input,
            cap_len,
            Z_IMAGE_CAP_DIM,
            Z_IMAGE_DIM,
        )?;
        let mut caption_values = metal_ops::read(&self.context, &caption_embed)?;
        if cap_padded_len > cap_len {
            let pad = component.store.load_tensor("cap_pad_token")?;
            if pad.len() != Z_IMAGE_DIM {
                return Err("cap_pad_token has an unexpected shape".to_string());
            }
            for _ in cap_len..cap_padded_len {
                caption_values.extend_from_slice(&pad);
            }
        }
        let caption = metal_ops::upload(&self.context, &caption_values);

        let (mut unified_ids, caption_ids) =
            position_ids(token_size, cap_padded_len, image_len, image_padded_len);
        let image_freqs = self.cis_freqs(&unified_ids)?;
        let caption_freqs = self.cis_freqs(&caption_ids)?;
        unified_ids.extend_from_slice(&caption_ids);
        let unified_freqs = self.cis_freqs(&unified_ids)?;

        let mut timestep = self.time_embedding(
            &component,
            scheduler.normalized_time(options.start_step) * 1000.0,
        )?;
        let mut image = image;
        for index in 0..2 {
            image = self.transformer_block(
                &component,
                image,
                &format!("noise_refiner.{index}"),
                image_padded_len,
                &image_freqs,
                Some(&timestep),
                None,
            )?;
        }
        if let Some(observer) = options.trace.as_deref_mut() {
            observer(
                ImageFirstStepBoundary::NoiseRefiner,
                &metal_ops::read(&self.context, &image)?,
            );
        }
        let mut caption = caption;
        for index in 0..2 {
            caption = self.transformer_block(
                &component,
                caption,
                &format!("context_refiner.{index}"),
                cap_padded_len,
                &caption_freqs,
                None,
                None,
            )?;
        }
        let image_values = metal_ops::read(&self.context, &image)?;
        // The context refiner has no timestep modulation and always starts
        // from the same caption embedding. Keep its output as the immutable
        // conditioning input for every denoising step instead of rebuilding
        // the two context-refiner blocks after each scheduler update.
        let refined_caption_values = metal_ops::read(&self.context, &caption)?;
        let mut unified_values =
            Vec::with_capacity((image_padded_len + cap_padded_len) * Z_IMAGE_DIM);
        unified_values.extend_from_slice(&image_values);
        unified_values.extend_from_slice(&refined_caption_values);
        let mut unified = metal_ops::upload(&self.context, &unified_values);
        for step in options.start_step..request.scheduler_steps as usize {
            Self::cancelled(cancellation)?;
            if step != options.start_step {
                // Each denoising step uses a new modulation embedding, while
                // image/caption embeddings and positional frequencies remain
                // stage-local immutable inputs.
                timestep =
                    self.time_embedding(&component, scheduler.normalized_time(step) * 1000.0)?;
            }
            for index in 0..30 {
                unified = self.transformer_block(
                    &component,
                    unified,
                    &format!("layers.{index}"),
                    image_padded_len + cap_padded_len,
                    &unified_freqs,
                    Some(&timestep),
                    None,
                )?;
                if step == 0 && FIRST_STEP_MAIN_TRACE_BLOCKS.contains(&index) {
                    if let Some(observer) = options.trace.as_deref_mut() {
                        let values = metal_ops::read(&self.context, &unified)?;
                        observer(ImageFirstStepBoundary::MainTransformerBlock(index), &values);
                        if index == 29 {
                            observer(ImageFirstStepBoundary::MainTransformer, &values);
                        }
                    }
                }
            }
            let velocity = self.final_velocity(
                &component,
                &unified,
                image_padded_len,
                image_len,
                token_size,
                &timestep,
            )?;
            if step == 0 {
                if let Some(observer) = options.trace.as_deref_mut() {
                    observer(
                        ImageFirstStepBoundary::Velocity,
                        &metal_ops::read(&self.context, &velocity)?,
                    );
                }
            }
            let sample = metal_ops::upload(&self.context, &latent);
            let next = metal_ops::scheduler_step(
                &mut self.context,
                &sample,
                &velocity,
                scheduler.sigmas[step + 1] - scheduler.sigmas[step],
            )?;
            latent = metal_ops::read(&self.context, &next)?;
            if step == 0 {
                if let Some(observer) = options.trace.as_deref_mut() {
                    observer(ImageFirstStepBoundary::SchedulerLatent, &latent);
                }
            }
            (options.on_step)(step, &latent);
            progress((step + 1) as u32, request.scheduler_steps);
            if options.stop_after_first_step {
                return Ok(latent);
            }
            if step + 1 < request.scheduler_steps as usize {
                let (next_patches, _, _) = patchify_image(
                    &latent,
                    LATENT_CHANNELS,
                    1,
                    latent_height,
                    latent_width,
                    DEFAULT_PATCH_SIZE,
                    DEFAULT_F_PATCH_SIZE,
                )?;
                let next_input = metal_ops::upload(&self.context, &next_patches);
                component.load_prefix(&self.context, "all_x_embedder.2-1")?;
                unified = metal_ops::linear(
                    &mut self.context,
                    &component,
                    component.weight("all_x_embedder.2-1.weight", &[Z_IMAGE_DIM, 64])?,
                    Some(component.weight("all_x_embedder.2-1.bias", &[Z_IMAGE_DIM])?),
                    &next_input,
                    image_len,
                    64,
                    Z_IMAGE_DIM,
                )?;
                let mut next_image = metal_ops::read(&self.context, &unified)?;
                if image_padded_len > image_len {
                    let pad = component.store.load_tensor("x_pad_token")?;
                    for _ in image_len..image_padded_len {
                        next_image.extend_from_slice(&pad);
                    }
                }

                // The noise refiner sees only image tokens. It must use the
                // next scheduler timestep, then the refined caption is
                // appended for the main transformer sequence.
                let next_timestep =
                    self.time_embedding(&component, scheduler.normalized_time(step + 1) * 1000.0)?;
                let mut next_image = metal_ops::upload(&self.context, &next_image);
                for index in 0..2 {
                    next_image = self.transformer_block(
                        &component,
                        next_image,
                        &format!("noise_refiner.{index}"),
                        image_padded_len,
                        &image_freqs,
                        Some(&next_timestep),
                        None,
                    )?;
                }
                let next_image = metal_ops::read(&self.context, &next_image)?;
                let mut next_unified =
                    Vec::with_capacity((image_padded_len + cap_padded_len) * Z_IMAGE_DIM);
                next_unified.extend_from_slice(&next_image);
                next_unified.extend_from_slice(&refined_caption_values);
                unified = metal_ops::upload(&self.context, &next_unified);
            }
        }

        Ok(latent)
    }

    fn decode_impl(
        &mut self,
        latents: &[f32],
        width: u32,
        height: u32,
        cancellation: &CancellationToken,
        progress: &mut dyn FnMut(u32, u32),
    ) -> Result<Vec<f32>, String> {
        if !crate::runtime::is_supported_image_dimensions(width, height) {
            return Err(format!(
                "native image VAE does not support dimensions {width}x{height}"
            ));
        }
        let latent_height = height as usize / VAE_SPATIAL_DIVISOR;
        let latent_width = width as usize / VAE_SPATIAL_DIVISOR;
        if latents.len() != LATENT_CHANNELS * latent_height * latent_width {
            return Err(format!(
                "native image VAE expects a [16, {latent_height}, {latent_width}] latent"
            ));
        }
        Self::cancelled(cancellation)?;
        self.context.begin_stage();
        let component = self.component(VAE_COMPONENT)?;
        let scaled = latents
            .iter()
            .map(|value| value / crate::vae::VAE_SCALE_FACTOR + crate::vae::VAE_SHIFT_FACTOR)
            .collect::<Vec<_>>();
        let input = metal_ops::upload(&self.context, &scaled);
        component.load_prefix(&self.context, "decoder.conv_in")?;
        let mut current = metal_ops::conv2d(
            &mut self.context,
            &component,
            component.weight("decoder.conv_in.weight", &[512, 16, 3, 3])?,
            Some(component.weight("decoder.conv_in.bias", &[512])?),
            &input,
            16,
            latent_height,
            latent_width,
            512,
            3,
            1,
            1,
        )?;
        component.wait_for_latest();
        current = self.vae_resnet(
            &component,
            current,
            "decoder.mid_block.resnets.0",
            512,
            512,
            latent_height,
            latent_width,
        )?;
        current = self.vae_attention(&component, current, latent_height, latent_width)?;
        current = self.vae_resnet(
            &component,
            current,
            "decoder.mid_block.resnets.1",
            512,
            512,
            latent_height,
            latent_width,
        )?;

        let mut cur_height = latent_height;
        let mut cur_width = latent_width;
        for (block, &(in_channels, out_channels, has_upsampler)) in [
            (512, 512, true),
            (512, 512, true),
            (512, 256, true),
            (256, 128, false),
        ]
        .iter()
        .enumerate()
        {
            for resnet in 0..3 {
                let resnet_in = if resnet == 0 {
                    in_channels
                } else {
                    out_channels
                };
                current = self.vae_resnet(
                    &component,
                    current,
                    &format!("decoder.up_blocks.{block}.resnets.{resnet}"),
                    resnet_in,
                    out_channels,
                    cur_height,
                    cur_width,
                )?;
                Self::cancelled(cancellation)?;
            }
            if has_upsampler {
                current = metal_ops::upsample(
                    &mut self.context,
                    &component,
                    &current,
                    out_channels,
                    cur_height,
                    cur_width,
                )?;
                cur_height *= 2;
                cur_width *= 2;
                component.load_prefix(
                    &self.context,
                    &format!("decoder.up_blocks.{block}.upsamplers.0.conv"),
                )?;
                current = metal_ops::conv2d(
                    &mut self.context,
                    &component,
                    component.weight(
                        &format!("decoder.up_blocks.{block}.upsamplers.0.conv.weight"),
                        &[out_channels, out_channels, 3, 3],
                    )?,
                    Some(component.weight(
                        &format!("decoder.up_blocks.{block}.upsamplers.0.conv.bias"),
                        &[out_channels],
                    )?),
                    &current,
                    out_channels,
                    cur_height,
                    cur_width,
                    out_channels,
                    3,
                    1,
                    1,
                )?;
                component.wait_for_latest();
            }
        }
        component.load_prefix(&self.context, "decoder.conv_norm_out")?;
        let normalized = metal_ops::group_norm(
            &mut self.context,
            &component,
            component.weight("decoder.conv_norm_out.weight", &[128])?,
            component.weight("decoder.conv_norm_out.bias", &[128])?,
            &current,
            128,
            cur_height,
            cur_width,
            crate::vae::GROUP_NORM_GROUPS,
            crate::vae::GROUP_NORM_EPS,
        )?;
        let activated = metal_ops::silu(&mut self.context, &component, &normalized)?;
        component.load_prefix(&self.context, "decoder.conv_out")?;
        let output = metal_ops::conv2d(
            &mut self.context,
            &component,
            component.weight("decoder.conv_out.weight", &[3, 128, 3, 3])?,
            Some(component.weight("decoder.conv_out.bias", &[3])?),
            &activated,
            128,
            cur_height,
            cur_width,
            3,
            3,
            1,
            1,
        )?;
        Self::cancelled(cancellation)?;
        progress(1, 1);
        metal_ops::read(&self.context, &output)
    }
}

/// Position ids of the padded image rows and of the padded caption rows. The
/// main blocks read the caption's directly after the image's, so each list has
/// one id for every row its blocks run over.
fn position_ids(
    token_size: (usize, usize, usize),
    cap_padded_len: usize,
    image_len: usize,
    image_padded_len: usize,
) -> (Vec<[i32; 3]>, Vec<[i32; 3]>) {
    (
        padded_image_ids(token_size, cap_padded_len, image_len, image_padded_len),
        create_coordinate_grid((cap_padded_len, 1, 1), (1, 0, 0)),
    )
}

fn round_up(value: usize, multiple: usize) -> Result<usize, String> {
    value
        .checked_add(multiple - 1)
        .map(|v| v / multiple * multiple)
        .ok_or_else(|| "image sequence length overflowed".to_string())
}

fn seeded_noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut output = Vec::with_capacity(count);
    while output.len() < count {
        let u1 = uniform(&mut state).max(f64::MIN_POSITIVE);
        let u2 = uniform(&mut state);
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        output.push((radius * angle.cos()) as f32);
        if output.len() < count {
            output.push((radius * angle.sin()) as f32);
        }
    }
    output
}

fn uniform(state: &mut u64) -> f64 {
    *state ^= *state << 7;
    *state ^= *state >> 9;
    *state ^= *state << 8;
    (*state as f64) / (u64::MAX as f64)
}

#[cfg(test)]
#[path = "metal_tests.rs"]
mod tests;
