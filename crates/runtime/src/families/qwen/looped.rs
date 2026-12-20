//! The loop of the ACE Music V1 Flash language model on the dense qwen flow.
//!
//! The model is a 24-layer dense `qwen3_5` whose layers 8 to 15 run one to
//! three times per token. Every visit has its own KV rows and gated-delta
//! state and shares its weights. The open ([`expand`]) turns that into a
//! plain longer model: one LOGICAL layer per visit, its tensor names pointing
//! at the physical layer's entries. The layer loops, the KV cache and the
//! recurrent state then need no change, and what is left is the update in
//! front of each visit's first layer ([`LoopState::encode`]).
//!
//! A loop that is wrong here still produces fluent music tokens, so nothing
//! but `tests/ace_flash_lm.rs`'s logits can tell.

use audio::music::ace_flash::lm::{boundary_constants, InitialState};
use model_io::ace_flash_loop_config::{
    AceFlashLoopConfig, ACE_FLASH_LOOP_DT_BIAS, ACE_FLASH_LOOP_LOG_A, ACE_FLASH_LOOP_PROJECTION,
};
use model_io::{ArchConfig, ResidentIndex};

use crate::real_forward_dispatch::encode_gemm_rows;
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_ROWS};
use crate::real_forward_utils::read_bf16_host;

const LAYERS: &str = "language_model.model.layers.";

/// Rewrites the physical architecture and index into the logical ones: one
/// layer per visit, every visit of a physical layer naming the same entries.
pub(crate) fn expand(
    arch: &mut ArchConfig,
    index: &mut ResidentIndex,
    config: &AceFlashLoopConfig,
    depth: u32,
) -> Result<(), RealForwardError> {
    let refuse = |why: String| RealForwardError::Unsupported(why);
    let physical = arch.num_layers as usize;
    let visits = config
        .visits(physical, depth)
        .map_err(|e| refuse(e.to_string()))?;
    let mask = &arch.full_attention_layer_mask;
    if mask.len() != physical {
        return Err(refuse(format!(
            "{} layer kinds for {physical} layers",
            mask.len()
        )));
    }
    arch.full_attention_layer_mask = visits.iter().map(|&layer| mask[layer]).collect();
    arch.num_layers = visits.len() as i64;

    let mut by_layer = vec![Vec::new(); physical];
    let mut entries = std::collections::HashMap::with_capacity(index.entries.len() * 2);
    for (name, entry) in index.entries.drain() {
        let layer = name
            .strip_prefix(LAYERS)
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(layer, suffix)| Some((layer.parse::<usize>().ok()?, suffix.to_string())));
        match layer {
            Some((layer, suffix)) if layer < physical => by_layer[layer].push((suffix, entry)),
            _ => {
                entries.insert(name, entry);
            }
        }
    }
    for (logical, &layer) in visits.iter().enumerate() {
        for (suffix, entry) in &by_layer[layer] {
            let name = format!("{LAYERS}{logical}.{suffix}");
            let mut entry = entry.clone();
            entry.name.clone_from(&name);
            entries.insert(name, entry);
        }
    }
    index.entries = entries;
    Ok(())
}

/// The loop's own weights and the rows one command buffer works on.
pub(crate) struct LoopState {
    core_start: usize,
    core: usize,
    depth: usize,
    ortho_eps: f32,
    hidden: usize,
    initial: InitialState,
    scale: gpu::MetalBuffer,
    decay: gpu::MetalBuffer,
    /// FP16 `[MAX_PREFILL_ROWS, hidden]`: the projected stream.
    projected: gpu::MetalBuffer,
    /// FP32, same shape: the first visit's write vector, read by every later
    /// visit of the same token.
    write: gpu::MetalBuffer,
    /// FP32, same shape: the starting state of each row's position.
    initial_rows: gpu::MetalBuffer,
}

impl LoopState {
    /// `arch` is the physical or the logical one, whose widths agree.
    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        weights: &gpu::ResidentGpuWeights,
        index: &ResidentIndex,
        arch: &ArchConfig,
        config: &AceFlashLoopConfig,
        depth: u32,
    ) -> Result<Self, RealForwardError> {
        let hidden = arch.hidden_size as usize;
        let vector = |name: &str| {
            let values = read_bf16_host(weights, index, name)?;
            if values.len() != hidden || values.iter().any(|v| !v.is_finite()) {
                return Err(RealForwardError::Unsupported(format!(
                    "tensor {name}: expected {hidden} finite values, found {}",
                    values.len()
                )));
            }
            Ok(values)
        };
        let (scale, decay) = boundary_constants(
            &vector(ACE_FLASH_LOOP_DT_BIAS)?,
            &vector(ACE_FLASH_LOOP_LOG_A)?,
        );
        let upload = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = context.new_output_buffer(bytes.len() as u64);
            gpu::write_buffer_bytes(&buffer, 0, &bytes);
            buffer
        };
        let (scale, decay) = (upload(&scale), upload(&decay));
        let cells = (MAX_PREFILL_ROWS * hidden) as u64;
        Ok(LoopState {
            core_start: config.core_start as usize,
            core: config.core() as usize,
            depth: depth as usize,
            ortho_eps: config.ortho_eps,
            hidden,
            initial: InitialState::new(config.state_seed, config.max_positions as usize, hidden),
            scale,
            decay,
            projected: context.new_output_buffer(cells * 2),
            write: context.new_output_buffer(cells * 4),
            initial_rows: context.new_output_buffer(cells * 4),
        })
    }

    /// Loads the starting states of positions `start..start + rows`. A host
    /// write into shared storage, so it must come before the pass that reads
    /// it is committed and after the previous one has completed.
    pub(crate) fn load_positions(&self, start: usize, rows: usize) -> Result<(), RealForwardError> {
        if rows > MAX_PREFILL_ROWS || start + rows > self.initial.positions() {
            return Err(RealForwardError::Unsupported(format!(
                "positions {start}..{} are outside the loop's {} starting states",
                start + rows,
                self.initial.positions()
            )));
        }
        for row in 0..rows {
            let bytes: Vec<u8> = self
                .initial
                .row(start + row)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            gpu::write_buffer_bytes(&self.initial_rows, row * self.hidden * 4, &bytes);
        }
        Ok(())
    }

    /// The visit that starts at logical layer `layer`, if one does.
    fn visit(&self, layer: usize) -> Option<usize> {
        let offset = layer.checked_sub(self.core_start)?;
        (offset % self.core == 0 && offset / self.core < self.depth).then(|| offset / self.core)
    }

    /// Encodes the boundary in front of logical layer `layer` over rows
    /// `0..rows` of `x`, or nothing when no visit starts there.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        context: &mut gpu::MetalContext,
        pass: &gpu::PassEncoder,
        weights: &gpu::ResidentGpuWeights,
        index: &ResidentIndex,
        x: &gpu::MetalBuffer,
        layer: usize,
        rows: usize,
    ) -> Result<(), RealForwardError> {
        let Some(visit) = self.visit(layer) else {
            return Ok(());
        };
        let first = visit == 0;
        if first {
            encode_gemm_rows(
                context,
                pass,
                weights,
                index,
                ACE_FLASH_LOOP_PROJECTION,
                self.hidden,
                self.hidden,
                (x, 0),
                (&self.projected, 0),
                rows,
                false,
            )?;
        }
        gpu::encode_loop_boundary(
            context,
            pass,
            &gpu::LoopBoundary {
                x,
                projected: &self.projected,
                write: &self.write,
                initial: &self.initial_rows,
                scale: &self.scale,
                decay: &self.decay,
            },
            rows,
            self.hidden,
            first,
            self.ortho_eps,
        )
        .map_err(RealForwardError::Gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_of(arch: &ArchConfig) -> ResidentIndex {
        let entry = |name: &str, at: u64| {
            (
                name.to_string(),
                model_io::ResidentIndexEntry {
                    name: name.to_string(),
                    dtype: 1,
                    file_offset: at,
                    size_bytes: 2,
                    shape: (1, 1, 1, 1),
                    scale_offset: 0,
                    scale_size: 0,
                    bias_offset: 0,
                    bias_size: 0,
                },
            )
        };
        let mut entries: std::collections::HashMap<_, _> = (0..arch.num_layers as u64)
            .map(|l| entry(&format!("{LAYERS}{l}.input_layernorm.weight"), 1000 + l))
            .collect();
        entries.extend([entry(ACE_FLASH_LOOP_PROJECTION, 1)]);
        ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: entries.len() as u64,
            },
            entries,
        }
    }

    #[test]
    fn every_visit_names_its_physical_layer() {
        let mut arch = model_io::ace_flash_lm();
        let mut index = index_of(&arch);
        expand(&mut arch, &mut index, &AceFlashLoopConfig::v1_flash(), 2).unwrap();
        assert_eq!(arch.num_layers, 32);
        assert_eq!(arch.full_attention_layer_mask.len(), 32);
        let physical = model_io::ace_flash_lm().full_attention_layer_mask;
        for (logical, layer) in [
            (7, 7),
            (8, 8),
            (15, 15),
            (16, 8),
            (23, 15),
            (24, 16),
            (31, 23),
        ] {
            let name = format!("{LAYERS}{logical}.input_layernorm.weight");
            let entry = &index.entries[&name];
            assert_eq!(entry.file_offset, 1000 + layer as u64, "logical {logical}");
            assert_eq!(entry.name, name);
            assert_eq!(arch.full_attention_layer_mask[logical], physical[layer]);
        }
        assert_eq!(index.entries.len(), 33);
        assert!(index.entries.contains_key(ACE_FLASH_LOOP_PROJECTION));
    }
}
