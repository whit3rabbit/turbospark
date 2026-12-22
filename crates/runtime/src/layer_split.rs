//! Splitting a prefill chunk's layers over several command buffers
//! (`gpu::GpuPolicy::prefill_layers_per_buffer`).
//!
//! A dense family encodes a whole chunk into one buffer. That is the right
//! size on the GPUs it was tuned on, and seconds long on an M1 or M2, where
//! macOS aborts it. The buffers are committed in order and none is waited on
//! before the last, so the split moves no result: the same dispatches run in
//! the same order over the same memory.
//!
//! Host writes must all land before the first layer. They already have to in
//! a single buffer, which would show every layer the last write.

use crate::real_forward::RealForwardError;

/// The committed buffers of one chunk. Dropping it, as an encode error does,
/// waits for them: they may still be writing scratch the next call reuses.
pub(crate) struct LayerSplit {
    label: &'static str,
    layers: usize,
    committed: Vec<gpu::CommittedPass>,
}

impl LayerSplit {
    /// For a chunk of `layers` layers whose first buffer is `label`.
    pub(crate) fn new(label: &'static str, layers: usize) -> Self {
        Self {
            label,
            layers,
            committed: Vec::new(),
        }
    }

    /// Call after encoding `layer`. Where the policy ends a buffer, commits
    /// `pass` and puts the next one in its place. The last layer never ends
    /// one, because the head follows it.
    pub(crate) fn after_layer(
        &mut self,
        context: &gpu::MetalContext,
        pass: &mut gpu::PassEncoder,
        layer: usize,
    ) -> Result<(), RealForwardError> {
        let done = layer + 1;
        let ends = context
            .policy()
            .prefill_layers_per_buffer
            .is_some_and(|every| done % every == 0 && done < self.layers);
        if !ends {
            return Ok(());
        }
        foundation::engaged!("prefill_layer_split");
        let full = std::mem::replace(pass, context.begin_pass_labeled(self.label));
        self.committed.push(
            full.commit_checked()
                .map_err(RealForwardError::Gpu)?
                .waiting_on_drop(),
        );
        Ok(())
    }

    /// Commits the chunk's last buffer, waits for all of them, and returns
    /// their GPU time in seconds.
    pub(crate) fn finish(mut self, last: gpu::PassEncoder) -> Result<f64, RealForwardError> {
        let last = last.commit_checked().map_err(RealForwardError::Gpu)?;
        let earlier: f64 = self
            .committed
            .drain(..)
            .map(gpu::CommittedPass::wait_with_gpu_time)
            .sum();
        Ok(earlier + last.wait_with_gpu_time())
    }
}
