//! Turning a command buffer the GPU did not finish into a failed operation.
//!
//! A wait on such a buffer returns normally and its outputs read as fluent,
//! wrong tokens (`gpu::MetalContext::fault`). The producer methods in
//! `real_forward_traits.rs` are the one boundary every family's flow returns
//! through, so the question is asked there, once per call, instead of at each
//! wait inside the flows.

use crate::real_forward::RealForwardRunner;
use crate::real_forward_types::RealForwardError;

impl RealForwardRunner {
    /// `result`, or the GPU fault that makes it worthless.
    ///
    /// The fault stays until [`crate::LogitProducer::reset`], so every later
    /// call on this state fails too, and [`Self::live_state_is_sound`] keeps
    /// the state from being reused or parked.
    pub(crate) fn unless_gpu_fault<T>(&self, result: Result<T, String>) -> Result<T, String> {
        match self.context.fault() {
            None => result,
            Some(fault) => Err(fault.to_string()),
        }
    }

    /// Whether the live state is sound, asked before it is parked or reused.
    /// Waits for the round-end fold first: it runs behind the host, so its
    /// failure can be the last thing a finished generation left unseen.
    pub(crate) fn live_state_is_sound(&mut self) -> bool {
        self.wait_pending_gdn_fold();
        let sound = self.context.fault().is_none();
        if !sound {
            self.kv_prefix.taint();
        }
        sound
    }

    /// [`Self::unless_gpu_fault`] for an image encode, whose caller has no
    /// generation to reset. The taint alone protects the trunk's state here,
    /// so the fault is cleared and the next image can be encoded.
    pub(crate) fn image_unless_gpu_fault<T>(
        &mut self,
        result: Result<T, RealForwardError>,
    ) -> Result<T, RealForwardError> {
        match self.context.fault() {
            None => result,
            Some(fault) => {
                self.kv_prefix.taint();
                self.context.clear_fault();
                Err(RealForwardError::Gpu(fault))
            }
        }
    }

    /// Test hook: see `gpu::MetalContext::inject_fault_after`.
    #[doc(hidden)]
    pub fn inject_gpu_fault_after(&self, checks: u32) {
        self.context.inject_fault_after(checks);
    }
}
