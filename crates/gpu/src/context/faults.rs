//! Sticky record of command buffers the GPU did not finish (`GpuFaults`).
//!
//! `waitUntilCompleted` returns NORMALLY on a buffer whose work the GPU
//! aborted (a fault, a timeout, macOS stopping a buffer that ran too long, or
//! a device-wide restart another process triggered), leaving whatever was
//! written before the fault in the output buffers. That decodes as fluent
//! wrong tokens with no error anywhere. Observed 2026-08-28 as a greedy
//! divergence under concurrent Metal test load.
//!
//! Most waits return nothing, so the fault is recorded here and the owner of
//! the context asks once per operation ([`MetalContext::fault`]) instead of
//! every wait growing a `Result`. A buffer that is never waited on (the
//! shared and hit-expert buffers, an asynchronous fold) is parked in
//! `in_flight` when its handle drops and checked by the same question.
//!
//! [`MetalContext::fault`]: super::MetalContext::fault

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use metal::MTLCommandBufferStatus;

use super::GpuError;

/// What Metal said about a command buffer that did not complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandBufferFault {
    /// The pass label, for example `cb1`.
    pub label: String,
    /// `NSError.code`, 0 when Metal attached no error.
    pub code: i64,
    /// `NSError.localizedDescription`, which names the cause.
    pub detail: String,
}

#[derive(Default)]
struct State {
    /// The first fault since the last clear. Later ones are usually its
    /// consequence, so the first names the buffer to look at.
    first: Option<CommandBufferFault>,
    /// Committed buffers nobody waited on, in commit order.
    in_flight: Vec<metal::CommandBuffer>,
    /// Every buffer ever parked. Unlike `in_flight` it does not depend on how
    /// fast the GPU is, so a test can hold an error path to none.
    parked: u64,
}

/// One per context, shared by every pass begun on it.
#[derive(Default)]
pub(crate) struct GpuFaults {
    state: Mutex<State>,
    /// Test hook: counts down over checked buffers, and the one that takes it
    /// from 1 to 0 is treated as failed. 0 is disarmed.
    inject: AtomicU32,
}

impl GpuFaults {
    fn state(&self) -> MutexGuard<'_, State> {
        // The state is a plain record, valid after a panic elsewhere.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Checks a buffer that has already been waited on, and records a fault.
    pub(crate) fn check(&self, buffer: &metal::CommandBufferRef) -> Result<(), GpuError> {
        match self.fault_of(buffer) {
            None => Ok(()),
            Some(fault) => {
                self.state().first.get_or_insert_with(|| fault.clone());
                Err(GpuError::CommandBuffer(fault))
            }
        }
    }

    /// Keeps a buffer whose handle dropped without a wait until it finishes.
    pub(crate) fn park(&self, buffer: metal::CommandBuffer) {
        let mut state = self.state();
        // Sweeping here bounds the list by the queue's own in-flight limit on
        // a context whose owner never asks.
        self.sweep(&mut state);
        state.in_flight.push(buffer);
        state.parked += 1;
    }

    pub(crate) fn parked(&self) -> u64 {
        self.state().parked
    }

    /// The first fault since the last [`Self::clear`], after checking every
    /// parked buffer that has finished.
    pub(crate) fn first(&self) -> Option<CommandBufferFault> {
        let mut state = self.state();
        self.sweep(&mut state);
        state.first.clone()
    }

    /// Forgets the fault and every parked buffer. The caller has drained the
    /// queue, so nothing parked can still fail.
    pub(crate) fn clear(&self) {
        let mut state = self.state();
        let parked = state.parked;
        *state = State {
            parked,
            ..State::default()
        };
    }

    pub(crate) fn inject_after(&self, checks: u32) {
        self.inject.store(checks, Ordering::Relaxed);
    }

    fn sweep(&self, state: &mut State) {
        let State {
            first, in_flight, ..
        } = state;
        in_flight.retain(|buffer| match buffer.status() {
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => {
                if let Some(fault) = self.fault_of(buffer) {
                    first.get_or_insert(fault);
                }
                false
            }
            _ => true,
        });
    }

    /// The fault of a finished buffer, printed once here so a caller that
    /// never asks still leaves a trace.
    fn fault_of(&self, buffer: &metal::CommandBufferRef) -> Option<CommandBufferFault> {
        let injected = self.take_injection();
        if buffer.status() == MTLCommandBufferStatus::Completed && !injected {
            return None;
        }
        let (code, detail) = if injected {
            (0, "injected by a test".to_string())
        } else {
            error_of(buffer)
        };
        let fault = CommandBufferFault {
            label: label_of(buffer),
            code,
            detail,
        };
        eprintln!(
            "[gpu] command buffer '{}' did not complete: {} (code {code}); its outputs are not \
             trustworthy",
            fault.label, fault.detail
        );
        Some(fault)
    }

    fn take_injection(&self) -> bool {
        self.inject.load(Ordering::Relaxed) > 0 && self.inject.fetch_sub(1, Ordering::Relaxed) == 1
    }
}

/// `NSError.code` and `localizedDescription` of a failed buffer.
// The allows are for objc's `sel_impl!`, whose expansion carries a
// `cfg(feature = "cargo-clippy")` this crate does not declare.
#[allow(unexpected_cfgs)]
fn error_of(buffer: &metal::CommandBufferRef) -> (i64, String) {
    use metal::objc::runtime::Object;
    use metal::objc::{msg_send, sel, sel_impl};
    // SAFETY: `error` is a documented `NSError*` accessor on
    // `MTLCommandBuffer`, called on a live, finished buffer; `code` and
    // `localizedDescription` are documented accessors on `NSError`, called
    // only when it is non-nil.
    #[allow(unsafe_code)]
    let (code, detail) = unsafe {
        let error: *mut Object = msg_send![buffer, error];
        if error.is_null() {
            (0, None)
        } else {
            (
                msg_send![error, code],
                owned_string(msg_send![error, localizedDescription]),
            )
        }
    };
    let detail = detail.unwrap_or_else(|| format!("status {:?}", buffer.status()));
    (code, detail)
}

/// The pass label. Read here rather than through metal-rs, whose accessor
/// builds a slice from a null pointer for an unlabelled buffer.
#[allow(unexpected_cfgs)]
fn label_of(buffer: &metal::CommandBufferRef) -> String {
    use metal::objc::{msg_send, sel, sel_impl};
    // SAFETY: `label` is a documented nullable `NSString*` accessor.
    #[allow(unsafe_code)]
    let label = unsafe { owned_string(msg_send![buffer, label]) };
    label.unwrap_or_else(|| "unlabelled".to_string())
}

/// Copies an `NSString`, or `None` for nil.
///
/// # Safety
/// `text` is nil or a live `NSString`.
#[allow(unexpected_cfgs, unsafe_code)]
unsafe fn owned_string(text: *mut metal::objc::runtime::Object) -> Option<String> {
    use metal::objc::{msg_send, sel, sel_impl};
    if text.is_null() {
        return None;
    }
    let utf8: *const std::ffi::c_char = msg_send![text, UTF8String];
    if utf8.is_null() {
        return None;
    }
    // Copied before the enclosing autorelease pool can drain the string.
    let text = std::ffi::CStr::from_ptr(utf8);
    Some(text.to_string_lossy().into_owned())
}
