//! What the Metal device can do, read once from `supportsFamily:`.
//!
//! Every row threshold and tile in this crate was tuned on an M4 Max
//! (`MTLGPUFamilyApple9`). M5-class GPUs add a matrix unit per GPU core
//! (the "neural accelerators", called NAX in MLX and oMLX kernels), so a
//! cutoff measured on Apple9 is not evidence for them. This probe lets a
//! dispatch, a benchmark record, or a bug report name the class of GPU it
//! ran on. It changes no dispatch on its own.
//!
//! The family is probed with a raw `supportsFamily:` because metal-rs 0.33's
//! `MTLGPUFamily` enum stops at `Apple9`; the SDK header defines `Apple10 =
//! 1010` and `Apple11 = 1011`.
//!
//! **Inferred, not verified:** that Apple10 is the first family with the
//! neural accelerators. The M4 Max here reports Apple9 true and Apple10
//! false; no M5 has run this probe. Re-check on the first M5 and record
//! the result before any default keys on [`GpuCaps::neural_accelerators`].

use metal::objc::runtime::{BOOL, YES};
use metal::objc::{msg_send, sel, sel_impl};
use metal::{Device, DeviceRef};

/// `MTLGPUFamilyApple1` in `MTLDevice.h`; `AppleN = 1000 + N`.
const MTL_GPU_FAMILY_APPLE_BASE: i64 = 1000;
/// Highest Apple family the SDK this was written against defines.
const HIGHEST_KNOWN_APPLE_FAMILY: u32 = 11;
/// First family assumed to carry per-core matrix units (see module docs).
pub const FIRST_NEURAL_ACCELERATOR_FAMILY: u32 = 10;

/// The device facts dispatch and provenance can key on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuCaps {
    /// `MTLDevice.name`, for example "Apple M4 Max".
    pub name: String,
    /// Highest `MTLGPUFamilyAppleN` the device reports, 0 when none.
    pub apple_family: u32,
    /// Whether the family is at or above [`FIRST_NEURAL_ACCELERATOR_FAMILY`].
    pub neural_accelerators: bool,
}

impl GpuCaps {
    /// Probe `device`. Families are checked from the highest known down, so
    /// an older OS that does not recognize a newer value just answers false.
    pub fn from_device(device: &DeviceRef) -> Self {
        let apple_family = (1..=HIGHEST_KNOWN_APPLE_FAMILY)
            .rev()
            .find(|&n| supports_apple_family(device, n))
            .unwrap_or(0);
        Self {
            name: device.name().to_string(),
            apple_family,
            neural_accelerators: has_neural_accelerators(apple_family),
        }
    }
}

/// The system default device's caps, or `None` with no Metal device.
pub fn gpu_caps() -> Option<GpuCaps> {
    Device::system_default().map(|d| GpuCaps::from_device(&d))
}

/// Pure so the threshold is testable without the hardware it names.
pub fn has_neural_accelerators(apple_family: u32) -> bool {
    apple_family >= FIRST_NEURAL_ACCELERATOR_FAMILY
}

// `msg_send!` expands to `cfg(feature = "cargo-clippy")`, which this crate
// does not declare.
#[allow(unexpected_cfgs)]
fn supports_apple_family(device: &DeviceRef, n: u32) -> bool {
    let family = MTL_GPU_FAMILY_APPLE_BASE + i64::from(n);
    // SAFETY: `supportsFamily:` is a documented `MTLDevice` method taking an
    // NSInteger (`MTLGPUFamily`) and returning BOOL, called on a live device.
    // A value the OS does not know answers NO rather than raising.
    #[allow(unsafe_code)]
    let yes: BOOL = unsafe { msg_send![device, supportsFamily: family] };
    yes == YES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neural_accelerator_threshold_is_apple10() {
        assert!(!has_neural_accelerators(0));
        assert!(!has_neural_accelerators(9));
        assert!(has_neural_accelerators(10));
        assert!(has_neural_accelerators(11));
    }

    #[test]
    fn probe_matches_metal_rs_for_the_families_it_names() {
        let Some(device) = Device::system_default() else {
            return;
        };
        let caps = GpuCaps::from_device(&device);
        // No floor on the family: CI's paravirtual GPU reports Apple5. The
        // raw probe must agree with metal-rs's typed one for every family
        // both name, or the 1000 + N mapping is wrong.
        use metal::MTLGPUFamily::*;
        for (n, typed) in [
            (1, Apple1),
            (2, Apple2),
            (3, Apple3),
            (4, Apple4),
            (5, Apple5),
            (6, Apple6),
            (7, Apple7),
            (8, Apple8),
            (9, Apple9),
        ] {
            assert_eq!(
                caps.apple_family >= n,
                device.supports_family(typed),
                "Apple{n}: {caps:?}"
            );
        }
        assert_eq!(
            caps.neural_accelerators,
            has_neural_accelerators(caps.apple_family)
        );
    }
}
