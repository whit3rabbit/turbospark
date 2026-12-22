//! What this crate does differently on GPUs older than the ones it was tuned
//! on.
//!
//! Every default here was measured on an M4 Max (Apple9). M1 and M2 report
//! Apple7 and Apple8, and other engines have hit three failures there that
//! an Apple9 never shows: macOS aborts a command buffer that runs for several
//! seconds, a register-heavy kernel compiles to fewer threads than its
//! dispatch asks for, and fast-math trig differs between two kernels computing
//! the same rotation. [`GpuPolicy`] turns on the handling for each.
//!
//! **None of this has run on an M1 or M2.** It is correctness handling only:
//! no kernel choice or threshold changes, because nothing here can measure
//! whether one would help. `docs/SPLASH_KERNELS.md` lists what to try with the
//! hardware.

use crate::device_caps::GpuCaps;

/// The oldest family the defaults were measured on (M3 and M4).
const FIRST_TUNED_FAMILY: u32 = 9;

/// Layers per prefill command buffer on an older GPU. An all-layer buffer is
/// 0.34 to 0.5 s on an M4 Max for a 27B, so seconds on an M1. Four of its 64
/// layers keep one buffer far from the abort at any plausible slowdown.
const OLDER_GPU_LAYERS_PER_BUFFER: usize = 4;

/// Per-family behaviour of a [`crate::MetalContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPolicy {
    /// Layers a dense prefill encodes before it commits a command buffer and
    /// opens the next. `None` keeps the whole chunk in one.
    pub prefill_layers_per_buffer: Option<usize>,
    /// Compile the multi-row attention partial before choosing it, and keep
    /// the per-row loop if the compiled kernel allows too few threads.
    pub check_attention_threads: bool,
    /// Compute rotary angles with `precise::` trig instead of fast math.
    pub precise_rope: bool,
    /// Pretend compiled pipelines allow at most this many threads. Tests
    /// only: an M4 cannot otherwise reach the fallback.
    #[doc(hidden)]
    pub simulated_thread_limit: Option<u64>,
}

impl GpuPolicy {
    /// The policy for `MTLGPUFamilyApple{family}`. 0 is a GPU that reports no
    /// Apple family; it and the virtual GPUs that report an early one get the
    /// careful path.
    pub fn for_family(family: u32) -> Self {
        let older = family < FIRST_TUNED_FAMILY;
        Self {
            prefill_layers_per_buffer: older.then_some(OLDER_GPU_LAYERS_PER_BUFFER),
            check_attention_threads: older,
            precise_rope: older,
            simulated_thread_limit: None,
        }
    }

    /// The device's policy, with `TURBOSPARK_GPU_FAMILY` and
    /// `TURBOSPARK_PREFILL_LAYERS_PER_BUFFER` applied.
    pub(crate) fn from_environment(caps: &GpuCaps) -> Self {
        let read = |name| std::env::var(name).ok();
        Self::resolve(
            caps.apple_family,
            read("TURBOSPARK_GPU_FAMILY").as_deref(),
            read("TURBOSPARK_PREFILL_LAYERS_PER_BUFFER").as_deref(),
        )
    }

    fn resolve(device_family: u32, family: Option<&str>, layers: Option<&str>) -> Self {
        // Lower only: the older path runs on a newer GPU, but claiming a
        // family the device lacks would skip handling it needs.
        let family = family
            .and_then(|v| v.parse().ok())
            .map_or(device_family, |asked: u32| asked.min(device_family));
        let mut policy = Self::for_family(family);
        if let Some(layers) = layers.and_then(|v| v.parse::<usize>().ok()) {
            policy.prefill_layers_per_buffer = (layers > 0).then_some(layers);
        }
        policy
    }

    /// The threads a compiled `pipeline` allows per threadgroup.
    pub(crate) fn thread_limit(&self, pipeline: &metal::ComputePipelineStateRef) -> u64 {
        let compiled = pipeline.max_total_threads_per_threadgroup();
        self.simulated_thread_limit
            .map_or(compiled, |limit| limit.min(compiled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TODAY: GpuPolicy = GpuPolicy {
        prefill_layers_per_buffer: None,
        check_attention_threads: false,
        precise_rope: false,
        simulated_thread_limit: None,
    };
    const OLDER: GpuPolicy = GpuPolicy {
        prefill_layers_per_buffer: Some(4),
        check_attention_threads: true,
        precise_rope: true,
        simulated_thread_limit: None,
    };

    #[test]
    fn families_seven_to_ten() {
        for (family, expected) in [(7, OLDER), (8, OLDER), (9, TODAY), (10, TODAY)] {
            assert_eq!(GpuPolicy::for_family(family), expected, "Apple{family}");
        }
        assert_eq!(GpuPolicy::for_family(0), OLDER);
    }

    #[test]
    fn the_family_override_only_lowers() {
        assert_eq!(GpuPolicy::resolve(9, Some("7"), None), OLDER);
        assert_eq!(GpuPolicy::resolve(7, Some("9"), None), OLDER);
        for ignored in [None, Some(""), Some("m1")] {
            assert_eq!(GpuPolicy::resolve(9, ignored, None), TODAY);
        }
    }

    #[test]
    fn the_buffer_override_works_on_any_family() {
        let layers =
            |family, value| GpuPolicy::resolve(family, None, value).prefill_layers_per_buffer;
        assert_eq!(layers(9, Some("2")), Some(2));
        assert_eq!(layers(7, Some("0")), None);
        assert_eq!(layers(7, Some("many")), Some(4));
    }
}
