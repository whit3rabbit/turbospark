//! The `ace_flash_loop.json` sidecar: the loop settings of the ACE Music V1
//! Flash language model, which `ArchConfig` has no field for.
//!
//! A sidecar for `inkling2_config`'s reason: no other family has these values.
//! Written by the intake from the checkpoint's `loop/config.json`, read by the
//! runtime at open. Every field is required, so an omitted one fails the parse
//! instead of taking a default.

use serde::{Deserialize, Serialize};

use crate::{ArchConfig, ModelFamily};

/// File name of the sidecar inside an install directory.
pub const ACE_FLASH_LOOP_CONFIG_FILE: &str = "ace_flash_loop.json";

/// Resident tensor names of the loop's own weights. They sit outside the layer
/// namespace because every visit shares them.
pub const ACE_FLASH_LOOP_PROJECTION: &str = "loop.projection.weight";
pub const ACE_FLASH_LOOP_DT_BIAS: &str = "loop.dt_bias";
pub const ACE_FLASH_LOOP_LOG_A: &str = "loop.log_a";

/// How often the core layers may run per token. The model was trained for
/// these three and nothing else.
pub const ACE_FLASH_LOOP_DEPTHS: std::ops::RangeInclusive<u32> = 1..=3;

/// The loop settings of one install.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AceFlashLoopConfig {
    /// First looped layer.
    pub core_start: u32,
    /// One past the last looped layer.
    pub core_end: u32,
    /// Visits per token when a caller names no depth.
    pub default_depth: u32,
    /// Denominator guard of the orthogonal injection (`ortho_eps`).
    pub ortho_eps: f32,
    /// Rows of the starting-state table. A position past it has no starting
    /// state, so it bounds the context.
    pub max_positions: u32,
    /// Seed of the starting-state table (`mx.random.key`). The checkpoint does
    /// not ship the table; the reference draws it at load.
    pub state_seed: u64,
}

/// Why a sidecar was refused.
#[derive(Debug, Clone, PartialEq)]
pub struct AceFlashLoopConfigError(pub String);

impl std::fmt::Display for AceFlashLoopConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{ACE_FLASH_LOOP_CONFIG_FILE}: {}", self.0)
    }
}

impl std::error::Error for AceFlashLoopConfigError {}

impl AceFlashLoopConfig {
    /// `lm-mlx-4bit` at `24af681c`.
    pub fn v1_flash() -> Self {
        AceFlashLoopConfig {
            core_start: 8,
            core_end: 16,
            default_depth: 2,
            ortho_eps: 1e-6,
            max_positions: 24_576,
            state_seed: 42,
        }
    }

    /// Looped layers per visit.
    pub fn core(&self) -> u32 {
        self.core_end - self.core_start
    }

    /// Refuses values the flow does not implement, and any disagreement with
    /// `arch` (the physical one).
    pub fn validate_against(&self, arch: &ArchConfig) -> Result<(), AceFlashLoopConfigError> {
        let e = |m: String| Err(AceFlashLoopConfigError(m));
        if arch.family != ModelFamily::AceFlashLoop {
            return e(format!(
                "family is {}, not ace_flash_loop",
                arch.family.as_str()
            ));
        }
        let layers = u32::try_from(arch.num_layers).unwrap_or(0);
        if !(self.core_start < self.core_end && self.core_end <= layers) {
            return e(format!(
                "loop core [{}, {}) must be non-empty and end by layer {layers}",
                self.core_start, self.core_end
            ));
        }
        if !ACE_FLASH_LOOP_DEPTHS.contains(&self.default_depth) {
            return e(format!(
                "defaultDepth {} is outside 1 to 3",
                self.default_depth
            ));
        }
        if !(self.ortho_eps.is_finite() && self.ortho_eps > 0.0) {
            return e(format!(
                "orthoEps {} must be finite and positive",
                self.ortho_eps
            ));
        }
        if self.max_positions == 0 {
            return e("maxPositions must be positive".into());
        }
        Ok(())
    }

    /// The physical layer behind each visit, in running order: the layers
    /// before the core, the core `depth` times, then the rest.
    pub fn visits(
        &self,
        num_layers: usize,
        depth: u32,
    ) -> Result<Vec<usize>, AceFlashLoopConfigError> {
        if !ACE_FLASH_LOOP_DEPTHS.contains(&depth) {
            return Err(AceFlashLoopConfigError(format!(
                "loop depth {depth} is outside 1 to 3"
            )));
        }
        let (start, end) = (self.core_start as usize, self.core_end as usize);
        let mut visits: Vec<usize> = (0..start).collect();
        for _ in 0..depth {
            visits.extend(start..end);
        }
        visits.extend(end..num_layers);
        Ok(visits)
    }

    /// Reads and validates `dir/ace_flash_loop.json`.
    pub fn load(dir: &std::path::Path, arch: &ArchConfig) -> Result<Self, AceFlashLoopConfigError> {
        let path = dir.join(ACE_FLASH_LOOP_CONFIG_FILE);
        let text = std::fs::read_to_string(&path)
            .map_err(|err| AceFlashLoopConfigError(format!("{}: {err}", path.display())))?;
        let cfg: AceFlashLoopConfig =
            serde_json::from_str(&text).map_err(|err| AceFlashLoopConfigError(err.to_string()))?;
        cfg.validate_against(arch)?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_release_validates_and_repeats_the_core() {
        let arch = crate::ace_flash_lm();
        let cfg = AceFlashLoopConfig::v1_flash();
        cfg.validate_against(&arch).unwrap();
        assert_eq!(
            cfg.visits(24, 1).unwrap(),
            (0..24).collect::<Vec<_>>(),
            "one pass is the plain layer order"
        );
        let two = cfg.visits(24, 2).unwrap();
        assert_eq!(two.len(), 32);
        assert_eq!(two[8..16], two[16..24]);
        assert_eq!(two[16], 8);
        assert_eq!(two[24], 16);
        assert_eq!(cfg.visits(24, 3).unwrap().len(), 40);
        assert!(cfg.visits(24, 0).is_err());
        assert!(cfg.visits(24, 4).is_err());
    }

    #[test]
    fn a_bad_or_partial_sidecar_is_refused() {
        let arch = crate::ace_flash_lm();
        let ok = AceFlashLoopConfig::v1_flash();
        let cases: [fn(&mut AceFlashLoopConfig); 5] = [
            |c| c.core_end = 25,
            |c| c.core_start = 16,
            |c| c.default_depth = 4,
            |c| c.ortho_eps = 0.0,
            |c| c.max_positions = 0,
        ];
        for change in cases {
            let mut bad = ok.clone();
            change(&mut bad);
            assert!(bad.validate_against(&arch).is_err(), "{bad:?}");
        }
        assert!(ok.validate_against(&crate::qwen_gdn_dense_27b()).is_err());
        let mut json = serde_json::to_value(&ok).unwrap();
        json.as_object_mut().unwrap().remove("stateSeed");
        assert!(serde_json::from_value::<AceFlashLoopConfig>(json).is_err());
    }
}
