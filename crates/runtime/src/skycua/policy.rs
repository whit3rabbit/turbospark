//! Opens an install's `policy/` folder: the config that says how the heads
//! were trained, and the strict tensor reader the loaders take from.
//!
//! Both refuse anything they do not recognize. A head read at the wrong size
//! or in the wrong mode returns a plausible wrong action, not an error.

use std::collections::BTreeSet;
use std::path::Path;

use model_io::{ArchConfig, SafetensorsFile};
use serde::Deserialize;

use super::heads::Heads;
use super::lora::PolicyLora;
use crate::real_forward_types::RealForwardError;

/// The overlay's folder inside an install (`turbospark-catalog` writes it).
pub const POLICY_DIR: &str = "policy";
const CONFIG_FILE: &str = "config.json";
const WEIGHTS_FILE: &str = "model.safetensors";
/// The real config is 29 KB and the real header 36 KB.
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 1024 * 1024;

const VERSION: u64 = 3;
/// Rows of `latent_slots.weight`, of which the prompt uses the first
/// `num_latent_slots`.
const LATENT_TABLE: usize = 32;
/// The latent rows the prompt layout has room for.
pub(crate) const LATENT_SLOTS: usize = 8;

#[derive(Debug, Deserialize)]
struct ConfigFile {
    version: u64,
    model: PolicyConfig,
}

/// The fields that change what the engine computes. The rest describe
/// training or the prompt, and [`PolicyConfig::check`] pins the prompt ones.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PolicyConfig {
    hidden_size: usize,
    pub(crate) width: usize,
    num_latent_slots: usize,
    pub(crate) lora_rank: usize,
    pub(crate) lora_alpha: f32,
    pub(crate) lora_start_layer: usize,
    lora_all_full_attn: bool,
    layer_types: Vec<String>,
    pointer_mode: String,
    offset_mode: String,
    offset_decode: String,
    drag_end_condition: String,
    prefix_bidir: bool,
    variable_browser_scroll: bool,
    fast_state_feedback: bool,
    fast_keep_last_think: bool,
    slow_plan_handoff: bool,
    format_version: String,
    action_version: u64,
}

impl PolicyConfig {
    pub(crate) fn read(policy: &Path, arch: &ArchConfig) -> Result<Self, RealForwardError> {
        let path = policy.join(CONFIG_FILE);
        let refuse = |why: String| refused(format!("{}: {why}", path.display()));
        let size = std::fs::metadata(&path)
            .map_err(|e| refuse(e.to_string()))?
            .len();
        if size > MAX_CONFIG_BYTES {
            return Err(refuse(format!("{size} bytes is not a policy config")));
        }
        let bytes = std::fs::read(&path).map_err(|e| refuse(e.to_string()))?;
        let version: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| refuse(e.to_string()))?;
        if version.get("version").and_then(|v| v.as_u64()) != Some(VERSION) {
            return Err(refuse(format!(
                "only policy version {VERSION} is supported"
            )));
        }
        let file: ConfigFile = serde_json::from_slice(&bytes).map_err(|e| refuse(e.to_string()))?;
        debug_assert_eq!(file.version, VERSION);
        file.model.check(arch).map_err(refuse)?;
        Ok(file.model)
    }

    fn check(&self, arch: &ArchConfig) -> Result<(), String> {
        let modes = [
            ("pointer_mode", &self.pointer_mode, "attn_fused_v2"),
            ("offset_mode", &self.offset_mode, "subpatch_local"),
            ("offset_decode", &self.offset_decode, "argmax"),
            (
                "drag_end_condition",
                &self.drag_end_condition,
                "start_conditioned",
            ),
            ("format_version", &self.format_version, "qwen38_tool_v1"),
        ];
        for (name, got, want) in modes {
            if got != want {
                return Err(format!("{name} is {got:?}, and only {want:?} is supported"));
            }
        }
        let flags = [
            ("lora_all_full_attn", self.lora_all_full_attn),
            ("prefix_bidir", self.prefix_bidir),
            ("variable_browser_scroll", self.variable_browser_scroll),
            ("fast_state_feedback", self.fast_state_feedback),
            ("fast_keep_last_think", self.fast_keep_last_think),
            ("slow_plan_handoff", self.slow_plan_handoff),
        ];
        if let Some((name, _)) = flags.iter().find(|(_, on)| !on) {
            return Err(format!("{name} is off, which is not supported"));
        }
        if self.action_version != 4 || self.num_latent_slots != LATENT_SLOTS {
            return Err(format!(
                "action version {} with {} latent slots is not supported",
                self.action_version, self.num_latent_slots
            ));
        }
        let layers = arch.num_layers as usize;
        let kinds = self.layer_types.len() == layers
            && self.layer_types.iter().enumerate().all(|(layer, kind)| {
                match arch.layer_is_linear(layer) {
                    true => kind == "linear_attention",
                    false => kind == "full_attention",
                }
            });
        if self.hidden_size != arch.hidden_size as usize || !kinds {
            return Err("the policy was trained on a different trunk".to_string());
        }
        if self.lora_start_layer > layers || self.lora_rank == 0 || self.width == 0 {
            return Err(format!(
                "a rank {} adapter from layer {} does not fit {layers} layers",
                self.lora_rank, self.lora_start_layer
            ));
        }
        Ok(())
    }
}

/// Everything the policy file holds.
pub(crate) struct Policy {
    pub(crate) heads: Heads,
    pub(crate) lora: PolicyLora,
    /// `[LATENT_SLOTS + 1, hidden]` FP16 bytes: the latent rows, then the
    /// action row, in prompt order.
    pub(crate) slots: Vec<u8>,
}

impl Policy {
    pub(crate) fn open(
        dir: &Path,
        context: &gpu::MetalContext,
        arch: &ArchConfig,
        batch: usize,
    ) -> Result<Self, RealForwardError> {
        let folder = dir.join(POLICY_DIR);
        let config = PolicyConfig::read(&folder, arch)?;
        let path = folder.join(WEIGHTS_FILE);
        let file = SafetensorsFile::open_with_header_limit(&path, MAX_HEADER_BYTES)
            .map_err(|e| refused(format!("{}: {e}", path.display())))?;
        let mut tensors = TensorReader::new(&file);
        let hidden = arch.hidden_size as usize;
        let full_layers = (0..arch.num_layers as usize)
            .filter(|&l| !arch.layer_is_linear(l))
            .count();
        let heads = Heads::load(
            &mut tensors,
            hidden,
            config.width,
            full_layers * arch.num_heads as usize,
            arch.vision.hidden_size as usize,
        )?;
        let latent = tensors.take("latent_slots.weight", &[LATENT_TABLE, hidden])?;
        let action = tensors.take("action_slots.weight", &[1, hidden])?;
        let slots = latent[..LATENT_SLOTS * hidden]
            .iter()
            .chain(&action)
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect();
        let lora = PolicyLora::load(&mut tensors, context, arch, &config, batch)?;
        tensors.finish()?;
        Ok(Self { heads, lora, slots })
    }
}

/// Hands out each tensor once, at the one shape its reader expects.
pub(crate) struct TensorReader<'a> {
    file: &'a SafetensorsFile,
    unread: BTreeSet<&'a str>,
}

impl<'a> TensorReader<'a> {
    pub(crate) fn new(file: &'a SafetensorsFile) -> Self {
        Self {
            file,
            unread: file.tensor_names().collect(),
        }
    }

    pub(crate) fn take(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>, RealForwardError> {
        let found = self
            .file
            .descriptor(name)
            .ok_or_else(|| refused(format!("the policy has no tensor {name}")))?;
        if found.dtype != "F32" || found.shape != shape {
            return Err(refused(format!(
                "policy tensor {name} is {} {:?}, expected F32 {shape:?}",
                found.dtype, found.shape
            )));
        }
        let values = self
            .file
            .load_as_f32(name)
            .map_err(RealForwardError::Model)?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(refused(format!("policy tensor {name} is not finite")));
        }
        self.unread.remove(name);
        Ok(values)
    }

    /// Refuses a file holding a tensor nothing read.
    pub(crate) fn finish(self) -> Result<(), RealForwardError> {
        match self.unread.first() {
            None => Ok(()),
            Some(name) => Err(refused(format!(
                "the policy holds {} tensors this port does not know, such as {name}",
                self.unread.len()
            ))),
        }
    }
}

pub(crate) fn refused(why: String) -> RealForwardError {
    RealForwardError::Unsupported(format!("SkyCUA: {why}"))
}
