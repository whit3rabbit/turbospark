//! The real-checkpoint Qwen decode flow for [`RealForwardRunner`], serving
//! BOTH the `qwen36` family and (ROADMAP's 1-bit entry) the dense `qwen3_5`
//! one, which differ in their FFN half and in nothing else.

#[cfg(feature = "ane-prefill")]
mod ane_split;
mod attn;
mod batched;
mod batched_layers;
mod batched_scratch;
mod dense;
mod dflash;
mod dflash_draft;
pub(crate) use dflash_draft::{read_bf16_row, read_f16_rows, top_k_finite, CodebookView};
mod dflash_state;
mod dflash_tree;
mod hadamard;
mod looped;
mod moe;
mod moe_batch;
mod moe_prefill;
mod moe_prefill_batched;
mod mtp;
mod mtp_dump;
mod mtp_state;
mod prefetch;
mod prefill;
mod prefill_layers;
mod produce;
mod state;
mod verify_layers;

#[cfg(feature = "ane-prefill")]
pub(crate) use ane_split::AnePrefill;
#[cfg(feature = "ane-prefill")]
pub use ane_split::{chip_is_m4_or_newer, hardware_supports_ane_prefill, AnePrefillMode};

#[cfg(not(feature = "ane-prefill"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnePrefillMode {
    Off,
    Auto,
    Split,
    Break,
}

#[cfg(not(feature = "ane-prefill"))]
impl AnePrefillMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "off" | "0" | "false" => Some(Self::Off),
            "1" | "on" | "true" | "split" => Some(Self::Split),
            "break" => Some(Self::Break),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Split => "split",
            Self::Break => "break",
        }
    }

    pub fn is_split(&self) -> bool {
        matches!(self, Self::Split)
    }
}

#[cfg(not(feature = "ane-prefill"))]
pub fn chip_is_m4_or_newer(_name: &str) -> bool {
    false
}

#[cfg(not(feature = "ane-prefill"))]
pub fn hardware_supports_ane_prefill() -> bool {
    false
}
pub(crate) use attn::{encode_full_attention_block, QkNormConvention};
/// Re-exported for `real_forward_rollback`'s retaining rollback, whose
/// replay half lives beside the verify encoders it mirrors.
pub(crate) use batched_layers::{commit_linear_state_batched, replay_linear_state_batched};
/// The stages `skycua/engine.rs` puts its LoRA and its bidirectional
/// attention between.
pub(crate) use batched_layers::{
    encode_dense_ffn_act_batched, encode_full_attention_in_proj_batched,
    encode_full_attention_o_proj_batched, encode_linear_core_batched,
    encode_linear_in_proj_batched, encode_linear_out_proj_batched, full_attention_kv_slots,
};
pub(crate) use batched_scratch::BatchedScratch;
pub(crate) use dflash::{dflash_chunked_prefill, DflashState};
pub(crate) use dflash_state::dflash_auto_block;
pub use dflash_state::{
    install_has_dflash, DflashDraftPolicy, DFLASH_BLOCK, DFLASH_SERVING_BLOCK,
    DFLASH_SERVING_BLOCK_TILE,
};
pub(crate) use hadamard::HadamardPlan;
pub(crate) use looped::{expand as expand_loop, LoopState};
pub(crate) use moe::QwenGpuRouting;
pub(crate) use mtp_state::MtpState;
pub use mtp_state::{install_has_mtp_head, MtpDraftPolicy};
pub(crate) use state::RealQwenState;

/// Both drafters a speculative caller can ask for at open, as ONE argument
/// so the opener signatures do not grow a parameter per future drafter.
///
/// At most one is ever non-`Off` in practice -- a round drafts with one
/// model -- but nothing here enforces that, because the interesting
/// failure (both asked for) is better refused where the drafter is chosen,
/// with the caller's names in the message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftPolicies {
    pub mtp: MtpDraftPolicy,
    pub dflash: DflashDraftPolicy,
}

impl DraftPolicies {
    pub fn off() -> Self {
        Self {
            mtp: MtpDraftPolicy::Off,
            dflash: DflashDraftPolicy::Off,
        }
    }

    /// Both from the environment, for `open_with_slot_policy`.
    pub fn from_env() -> Self {
        Self {
            mtp: MtpDraftPolicy::from_env(),
            dflash: DflashDraftPolicy::from_env(),
        }
    }

    /// Only the MTP head asked for; what every existing MTP probe passes.
    pub fn mtp(policy: MtpDraftPolicy) -> Self {
        Self {
            mtp: policy,
            dflash: DflashDraftPolicy::Off,
        }
    }
}

pub(crate) const RMS_EPS: f32 = 1e-6;

/// The stable prefix every MoE speculation refusal opens with, named ONCE
/// because four assertion sites in two languages match on it.
///
/// Both `speculation_blocker` and `dflash_speculation_blocker` refuse a routed
/// install and each words the rest of its sentence for its own drafter, so
/// what the tests can share is this leading phrase and nothing else. Before it
/// existed the shared substring was `"dense-only"`, repeated as a literal in
/// two Rust test files and one Swift one, which is exactly how a message and
/// its guards drift apart: `5640c3f` gave the routed pair a batched kernel,
/// `c9c8848` swept the docs the same day, and all four guards went on
/// asserting a sentence that had stopped being true. Swift cannot import a
/// Rust constant, so `RealModelTests` keeps the one literal copy and says so.
///
/// **IT NAMES A POLICY, NOT A CAPABILITY.** The batched routed verify runs and
/// is gated (`families/qwen/moe_batch.rs`, bit-identical to M sequential
/// `produce` calls); what no MoE checkpoint of this architecture ships is a
/// DRAFTER this port can ingest. Lifting either arm is a checkpoint question.
pub const MOE_SPECULATION_BLOCKER_MARKER: &str = "no MoE drafter";

/// The stable prefix every vision speculation refusal opens with, named ONCE
/// for the same reason [`MOE_SPECULATION_BLOCKER_MARKER`] is: assertion sites
/// in tests match on it, and a message and its guards must not drift apart.
///
/// Both blockers refuse a vision-active arch, and `produce_batched` carries
/// the same phrase by name as the defense-in-depth arm. The condition this
/// marker names is UNREACHABLE on every install that exists today (no
/// published conversion carries both a tower and a drafter), which is exactly
/// why it is a refusal rather than a vision-aware verify pass: there is no
/// artifact to test that pass against, and an untested numeric path that
/// MUTES its own wrongness behind fluent output is the worse failure
/// (`docs/VISION.md`'s "Still not built" paragraph).
pub const VISION_SPECULATION_BLOCKER_MARKER: &str = "the verify pass is vision-blind";

use crate::real_forward::RealForwardRunner;

/// The trunk's tensor-name prefix.
pub(crate) const TRUNK_PREFIX: &str = "language_model.model";

/// The multi-token-prediction head's, for `prefixed_layer_tensor`.
///
/// **No trailing dot**, unlike `repack`'s `classify::MTP_PREFIX`. The two
/// answer different questions and are deliberately not shared: that one
/// MATCHES a name (`name.starts_with("mtp.")`) and this one BUILDS one
/// (`format!("{prefix}.layers.{layer}.{suffix}")`), so a single constant
/// would be wrong at one of the two sites.
pub(crate) const MTP_PREFIX: &str = "mtp";

pub(crate) fn layer_tensor(layer: usize, suffix: &str) -> String {
    prefixed_layer_tensor(TRUNK_PREFIX, layer, suffix)
}

/// `TURBOSPARK_QWEN_FUSED_FFN`, default on, read once. Selects the fused
/// INT4 FFN kernels (`dequant_int4_fused.metal`, docs/KAPITSA_KERNELS.md
/// items 4 and 5) for the sequential decode path's dense FFN and shared
/// expert: gate+up+activation in one dispatch, and the down projection with
/// its tail (residual add, or the shared expert's scalar gate) folded into
/// the store epilogue. Bit-identical to the five/six-dispatch chain by
/// construction (the shader header carries the rounding contract) and by the
/// gpu-side parity tests; `=Ok("0")` restores the per-tensor dispatch chain
/// as the A/B arm and kill switch. Non-INT4 tensors and hadamard-folded
/// layers never take the fused branch regardless of this flag.
pub(crate) fn fused_ffn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TURBOSPARK_QWEN_FUSED_FFN").as_deref() != Ok("0"))
}

/// [`layer_tensor`] under an explicit prefix.
///
/// The ONLY reason this exists is the multi-token-prediction head
/// (`docs/MTP_SPECULATIVE.md`), whose single block is shape-identical to a
/// trunk full-attention layer field for field and so can run the SAME
/// encoders under `mtp.layers.0.*` -- rather than a second copy of them,
/// which is what Gotcha 11 is about the cost of.
///
/// It is a STRING change and not a flow change: every caller passing
/// [`TRUNK_PREFIX`] resolves the byte-identical name it resolved before, and
/// `qwen38_quality_gate` was re-run to say so rather than to hope so.
pub(crate) fn prefixed_layer_tensor(prefix: &str, layer: usize, suffix: &str) -> String {
    format!("{prefix}.layers.{layer}.{suffix}")
}

impl RealForwardRunner {
    pub fn gdn_state_abs_max(&mut self, layer: usize) -> Option<f32> {
        let qwen = self.real_qwen.as_ref()?;
        if !qwen.gdn.is_linear(layer) {
            return None;
        }
        let buf = qwen.gdn.state_buffer(layer);
        let len = (buf.length() as usize) / 4;
        let contents = gpu::read_f32_buffer(buf, len);
        let mut max = 0.0f32;
        for &v in &contents {
            max = max.max(v.abs());
        }
        Some(max)
    }
}
