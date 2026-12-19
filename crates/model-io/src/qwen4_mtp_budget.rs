//! What the qwen4_exp MTP drafter allocates beyond the trunk, and the context
//! resolution that counts it.
//!
//! The head (`crates/runtime/src/families/qwen4/mtp.rs`) opens only under an
//! explicit draft depth (`--speculative N` with the mtp drafter, `speculation`
//! on the C ABI, `TURBOSPARK_MTP_DRAFT=N`), so an open that names none
//! allocates none of this and never reaches [`resolve_max_context_with_qwen4_mtp`].
//! An open that names one allocates, on top of the trunk:
//!
//! - the head's own KV (one full-attention layer, FP16 whatever `--kv-bits`
//!   says: `Qwen4MtpHead::build` passes no quantization) and QSA indexer
//!   state, both at `max_context`;
//! - the head's scratch, `QWEN4_MTP_SCRATCH_ROWS` rows of five buffers;
//! - the head's routed-expert slot cache: `expert_slots` slots of the
//!   `mtpLayers` stride, a streamer of its own (`qwen4_attach_mtp_experts`);
//! - verify scratch: the all-rows logits and normed buffers the verify
//!   allocates on first use (`families/qwen4/prefill.rs`), plus the loop's
//!   host round buffers (`speculative.rs`: `depth + 1` rows of logits and one
//!   draft row);
//! - the per-row verify state (`Qwen4RowStates`, `families/qwen4/verify.rs`):
//!   one row per kept verify row up to [`QWEN4_ROW_STATE_MAX_ROWS`], each every
//!   linear layer's delta-rule state and conv tail plus the PLE conv tail.
//!   Allocated lazily, at the first verify, and counted here at the most the
//!   depth can reach, so the budget never admits what a later round takes.
//!
//! `mistral_large5`'s head (`families/mistral5/mtp.rs`) has the same terms and
//! is counted here too, its indexer key rows as `head_qsa`. Three differ: its
//! head reads one stream, its verify buffers hold `depth + 1` rows, and it
//! keeps every row's recurrent state, with no replay past a cap.
//!
//! Every term is derived from the architecture and the install's layout, not
//! from a measured constant. The runtime constants mirrored below are pinned
//! against their sources by `qwen4_mtp_budget_mirrors_the_runtime` in
//! `crates/runtime`.

use std::path::Path;

use crate::context_policy::{
    gdn_state_bytes, kv_bytes_for_context_with, qsa_indexer_terms, resolve_max_context_by,
    resolve_max_context_with, CommittedBytes, ContextPlan, ContextRefused, MaxContext,
};
use crate::{ArchConfig, KvQuant, LoadPolicy};

/// Rows a verify captures at most (`families/qwen4/verify.rs`
/// `ROW_STATE_MAX_ROWS` is this value). A round that keeps more takes the
/// exact replay instead.
pub const QWEN4_ROW_STATE_MAX_ROWS: usize = 4;

/// Rows of the head's scratch and the verify's all-rows buffers: the
/// runtime's `MAX_PREFILL_BATCH`.
pub const QWEN4_MTP_SCRATCH_ROWS: u64 = 16;

/// Rows of the PLE dilated conv's recurrent tail: the runtime's
/// `families/qwen4/state.rs` `PLE_CONV_HISTORY`.
pub const QWEN4_PLE_CONV_HISTORY: u64 = 9;

const FP16: u64 = 2;

/// The families whose streamed-MoE head this module prices.
fn prices_head_of(arch: &ArchConfig) -> bool {
    use crate::ModelFamily::{MistralLarge5, Qwen4Exp};
    matches!(arch.family, Qwen4Exp | MistralLarge5)
}

/// The drafter's bytes, by term. [`Self::total`] is what an MTP open adds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen4MtpBytes {
    /// The head's K and V rows at `max_context`.
    pub head_kv: u64,
    /// The head's QSA indexer state at `max_context`.
    pub head_qsa: u64,
    /// `concat`, `h_norm`, `e_raw`, `e_norm` and `wide`.
    pub head_scratch: u64,
    /// The head's streamed expert slot cache.
    pub head_expert_slots: u64,
    /// The verify's all-rows GPU buffers and the loop's host round buffers.
    pub verify_scratch: u64,
    /// The per-row verify state at the most rows the depth can capture.
    pub row_states: u64,
}

impl Qwen4MtpBytes {
    pub fn total(&self) -> u64 {
        self.fixed()
            .saturating_add(self.head_kv)
            .saturating_add(self.head_qsa)
    }

    /// The terms that do not grow with the context window.
    pub fn fixed(&self) -> u64 {
        self.head_scratch
            .saturating_add(self.head_expert_slots)
            .saturating_add(self.verify_scratch)
            .saturating_add(self.row_states)
    }
}

impl std::fmt::Display for Qwen4MtpBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (head KV {}, head QSA {}, head scratch {}, head expert slots {}, verify \
             scratch {}, per-row verify state {})",
            mib(self.total()),
            mib(self.head_kv),
            mib(self.head_qsa),
            mib(self.head_scratch),
            mib(self.head_expert_slots),
            mib(self.verify_scratch),
            mib(self.row_states),
        )
    }
}

/// The trunk architecture as the head's KV and QSA managers see it: the
/// trunk's layers as placeholders (mask 2), the head as the one
/// full-attention layer at index `num_layers`. `Qwen4MtpHead::build` builds
/// exactly this.
pub fn qwen4_mtp_head_arch(arch: &ArchConfig) -> ArchConfig {
    let layers = arch.num_layers.max(0) as usize;
    let mut head = arch.clone();
    head.num_layers = layers as i64 + 1;
    head.full_attention_layer_mask = vec![2; layers];
    head.full_attention_layer_mask.push(1);
    head
}

/// The head's KV and QSA bytes at `context`: `(kv, qsa)`.
pub fn qwen4_mtp_head_context_bytes(arch: &ArchConfig, context: u32) -> (u64, u64) {
    let head = qwen4_mtp_head_arch(arch);
    let layer = head.num_layers as usize - 1;
    let (k, v) = crate::kv_layer_strides(&head, layer, KvQuant::Off);
    let kv = (context as u64).saturating_mul(k.saturating_add(v));
    // The head's own manager has one full layer and no score buffer (that
    // one is the family state's, shared with the trunk).
    if arch.mistral5.is_active() {
        let key = (arch.mistral5.index_head_dim.max(0) as u64).saturating_mul(FP16);
        return (kv, (context as u64).saturating_mul(key));
    }
    let qsa = qsa_indexer_terms(&head, context as u64).map_or(0, |(per_layer, _)| per_layer);
    (kv, qsa)
}

/// Bytes one captured verify row holds: every linear layer's delta-rule
/// state and conv tail (what `gdn_state_bytes` prices for a session), then
/// the PLE conv tail.
pub fn qwen4_row_state_row_bytes(arch: &ArchConfig) -> u64 {
    let wide =
        (arch.hyper_connections.mult.max(0) as u64).saturating_mul(arch.hidden_size.max(0) as u64);
    let ple_tail = (QWEN4_PLE_CONV_HISTORY.saturating_mul(wide)).max(1) * FP16;
    gdn_state_bytes(arch).saturating_add(ple_tail)
}

/// Everything an MTP open of `depth` adds on `arch` at `max_context`, with
/// `expert_slots` slots of the head's `head_expert_stride`
/// (`packed_experts/layout.json`'s `mtpLayers` entry). Zero for a depth of 0
/// or a family with no such head.
pub fn qwen4_mtp_draft_bytes(
    arch: &ArchConfig,
    depth: usize,
    expert_slots: usize,
    head_expert_stride: u64,
    max_context: u32,
) -> Qwen4MtpBytes {
    if depth == 0 || !prices_head_of(arch) {
        return Qwen4MtpBytes::default();
    }
    let hidden = arch.hidden_size.max(0) as u64;
    if arch.mistral5.is_active() {
        let vocab = arch.vocab_size.max(0) as u64;
        let (head_kv, head_qsa) = qwen4_mtp_head_context_bytes(arch, max_context);
        let logit = std::mem::size_of::<foundation::LogitValue>() as u64;
        let depth = depth as u64;
        return Qwen4MtpBytes {
            head_kv,
            head_qsa,
            // Trunk rows, embeddings, the pair and the layer's input; then
            // the one output row.
            head_scratch: (QWEN4_MTP_SCRATCH_ROWS * 5 + 1) * hidden * FP16,
            head_expert_slots: (expert_slots as u64).saturating_mul(head_expert_stride),
            verify_scratch: (depth + 1) * vocab * FP16 + (depth + 2) * vocab * logit,
            row_states: depth.saturating_mul(gdn_state_bytes(arch)),
        };
    }
    let hc = arch.hyper_connections.mult.max(0) as u64;
    let vocab = arch.vocab_size.max(0) as u64;
    let rows = |n: u64| QWEN4_MTP_SCRATCH_ROWS * n.max(1) * FP16;
    let (head_kv, head_qsa) = qwen4_mtp_head_context_bytes(arch, max_context);
    let head_scratch = rows(hc * 2 * hidden) + 2 * rows(hc * hidden) + 2 * rows(hidden);
    let logit = std::mem::size_of::<foundation::LogitValue>() as u64;
    // GPU: `verify_logits` and `verify_normed`. Host: the round's
    // `(depth + 1) * vocab` batch and the one-row draft buffer; the plain
    // loop's own one-row buffer is not extra.
    let verify_scratch = QWEN4_MTP_SCRATCH_ROWS * vocab * FP16
        + QWEN4_MTP_SCRATCH_ROWS * hidden * FP16
        + (depth as u64 + 2) * vocab * logit;
    // A verify of `depth + 1` rows keeps at most `depth` of them.
    let captured = depth.min(QWEN4_ROW_STATE_MAX_ROWS) as u64;
    Qwen4MtpBytes {
        head_kv,
        head_qsa,
        head_scratch,
        head_expert_slots: (expert_slots as u64).saturating_mul(head_expert_stride),
        verify_scratch,
        row_states: captured.saturating_mul(qwen4_row_state_row_bytes(arch)),
    }
}

/// What an MTP open asks for, as the budget needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4MtpRequest {
    pub depth: usize,
    /// The slot count the trunk's cache resolves to; the head takes the same.
    pub expert_slots: usize,
    /// The `mtpLayers` entry's per-expert stride.
    pub head_expert_stride: u64,
}

/// The request for the install at `model_dir`, given what its trunk commits.
/// `None` for a family with no such head, at depth 0, or when the install's layout carries no
/// single `mtpLayers` entry: the open refuses that by name.
///
/// The slot count is read back from `committed.slot_cache`, which
/// [`crate::committed_breakdown_with_wiring`] sizes as the trunk's per-slot
/// bytes times the resolved count, so the division is exact. Under mapped
/// residency there is no slot cache and the count is 0 (the open refuses the
/// head there by name).
pub fn qwen4_mtp_request_for_install(
    model_dir: &Path,
    arch: &ArchConfig,
    depth: usize,
    committed: &CommittedBytes,
) -> Option<Qwen4MtpRequest> {
    if depth == 0 || !prices_head_of(arch) {
        return None;
    }
    let head_expert_stride = qwen4_mtp_head_expert_stride(model_dir)?;
    let max = crate::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES;
    let per_slot: u64 = crate::load_packed_experts_layout(model_dir, max)
        .ok()?
        .layers
        .iter()
        .map(|l| l.expert_stride)
        .sum();
    let expert_slots = committed.slot_cache.checked_div(per_slot).unwrap_or(0) as usize;
    Some(Qwen4MtpRequest {
        depth,
        expert_slots,
        head_expert_stride,
    })
}

/// The per-expert stride of the install's one `mtpLayers` entry, or `None`
/// when the layout carries no head (or not exactly one entry, which the open
/// refuses by name). Shared by the open's request and the catalog fit, so the
/// two read the head from the same place.
pub fn qwen4_mtp_head_expert_stride(model_dir: &Path) -> Option<u64> {
    let max = crate::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES;
    let entries = crate::load_packed_experts_mtp_layers(model_dir, max).ok()?;
    let [entry] = entries.as_slice() else {
        return None;
    };
    Some(entry.expert_stride)
}

/// [`crate::largest_context_within_with`] with the drafter counted: the
/// head's fixed terms come off `budget` first, and its KV and QSA rows join
/// the trunk's per-context cost, exactly as
/// [`resolve_max_context_with_qwen4_mtp`] charges them. Equal to the
/// trunk-only answer at depth 0 or for a family with no such head.
pub fn largest_context_within_with_qwen4_mtp(
    arch: &ArchConfig,
    budget: u64,
    quant: KvQuant,
    mtp: Qwen4MtpRequest,
) -> u32 {
    if mtp.depth == 0 || !prices_head_of(arch) {
        return crate::largest_context_within_with(arch, budget, quant);
    }
    let fixed =
        qwen4_mtp_draft_bytes(arch, mtp.depth, mtp.expert_slots, mtp.head_expert_stride, 0).fixed();
    crate::context_policy::largest_context_within_by(budget.saturating_sub(fixed), &|context| {
        let (kv, qsa) = qwen4_mtp_head_context_bytes(arch, context);
        kv_bytes_for_context_with(arch, context, quant)
            .saturating_add(kv)
            .saturating_add(qsa)
    })
}

/// A context resolved with the drafter counted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MtpPlan {
    /// `kv_bytes` here includes the head's KV and QSA rows.
    pub plan: ContextPlan,
    /// The drafter's bytes at `plan.resolved`.
    pub mtp: Qwen4MtpBytes,
    /// The trunk's commitment plus the drafter's fixed terms (folded into
    /// `slot_cache`, the "counted" side a custom ceiling bounds). What any
    /// later budget in the same open must read.
    pub committed: CommittedBytes,
}

/// A context refusal with the drafter counted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MtpRefused {
    /// The refusal, its figures including the drafter's bytes.
    pub refused: ContextRefused,
    pub family: crate::ModelFamily,
    pub depth: usize,
    /// The drafter's bytes at the refused window.
    pub mtp: Qwen4MtpBytes,
    /// Whether the same request fits with no draft depth named.
    pub fits_without: bool,
}

impl std::fmt::Display for Qwen4MtpRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}. These figures count the {} MTP drafter at depth {} (--speculative \
             with the mtp drafter, `speculation` on the C ABI, or TURBOSPARK_MTP_DRAFT): {}. ",
            self.refused,
            self.family.as_str(),
            self.depth,
            self.mtp
        )?;
        if self.fits_without {
            f.write_str("Without speculative drafting this request fits; ")?;
        }
        f.write_str(
            "a smaller --max-context, fewer expert-cache slots, a lower draft depth or no \
             draft depth needs less",
        )
    }
}

/// [`resolve_max_context_with`] for an open that names an MTP draft depth on
/// a family this module prices. The head's KV and QSA rows join the trunk's per-context cost,
/// so `Auto` sizes a window that holds both; the fixed terms join the
/// commitment. A request that no longer fits is refused as
/// [`ContextRefused::Qwen4Mtp`], naming the drafter and its bytes, by the
/// same rules (and tiers) the trunk alone is.
#[allow(clippy::too_many_arguments)]
pub fn resolve_max_context_with_qwen4_mtp(
    request: MaxContext,
    arch: &ArchConfig,
    trained: Option<u32>,
    default_context: u32,
    physical: u64,
    committed: CommittedBytes,
    policy: &LoadPolicy,
    quant: KvQuant,
    mtp: Qwen4MtpRequest,
) -> Result<Qwen4MtpPlan, ContextRefused> {
    let bytes_at = |context: u32| {
        qwen4_mtp_draft_bytes(
            arch,
            mtp.depth,
            mtp.expert_slots,
            mtp.head_expert_stride,
            context,
        )
    };
    let with = CommittedBytes {
        resident: committed.resident,
        slot_cache: committed.slot_cache.saturating_add(bytes_at(0).fixed()),
    };
    let kv_at = |context: u32| {
        let (kv, qsa) = qwen4_mtp_head_context_bytes(arch, context);
        kv_bytes_for_context_with(arch, context, quant)
            .saturating_add(kv)
            .saturating_add(qsa)
    };
    match resolve_max_context_by(
        request,
        trained,
        default_context,
        physical,
        with,
        policy,
        &kv_at,
    ) {
        Ok(plan) => Ok(Qwen4MtpPlan {
            mtp: bytes_at(plan.resolved),
            plan,
            committed: with,
        }),
        Err(refused) => {
            let fits_without = resolve_max_context_with(
                request,
                arch,
                trained,
                default_context,
                physical,
                committed,
                policy,
                quant,
            )
            .is_ok();
            let at = refused_window(&refused);
            Err(ContextRefused::Qwen4Mtp(Box::new(Qwen4MtpRefused {
                refused,
                family: arch.family,
                depth: mtp.depth,
                mtp: bytes_at(at),
                fits_without,
            })))
        }
    }
}

/// The window a refusal is about: the one asked for, or what `Auto` reached.
fn refused_window(refused: &ContextRefused) -> u32 {
    match refused {
        ContextRefused::TooLarge(e) => e.requested,
        ContextRefused::OverCap(e) => e.requested,
        ContextRefused::FloorUnmet(e) => e.resolved,
        ContextRefused::Qwen4Mtp(e) => refused_window(&e.refused),
    }
}

fn mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(test)]
#[path = "qwen4_mtp_budget_tests.rs"]
mod tests;
