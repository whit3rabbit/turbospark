//! The DFlash2 block-diffusion drafter's state and context-KV half
//! (`docs/DFLASH2.md`). The draft forward itself is `dflash_draft/`.
//!
//! Two facts about this drafter organize everything below:
//!
//! 1. **Its KV cache holds TARGET-derived rows for committed positions.**
//!    Every round, the states the trunk's verify pass captured at layers
//!    `[5, 19, 33, 47, 61]` are fused by `fc`, normed by `hidden_norm`, and
//!    projected by the drafter's own `k_proj`/`v_proj` into the cache. The
//!    drafter never runs its layers over the context; a draft pass is
//!    always and only the `block + 1` query rows (bonus token + masks).
//! 2. **The capture buffer is the fc input, already laid out.** Five aux
//!    states per row, concatenated `[row][aux][hidden]`, is exactly the
//!    `[rows, 5 * hidden]` matrix `fc` multiplies, so nothing rearranges a
//!    captured row between the trunk pass and the context write.
//!
//! The cursor discipline, which is where a quiet bug would live:
//!
//! - `kv.position()` counts positions whose rows are FINAL (target-derived
//!   for committed tokens). Query rows written by a draft sit AT or BEYOND
//!   the cursor and are always rewritten before anything reads them again:
//!   the next round's context write covers the accepted prefix, and the
//!   next draft rewrites its own block.
//! - `capture_base`/`capture_rows` describe the capture buffer's contents:
//!   set by every trunk pass (`produce`: one row; `produce_batched`: the
//!   batch). A rollback's shortened re-verify overwrites the same leading
//!   rows with identical values, so capture contents never need unwinding.
//! - At `dflash_draft_block` entry the invariant is `kv.position() ==
//!   capture_base + accepted - 1`... in the loop's terms, the context
//!   write covers `[kv.position(), base)` from capture rows
//!   `[0, base - kv.position())`, and the invariant checked is simply
//!   `capture_base == kv.position()` once the accepted prefix has been
//!   committed. It fails loudly rather than drafting off stale rows.
//!
//! Like `MtpState`, this allocates NOTHING unless a drafter was asked for
//! at open, so a dflash-carrying install with drafting off is
//! byte-identical in output and footprint to a dflashless one.

use model_io::{ArchConfig, ResidentIndex};

use super::batched::BatchedScratch;
pub use super::dflash_state::{dflash_speculation_blocker, install_has_dflash};
pub(crate) use super::dflash_state::{
    DflashConfig, DflashDraftPolicy, DflashShape, DFLASH_RESIDUAL_SCALE, DFLASH_RING_SLACK,
    DFLASH_TOP_K, DFLASH_WINDOW,
};
use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_types::QWEN_STEEL_PREFILL_BATCH;

/// Rows the capture buffer holds at open: the chunked prefill driver's
/// widest Steel micro-batch, because that driver captures a whole
/// micro-batch before the context write consumes it in slices of at most
/// `gpu::MAX_BATCH_ROWS` (`prefill.rs`, `Priming::Dflash`). The ANE prefill
/// split's wider micro-batch widens it (`DflashState::ensure_capture_rows`). The verify pass fills at most
/// `block + 1 <= MAX_BATCH_ROWS` of them. Only `capture` is this wide: the
/// write's `ctx_combined` / `ctx_normed` intermediates are per slice.
pub(crate) const DFLASH_CAPTURE_ROWS: usize = QWEN_STEEL_PREFILL_BATCH;
const _: () = assert!(DFLASH_CAPTURE_ROWS >= gpu::MAX_BATCH_ROWS);

/// Whether a DFlash2 run prefills through the chunked driver
/// (`TURBOSPARK_DFLASH_CHUNKED_PREFILL`, on unless `0`). Off keeps the
/// token-at-a-time walk, the reference the chunked variant is tested
/// against. Read once per process.
pub(crate) fn dflash_chunked_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TURBOSPARK_DFLASH_CHUNKED_PREFILL").as_deref() != Ok("0"))
}

/// The drafter's per-open state.
pub(crate) struct DflashState {
    pub(crate) kv: gpu::KvCacheManager,
    /// `[capture_capacity][aux_count][hidden]`, the fc input layout.
    pub(crate) capture: gpu::MetalBuffer,
    /// Rows `capture` holds: [`DFLASH_CAPTURE_ROWS`], or the ANE prefill
    /// split's micro-batch width once the split has run with the drafter
    /// open ([`Self::ensure_capture_rows`]).
    pub(crate) capture_capacity: usize,
    /// Position of capture row 0; set by every trunk pass.
    pub(crate) capture_base: usize,
    /// Valid leading rows in the capture buffer.
    pub(crate) capture_rows: usize,
    /// Proposals per round.
    pub(crate) block: usize,
    pub(crate) shape: DflashShape,
    /// The drafter's taps, mask id, rope theta and depth, from the install's
    /// sidecar or the 27B defaults ([`DflashConfig::for_install`]).
    pub(crate) config: DflashConfig,
    /// The M-row scratch the QWEN trunk's verify pass runs on, owned here so
    /// a dflash-only install (no MTP head) can still verify batched. `None`
    /// on a trunk that brings its own (Muse, `families/museglimmer/verify.rs`).
    pub(crate) batched: Option<BatchedScratch>,
    // The draft pass's own buffers, sized MAX_BATCH_ROWS rows.
    pub(crate) x: gpu::MetalBuffer,
    pub(crate) normed: gpu::MetalBuffer,
    pub(crate) conv_p: gpu::MetalBuffer,
    pub(crate) conv_f: gpu::MetalBuffer,
    pub(crate) sub_out: gpu::MetalBuffer,
    pub(crate) coeffs: gpu::MetalBuffer,
    pub(crate) q: gpu::MetalBuffer,
    pub(crate) attn_out: gpu::MetalBuffer,
    pub(crate) attn: gpu::AttentionScratch,
    pub(crate) ffn_gate: gpu::MetalBuffer,
    pub(crate) ffn_up: gpu::MetalBuffer,
    pub(crate) ffn_act: gpu::MetalBuffer,
    /// fc / hidden_norm outputs for the context write, `[rows][hidden]`.
    pub(crate) ctx_combined: gpu::MetalBuffer,
    pub(crate) ctx_normed: gpu::MetalBuffer,
    /// The selector's `hidden_projection` output, `[rows][rank]`.
    pub(crate) hproj: gpu::MetalBuffer,
    /// The drafter head's logits, `[rows][vocab]` (the TRUNK's lm_head).
    pub(crate) logits: gpu::MetalBuffer,
}

impl DflashState {
    /// Returns `None` when no drafter was asked for; ERRORS when one was
    /// asked for and the install cannot serve it, exactly `MtpState`'s
    /// two-condition split.
    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        index: &ResidentIndex,
        arch: &ArchConfig,
        install_dir: &std::path::Path,
        max_context: usize,
        policy: DflashDraftPolicy,
        gdn_shape: Option<gpu::GdnShape>,
    ) -> Result<Option<Self>, RealForwardError> {
        let block = match policy {
            DflashDraftPolicy::Off => return Ok(None),
            DflashDraftPolicy::Auto => {
                if !install_has_dflash(index) {
                    return Ok(None);
                }
                super::dflash_auto_block(
                    crate::real_forward_dispatch::int4_mma8_setting(),
                    arch.num_experts == 0,
                )
            }
            DflashDraftPolicy::Fixed(block) | DflashDraftPolicy::Dflash2(block) => {
                // A drafterless MoE install gets the MoE reason, not the
                // generic advice below, which names the 27B drafter that
                // cannot run on this trunk.
                if arch.num_experts != 0 && !install_has_dflash(index) {
                    return Err(RealForwardError::Unsupported(
                        dflash_speculation_blocker(index, arch, false)
                            .expect("a drafterless MoE install is always blocked"),
                    ));
                }
                if !install_has_dflash(index) {
                    return Err(RealForwardError::Unsupported(format!(
                        "TURBOSPARK_DFLASH_DRAFT={block} asks for the DFlash2 drafter, but this \
                         install carries none (dflash.fc.weight is not in the resident index); \
                         stream it beside the trunk (docs/DFLASH2.md)"
                    )));
                }
                // Refused rather than promoted to 1: a caller that named a
                // block of zero named something no drafter can serve, and
                // silently drafting one token gives them a live drafter
                // whose every round the loop then refuses. `Off` is the
                // spelling for "no drafter".
                if block == 0 {
                    return Err(RealForwardError::Unsupported(
                        "the DFlash2 drafter was asked for at a block of 0; use Off (or \
                         TURBOSPARK_DFLASH_DRAFT=0) to turn drafting off"
                            .to_string(),
                    ));
                }
                block
            }
        };
        if block + 1 > gpu::MAX_BATCH_ROWS {
            return Err(RealForwardError::Unsupported(format!(
                "DFlash2 block {block} verifies {} rows, over the batched kernel's cap of {}",
                block + 1,
                gpu::MAX_BATCH_ROWS
            )));
        }

        let hidden = arch.hidden_size as usize;
        let vocab = arch.vocab_size as usize;
        let config = DflashConfig::for_install(install_dir, arch)?;
        let shape = DflashShape::derive(index, hidden, vocab, config.layers)?;
        // The install-side half of the aux contract: fc fuses as many
        // states as the config names taps.
        if shape.aux_count != config.aux_layers.len() {
            return Err(RealForwardError::Unsupported(format!(
                "dflash.fc.weight fuses {} aux states but this drafter taps {} trunk layers \
                 ({:?})",
                shape.aux_count,
                config.aux_layers.len(),
                config.aux_layers
            )));
        }

        // The drafter's own KV: `layers` sliding layers at ITS kv width, in
        // rings of window + slack, built from a cloned arch whose kv fields
        // are the DRAFTER's and not the trunk's. Nothing else reads this
        // manager, so the clone's unrelated fields are inert.
        let mut kv_arch = arch.clone();
        kv_arch.num_layers = shape.layers as i64;
        kv_arch.full_attention_layer_mask = vec![0u8; shape.layers];
        kv_arch.num_kv_heads = shape.num_kv_heads as i64;
        kv_arch.num_full_kv_heads = shape.num_kv_heads as i64;
        kv_arch.head_dim = shape.head_dim as i64;
        kv_arch.full_head_dim = shape.head_dim as i64;
        let kv = gpu::KvCacheManager::new(
            context.device(),
            &kv_arch,
            max_context,
            true,
            Some(DFLASH_WINDOW),
            1,
            Some(DFLASH_WINDOW + DFLASH_RING_SLACK),
        )
        .map_err(RealForwardError::Gpu)?;
        let kv_stride = shape.num_kv_heads * shape.head_dim * 2;
        for layer in 0..shape.layers {
            if kv.k_stride(layer) != kv_stride {
                return Err(RealForwardError::Unsupported(format!(
                    "the drafter's KV stride {} is not the {kv_stride} bytes a batched \
                     projection writes per row",
                    kv.k_stride(layer)
                )));
            }
        }

        let rows = gpu::MAX_BATCH_ROWS as u64;
        let h = hidden as u64;
        let inter = shape.inter as u64;
        let vocab = arch.vocab_size as u64;
        // Built before `halfs` binds `context` immutably: the verify
        // scratch's argument buffer needs it mutably. The tape records: a
        // partial round replays the accepted prefix over it instead of
        // re-verifying (`RealForwardRunner::rollback_retaining`).
        let batched = gdn_shape
            .map(|shape| BatchedScratch::new(context, arch, shape, block + 1, true))
            .transpose()
            .map_err(RealForwardError::Gpu)?;
        let halfs = |n: u64| context.new_output_buffer(rows * n * 2);
        let state = Self {
            kv,
            capture: context
                .new_output_buffer(DFLASH_CAPTURE_ROWS as u64 * shape.aux_count as u64 * h * 2),
            capture_capacity: DFLASH_CAPTURE_ROWS,
            capture_base: 0,
            capture_rows: 0,
            block,
            // The GQA-shared decode kernel, as the trunk's scratch uses for
            // this family. The drafter runs `block + 1` one-row attention
            // dispatches per layer over a 2,048-token ring, and the barrier
            // kernel's cost grows with that span: the draft phase measured
            // 21.2 ms at a 2,940-token prompt against 11.4 ms with this
            // kernel (`docs/KAPITSA_KERNELS.md`, lever 8). It is not
            // bit-identical to the barrier kernel, which only moves the
            // PROPOSALS (acceptance was unchanged on the real install);
            // verification keeps the output lossless. The dispatcher falls
            // back to the barrier kernel for any shape it does not serve.
            attn: gpu::AttentionScratch::new(
                context,
                shape.num_heads as u32,
                shape.head_dim as u32,
            )
            .with_decode_kernel(gpu::DecodeAttentionKernel::GqaShared),
            batched,
            x: halfs(h),
            normed: halfs(h),
            conv_p: halfs(h),
            conv_f: halfs(h),
            sub_out: halfs(h),
            coeffs: context.new_output_buffer(rows * shape.conv_rows as u64 * 2),
            q: halfs(shape.num_heads as u64 * shape.head_dim as u64),
            attn_out: halfs(shape.num_heads as u64 * shape.head_dim as u64),
            ffn_gate: halfs(inter),
            ffn_up: halfs(inter),
            ffn_act: halfs(inter),
            ctx_combined: halfs(h),
            ctx_normed: halfs(h),
            hproj: context.new_output_buffer(rows * shape.rank as u64 * 2),
            logits: halfs(vocab),
            shape,
            config,
        };
        Ok(Some(state))
    }

    pub(crate) fn reset(&mut self) {
        self.kv.reset();
        self.capture_base = 0;
        self.capture_rows = 0;
    }

    /// Widens `capture` to at least `rows` rows. Only the ANE prefill split
    /// asks (its micro-batch is 2048 rows against Steel's 64), and it asks
    /// before a micro-batch is encoded, so nothing in flight reads the old
    /// buffer. Grown here rather than at open because the split can be
    /// switched on after open (`set_ane_prefill`), and an install that never
    /// splits never pays for it: at Qwen3.8-27B's shape (5 aux taps of 5120)
    /// 2048 rows are 100 MiB, computed, not measured.
    #[cfg(feature = "ane-prefill")]
    pub(crate) fn ensure_capture_rows(&mut self, context: &gpu::MetalContext, rows: usize) {
        if rows <= self.capture_capacity {
            return;
        }
        let row_bytes = self.shape.aux_count as u64 * self.shape.hidden as u64 * 2;
        self.capture = context.new_output_buffer(rows as u64 * row_bytes);
        self.capture_capacity = rows;
        self.capture_base = 0;
        self.capture_rows = 0;
    }

    /// The Qwen trunk's verify scratch, or an error on a trunk that verifies
    /// on its own.
    pub(crate) fn verify_scratch(&self) -> Result<&BatchedScratch, RealForwardError> {
        self.batched.as_ref().ok_or_else(|| {
            RealForwardError::Unsupported(
                "this DFlash2 drafter was opened beside a trunk with no Qwen verify scratch"
                    .to_string(),
            )
        })
    }

    /// Encodes the copy of trunk `layer`'s output rows (`x`'s first `rows`)
    /// into this drafter's capture, or nothing if it does not tap the layer.
    pub(crate) fn encode_tap(
        &self,
        context: &mut gpu::MetalContext,
        pass: &gpu::PassEncoder,
        x: &gpu::MetalBuffer,
        layer: usize,
        rows: usize,
    ) -> Result<(), RealForwardError> {
        let Some(aux) = self.aux_slot(layer) else {
            return Ok(());
        };
        let hidden = self.shape.hidden;
        gpu::encode_dflash_copy_rows(
            context,
            pass,
            (x, 0),
            (&self.capture, (aux * hidden) as u64 * 2),
            rows as u32,
            hidden as u32,
            (self.shape.aux_count * hidden) as u32,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// Records what a trunk pass just captured. Called by the hooks in
    /// `produce_real_qwen` / `produce_batched` after their pass commits.
    pub(crate) fn note_capture(&mut self, base: usize, rows: usize) {
        self.capture_base = base;
        self.capture_rows = rows;
    }

    /// Which capture column trunk `layer` feeds, or `None` when the
    /// drafter does not tap it.
    pub(crate) fn aux_slot(&self, layer: usize) -> Option<usize> {
        self.config.aux_layers.iter().position(|&l| l == layer)
    }
}

impl RealForwardRunner {
    /// Why DFlash2 speculation cannot run on this runner, or `None` if it
    /// can; the CLI's hard-fail message for `--speculative-drafter dflash`.
    pub fn dflash_speculation_blocker(&self) -> Option<String> {
        // Inkling 2's block drafter is DSpark, with its own batched verify:
        // the routed-MoE refusal below is about Qwen's drafters.
        if self.real_inkling2.is_some() {
            return self.inkling2_speculation_blocker();
        }
        if self.real_muse.is_some() && self.real_dflash.is_some() {
            if let Some(reason) = self.muse_batched_refusal() {
                return Some(reason);
            }
        }
        // As in `speculation_blocker`: `--kv-bits` leaves an `Auto` drafter
        // closed.
        let kv_bits = self.qwen_kv_bits_speculation_blocker();
        let has_drafter = self.real_dflash.is_some()
            || (kv_bits.is_some() && super::install_has_dflash(&self.index));
        dflash_speculation_blocker(&self.index, &self.arch, has_drafter).or(kv_bits)
    }
}
