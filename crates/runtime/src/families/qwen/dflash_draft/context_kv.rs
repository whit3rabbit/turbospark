use super::ring_spans;
use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_dispatch::encode_gemm_any;
use crate::real_forward_utils::norm_view;

impl RealForwardRunner {
    /// The context-KV write: capture rows `[0, rows)` become target-derived
    /// KV at positions `[capture_base, capture_base + rows)`, and the
    /// cursor advances to `capture_base + rows`.
    ///
    /// The rows are written from CAPTURE_BASE and not from the cursor
    /// because the write must cover the whole span the last verify
    /// accepted, part of which sits BEHIND the post-rewind cursor: the
    /// accepted proposals' slots still hold DRAFT-written KV (mask-token
    /// inputs), and the reference overwrites every accepted row with
    /// target-derived KV each round. Rows behind the cursor that were
    /// already correct are rewritten with identical values, which is
    /// idempotent by determinism.
    ///
    /// The recipe is the reference's `precompute_and_store_context_kv`,
    /// split into the per-layer projections this engine already dispatches
    /// rather than one fused GEMM: fc, `hidden_norm`, then per layer
    /// `k_proj`/`v_proj` straight into the slots (batched: the slot stride
    /// IS the kernel's row stride, asserted at build), per-head `k_norm` in
    /// place, RoPE in place at each row's own position.
    ///
    /// `first_row` slices a capture wider than one GEMM can take: rows
    /// `[first_row, first_row + rows)` land at positions from `capture_base +
    /// first_row`. Every GEMM here goes through `encode_gemm_any`, which caps
    /// `rows` at `gpu::MAX_BATCH_ROWS`, so the chunked prefill driver writes
    /// its 64-row micro-batch as consecutive slices rather than widening
    /// this pass. Each slice advances the cursor to its own end and marks
    /// the capture consumed; the write reads only `capture_base`, so later
    /// slices of the same capture are unaffected, and the driver re-notes
    /// the capture after its last slice. Every other caller passes 0.
    pub(crate) fn dflash_context_write(
        &mut self,
        first_row: usize,
        rows: usize,
    ) -> Result<(), RealForwardError> {
        let (hidden, aux_count, layers, num_kv, head_dim, capacity) = {
            let d = self.real_dflash.as_ref().expect("caller checked");
            (
                d.shape.hidden,
                d.shape.aux_count,
                d.shape.layers,
                d.shape.num_kv_heads,
                d.shape.head_dim,
                d.capture_capacity,
            )
        };
        let aux_width = hidden * aux_count;
        let kv_dim = num_kv * head_dim;
        if first_row + rows > capacity {
            return Err(RealForwardError::Unsupported(format!(
                "the DFlash2 context write asks for capture rows [{first_row}, {}) of a \
                 {capacity}-row buffer",
                first_row + rows,
            )));
        }
        let base_pos = self
            .real_dflash
            .as_ref()
            .expect("caller checked")
            .capture_base
            + first_row;
        let capture_off = (first_row * aux_width * 2) as u64;
        // BEFORE the pass, not after it: this is a pure function of
        // `capture_base`, `rows` and the cursor, and refusing after
        // `commit_and_wait` would have already written the rows the
        // refusal says were not written.
        {
            let d = self.real_dflash.as_ref().expect("caller checked");
            if base_pos + rows < d.kv.position() {
                return Err(RealForwardError::Unsupported(format!(
                    "the DFlash2 context write would move the cursor BACKWARD: {} to {}",
                    d.kv.position(),
                    base_pos + rows
                )));
            }
            // `advance_by` below would step over the missing rows, and the
            // drafter would then attend to whatever their slots hold.
            if base_pos > d.kv.position() {
                return Err(RealForwardError::Unsupported(format!(
                    "the DFlash2 context write at {base_pos} would leave a gap: its cache \
                     covers [0, {})",
                    d.kv.position()
                )));
            }
        }

        let pass = self.context.begin_pass_labeled("dflash ctx kv");
        let (context, weights, index, dflash) = (
            &mut self.context,
            &self.weights,
            &self.index,
            self.real_dflash.as_ref().expect("caller checked"),
        );

        encode_gemm_any(
            context,
            &pass,
            weights,
            index,
            "dflash.fc.weight",
            hidden,
            aux_width,
            (&dflash.capture, capture_off),
            (&dflash.ctx_combined, 0),
            rows,
        )?;
        let hidden_norm = norm_view(weights, index, "dflash.hidden_norm.weight", hidden)?;
        // One dispatch over all rows: the per-head kernel reduces each
        // `hidden`-wide row on its own and shares the one weight, which is
        // exactly the per-row norm.
        gpu::encode_rms_norm_bf16w_perhead(
            context,
            &pass,
            (&dflash.ctx_combined, 0),
            hidden_norm,
            (&dflash.ctx_normed, 0),
            rows as u32,
            hidden as u32,
            dflash.config.rms_eps,
        )
        .map_err(RealForwardError::Gpu)?;
        let spans = ring_spans(dflash.kv.capacity(0), base_pos, rows);
        for layer in 0..layers {
            let name = |s: &str| format!("dflash.layers.{layer}.{s}");
            let k_norm = norm_view(weights, index, &name("self_attn.k_norm.weight"), head_dim)?;
            for is_k in [true, false] {
                let suffix = if is_k {
                    "self_attn.k_proj.weight"
                } else {
                    "self_attn.v_proj.weight"
                };
                for &(row0, count) in spans.iter().filter(|s| s.1 > 0) {
                    let (buf, off) = if is_k {
                        dflash.kv.k_slot(layer, base_pos + row0)
                    } else {
                        dflash.kv.v_slot(layer, base_pos + row0)
                    };
                    encode_gemm_any(
                        context,
                        &pass,
                        weights,
                        index,
                        &name(suffix),
                        kv_dim,
                        hidden,
                        (&dflash.ctx_normed, (row0 * hidden * 2) as u64),
                        (buf, off as u64),
                        count,
                    )?;
                }
            }
            // Per SPAN, not per `rows`: the ring wrap the spans split is what
            // makes one contiguous run wrong on a straddling round.
            for &(row0, count) in spans.iter().filter(|s| s.1 > 0) {
                let (k_buf, k_row) = dflash.kv.k_slot(layer, base_pos + row0);
                let k_row = k_row as u64;
                gpu::encode_rms_norm_bf16w_perhead(
                    context,
                    &pass,
                    (k_buf, k_row),
                    k_norm,
                    (k_buf, k_row),
                    (num_kv * count) as u32,
                    head_dim as u32,
                    dflash.config.rms_eps,
                )
                .map_err(RealForwardError::Gpu)?;
                gpu::encode_rope_proportional_neox_rows(
                    context,
                    &pass,
                    (k_buf, k_row),
                    (base_pos + row0) as u32,
                    count as u32,
                    num_kv as u32,
                    head_dim as u32,
                    (head_dim / 2) as u32,
                    dflash.config.theta,
                )
                .map_err(RealForwardError::Gpu)?;
            }
        }
        // The wait is unconditional: priming exists FOR the KV rows, and
        // they are not written until the GPU has run this pass.
        pass.commit_checked().map_err(RealForwardError::Gpu)?.wait();
        let d = self.real_dflash.as_mut().expect("caller checked");
        let target = base_pos + rows;
        d.kv.advance_by(target - d.kv.position());
        // Consumed: a later draft must not rewrite these rows, which the
        // next trunk pass replaces wholesale.
        d.capture_rows = 0;
        Ok(())
    }
}
