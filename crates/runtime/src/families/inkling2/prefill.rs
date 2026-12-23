//! Chunked prefill for Inkling 2: the prompt through the multi-row verify
//! forward ([`super::verify`]), up to `PANEL_MAX_ROWS` rows per command
//! buffer, instead of one `produce` per token.
//!
//! Correctness rides an existing contract: every multi-row kernel computes
//! exactly the arithmetic of its decode twin, and
//! `tests/real_forward_inkling2_verify.rs` holds verify rows bit-identical to
//! sequential decode. So a chunked prefill leaves the same KV rows, conv
//! tails and last-row logits as the token-at-a-time loop, bit for bit
//! (`tests/real_forward_inkling2_prefill.rs`).
//!
//! Resident residency and native (NVFP4 / MXFP8) experts only, the verify
//! path's own limits; [`RealForwardRunner::inkling2_chunked_refusal`] answers
//! both `supports_chunked_prefill` and this driver's backstop, so they cannot
//! disagree. `TURBOSPARK_INKLING2_CHUNKED_PREFILL=0` restores the per-token
//! loop on an install that supports chunking (the A/B arm).

use foundation::LogitValue;

use crate::real_forward::{RealForwardError, RealForwardRunner};

/// Rows per prefill pass: `TURBOSPARK_INKLING2_PANEL_ROWS` (1 to
/// `PANEL_MAX_ROWS`), default `PANEL_MAX_ROWS`. A throughput choice only:
/// both prefill arms give a result independent of the panel size (the exact
/// arm bit for bit against sequential decode, the matrix-unit arm by row
/// independence).
fn panel_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        let max = super::verify::PANEL_MAX_ROWS;
        std::env::var("TURBOSPARK_INKLING2_PANEL_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(max, |r| r.clamp(1, max))
    })
}

fn chunked_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TURBOSPARK_INKLING2_CHUNKED_PREFILL").as_deref() != Ok("0"))
}

/// The open-time GPU touch (`RealForwardRunner::inkling2_prewarm`): on unless
/// `TURBOSPARK_INKLING2_PREWARM=0`.
fn prewarm_enabled() -> bool {
    std::env::var("TURBOSPARK_INKLING2_PREWARM").as_deref() != Ok("0")
}

impl RealForwardRunner {
    /// The first command buffer that references the resident experts (about
    /// 15.7 GB) and the dense weights waits about 1.2 to 2.8 s before its GPU
    /// work starts, while the driver maps them; measured 2026-11-23, a first
    /// decode token at 1.5 to 2.8 s wall for 30 ms of GPU. This submits one
    /// tiny dispatch per buffer at the end of open WITHOUT waiting, so that
    /// mapping overlaps whatever comes next (the rest of the caller's setup,
    /// a user typing the first message). The first real pass queues behind
    /// it on the same queue, so it is never slower than without. Resident
    /// installs only (a streamed open has no expert buffers to map). Writes
    /// one half into a scratch buffer; the model's buffers are only read.
    pub(crate) fn inkling2_prewarm(&mut self) -> Result<(), RealForwardError> {
        if !prewarm_enabled() || !self.inkling2_has_resident_experts() {
            return Ok(());
        }
        foundation::engaged!("inkling2_prewarm");
        // Not waited on here. Metal retains the buffer objects but not the
        // mapping behind the trunk, so the readers hold the pass until a real
        // one has finished or the runner goes away.
        self.trunk_readers.prewarm = self
            .inkling2_prewarm_commit()?
            .map(gpu::CommittedPass::waiting_on_drop);
        Ok(())
    }

    /// Starts the bounded keep-warm (KERN-05 Step 3) when
    /// `TURBOSPARK_INKLING2_KEEPWARM_MS=<50..=5000>` is set, optionally with
    /// `TURBOSPARK_INKLING2_KEEPWARM_WINDOW_S=<1..=3600>` (default 120). Off
    /// by default. A thread names the buffers the prewarm names (every
    /// resident expert buffer and the trunk) once per interval while the
    /// runner is idle, until the window after its last pass, and not under
    /// memory pressure. Without it the first pass after 1 to 2 s idle waits
    /// 150 to 260 ms on mlx4 while macOS remaps them; with it, 2 to 6 ms
    /// (`docs/designs/speedup-kern.md`). A streamed install names nothing
    /// (its experts are mapped and the system must stay free to drop them),
    /// so the knob is refused there rather than ignored, and so is a bad
    /// value.
    pub(crate) fn inkling2_start_keep_warm(&mut self) -> Result<(), RealForwardError> {
        let env = |k: &str| std::env::var(k).ok();
        let cfg = gpu::KeepWarmConfig::parse(
            env("TURBOSPARK_INKLING2_KEEPWARM_MS").as_deref(),
            env("TURBOSPARK_INKLING2_KEEPWARM_WINDOW_S").as_deref(),
        )
        .map_err(|e| RealForwardError::Unsupported(format!("TURBOSPARK_INKLING2_KEEPWARM: {e}")))?;
        let Some(cfg) = cfg else {
            return Ok(());
        };
        let Some(st) = self.real_inkling2.as_ref() else {
            return Ok(());
        };
        let Some(res) = st.resident.as_ref() else {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_INKLING2_KEEPWARM: only an install with resident experts keeps \
                 warm; a streamed install's experts are mapped and never named"
                    .to_string(),
            ));
        };
        let mut buffers: Vec<gpu::MetalBuffer> = res.layers.to_vec();
        buffers.push(self.weights.buffer().to_owned());
        self.trunk_readers.keep_warm =
            Some(gpu::KeepWarm::start(&self.context, buffers, cfg).map_err(RealForwardError::Gpu)?);
        foundation::engaged!("inkling2_keep_warm");
        Ok(())
    }

    /// The keep-warm's counters, or `None` when none is running.
    pub(crate) fn inkling2_keep_warm_stats(&self) -> Option<gpu::KeepWarmStats> {
        self.trunk_readers
            .keep_warm
            .as_ref()
            .map(gpu::KeepWarm::stats)
    }

    /// Whether this is an Inkling 2 runner with resident experts, the only
    /// case [`Self::inkling2_prewarm_commit`] has buffers to name.
    pub(crate) fn inkling2_has_resident_experts(&self) -> bool {
        self.real_inkling2
            .as_ref()
            .is_some_and(|st| st.resident.is_some())
    }

    /// The prewarm's command buffer: one tiny dispatch per resident expert
    /// buffer and one on the trunk, committed and NOT waited on. Shared by
    /// the open-time prewarm and tslab's idle-gap `prewarm` arm (KERN-05),
    /// which waits on it. `None` without resident experts. Ignores
    /// `TURBOSPARK_INKLING2_PREWARM` and marks nothing engaged: the caller
    /// decides both.
    pub(crate) fn inkling2_prewarm_commit(
        &mut self,
    ) -> Result<Option<gpu::CommittedPass>, RealForwardError> {
        let Some(res) = self
            .real_inkling2
            .as_ref()
            .and_then(|st| st.resident.as_ref())
        else {
            return Ok(None);
        };
        let scratch = self.context.new_output_buffer(16);
        let pass = self.context.begin_pass_labeled("inkling2 prewarm");
        let mut touch = |b: &gpu::MetalBuffer| {
            gpu::encode_inkling2_copy_half(&mut self.context, &pass, (b, 0), (&scratch, 0), 1)
                .map_err(RealForwardError::Gpu)
        };
        for b in &res.layers {
            touch(b)?;
        }
        touch(self.weights.buffer())?;
        Ok(Some(pass.commit_checked().map_err(RealForwardError::Gpu)?))
    }

    /// Why this install cannot take the chunked driver, or `None` when it
    /// can. Install-level only.
    pub(crate) fn inkling2_chunked_refusal(&self) -> Option<String> {
        let st = self.real_inkling2.as_ref()?;
        if st.resident.is_none() {
            return Some(
                "Inkling 2 chunked prefill needs resident expert residency; the streamed \
                 path routes on the host and has no multi-row form"
                    .to_string(),
            );
        }
        st.multi_row_refusal()
    }

    /// Whether a block drafter can be primed from the chunked driver's
    /// panels instead of the token-at-a-time walk. The walk costs a full
    /// forward per prompt token and never reaches the matrix-unit prefill,
    /// so it also leaves a different KV from plain decode's prefill.
    /// `TURBOSPARK_DFLASH_CHUNKED_PREFILL=0` keeps the walk.
    pub(crate) fn inkling2_chunked_drafter_prefill(&self) -> bool {
        self.inkling2_dspark_open()
            && chunked_enabled()
            && self.inkling2_chunked_refusal().is_none()
            && self.prompt_vision.is_none()
            && self
                .real_inkling2
                .as_ref()
                .is_some_and(|s| s.loopcd.is_none())
    }

    pub(crate) fn prefill_chunk_real_inkling2(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        self.prefill_panels_inkling2(tokens, start_position, logits, None)
    }

    /// [`Self::prefill_chunk_real_inkling2`] that also writes the drafter's
    /// context rows, panel by panel, because the next panel overwrites the
    /// taps. `hold_last` leaves the prompt's final position unwritten, as the
    /// walk does; the first draft round writes it.
    pub(crate) fn prefill_chunk_real_inkling2_priming_drafter(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        hold_last: bool,
    ) -> Result<(), RealForwardError> {
        foundation::engaged!("dflash_chunked_prefill");
        let end = start_position + tokens.len() - usize::from(hold_last && !tokens.is_empty());
        self.prefill_chunk_is_final = hold_last;
        let result = self.prefill_panels_inkling2(tokens, start_position, logits, Some(end));
        self.prefill_chunk_is_final = true;
        result
    }

    fn prefill_panels_inkling2(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        prime_to: Option<usize>,
    ) -> Result<(), RealForwardError> {
        if tokens.is_empty() {
            return Err(RealForwardError::Unsupported(
                "prefill_chunk called with an empty chunk".to_string(),
            ));
        }
        // LoopCD has no multi-row form; the per-token path fills its
        // reference slots through the headless passes.
        if self
            .real_inkling2
            .as_ref()
            .is_some_and(|s| s.loopcd.is_some())
        {
            return self.prefill_chunk_inkling2_sequential(tokens, start_position, logits);
        }
        if let Some(why) = self.inkling2_chunked_refusal() {
            return Err(RealForwardError::Unsupported(why));
        }
        if !chunked_enabled() {
            return self.prefill_chunk_inkling2_sequential(tokens, start_position, logits);
        }
        foundation::engaged!("inkling2_chunked_prefill");
        let rows = panel_rows();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(rows);
            let last = offset + take == tokens.len();
            // Only the final row's logits are returned, so only it pays for
            // the 201k-row head; a non-final panel runs no head at all.
            let (out, head): (&mut [LogitValue], _) = if last {
                (&mut *logits, super::verify::HeadRows::Last)
            } else {
                (&mut [], super::verify::HeadRows::None)
            };
            self.rows_real_inkling2(
                &tokens[offset..offset + take],
                start_position + offset,
                out,
                head,
            )?;
            if let Some(to) = prime_to {
                self.inkling2_dspark_sync(to.min(start_position + offset + take))?;
            }
            offset += take;
        }
        // A prefill is not a verify: nothing may roll it back.
        if let Some(st) = self.real_inkling2.as_mut() {
            st.verify = None;
        }
        Ok(())
    }

    /// One `produce` per token, the head only on the last.
    fn prefill_chunk_inkling2_sequential(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let last = tokens.len() - 1;
        for (i, &token) in tokens.iter().enumerate() {
            let position = start_position + i;
            if i == last {
                self.produce_real_inkling2(token, position, logits)?;
            } else {
                self.skip_head = true;
                let result = self.produce_real_inkling2(token, position, logits);
                self.skip_head = false;
                result?;
            }
        }
        Ok(())
    }
}
