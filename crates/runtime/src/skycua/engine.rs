//! The fast route's forward pass: the whole prompt in one bidirectional
//! prefix, then, for an action that carries text, a causal continuation.
//!
//! It is its own driver because the order is different from every prefill
//! here. Full attention reads the WHOLE prompt's keys, so a layer's K/V rows
//! must all exist before its first query runs: layers are the outer loop and
//! 64-row slices the inner one, where the chunked prefill has it the other
//! way round. The recurrent layers stay causal and run their slices in order.
//!
//! The two routes share nothing but weights. A prefix leaves K/V rows and
//! recurrent state no token sequence explains, so [`SkyCua`] resets the
//! runner around every fast call.

use std::path::Path;

use foundation::LogitValue;
use gpu::{MetalBuffer, MetalContext, PassEncoder};
use model_io::{ArchConfig, ModelFamily, ResidentIndex};

use super::actions::{Domain, Support};
use super::heads::{Decision, HeadInput, Trace};
use super::lora::{PolicyLora, Site};
use super::policy::{refused, Policy, LATENT_SLOTS, POLICY_DIR};
use crate::families::qwen::{
    encode_dense_ffn_act_batched, encode_full_attention_in_proj_batched,
    encode_full_attention_o_proj_batched, encode_linear_core_batched,
    encode_linear_in_proj_batched, encode_linear_out_proj_batched, full_attention_kv_slots,
    layer_tensor, BatchedScratch, RealQwenState, RMS_EPS, TRUNK_PREFIX,
};
use crate::producer::LogitProducer;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_rows, encode_gemv_any};
use crate::real_forward_types::{RealForwardError, QWEN_STEEL_PREFILL_BATCH};
use crate::real_forward_utils::norm_view;

const SLICE: usize = QWEN_STEEL_PREFILL_BATCH;
const EMBED: &str = "language_model.model.embed_tokens.weight";
const HEAD: &str = "language_model.lm_head.weight";
/// Rows from the end of the latent ones to the end of the prompt: a newline,
/// the closing think tag, a newline and the action row.
const ROWS_AFTER_LATENTS: usize = 4;

/// `(t, h, w)`, equal for text.
pub(crate) type Position = (u32, u32, u32);

/// One image's rows, which replace its placeholder tokens' embeddings.
pub(crate) struct ImageRows<'a> {
    pub(crate) start: usize,
    /// `[tokens, hidden]` FP16 bits from the vision tower's merger.
    pub(crate) merged: &'a [u16],
}

/// A compiled fast prompt.
pub(crate) struct FastInput<'a> {
    /// Ends in the latent placeholders, the closing think tokens and the
    /// action placeholder (see [`FastInput::slot_position`]).
    pub(crate) ids: &'a [i32],
    pub(crate) positions: &'a [Position],
    /// In prompt order. The last one is the current screenshot.
    pub(crate) images: &'a [ImageRows<'a>],
    /// The current screenshot's image tokens down and across.
    pub(crate) grid: (usize, usize),
    /// `[rows * cols, 4, vision hidden]` FP16 bits of the current screenshot
    /// before the merger.
    pub(crate) pre_merger: &'a [u16],
}

impl FastInput<'_> {
    /// Where learned row `slot` goes. The action row is the prompt's last,
    /// and the latent rows end just before the closing think tokens.
    fn slot_position(&self, slot: usize) -> usize {
        let action = self.ids.len() - 1;
        match slot {
            LATENT_SLOTS => action,
            latent => action + 1 - ROWS_AFTER_LATENTS - LATENT_SLOTS + latent,
        }
    }

    fn check(&self, hidden: usize, vision: usize) -> Result<(), String> {
        let n = self.ids.len();
        if n <= ROWS_AFTER_LATENTS + LATENT_SLOTS || self.positions.len() != n {
            return Err(format!(
                "{n} tokens with {} positions",
                self.positions.len()
            ));
        }
        let mut free = 0;
        for image in self.images {
            let tokens = image.merged.len() / hidden;
            let end = image.start.saturating_add(tokens);
            if image.start < free
                || tokens == 0
                || image.merged.len() % hidden != 0
                || end > self.slot_position(0)
            {
                return Err(format!("an image at {} with {tokens} rows", image.start));
            }
            free = end;
        }
        let patches = self.grid.0 * self.grid.1;
        let current = self.images.last().map_or(0, |i| i.merged.len() / hidden);
        if patches == 0 || current != patches || self.pre_merger.len() != patches * 4 * vision {
            return Err(format!("a {:?} screenshot with {current} rows", self.grid));
        }
        Ok(())
    }
}

/// How far a row's attention reaches.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// The whole pass, which must start at position 0.
    Prefix,
    /// Its own position and the ones before it.
    Causal,
}

/// The SkyCUA policy for one open trunk. The trunk stays with its owner,
/// which can serve plain text with it between actions.
pub struct SkyCua {
    policy: Policy,
    /// `[rows, hidden]` FP16: the residual stream of every row of a pass.
    stream: Option<(MetalBuffer, usize)>,
    /// `[full-attention layers, heads * head_dim]` FP16: the action row's
    /// rotated queries.
    queries: MetalBuffer,
    /// Rows in the cache, and the next text position.
    cursor: (usize, u32),
}

impl SkyCua {
    /// Whether `dir` is an install that carries a policy.
    pub fn is_installed(dir: &Path) -> bool {
        dir.join(POLICY_DIR).is_dir()
    }

    /// Reads and checks the policy of `runner`, which must be the trunk in
    /// `dir` without steering.
    pub fn attach(runner: &mut RealForwardRunner, dir: &Path) -> Result<Self, RealForwardError> {
        let arch = runner.arch.clone();
        let served = gpu::attention_decode_gqa_supported(
            arch.full_head_dim as u32,
            arch.num_heads as u32,
            arch.num_full_kv_heads as u32,
        );
        let qwen = match &mut runner.real_qwen {
            Some(qwen)
                if arch.family == ModelFamily::QwenGdnDense
                    && qwen.dense
                    && qwen.hadamard.is_none()
                    && qwen.looped.is_none()
                    && runner.steering.is_none()
                    && arch.vision.hidden_size > 0
                    && served =>
            {
                qwen
            }
            _ => {
                return Err(refused(
                    "the policy needs the plain dense qwen35 trunk with its vision tower".into(),
                ))
            }
        };
        // The pointer reads the keys back from the cache.
        if (0..arch.num_layers as usize).any(|l| runner.kv.layer_quant(l).is_some()) {
            return Err(refused(
                "the policy needs the full-precision cache (--kv-bits off)".into(),
            ));
        }
        qwen.ensure_batched_prefill(
            &mut runner.context,
            &arch,
            runner.prefill_steel,
            true,
            SLICE,
        )?;
        let batch = qwen.batched_prefill().batch;
        let policy = Policy::open(dir, &runner.context, &arch, batch)?;
        let full = (0..arch.num_layers as usize)
            .filter(|&l| !arch.layer_is_linear(l))
            .count();
        let queries = runner
            .context
            .new_output_buffer((full as i64 * arch.num_heads * arch.full_head_dim * 2) as u64);
        Ok(Self {
            policy,
            stream: None,
            queries,
            cursor: (0, 0),
        })
    }

    /// The fast route on `runner`, the one this was attached to.
    pub(crate) fn on<'a>(&'a mut self, runner: &'a mut RealForwardRunner) -> Engine<'a> {
        Engine { runner, cua: self }
    }
}

/// The policy and its trunk, for the length of one action.
pub(crate) struct Engine<'a> {
    pub(crate) runner: &'a mut RealForwardRunner,
    cua: &'a mut SkyCua,
}

impl Engine<'_> {
    /// Reads the prompt and decides one action. Leaves the cache ready for
    /// [`Self::write`]; call [`Self::finish`] when the action is complete.
    pub(crate) fn decide(
        &mut self,
        input: &FastInput<'_>,
        domain: Domain,
        support: &Support,
        trace: Trace<'_>,
    ) -> Result<Decision, RealForwardError> {
        self.run_prefix(input, Reach::Prefix, true)?;
        let hidden = self.runner.arch.hidden_size as usize;
        let patches = input.grid.0 * input.grid.1;
        let first = input.images.last().expect("checked by run_prefix").start;
        let maps = self.maps(first, patches);
        let widen = |bits: &u16| half::f16::from_bits(*bits).to_f32();
        self.cua.policy.heads.decide(
            &HeadInput {
                h: &self.states(input.ids.len() - 1, 1),
                visual: &self.states(first, patches)[..patches * hidden],
                grid: input.grid,
                maps: &maps,
                pre_merger: &input.pre_merger.iter().map(widen).collect::<Vec<_>>(),
            },
            domain,
            support,
            trace,
        )
    }

    /// Appends text tokens after the action row and returns the next token's
    /// logits.
    pub(crate) fn write(&mut self, tokens: &[i32]) -> Result<Vec<LogitValue>, RealForwardError> {
        let (rows, next) = self.cua.cursor;
        if rows == 0 || tokens.is_empty() {
            return Err(refused("the writer has no prefix to continue".into()));
        }
        let positions: Vec<Position> = (0..tokens.len() as u32)
            .map(|i| (next + i, next + i, next + i))
            .collect();
        self.pass(tokens, &positions, &[], rows, Reach::Causal, true)?;
        let arch = &self.runner.arch;
        let (hidden, vocab) = (arch.hidden_size as usize, arch.vocab_size as usize);
        let name = if arch.tie_word_embeddings {
            EMBED
        } else {
            HEAD
        };
        let stream = &self.cua.stream.as_ref().expect("allocated by the pass").0;
        let runner = &mut self.runner;
        let pass = runner.context.begin_pass_labeled("skycua writer head");
        encode_gemv_any(
            &mut runner.context,
            &pass,
            &runner.weights,
            &runner.index,
            name,
            vocab,
            hidden,
            (stream, ((tokens.len() - 1) * hidden * 2) as u64),
            (&runner.scratch.logits, 0),
        )?;
        pass.commit_and_wait_checked()
            .map_err(RealForwardError::Gpu)?;
        Ok(gpu::read_buffer_f16(&runner.scratch.logits, 0, vocab))
    }

    /// Drops the prefix, so nothing of it can reach another route.
    pub(crate) fn finish(&mut self) {
        self.cua.cursor = (0, 0);
        self.runner.reset();
    }

    /// Runs the whole prompt from an empty cache.
    pub(crate) fn run_prefix(
        &mut self,
        input: &FastInput<'_>,
        reach: Reach,
        lora: bool,
    ) -> Result<(), RealForwardError> {
        self.finish();
        let hidden = self.runner.arch.hidden_size as usize;
        input
            .check(hidden, self.runner.arch.vision.hidden_size as usize)
            .map_err(|why| refused(format!("malformed prompt: {why}")))?;
        let slots = std::mem::take(&mut self.cua.policy.slots);
        let mut rows: Vec<(usize, Vec<u8>)> = input
            .images
            .iter()
            .map(|image| {
                let bytes = image.merged.iter().flat_map(|x| x.to_le_bytes()).collect();
                (image.start, bytes)
            })
            .collect();
        rows.extend(
            slots
                .chunks_exact(hidden * 2)
                .enumerate()
                .map(|(slot, row)| (input.slot_position(slot), row.to_vec())),
        );
        self.cua.policy.slots = slots;
        let result = self.pass(input.ids, input.positions, &rows, 0, reach, lora);
        if result.is_err() {
            self.finish();
        }
        result
    }

    /// `count` rows of the last pass's final-normed states, from its row
    /// `first`.
    pub(crate) fn states(&self, first: usize, count: usize) -> Vec<f32> {
        let hidden = self.runner.arch.hidden_size as usize;
        let stream = &self.cua.stream.as_ref().expect("a pass has run").0;
        widen(stream, first * hidden, count * hidden)
    }

    /// `[layers * heads, count]`: how strongly the action row's heads attend
    /// to each of `count` rows from `first`, before the softmax.
    pub(crate) fn maps(&self, first: usize, count: usize) -> Vec<f32> {
        let arch = &self.runner.arch;
        let (heads, kv_heads) = (arch.num_heads as usize, arch.num_full_kv_heads as usize);
        let dim = arch.full_head_dim as usize;
        let scale = (dim as f32).sqrt().recip();
        let full = (0..arch.num_layers as usize).filter(|&l| !arch.layer_is_linear(l));
        let mut out = Vec::new();
        for (i, layer) in full.enumerate() {
            let queries = widen(&self.cua.queries, i * heads * dim, heads * dim);
            let (buffer, offset) = self.runner.kv.k_slot(layer, first);
            let keys = widen(buffer, offset / 2, count * kv_heads * dim);
            for (head, q) in queries.chunks_exact(dim).enumerate() {
                let kv_head = head / (heads / kv_heads);
                out.extend(
                    keys.chunks_exact(kv_heads * dim)
                        .map(|row| scale * super::heads::dot(q, &row[kv_head * dim..][..dim])),
                );
            }
        }
        out
    }

    /// Runs every layer and the final norm over `ids`, whose first row is at
    /// cache position `start`. `replaced` holds rows that are not token
    /// lookups, as FP16 bytes.
    fn pass(
        &mut self,
        ids: &[i32],
        positions: &[Position],
        replaced: &[(usize, Vec<u8>)],
        start: usize,
        reach: Reach,
        lora: bool,
    ) -> Result<(), RealForwardError> {
        let arch = self.runner.arch.clone();
        let hidden = arch.hidden_size as usize;
        let n = ids.len();
        let room = (0..arch.num_layers as usize)
            .filter(|&l| !arch.layer_is_linear(l))
            .map(|l| self.runner.kv.capacity(l))
            .min()
            .unwrap_or(0);
        if start + n > room {
            return Err(refused(format!(
                "{} rows do not fit the {room} token context",
                start + n
            )));
        }
        if self.cua.stream.as_ref().is_none_or(|(_, rows)| *rows < n) {
            let rows = n.next_multiple_of(SLICE);
            self.cua.stream = None;
            let buffer = self
                .runner
                .context
                .new_output_buffer((rows * hidden * 2) as u64);
            self.cua.stream = Some((buffer, rows));
        }
        let stream = &self.cua.stream.as_ref().expect("allocated just above").0;
        let runner = &mut self.runner;
        let context = &mut runner.context;

        let mut looked_up = vec![true; n];
        // Every earlier pass has completed, so the stream is the host's until
        // the commit below, and no dispatch writes the rows copied here.
        for (at, bytes) in replaced {
            gpu::write_buffer_bytes(stream, at * hidden * 2, bytes);
            looked_up[*at..][..bytes.len() / (hidden * 2)].fill(false);
        }
        gpu::autorelease_pool(|| {
            let pass = context.begin_pass_labeled("skycua embeddings");
            for (row, &id) in ids.iter().enumerate().filter(|(row, _)| looked_up[*row]) {
                let id =
                    u32::try_from(id).map_err(|_| refused(format!("token id {id} is negative")))?;
                encode_embed_any(
                    context,
                    &pass,
                    &runner.weights,
                    &runner.index,
                    EMBED,
                    (stream, (row * hidden * 2) as u64),
                    id,
                    hidden as u32,
                    arch.vocab_size as usize,
                    1.0,
                )?;
            }
            pass.commit_and_wait_checked()
                .map_err(RealForwardError::Gpu)
        })?;

        let layers = Layers {
            weights: &runner.weights,
            index: &runner.index,
            arch: &arch,
            qwen: runner.real_qwen.as_ref().expect("checked by attach"),
            kv: &runner.kv,
            lora: lora.then_some(&self.cua.policy.lora),
            stream,
            queries: &self.cua.queries,
            positions,
            start,
            reach,
        };
        // One buffer per layer, and at most two in flight: replacing the
        // older one waits for it.
        let mut running: Option<gpu::CommittedPass> = None;
        let mut full = 0;
        for layer in 0..arch.num_layers as usize {
            let committed = gpu::autorelease_pool(|| {
                let pass = context.begin_pass_labeled("skycua layer");
                if arch.layer_is_linear(layer) {
                    layers.encode_linear(context, &pass, layer)?;
                } else {
                    layers.encode_full(context, &pass, layer, full)?;
                    full += 1;
                }
                if layer + 1 == arch.num_layers as usize {
                    layers.encode_final_norm(context, &pass)?;
                }
                pass.commit_checked().map_err(RealForwardError::Gpu)
            })?;
            drop(running.replace(committed.waiting_on_drop()));
        }
        drop(running);
        if let Some(fault) = context.fault() {
            return Err(RealForwardError::Gpu(fault));
        }
        let last = positions.iter().map(|p| p.0.max(p.1).max(p.2)).max();
        self.cua.cursor = (start + n, last.unwrap_or(0) + 1);
        Ok(())
    }
}

/// One pass's layers, encoded in slices of the scratch's width.
struct Layers<'a> {
    weights: &'a gpu::ResidentGpuWeights,
    index: &'a ResidentIndex,
    arch: &'a ArchConfig,
    qwen: &'a RealQwenState,
    kv: &'a gpu::KvCacheManager,
    lora: Option<&'a PolicyLora>,
    stream: &'a MetalBuffer,
    queries: &'a MetalBuffer,
    positions: &'a [Position],
    start: usize,
    reach: Reach,
}

impl Layers<'_> {
    fn scratch(&self) -> &BatchedScratch {
        self.qwen.batched_prefill()
    }

    /// `(first row, rows)` of each slice.
    fn slices(&self) -> impl Iterator<Item = (usize, usize)> {
        let (n, batch) = (self.positions.len(), self.scratch().batch);
        (0..n).step_by(batch).map(move |at| (at, batch.min(n - at)))
    }

    fn hidden(&self) -> usize {
        self.arch.hidden_size as usize
    }

    fn row(&self, at: usize) -> (&MetalBuffer, u64) {
        (self.stream, (at * self.hidden() * 2) as u64)
    }

    /// `m` rows of the stream through the layer norm `name`.
    fn encode_norm(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        name: &str,
        (at, m): (usize, usize),
        out: (&MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        let weight = norm_view(self.weights, self.index, name, self.hidden())?;
        // Rows as heads: the same arithmetic per row (see
        // `encode_qwen_dense_attn_residual_batched`).
        gpu::encode_rms_norm_bf16w_perhead(
            context,
            pass,
            self.row(at),
            weight,
            out,
            m as u32,
            self.hidden() as u32,
            RMS_EPS,
        )
        .map_err(RealForwardError::Gpu)
    }

    fn encode_final_norm(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
    ) -> Result<(), RealForwardError> {
        let all = (0, self.positions.len());
        let name = format!("{TRUNK_PREFIX}.norm.weight");
        self.encode_norm(context, pass, &name, all, self.row(0))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
        site: Site,
        x: &MetalBuffer,
        y: (&MetalBuffer, u64),
        m: usize,
    ) -> Result<(), RealForwardError> {
        match self.lora {
            Some(lora) => lora.encode(context, pass, layer, site, (x, 0), y, m),
            None => Ok(()),
        }
    }

    fn encode_linear(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
    ) -> Result<(), RealForwardError> {
        let s = self.scratch();
        let (w, i, arch, qwen) = (self.weights, self.index, self.arch, self.qwen);
        let norm = layer_tensor(layer, "input_layernorm.weight");
        for (at, m) in self.slices() {
            self.encode_norm(context, pass, &norm, (at, m), (&s.normed, 0))?;
            encode_linear_in_proj_batched(context, pass, w, i, arch, qwen, s, layer, m, true)?;
            let qkv = (&s.gdn_qkv_raw, 0);
            self.encode_lora(context, pass, layer, Site::GdnQkv, &s.normed, qkv, m)?;
            encode_linear_core_batched(context, pass, w, i, qwen, s, layer, m, None)?;
            encode_linear_out_proj_batched(context, pass, w, i, arch, qwen, s, layer, m)?;
            self.encode_lora(context, pass, layer, Site::GdnOut, &s.gdn_out, (&s.o, 0), m)?;
            self.encode_tail(context, pass, layer, (at, m))?;
        }
        Ok(())
    }

    /// `full` counts the full-attention layers before this one.
    fn encode_full(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
        full: usize,
    ) -> Result<(), RealForwardError> {
        let gpu_err = RealForwardError::Gpu;
        let s = self.scratch();
        let (w, i, arch) = (self.weights, self.index, self.arch);
        let (heads, kv_heads) = (arch.num_heads as u32, arch.num_full_kv_heads as u32);
        let dim = arch.full_head_dim as u32;
        let q_dim = (heads * dim) as usize;
        let norm = layer_tensor(layer, "input_layernorm.weight");
        let weight = |name: &str| {
            let name = layer_tensor(layer, &format!("self_attn.{name}.weight"));
            norm_view(w, i, &name, dim as usize)
        };
        let (q_norm, k_norm) = (weight("q_norm")?, weight("k_norm")?);

        // Every key and value of the pass, before the first query reads them.
        for (at, m) in self.slices() {
            let slots = full_attention_kv_slots(arch, self.kv, layer, self.start + at)?;
            let (k, v) = ((slots.0, slots.1 as u64), (slots.2, slots.3 as u64));
            self.encode_norm(context, pass, &norm, (at, m), (&s.normed, 0))?;
            encode_full_attention_in_proj_batched(
                context,
                pass,
                w,
                i,
                arch,
                s,
                slots,
                TRUNK_PREFIX,
                layer,
                m,
                false,
            )?;
            self.encode_lora(context, pass, layer, Site::K, &s.normed, k, m)?;
            self.encode_lora(context, pass, layer, Site::V, &s.normed, v, m)?;
            let rows = kv_heads * m as u32;
            gpu::encode_rms_norm_bf16w_perhead(context, pass, k, k_norm, k, rows, dim, RMS_EPS)
                .map_err(gpu_err)?;
            self.encode_rope(context, pass, k, kv_heads, (at, m))?;
        }

        for (at, m) in self.slices() {
            self.encode_norm(context, pass, &norm, (at, m), (&s.normed, 0))?;
            encode_gemm_rows(
                context,
                pass,
                w,
                i,
                &layer_tensor(layer, "self_attn.q_proj.weight"),
                2 * q_dim,
                self.hidden(),
                (&s.normed, 0),
                (&s.q_packed, 0),
                m,
                s.steel_gemm,
            )?;
            let (packed, q) = ((&s.q_packed, 0), (&s.q, 0));
            self.encode_lora(context, pass, layer, Site::Q, &s.normed, packed, m)?;
            let rows = heads * m as u32;
            gpu::encode_split_q_gate(context, pass, packed, q, (&s.attn_gate, 0), rows, dim)
                .map_err(gpu_err)?;
            gpu::encode_rms_norm_bf16w_perhead(context, pass, q, q_norm, q, rows, dim, RMS_EPS)
                .map_err(gpu_err)?;
            self.encode_rope(context, pass, q, heads, (at, m))?;
            if at + m == self.positions.len() && self.reach == Reach::Prefix {
                // The action row is a prefix's last.
                gpu::encode_dflash_copy_rows(
                    context,
                    pass,
                    (&s.q, ((m - 1) * q_dim * 2) as u64),
                    (self.queries, (full * q_dim * 2) as u64),
                    1,
                    q_dim as u32,
                    q_dim as u32,
                )
                .map_err(gpu_err)?;
            }
            self.encode_attention(context, pass, layer, (at, m))?;
            let out = (&s.attn_out, 0);
            gpu::encode_sigmoid_gate_mul(context, pass, out, (&s.attn_gate, 0), (q_dim * m) as u32)
                .map_err(gpu_err)?;
            encode_full_attention_o_proj_batched(
                context,
                pass,
                w,
                i,
                arch,
                s,
                TRUNK_PREFIX,
                layer,
                m,
            )?;
            self.encode_lora(context, pass, layer, Site::O, &s.attn_out, (&s.o, 0), m)?;
            self.encode_tail(context, pass, layer, (at, m))?;
        }
        Ok(())
    }

    fn encode_rope(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        rows: (&MetalBuffer, u64),
        heads: u32,
        (at, m): (usize, usize),
    ) -> Result<(), RealForwardError> {
        let arch = self.arch;
        let section = arch.vision.mrope_section.map(|n| n as u32);
        gpu::encode_rope_mrope_interleaved_rows(
            context,
            pass,
            rows,
            &self.positions[at..at + m],
            heads,
            arch.full_head_dim as u32,
            self.qwen.rotary_dim,
            section.into(),
            arch.full_rope_theta as f32,
        )
        .map_err(RealForwardError::Gpu)
    }

    fn encode_attention(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
        (at, m): (usize, usize),
    ) -> Result<(), RealForwardError> {
        let s = self.scratch();
        let arch = self.arch;
        let partials = s.rows_attention.as_ref().ok_or_else(|| {
            refused("the multi-row attention is not available on this device".into())
        })?;
        let (k, _, v, _) = full_attention_kv_slots(arch, self.kv, layer, 0)?;
        let (dim, heads, kv_heads) = (
            arch.full_head_dim as u32,
            arch.num_heads as u32,
            arch.num_full_kv_heads as u32,
        );
        let (q, out) = ((&s.q, 0), (&s.attn_out, 0));
        let (rows, scale) = (m as u32, arch.attention_scale as f32);
        match self.reach {
            Reach::Prefix => gpu::encode_attention_decode_gqa_rows_uniform(
                context,
                pass,
                q,
                k,
                v,
                partials,
                out,
                dim,
                heads,
                kv_heads,
                self.positions.len() as u32,
                rows,
                scale,
            ),
            Reach::Causal => gpu::encode_attention_decode_gqa_rows(
                context,
                pass,
                q,
                k,
                v,
                partials,
                out,
                dim,
                heads,
                kv_heads,
                (self.start + at) as u32,
                rows,
                0,
                0,
                scale,
            ),
        }
        .map_err(RealForwardError::Gpu)
    }

    /// The layer after its attention or recurrent block, whose output is in
    /// `o`: residual, norm, FFN, residual.
    fn encode_tail(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
        (at, m): (usize, usize),
    ) -> Result<(), RealForwardError> {
        let gpu_err = RealForwardError::Gpu;
        let s = self.scratch();
        let (hidden, inter) = (self.hidden(), self.arch.intermediate_size as usize);
        let count = (hidden * m) as u32;
        let silu = self.arch.hidden_activation.contains("silu");
        gpu::encode_residual_add(context, pass, self.row(at), (&s.o, 0), count).map_err(gpu_err)?;
        let norm = layer_tensor(layer, "post_attention_layernorm.weight");
        self.encode_norm(context, pass, &norm, (at, m), (&s.moe_x, 0))?;
        for (site, rows, cols, x, y) in [
            (Site::Gate, inter, hidden, &s.moe_x, &s.ffn_gate),
            (Site::Up, inter, hidden, &s.moe_x, &s.ffn_up),
            (Site::Down, hidden, inter, &s.ffn_act, &s.h2),
        ] {
            if site == Site::Down {
                encode_dense_ffn_act_batched(context, pass, s, inter, silu, m)?;
            }
            encode_gemm_rows(
                context,
                pass,
                self.weights,
                self.index,
                &layer_tensor(layer, &format!("{}.weight", site.name())),
                rows,
                cols,
                (x, 0),
                (y, 0),
                m,
                s.steel_gemm,
            )?;
            self.encode_lora(context, pass, layer, site, x, (y, 0), m)?;
        }
        gpu::encode_residual_add(context, pass, self.row(at), (&s.h2, 0), count).map_err(gpu_err)
    }
}

/// `count` halfs from element `first`, as FP32.
fn widen(buffer: &MetalBuffer, first: usize, count: usize) -> Vec<f32> {
    gpu::read_buffer_f16(buffer, first * 2, count)
        .iter()
        .map(|x| x.to_f32())
        .collect()
}
