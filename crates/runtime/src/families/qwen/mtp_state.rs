use model_io::{ArchConfig, ResidentIndex};

use crate::families::qwen::{
    prefixed_layer_tensor, MOE_SPECULATION_BLOCKER_MARKER, TRUNK_PREFIX,
    VISION_SPECULATION_BLOCKER_MARKER,
};
use crate::real_forward::RealForwardError;
use crate::real_forward_utils::entry;

/// `mtp.fc.weight` and the three norms that are not inside the block.
pub(crate) const FC: &str = "mtp.fc.weight";
pub(crate) const PRE_FC_NORM_EMBEDDING: &str = "mtp.pre_fc_norm_embedding.weight";
pub(crate) const PRE_FC_NORM_HIDDEN: &str = "mtp.pre_fc_norm_hidden.weight";
pub(crate) const FINAL_NORM: &str = "mtp.norm.weight";
/// The TRUNK's final norm. The head's hidden input is what this produces,
/// not the residual stream underneath it; see `mtp_step`.
pub(crate) const TRUNK_FINAL_NORM: &str = "language_model.model.norm.weight";

/// Every tensor a draft step binds, probed at build so a half-ingested head
/// fails at open rather than at the first draft.
pub(crate) const REQUIRED: [&str; 15] = [
    FC,
    PRE_FC_NORM_EMBEDDING,
    PRE_FC_NORM_HIDDEN,
    FINAL_NORM,
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
];

/// The head's per-open state: its own KV and the buffer `fc` reads.
pub(crate) struct MtpState {
    /// One full-attention layer. See the module header for why this is not
    /// the trunk's cache widened by one.
    pub(crate) kv: gpu::KvCacheManager,
    /// `[MAX_PREFILL_ROWS, 2 * hidden]` halfs: per row, the normalized
    /// next-token embedding in the low half and the normalized trunk hidden
    /// state in the high half. A draft step uses row 0; priming a chunked
    /// prefill micro-batch uses one row per prompt position
    /// (`mtp_prime_rows_batched`). `fc` is the only tensor in the model whose
    /// input is `2 * hidden` wide, so nothing else can be read through this
    /// buffer by accident.
    pub(crate) concat: gpu::MetalBuffer,
    /// How many tokens a round proposes, from `TURBOSPARK_MTP_DRAFT`.
    pub(crate) depth: usize,
    /// The M-row buffers the batched verify pass runs on (step 4).
    ///
    /// It lives HERE rather than beside `DecodeScratch` for the same reason
    /// the rest of this state does: it exists only when an `MtpState` is
    /// built, so an install without a head, or a caller passing
    /// `MtpDraftPolicy::Off` (every measuring harness, which is what keeps
    /// `qwen38_memory_oracle`'s frozen row describing the pre-MTP engine),
    /// allocates none of it. `TURBOSPARK_MTP_DRAFT` unset is `Auto`, the
    /// intended default, and DOES allocate this when the install carries a
    /// head. Sized for `depth + 1` rows, because a round verifies the
    /// confirmed token plus `depth` proposals.
    pub(crate) batched: super::batched::BatchedScratch,
    /// Surviving intermediates dump directory from TURBOSPARK_MTP_DUMP,
    /// resolved once at open rather than re-reading the environment on every draft step.
    pub(crate) dump_dir: Option<std::path::PathBuf>,
}

impl MtpState {
    /// Returns `None` when no draft depth was asked for, so an install that
    /// HAS a head still allocates nothing until someone wants drafts.
    ///
    /// **The two conditions are deliberately different in kind.** Whether the
    /// install has a head is read off the resident index and cannot drift
    /// from the bytes (there is no manifest field, by design); whether to
    /// build the state is an operator's request. An install without a head
    /// and a depth asked for is an ERROR rather than a silent no-op -- the
    /// caller asked for something this install cannot do.
    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        index: &ResidentIndex,
        arch: &ArchConfig,
        max_context: usize,
        policy: MtpDraftPolicy,
        gdn_shape: gpu::GdnShape,
    ) -> Result<Option<Self>, RealForwardError> {
        // The two conditions answer different questions and the ORDER used to
        // hide the detection entirely: `depth == 0` returned before anything
        // looked at the index, so the presence check below existed only to
        // word an error, and an install that HAD a head decoded sequentially
        // and silently unless an operator happened to set the env var.
        let depth = match policy {
            MtpDraftPolicy::Off => return Ok(None),
            MtpDraftPolicy::Auto => {
                if !install_has_mtp_head(index) {
                    return Ok(None);
                }
                MtpDraftPolicy::AUTO_DEPTH
            }
            MtpDraftPolicy::Fixed(depth) => {
                if !install_has_mtp_head(index) {
                    // Still an ERROR under an explicit request, and only under
                    // one: the caller named something this install cannot do.
                    return Err(RealForwardError::Unsupported(format!(
                        "TURBOSPARK_MTP_DRAFT={depth} asks for speculative drafting, but this \
                         install carries no multi-token-prediction head ({FC} is not in the \
                         resident index). The mlx-community conversion drops `mtp.*`; stream an \
                         install that adds the official checkpoint's last shard (docs/MTP.md)."
                    )));
                }
                depth
            }
        };
        for name in REQUIRED {
            entry(index, name)?;
        }

        // A ONE-LAYER, FULL-ATTENTION clone. Every other field is the
        // trunk's, so the head's block is sized exactly as the layers it was
        // trained beside -- which is the same statement `mtp_head_network.rs`
        // makes about the published shapes, arriving here as a construction
        // rather than as an assertion.
        let mut head_arch = arch.clone();
        head_arch.num_layers = 1;
        head_arch.full_attention_layer_mask = vec![1];

        // `fp16_ring_enabled: false` and no sliding window: this block is
        // full attention, so a ring would be a linear buffer with extra
        // arithmetic. The chunk budget is 1 because a draft step is one
        // token and never a prefill chunk.
        let kv = gpu::KvCacheManager::new(
            context.device(),
            &head_arch,
            max_context,
            false,
            None,
            1,
            None,
        )
        .map_err(RealForwardError::Gpu)?;

        let hidden = arch.hidden_size as u64;
        // `depth + 1`: a round verifies the confirmed token plus `depth`
        // proposals, so the widest pass is one row wider than the block.
        // The tape records: the MTP path's partial rounds replay over it
        // exactly as the DFlash2 path does.
        let batched = super::batched::BatchedScratch::new(
            context,
            arch,
            gdn_shape,
            depth.saturating_add(1),
            true,
        )
        .map_err(RealForwardError::Gpu)?;
        let dump_dir = dump_dir();
        // 1.25 MiB at this architecture's 64 Steel rows, paid only with a head
        // open, so the frozen MTP-off oracle row does not move.
        let rows = crate::real_forward_types::MAX_PREFILL_ROWS as u64;
        Ok(Some(Self {
            kv,
            concat: context.new_output_buffer(rows * 2 * hidden * 2),
            depth,
            batched,
            dump_dir,
        }))
    }

    /// Rewinds the head to empty context, beside the trunk's own reset.
    pub(crate) fn reset(&mut self) {
        self.kv.reset();
    }

    /// The dtype tags [`crate::real_forward_dispatch::encode_gemm_any`]
    /// accepts. LITERALS, mirroring that function's own arms for the reason
    /// its comment gives: a named constant in a match there becomes a
    /// catch-all binding rather than a comparison. 4 is INT4-affine; 5 is
    /// INT8-affine (`dequant_int8_gemm_parity.rs`); 15 and
    /// 16 are the 1-bit and 2-bit affine pair, whose batched kernels landed
    /// with ROADMAP P3.3 and are held bit-exact against their GEMVs by the
    /// gpu crate's parity tests. 6, 7, 8 and 13 are GGUF Q8_0, Q4_K, Q6_K and
    /// Q5_K, held bit-exact the same way (`dequant_kquant_gemm_parity.rs`). 1
    /// is a resident BF16 matrix, which a GGUF `qwen35` carries for its F32
    /// `ssm_alpha`/`ssm_beta` (`gemv_bf16_gemm_parity.rs`).
    /// The list itself is `model_io::mtp_verify`'s, so the GGUF probe
    /// predicts with the same set.
    const BATCHED_GEMM_DTYPES: [u8; 9] = model_io::MTP_BATCHED_GEMM_DTYPES;

    /// The GGUF members of [`Self::BATCHED_GEMM_DTYPES`]. A GGUF trunk is the
    /// one kind of install that mixes block types by tensor (Q4_K_M puts
    /// Q6_K on some layers, Q4_K_S puts Q5_K on others, and a low-bit mix
    /// can carry Q3_K), so for these the single `q_proj` probe below is not
    /// enough and every projection the verify dispatches is checked.
    const GGUF_BATCHED_DTYPES: [u8; 4] = model_io::MTP_GGUF_BATCHED_DTYPES;

    /// Every trunk projection `produce_batched` sends through
    /// `encode_gemm_any`, per layer. Absent names are skipped: a linear
    /// layer has no `self_attn.*` and a full one no `linear_attn.*`.
    /// Shared with the GGUF probe (`model_io::mtp_verify`).
    const VERIFY_PROJECTIONS: [&'static str; 12] = model_io::MTP_VERIFY_PROJECTIONS;

    /// The first verify-dispatched matrix on a GGUF trunk whose dtype has no
    /// batched kernel, as `(name, dtype)`. Includes the LM head the verify
    /// runs (`encode_qwen_batched_head`'s choice of tied or untied).
    fn first_unbatched_gguf_matrix(
        index: &ResidentIndex,
        arch: &ArchConfig,
    ) -> Option<(String, u8)> {
        let layers = (0..arch.num_layers as usize).flat_map(|l| {
            Self::VERIFY_PROJECTIONS
                .iter()
                .map(move |s| prefixed_layer_tensor(TRUNK_PREFIX, l, s))
        });
        let head = if arch.tie_word_embeddings {
            "language_model.model.embed_tokens.weight"
        } else {
            "language_model.lm_head.weight"
        };
        layers
            .chain(std::iter::once(head.to_string()))
            .find_map(|name| {
                let e = index.entries.get(&name)?;
                (!Self::BATCHED_GEMM_DTYPES.contains(&e.dtype)).then_some((name, e.dtype))
            })
    }

    /// Why a speculative round could not run on this install, or `None` if it
    /// can. Checked at OPEN, so a caller learns before generating rather than
    /// part-way through a round.
    ///
    /// **A head is necessary and not sufficient, and that gap is a latent bug
    /// this function exists to close.** Drafting needs `mtp.fc.weight`;
    /// VERIFYING needs `produce_batched`, which is INT4 only, because
    /// `encode_gemm_any` has no other arm. So a 1-bit or 2-bit checkpoint
    /// that happened to carry a head would pass a head-presence check, enable
    /// speculation, and then fail at the first verify with the generation
    /// already under way.
    ///
    /// **THE MoE ARM IS THE OTHER KIND OF REFUSAL AND THE TWO ARE NOT
    /// INTERCHANGEABLE.** `produce_batched` was dense-only until ROADMAP
    /// Phase 3 (`5640c3f`) landed the routed half, so that arm no longer
    /// reports a capability the engine lacks: it reports that nothing can
    /// DRIVE the verify unless the install carries a drafter, and the only
    /// published one for this architecture is the Qwen3.6-35B-A3B DFlash2
    /// drafter. Lifting it is a checkpoint question rather than a kernel one,
    /// which is why the message says so.
    ///
    /// Note this says nothing about whether a model DECODES: every one of
    /// those installs decodes normally, and the batched pass is used by
    /// speculation alone.
    pub(crate) fn speculation_blocker(
        index: &ResidentIndex,
        arch: &ArchConfig,
        has_head: bool,
    ) -> Option<String> {
        // THE VISION ARM COMES FIRST, because it is the one condition every
        // arm below would wave through: an install with a tower AND a head
        // passes the MoE, dtype and head checks and then computes WRONG
        // NUMBERS rather than an error -- `produce_batched` embeds every row
        // from the token table and rotates at the raw position, while a
        // decode past an image must blit tower rows and rotate at the mRoPE
        // triple (`docs/VISION.md`'s "Still not built" paragraph). No install
        // that exists carries both, so this arm is reached only by a repack
        // that does not exist yet, which is the cheapest possible time to
        // refuse it. The runner passes its OWN `arch` here and
        // `attach_vision_sidecar` mutates that field, so a sidecar-attached
        // trunk trips this arm at the same `resolve_speculation` call every
        // front end makes after the attach.
        if arch.vision.is_active() {
            return Some(format!(
                "{VISION_SPECULATION_BLOCKER_MARKER}: this runner has a vision tower, and the \
                 batched verify embeds every row from the token table and rotates at the raw \
                 position, so a speculative round past an image would attend and rotate by \
                 the wrong values; run text-only or disable speculation (docs/VISION.md)"
            ));
        }
        // THE ARCHITECTURAL CHECKS COME NEXT, and the order is a choice about
        // which reason is more useful. Neither a MoE nor a sub-4-bit install
        // can speculate on any head it acquires from the official checkpoint,
        // so naming THIS install's missing head would send a reader after a
        // shard that does not help. It also makes these two arms reachable on
        // the fixtures that exist, which a head-first order does not.
        //
        // THE MoE ARM IS A POLICY AND SAYS SO. It used to read "the routed
        // pair has no batched kernel", which was true until `5640c3f` and
        // sends a reader hunting a kernel that now exists and is gated
        // (`moe_batch.rs`). What is missing is a DRAFTER: most mlx
        // conversions of the MoE families drop `mtp.*`, the ones that keep it
        // (Qwen4 oQ -mtp) carry a full MoE head, and Ornith's own head is itself MoE where
        // `REQUIRED` names the dense FFN tensors a `qwen3_5` head has.
        if arch.num_experts != 0 {
            return Some(format!(
                "{MOE_SPECULATION_BLOCKER_MARKER}: this install routes to {} experts, \
                 and this port has no MoE drafter: the mtp.* heads some conversions \
                 ship (the Qwen4 oQ -mtp repos) are full MoE layers it does not run. \
                 The batched routed verify itself runs, so the gap is the head, not \
                 a missing kernel",
                arch.num_experts
            ));
        }
        // The batched GEMM has one arm. Read off a tensor the verify really
        // dispatches rather than off the manifest, so a hand-edited manifest
        // cannot talk its way past it.
        //
        // THE FIRST FULL-ATTENTION LAYER, not layer 0. This architecture is
        // three linear layers to one full, so layer 0 has no `self_attn.*` at
        // all -- probing it reports "not in the resident index" on a perfectly
        // good install, which is a wrong answer dressed as a cautious one.
        let full = (0..arch.num_layers as usize).find(|&l| !arch.layer_is_linear(l));
        let Some(full) = full else {
            return Some(
                "the batched verify needs a full-attention layer to probe and this \
                 install declares none"
                    .to_string(),
            );
        };
        let probe = prefixed_layer_tensor(TRUNK_PREFIX, full, "self_attn.q_proj.weight");
        // Scanned only when the probe is a GGUF block type, so an affine
        // install keeps exactly the one-probe check it had.
        let gguf_gap = index
            .entries
            .get(&probe)
            .filter(|e| Self::GGUF_BATCHED_DTYPES.contains(&e.dtype))
            .and_then(|_| Self::first_unbatched_gguf_matrix(index, arch));
        match index.entries.get(&probe) {
            None => Some(format!(
                "cannot tell whether the batched verify can run: {probe} is not in \
                 the resident index"
            )),
            Some(e) if !Self::BATCHED_GEMM_DTYPES.contains(&e.dtype) => Some(format!(
                "the batched verify covers raw BF16 (1), INT4-affine (4), INT8-affine (5), \
                 the 1-bit (15) / 2-bit (16) affine pair and GGUF Q8_0 (6) / Q4_K (7) / Q6_K (8) \
                 / Q5_K (13), and this \
                 install's {probe} is dtype {}; the model decodes normally, only \
                 speculation is unavailable",
                e.dtype
            )),
            Some(_) if gguf_gap.is_some() => {
                let (name, dtype) = gguf_gap.unwrap_or_default();
                Some(format!(
                    "the batched verify covers raw BF16 (1) and GGUF Q8_0 (6) / Q4_K (7) \
                     / Q6_K (8) / Q5_K (13), and this mixed-type install's {name} is dtype {dtype}; the model decodes \
                     normally, only speculation is unavailable"
                ))
            }
            Some(_) => {
                if !has_head {
                    // CARRIES THE POINTER `MtpState::build`'s open-time error
                    // carries, and the reason it has to is a consequence of
                    // the headless arm in `draft_policies`: since 2026-08-21 a
                    // named block on a DENSE headless install is refused HERE
                    // rather than at the open, so this is the only string such
                    // a caller sees, and it had quietly lost the half that
                    // says which artifact fixes it. The advice is correct on a
                    // dense install and a wild goose chase on a MoE one, which
                    // is why the MoE arm above returns first.
                    return Some(format!(
                        "this install carries no multi-token-prediction head \
                         ({FC} is not in the resident index); the mlx conversion drops \
                         mtp.*, so stream an install that adds the official checkpoint's \
                         last shard (docs/MTP.md)"
                    ));
                }
                None
            }
        }
    }

    /// How many head positions have been written: the head's KV covers
    /// `[0, kv_position())`, so the next step must be taken AT that position.
    ///
    /// This is a real invariant rather than bookkeeping, because
    /// `encode_full_attention_block` derives its attention span from the
    /// `position` ARGUMENT (`position + 1`) and never from this cursor. A step
    /// taken PAST the cursor attends over rows nobody has written; a step
    /// taken BEHIND it silently re-drafts history. Neither is an error on its
    /// own, which is why `RealForwardRunner::mtp_step` checks it.
    pub(crate) fn kv_position(&self) -> usize {
        self.kv.position()
    }
}

/// Reads `TURBOSPARK_MTP_DUMP`: a directory to write one draft step's
/// surviving intermediates into, for `scripts/mtp_bisect.py`. Off by
/// default, and it OVERWRITES on every step, so a caller that wants a
/// specific position takes exactly one step with it set.
pub(crate) fn parse_dump_dir(val: Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    val.map(std::path::PathBuf::from)
}

pub(crate) fn dump_dir() -> Option<std::path::PathBuf> {
    parse_dump_dir(std::env::var_os("TURBOSPARK_MTP_DUMP"))
}

/// What a caller asked for, which is NOT the same question as whether the
/// install can serve it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MtpDraftPolicy {
    /// Build a head iff the install carries one. An install without one is
    /// not an error: nobody asked for anything this install cannot do.
    Auto,
    /// Never build one, whatever the install carries. What every MEASURING
    /// caller passes, for AGENTS.md Gotcha 35's reason -- a harness that
    /// sensed the environment would let a frozen footprint row acquire the
    /// head's allocation without saying so.
    Off,
    /// Build one at this depth, and ERROR if the install has no head.
    Fixed(usize),
}

impl MtpDraftPolicy {
    /// The depth `Auto` resolves to. A round of block B takes `B + 1` draft
    /// steps and verifies `B + 1` rows, so this is the largest block the
    /// resolved state can serve; block 2 is the measured optimum
    /// (`docs/MTP.md`), and a caller wanting more asks for it explicitly.
    pub const AUTO_DEPTH: usize = 2;

    /// Reads `TURBOSPARK_MTP_DRAFT`.
    pub fn from_env() -> Self {
        let val = std::env::var("TURBOSPARK_MTP_DRAFT").ok();
        Self::from_env_value(val.as_deref())
    }

    /// The mapping [`Self::from_env`] applies, as a pure function of the
    /// string, so it can be tested without a process-global write that would
    /// race every other test in the binary.
    ///
    /// **UNSET is `Auto`, and that one line is what turned this feature from
    /// opt-in into detected.** An explicit 0 is still off, and any other
    /// parsable number is still an explicit depth, so nothing that used to
    /// work reads differently. `off`, `false` and `no` (any case) are also
    /// off, because a user writing `TURBOSPARK_MTP_DRAFT=off` means it and
    /// used to keep drafting. Any other UNPARSABLE value is `Auto`, matching
    /// the unset case so a typo does not silently disable a feature the
    /// install can serve, and prints one warning so the typo is visible.
    /// An empty value reads as unset, with no warning.
    pub fn from_env_value(raw: Option<&str>) -> Self {
        let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
            return MtpDraftPolicy::Auto;
        };
        if ["off", "false", "no"]
            .iter()
            .any(|word| v.eq_ignore_ascii_case(word))
        {
            return MtpDraftPolicy::Off;
        }
        match v.parse::<usize>() {
            Ok(0) => MtpDraftPolicy::Off,
            Ok(n) => MtpDraftPolicy::Fixed(n),
            Err(_) => {
                eprintln!(
                    "warning: TURBOSPARK_MTP_DRAFT={v:?} is not a depth or off/false/no/0; \
                     using auto"
                );
                MtpDraftPolicy::Auto
            }
        }
    }
}

/// Whether this install carries a multi-token-prediction head.
///
/// **This is read off the RESIDENT INDEX and there is no manifest field, by
/// design** (`crates/repack/CLAUDE.md`): the answer is the bytes, so nothing
/// can claim a head the install does not have, and a hand-edited manifest
/// cannot lie about it. It is also the whole of the detection story -- the
/// head's other tensors are checked in `MtpState::build`, where a partial
/// head is an error rather than a reason to decline.
pub fn install_has_mtp_head(index: &ResidentIndex) -> bool {
    index.entries.contains_key(FC)
        || crate::families::mistral5::install_has_mistral5_mtp_head(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_words_disable_drafting_in_any_case() {
        use MtpDraftPolicy as P;
        for raw in [
            "off", "OFF", "Off", "false", "FALSE", "no", "No", " off ", "0",
        ] {
            assert_eq!(P::from_env_value(Some(raw)), P::Off, "{raw:?}");
        }
    }

    #[test]
    fn depths_unset_and_typos_keep_their_mapping() {
        use MtpDraftPolicy as P;
        assert_eq!(P::from_env_value(None), P::Auto);
        assert_eq!(P::from_env_value(Some("")), P::Auto);
        assert_eq!(P::from_env_value(Some("  ")), P::Auto);
        assert_eq!(P::from_env_value(Some("2")), P::Fixed(2));
        assert_eq!(P::from_env_value(Some(" 4 ")), P::Fixed(4));
        // Unparsable stays Auto (with a warning), so a typo cannot disable it.
        assert_eq!(P::from_env_value(Some("yes")), P::Auto);
        assert_eq!(P::from_env_value(Some("offf")), P::Auto);
        assert_eq!(P::from_env_value(Some("-1")), P::Auto);
    }

    #[test]
    fn an_install_with_no_full_attention_layer_is_refused_by_name() {
        let mut arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        arch.full_attention_layer_mask = vec![2; 4];
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 0,
            },
            entries: std::collections::HashMap::new(),
        };
        let reason = MtpState::speculation_blocker(&index, &arch, true)
            .expect("should be refused because install declares no full-attention layer");
        assert!(
            reason.contains("declares none"),
            "expected 'declares none' in refusal, got: {reason}"
        );
    }

    #[test]
    fn dump_dir_resolution_maps_os_str() {
        assert_eq!(
            parse_dump_dir(Some(std::ffi::OsString::from("/tmp/test_dump"))),
            Some(std::path::PathBuf::from("/tmp/test_dump"))
        );
        assert_eq!(parse_dump_dir(None), None);
    }

    /// The vision arm must come FIRST: with an EMPTY index (no probe tensor,
    /// so the "cannot tell" arm is what fires without it) and a head present,
    /// a vision-active arch still reports the VISION reason. The empty index
    /// is what makes this discriminating -- an index carrying a valid INT4
    /// probe would refuse either way, and the test could not tell the arms
    /// apart.
    #[test]
    fn a_vision_active_arch_outranks_every_other_refusal() {
        let mut arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        arch.vision = turbospark_repack::tiny_vision_config();
        assert!(
            arch.vision.is_active(),
            "fixture setup: the toy vision config must count as active"
        );
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 0,
            },
            entries: std::collections::HashMap::new(),
        };
        let reason = MtpState::speculation_blocker(&index, &arch, true)
            .expect("a vision-active arch must be refused");
        assert!(
            reason.contains(VISION_SPECULATION_BLOCKER_MARKER),
            "expected the vision marker first, got: {reason}"
        );
        assert!(
            !reason.contains("not in the resident index"),
            "the empty-index arm fired, so the vision arm is not first: {reason}"
        );
    }

    /// An index carrying every verify projection on every layer, plus both
    /// LM head names, at `dtype`, with `overrides` applied by name.
    fn index_at(arch: &ArchConfig, dtype: u8, overrides: &[(&str, u8)]) -> ResidentIndex {
        let mut names: Vec<String> = (0..arch.num_layers as usize)
            .flat_map(|l| {
                MtpState::VERIFY_PROJECTIONS
                    .iter()
                    .map(move |s| prefixed_layer_tensor(TRUNK_PREFIX, l, s))
            })
            .collect();
        names.push("language_model.lm_head.weight".to_string());
        names.push("language_model.model.embed_tokens.weight".to_string());
        let entries = names
            .into_iter()
            .map(|name| {
                let dtype = overrides
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map_or(dtype, |&(_, d)| d);
                let e = model_io::ResidentIndexEntry {
                    name: name.clone(),
                    dtype,
                    file_offset: 0,
                    size_bytes: 0,
                    shape: (0, 0, 0, 0),
                    scale_offset: 0,
                    scale_size: 0,
                    bias_offset: 0,
                    bias_size: 0,
                };
                (name, e)
            })
            .collect();
        ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 0,
            },
            entries,
        }
    }

    /// A uniform K-quant trunk with a head speculates, at each batched type.
    #[test]
    fn a_kquant_trunk_with_a_head_can_speculate() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        for dtype in [6u8, 7, 8] {
            let index = index_at(&arch, dtype, &[]);
            assert_eq!(
                MtpState::speculation_blocker(&index, &arch, true),
                None,
                "dtype {dtype}"
            );
        }
    }

    /// A Q4_K trunk whose `q_proj` probe passes but one projection elsewhere
    /// is Q3_K (24) is refused at open, naming that tensor. The single probe
    /// alone would have enabled speculation and failed at the first verify.
    #[test]
    fn a_mixed_kquant_trunk_names_the_unbatched_matrix() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        let odd = prefixed_layer_tensor(TRUNK_PREFIX, 1, "mlp.down_proj.weight");
        let index = index_at(&arch, 7, &[(&odd, 24)]);
        let reason = MtpState::speculation_blocker(&index, &arch, true)
            .expect("a Q3_K projection has no batched kernel");
        assert!(reason.contains(&odd), "{reason}");
        assert!(reason.contains("dtype 24"), "{reason}");
    }

    /// A Q4_K_S trunk mixes Q5_K (13) into its Q4_K projections; Q5_K has a
    /// batched kernel, so the scan passes it.
    #[test]
    fn a_q4_k_s_trunk_with_q5_k_projections_can_speculate() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        let down = prefixed_layer_tensor(TRUNK_PREFIX, 1, "mlp.down_proj.weight");
        let v = prefixed_layer_tensor(TRUNK_PREFIX, 1, "self_attn.v_proj.weight");
        let index = index_at(&arch, 7, &[(&down, 13), (&v, 13)]);
        assert_eq!(MtpState::speculation_blocker(&index, &arch, true), None);
    }

    /// A Q4_K_M / Q6_K GGUF ships `ssm_alpha`/`ssm_beta` as F32, narrowed to
    /// BF16 (1) at repack. Those have a batched kernel now, so the scan
    /// passes them.
    #[test]
    fn a_kquant_trunk_with_bf16_gdn_gates_can_speculate() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        let a = prefixed_layer_tensor(TRUNK_PREFIX, 0, "linear_attn.in_proj_a.weight");
        let b = prefixed_layer_tensor(TRUNK_PREFIX, 0, "linear_attn.in_proj_b.weight");
        let index = index_at(&arch, 8, &[(&a, 1), (&b, 1)]);
        assert_eq!(MtpState::speculation_blocker(&index, &arch, true), None);
    }

    /// An INT8 trunk speculates, alone or mixed with INT4 matrices as in
    /// Ajax-9B's 4-bit build; a dtype with no batched arm is still named.
    #[test]
    fn an_int8_trunk_with_a_head_can_speculate() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        let up = prefixed_layer_tensor(TRUNK_PREFIX, 1, "mlp.up_proj.weight");
        for overrides in [&[][..], &[(up.as_str(), 4)][..]] {
            let index = index_at(&arch, 5, overrides);
            assert_eq!(MtpState::speculation_blocker(&index, &arch, true), None);
        }
        let reason = MtpState::speculation_blocker(&index_at(&arch, 24, &[]), &arch, true)
            .expect("Q3_K has no batched kernel");
        assert!(reason.contains("dtype 24"), "{reason}");
    }

    /// The scan is GGUF-only: an INT4 trunk with an odd non-probe matrix
    /// keeps the one-probe behavior it had before the K-quant arms.
    #[test]
    fn an_affine_trunk_keeps_the_single_probe_check() {
        let arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        let odd = prefixed_layer_tensor(TRUNK_PREFIX, 1, "mlp.down_proj.weight");
        let index = index_at(&arch, 4, &[(&odd, 24)]);
        assert_eq!(MtpState::speculation_blocker(&index, &arch, true), None);
    }
}
