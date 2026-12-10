//! The real-checkpoint `qwen4_exp` (Qwen3.8-Flash-Next) decode flow for
//! [`RealForwardRunner`](crate::real_forward::RealForwardRunner).
//!
//! **A SEVENTH FLOW, not a variant of `families/qwen/`.** The two share a
//! GDN-or-attention-per-layer shape and a shared-expert-gated MoE, and
//! diverge in everything else that matters: this family's residual stream
//! is `hc_count * hidden_size` wide (10240, not 2560) and every layer
//! replaces its plain residual add with a hyper-connection read/inject
//! pair; there is no `input_layernorm` or `post_attention_layernorm`
//! tensor anywhere (the hyper-connection's own `hc_norm` is the pre-norm
//! for its sublayer); one layer carries a 51.2B-parameter hashed n-gram
//! embedding table read by 16 host-side row lookups a token. Hugging Face
//! expresses most RMSNorm weights as offsets from unity, but the llama.cpp
//! GGUF converter folds that shift into the stored scale, so this runtime
//! applies the GGUF scales directly. The GDN gated norm also uses a direct
//! scale and the SIGMOID gate variant (`docs/QWEN4_PHASE0.md` item 9).
//! Sharing `families/qwen/`'s flow for the parts that
//! coincide would mean threading a `hc: Option<...>` and a wide-vs-narrow
//! residual width through code four OTHER families and the MTP head
//! already depend on staying exactly as it is (`crates/runtime` Gotcha
//! 11's argument, one family over).
//!
//! **VERIFICATION NOTE, READ BEFORE TRUSTING ANY FORMULA BELOW.** This
//! family's Phase 0 fact-finding (`docs/QWEN4_PHASE0.md`) itself carried a
//! wrong pseudocode for the PLE hash's multiplier pairing until it was
//! checked against `transformers`' actual `modular_qwen4_exp.py` source
//! directly -- a plausible-looking formula that silently dropped the
//! current token from every bigram hash. The hyper-connection formula
//! below WAS cross-checked the same way and matches its reference exactly;
//! nothing else in this module header has been. Re-verify a formula
//! against source before extending code built from it, rather than
//! trusting this file's own summary the way the original PLE section
//! could not be trusted.
//!
//! ## The decoder layer, as pseudocode
//!
//! `H = hidden_size` (2560), `C = hc_count` (4), so the residual carried
//! between layers is `C * H = 10240` wide. Ported field-for-field from
//! `docs/QWEN4_PHASE0.md` section 2, which is itself transcribed from
//! `modular_qwen4_exp.py`'s `Qwen4ExpDecoderLayer.forward` and
//! `Qwen4ExpModel.forward`.
//!
//! ```text
//! # entry, once: hidden = embed_tokens(ids).repeat(1, 1, C)   // replicated, not padded
//!
//! def layer(hidden):                        // hidden: [.., 10240]
//!     if layer_idx == 1:                    // the PLE layer, and only this one
//!         hidden = hidden + ple(hidden, input_ids)            // "## PLE" below
//!
//!     mixed, raw, inject_w = attn_hc(hidden)                  // "## Hyper-connections"
//!     out = gdn(mixed) if linear else qsa(mixed)               // "## GDN" / "## QSA" below
//!     hidden = raw + (out[.., None, :] * inject_w[.., :, None]).flatten()
//!
//!     mixed, raw, inject_w = mlp_hc(hidden)
//!     out = moe(mixed)                                         // "## MoE" below
//!     hidden = raw + (out[.., None, :] * inject_w[.., :, None]).flatten()
//!     return hidden
//!
//! # exit, once: hidden = hyper_connection_mixer(hidden)   // collapses 10240 -> 2560,
//! #                                                        // INCLUDES its own hc_norm
//! #             logits = lm_head(hidden)                  // no softcap, no separate final norm
//! ```
//!
//! **THE INJECTION TRAP.** `raw` is the UN-normalized hyper input (the wide
//! stream as it stood before this sublayer's `hc_norm`); the mix that
//! produced `out` read the NORMALIZED one. Both come back from one
//! `attn_hc`/`mlp_hc` call for exactly that reason. Swapping them decodes
//! fluently and is a different model (`docs/QWEN4_PHASE0.md` section 2).
//!
//! ## Hyper-connections (`attn_hc` / `mlp_hc`, `hc.rs`)
//!
//! ```text
//! raw          = hyper_input                                    // [.., C*H]
//! normed       = hc_norm(raw)                 // grouped RMS, group=H, direct GGUF scale
//! w = silu(input_mix_weight_down(normed) / C)                   // C*H -> hc_lowrank (320)
//! w = sigmoid(input_mix_weight_up(w))                           // 320 -> C*H
//! mixed        = (w.view(C,H) * normed.view(C,H)).mean(dim=C)   // [.., H], MEAN not sum
//! inject_w     = 2 * sigmoid(block_inject_weight(normed) / C)   // C*H -> C
//! return mixed, raw, inject_w
//! ```
//!
//! The FINAL `hyper_connection_mixer` (once, after layer 47) is the same
//! module with no `block_inject_weight`: it returns `mixed` alone, which
//! is already RMS-normed by the `hc_norm` inside it -- there is no separate
//! tensor for a final norm anywhere in this checkpoint.
//!
//! ## PLE (`ple.rs`, layer index 1 only)
//!
//! ```text
//! rows   = ngram_hash(token_history)              // 16 row ids, model_io::ngram_hash
//! emb    = concat(table[rows[h]] for h in 0..16)  // [.., 2560], host mmap + dequant
//! key    = norm_key(key_proj(emb)).view(C, H)     // 2560 -> 10240, grouped scaled norm
//! value  = value_proj(emb)                        // 2560 -> 2560
//! query  = norm_query(hidden).view(C, H)          // hidden is the 10240 residual
//! gate   = (key * query).sum(-1) / sqrt(H)        // [.., C, 1]
//! gate   = sign(gate) * sqrt(max(|gate|, 1e-6))   // SIGNED sqrt, ple_gate kernel
//! gv     = sigmoid(gate) * value                  // broadcast to [.., C, H] = 10240
//! out    = gv.flatten() + silu(dilated_conv(norm_conv(gv.flatten())))  // dilation=3, k=4
//! ```
//!
//! ## GDN (`attn.rs`, mask-2 layers, 36 of 48)
//!
//! Identical shape to `families/qwen/attn.rs::encode_linear_block` --
//! fused in-proj, causal conv, per-head qk norm, delta recurrence -- with
//! TWO differences: `num_v_heads` is 48 here against 32, and the gated
//! output norm uses the SIGMOID variant (`FC_GDN_GATE_SIGMOID`,
//! `docs/QWEN4_PHASE0.md` item 0 finding 4) rather than silu. Not shared
//! code with that function: a different state type, and Gotcha 11's
//! argument against touching a verified shared flow for what looks like a
//! parameter change.
//!
//! ## QSA (`attn.rs`, mask-1 layers, 12 of 48)
//!
//! Query-sparse attention, `docs/QWEN4_PHASE0.md` section 5. Attention
//! proper is `families/qwen/attn.rs::encode_full_attention_block`'s exact
//! shape (packed `[query; gate]` in `q_proj`, per-head `q_norm`/`k_norm`,
//! `rope_neox_subdim` at `rotary_dim = 64`), direct GGUF scales, 24 q heads
//! over 2 kv, `head_dim` 256, `theta` 1e7. In front of it sits the
//! INDEXER: every token `index_qk_proj` projects 4 query heads and one raw
//! key head of 128; the key goes into `gpu::QsaIndexerCacheManager`'s
//! per-layer history and each newly completed block of 4 keys is pooled,
//! per-head-scaled and roped at its first token's position
//! (`gpu::encode_qsa_advance_blocks`). Below `index_top_k` complete blocks
//! (`visible <= 2051`) selection is a no-op by construction and the dense
//! kernel runs unchanged, so this flow's below-budget output is
//! byte-identical to what it was before the indexer was wired. Above it the
//! query is normed and roped, `qsa_score_blocks_fp16` scores every block,
//! `qsa_topk.metal` writes selected positions and a count, and
//! `attention_decode_indexed_partial` reads both in the same command buffer.
//! `compute::select_blocks` remains the CPU oracle.
//! `TURBOSPARK_QSA_FORCE_DENSE=1` keeps the dense kernel
//! above budget, as a diagnostic arm.
//!
//! ## MoE (`moe.rs`, every layer)
//!
//! Softmax-before-topk with top-10 renormalization
//! (`docs/QWEN4_PHASE0.md` item 7) is algebraically IDENTICAL to this
//! port's existing `router_topk_gemma4` (top-k on raw logits, softmax over
//! only the selected set -- the two differ only in which order the
//! softmax normalizer and the top-k selection happen, and the normalizer
//! cancels in the renormalization either way). No router bias here (unlike
//! `gpt-oss`, where a bias WOULD break that equivalence), so the existing
//! function is reused unchanged. SlotStream's independent Qwen4 reference
//! casts the routed expert sum to the model dtype before adding the gated
//! shared expert. Preserve that FP16 boundary instead of carrying over the
//! Qwen3 shared-seed reduction order.
//!
//! ## Vision
//!
//! An install repacked with its tower takes image prompts through the same
//! two seams as `families/qwen/`: the tower row replaces the tiled embedding
//! lookup at an image position (`produce.rs`, `prefill.rs`), and a QSA layer
//! rotates q and k at the mRoPE triple (`attn.rs`). PLE still hashes the
//! placeholder id. An image prompt is refused where QSA selection could run,
//! see `RealQwen4State::qsa_can_select` and `docs/QWEN4EXP_VISION_PHASE0.md`.
//!
//! ## Deliberately unsupported in this cut
//!
//! Speculative decoding with an image prompt: the verify (`verify.rs`)
//! embeds every row from the token table, so it refuses a vision prompt.
//! A text verify and its rollback are wired; see `verify.rs`.
//!
//! **Chunked prefill is wired** (`prefill.rs`, since the QSA indexer landed):
//! `prefill_chunk_real_qwen4` loops the same per-token encoders sequential
//! decode uses inside a `MAX_PREFILL_BATCH`-token micro-batch, one command
//! buffer per layer, matching `families/gemma4/prefill.rs`'s shape. A prompt
//! longer than the indexer budget uses the GPU selector in each prefill
//! micro-batch, with no QSA score readback or mid-layer wait.

pub(crate) mod attn;
mod batched;
mod cb1_trace;
pub(crate) mod hc;
pub(crate) mod moe;
mod moe_batch;
mod mtp;
pub(crate) mod ple;
pub(crate) mod prefill;
mod prefill_bank;
mod produce;
mod state;
mod verify;

pub(crate) use mtp::{
    install_has_qwen4_mtp_head, qwen4_auto_residency_blocker, QWEN4_HEADLESS_BLOCKER,
};
pub use mtp::{Qwen4MtpProbe, Qwen4MtpState};
pub(crate) use state::RealQwen4State;
pub(crate) use verify::Qwen4Checkpoint;
pub use verify::Qwen4RecurrentState;

/// The trunk's tensor-name prefix. The MTP head's layer tensors use it too,
/// at layer index `num_layers`; only its `nextn` adapters are under `mtp.`
/// (`mtp.rs`).
pub(crate) const TRUNK_PREFIX: &str = "language_model.model";

pub(crate) const RMS_EPS: f32 = 1e-6;

pub(crate) fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("{TRUNK_PREFIX}.layers.{layer}.{suffix}")
}

/// Grouped RMSNorm with the install's weight convention. Hugging Face
/// expresses these weights as offsets from unity, and the MLX conversions
/// keep that, while llama.cpp's GGUF converter folds the `+1` into the
/// stored scale. Applying one convention to the other's weights decodes
/// fluent-looking garbage, which is how `00247a7f` broke every MLX install
/// while fixing GGUF ones.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_grouped(
    centered: bool,
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    x: (&gpu::MetalBuffer, u64),
    weight: (&gpu::MetalBuffer, u64),
    out: (&gpu::MetalBuffer, u64),
    groups: u32,
    group_dim: u32,
    eps: f32,
) -> Result<(), gpu::GpuError> {
    if centered {
        gpu::encode_rms_norm_bf16w_grouped_centered(
            context, pass, x, weight, out, groups, group_dim, eps,
        )
    } else {
        gpu::encode_rms_norm_bf16w_grouped(context, pass, x, weight, out, groups, group_dim, eps)
    }
}

/// Per-head RMSNorm with the install's weight convention, see
/// [`rms_norm_grouped`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_perhead(
    centered: bool,
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    x: (&gpu::MetalBuffer, u64),
    weight: (&gpu::MetalBuffer, u64),
    out: (&gpu::MetalBuffer, u64),
    num_heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<(), gpu::GpuError> {
    if centered {
        gpu::encode_rms_norm_bf16w_perhead_centered(
            context, pass, x, weight, out, num_heads, head_dim, eps,
        )
    } else {
        gpu::encode_rms_norm_bf16w_perhead(context, pass, x, weight, out, num_heads, head_dim, eps)
    }
}
