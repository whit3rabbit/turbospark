//! The architecture registry: which `general.architecture` strings (GGUF) and
//! `model_type` strings (Hugging Face) this port recognizes, and for the ones
//! it cannot run, what they would need (ROADMAP Phase M Stage 1).
//!
//! **This table does not decide what runs. It decides what the error says.**
//! [`ArchSupport::Supported`] has a baseline, GGUF name mapping and decode
//! flow; everything else is [`ArchSupport::Planned`], which is recognition
//! and nothing more. A caller that gets `Planned` must still refuse the
//! checkpoint.
//!
//! **Planned architectures deliberately get NO [`ModelFamily`] variant.**
//! `model_io::known_architecture` is an exhaustive match returning a real
//! baseline, and `arch_validation` compares that baseline against a manifest
//! field by field, so a placeholder variant would validate installs against
//! invented numbers. A variant appears when a baseline and a flow do, not
//! before. That is why this table is keyed by string.
//!
//! **Row admission rule, the same one `gguf_names.rs` states for its name
//! table: every key here was read off a REAL PUBLISHED FILE, never
//! transcribed from llama.cpp's `LLM_ARCH_NAMES`.** Each planned row carries
//! the repository it was read from in [`PlannedArch::witness`], and
//! `tests/arch_registry_network.rs` fetches those headers and asserts the
//! string still matches. A row with no witness cannot be added.
//!
//! Two things the probe settled that are easy to assume wrongly:
//!
//! 1. **Mixtral is not its own architecture.** `TheBloke/Mixtral-8x7B-
//!    Instruct-v0.1-GGUF` reports `llama`, exactly as
//!    `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` does; the MoE is expressed
//!    through `expert_count`, not through the architecture string. So one
//!    `llama` row covers dense Llama 2/3.x AND Mixtral, and the two halves
//!    need very different work (a dense FFN has no routed experts to stream).
//! 2. **A family's HF `model_type` is not its GGUF architecture and not its
//!    `ModelFamily::as_str`.** Qwen 3.6 reports `qwen3_5_moe` in
//!    `config.json`, `qwen35moe` in GGUF and `qwen36` in a manifest. All
//!    three differ, so all three tables are separate.

use model_io::ModelFamily;

/// A recognized GGUF architecture without a complete ingest-and-run path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedArch {
    /// The missing work, in one clause, so the refusal names a next step
    /// instead of just a fact.
    pub needs: &'static str,
    /// The published file this key was read off, as a fetchable URL.
    /// Consumed by `tests/arch_registry_network.rs`, which re-reads its
    /// header and asserts the string still matches. A row without one
    /// cannot be added.
    pub witness: &'static str,
}

/// What this port can do with an architecture string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchSupport {
    /// Has a baseline, GGUF name mapping and a decode flow.
    Supported(ModelFamily),
    /// Recognized only. Still a refusal at every GGUF call site.
    Planned(PlannedArch),
}

/// GGUF `general.architecture` -> family, for the architectures that run.
const SUPPORTED_GGUF: &[(&str, ModelFamily)] = &[
    ("gemma4", ModelFamily::Gemma4),
    // The text-only Gemma 3 line, 1B first. 4B and 12B carry linear rope
    // scaling on the global layers, which `gguf_config` reads and the Gemma
    // flow applies (synthetic gate only; no real 4B file run). The 27B is
    // refused at `gguf_config` for its key_length. No HF row: the
    // `gemma3_text` safetensors path (which needs the `+1` norm bake) is not
    // implemented, so the HF registry keeps refusing it.
    ("gemma3", ModelFamily::Gemma3),
    // Read off `bartowski/gemma-2-2b-it-GGUF`'s Q3_K_L header, 2026-11-19:
    // 26 layers, 8 q heads over 4 kv at head_dim 256, `attn_logit_softcapping`
    // 50 and `final_logit_softcapping` 30, `attention.sliding_window` 4096, no
    // q/k norm tensors, tied head, SentencePiece tokenizer (pre `default`). The
    // Gemma flow's dense arm without the q/k norms and with the attention-score
    // soft cap, which only the barrier decode kernel applies
    // (`AttentionScratch::with_softcap`). 9B should follow (head_dim 256); the
    // 27B is refused at `gguf_config` for its attention scale. Gated 2026-11-20
    // on gemma-2-2b-it Q4_K_M: against llama.cpp on the SAME bytes, mean KL
    // 0.0000079 nats at 99.27% top-1, perplexity 19.6696 against 19.6686 (shape
    // floor 0.00043, backend floor 0.0043); with the attention cap disabled the
    // same run reads 0.0000768 and 19.694, so the cap is exercised and right.
    ("gemma2", ModelFamily::Gemma2),
    // Promoted out of the planned table by ROADMAP Phase M2. This string
    // covers dense Llama 2/3.x and Mistral as well as the Mixtral MoEs, and
    // only `expert_count` tells the halves apart; both run (M4 made the dense
    // half runnable). Llama 3.x's `rope_freqs.weight` is read by value into
    // `ArchConfig::rope_freq_factors`.
    ("llama", ModelFamily::Llama),
    // llama.cpp named Qwen 3.6's converter after the 3.5 series it shares a
    // graph with; a real Qwen 3.6 GGUF says this, not "qwen36".
    ("qwen35moe", ModelFamily::QwenGdnMoe),
    // The DENSE half of that same architecture. Read off
    // `ornith-ai/Ornith-1.5-9B-GGUF/Ornith-1.5-9B-Q4_K_M.gguf`, the first
    // published `qwen35` file: 427 tensors, `block_count 32`, all types
    // already executable (Q4_K / Q6_K / F32).
    //
    // **NOTE HOW CLOSE THIS IS TO THE ROW ABOVE, and that the lookup is exact
    // equality rather than a prefix match** -- the same trap the two HF rows
    // carry, one table down. `qwen35` under a `starts_with` would resolve
    // every dense file to `QwenGdnMoe`: a baseline with 256 experts and a
    // decode flow with a router in it, i.e. fluent wrong output rather than
    // an error. `the_two_qwen_gguf_architectures_do_not_collapse_into_one_family`
    // pins both directions.
    ("qwen35", ModelFamily::QwenGdnDense),
    // Promoted out of the planned table after Mixtral showed that the memory
    // ceiling needs FINE-GRAINED MoE rather than merely MoE (AGENTS.md
    // Gotcha 36). Shares the `llama` decode flow; see `ModelFamily::Qwen3Moe`
    // for the two places they differ.
    ("qwen3moe", ModelFamily::Qwen3Moe),
    // Qwen3-VL-30B-A3B's text GGUF (llama.cpp `LLM_ARCH_QWEN3VLMOE`): the same
    // trunk tensors and metadata keys as `qwen3moe` under a different prefix,
    // plus interleaved-mRoPE metadata this port takes from the tower sidecar's
    // config. The tower is NOT in this file (llama.cpp keeps it in a separate
    // mmproj GGUF); it arrives as a `pull-vision` sidecar from the MLX repo.
    ("qwen3vlmoe", ModelFamily::Qwen3Moe),
    // Qwen3.8-Flash-Next's `qwen4exp` GGUFs share the existing Qwen4Exp
    // baseline and decode flow. Q2_0 gate/up/down, the IQ2_S/IQ2_XXS/IQ1_M
    // gate/up variants, and top-10 reduction are covered by Metal parity;
    // the published payload still needs its real install and runtime gates
    // (docs/QWEN4_EXP.md).
    ("qwen4exp", ModelFamily::Qwen4Exp),
    // Read off `unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF`'s UD-TQ1_0 header,
    // 2026-11-19: 48 layers, 512 experts top-10 at ffn 512 over hidden 2048,
    // the `ssm.*` keys of the Gated-DeltaNet hybrid, rope dim 64 of head_dim
    // 256, pre-tokenizer `qwen2`. The same decode flow as `qwen35moe`, and its
    // OWN string (exact equality). It differs from `qwen35moe` ONLY in source
    // conventions, handled at repack and invisible to the runtime: a fused
    // `ssm_ba` (beta then alpha per key-head group) where `qwen35moe` has
    // `ssm_alpha`/`ssm_beta`, and V heads already in the grouped order (see
    // `LinearAttentionConfig::source_v_heads_grouped`). Gated 2026-11-20 on
    // Unsloth's UD-TQ1_0 (19.1 GiB, streamed install): coherent 320-token
    // generations and, against llama.cpp on the SAME bytes on Metal, a mean KL
    // of 0.00312 nats at 97.5% top-1 between a 0.00135 shape floor and a
    // 0.00665 backend floor (docs/GGUF.md).
    ("qwen3next", ModelFamily::QwenGdnMoe),
    // Promoted by ROADMAP M5 step 3 and FULLY supported since step 4: a
    // baseline, a name table, a metadata mapping and its own decode flow
    // (`crates/runtime/src/families/gptoss/`), with both real-model gates
    // frozen against the published 12.1 GB checkpoint.
    //
    // It was promoted BEFORE the flow existed, on the same terms `llama`
    // was, and that ordering is the reusable part: it is what lets
    // `arch_from_gguf` derive an ArchConfig from the real header and check
    // it against the baseline, which is the cheapest place to catch a wrong
    // shape. M3 did the same and it is why that bring-up needed no second
    // download; M5 confirmed all 459 real tensor names mapped before a byte
    // of expert data was fetched.
    ("gpt-oss", ModelFamily::GptOss),
    // Read off `XHToken/Spark-X2.5-4B-GGUF`'s Q4_K_M, header-only 2026-09-08
    // (docs/SPARK_PHASE0.md): 290 tensors, `block_count 36`, fused
    // `attn_qkv` plus a per-head `attn_gate`, per-tensor Q4_K/Q6_K over F32
    // norms, every block type already executable. This is the FIRST family
    // whose GGUF conventions come from an upstream llama.cpp merge (PR 27868,
    // 2026-09-06) rather than a fork, so the name mapping below mirrors code
    // that is merged, tagged and stable.
    ("spark2_5", ModelFamily::Spark25),
    // The TENTH family, and the second to run on `llama`'s decode flow
    // rather than its own. Read off `Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf`
    // (`turbospark-model probe`, header-only, 2026-09-09; `docs/QWEN3_PHASE0.md`)
    // and cross-checked against llama.cpp's own `gguf-py/gguf/constants.py`:
    // `MODEL_ARCH.QWEN3` is a distinct string from `MODEL_ARCH.QWEN3MOE`
    // (`"qwen3"` against `"qwen3moe"`), and its tensor list is `QWEN3MOE`'s
    // minus the four routed-expert rows, plus plain `FFN_GATE`/`FFN_UP`/
    // `FFN_DOWN` -- exactly `Qwen3Moe`'s attention switch plus `Llama`'s
    // dense-FFN switch, both already carried by `RealLlamaState`.
    ("qwen3", ModelFamily::Qwen3Dense),
    // Dense Qwen2/Qwen2.5 uses the shared Llama flow with QKV projection
    // biases and the Qwen2 RMS epsilon. Read off the official single-file
    // Qwen2.5-7B Q3_K_M artifact (the block type remains parse-only until a
    // Q3_K resident kernel exists).
    // `Qwen/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q3_k_m.gguf`
    ("qwen2", ModelFamily::Qwen2Dense),
    ("minimax-m2", ModelFamily::MiniMaxM2),
    // Read off `bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`'s Q4_K_M
    // header. Not `nemotron_h`, the string of the dense Nemotron-H 1 models.
    ("nemotron_h_moe", ModelFamily::NemotronH),
    // Promoted out of the planned table by the `deepseek2` MLA bring-up
    // (ROADMAP Priority 2 item 3). Read off the witness below AND
    // `mradermacher/DeepSeek-V2-Lite-Chat-GGUF`'s Q8_0 (the checkpoint this
    // port installs; the Q4_K_M of the same repo refuses at `open()` on two
    // Q5_K expert layers, since the routed-pair kernel matrix has no Q5_K
    // arm). One string covers DeepSeek V2/V3, Kimi K2.5/K2.6, GLM-4.7-Flash
    // and Mistral-Large-3 -- the roadmap's multi-model unlock. Facts:
    // `docs/DEEPSEEK2_PHASE0.md`.
    ("deepseek2", ModelFamily::Deepseek2),
    // Read off `LiquidAI/LFM3-1.7B-GGUF`'s Q8_0 and Q4_K_M headers,
    // 2026-10-27 (docs/LFM3_PHASE0.md): `block_count 24`, per-layer
    // `head_count_kv` with 0 on the 13 short-conv layers, `shortconv.*`
    // tensors, and a `rope_freqs.weight` that encodes the zero-tail partial
    // rotary and is verified by value at repack. Agrees with the HF
    // `model_type` below.
    ("lfm3", ModelFamily::Lfm3),
    // Read off `ggml-org/Muse-Glimmer-30B-GGUF`'s Q4_K_M header, 2026-11-14:
    // 731 tensors (14 per layer over 52 layers plus the three globals),
    // untied head, a 52-entry bool `sliding_window_pattern`, `logit_scale`
    // and `final_logit_softcapping`, and `tokenizer.ggml.pre` `llama4`. The
    // architecture string is llama.cpp's, HYPHENATED, where the HF
    // `model_type` below is `muse_glimmer`: the third naming drift. The
    // converter bakes `+1` into the four per-layer norms, synthesizes the q/k
    // norms and permutes q/k rows for ggml's interleaved RoPE; the name
    // table and `gguf_checkpoint` undo or verify each (`gguf_names/muse.rs`).
    ("muse-glimmer", ModelFamily::MuseGlimmer),
    // Read off `ibm-granite/granite-4.2-3b-GGUF`'s Q4_K_M header, 2026-11-14:
    // 363 tensors, the nine plain Llama tensors per layer plus an untied
    // `output.weight`, and four IBM scalars (`attention.scale`,
    // `embedding_scale`, `residual_scale`, `logit_scale`). Granite 4.x sets
    // the last three to 1.0 and `attention.scale` to 1/head_dim (NOT Llama's
    // 1/sqrt(head_dim)), so it is the Llama flow with an explicit attention
    // scale, and `arch_from_gguf` REFUSES any file whose other scalars differ
    // (Granite 3.x carries 12.0 / 0.22 / 16.0, which the flow cannot express).
    ("granite", ModelFamily::Llama),
    // Read off `bartowski/Phi-3.5-mini-instruct-GGUF`'s Q6_K header,
    // 2026-11-19 (witness below): 32 layers, MHA, head_dim 96 with full
    // rotary, fused `attn_qkv` and `ffn_up` (up and gate in one tensor, gate
    // first), two F32 LongRoPE factor vectors, `original_context_length` 4096,
    // `attn_factor` 1.19. The Llama decode flow with the fused tensors split
    // at repack and a LongRoPE table pair; see `derive_phi3_extensions`.
    // Phi-4's mini conversions report the same string. Gated 2026-11-20 on
    // `bartowski/Phi-3.5-mini-instruct-GGUF` Q4_K_M: against llama.cpp on the
    // SAME bytes, mean KL 0.0000333 nats at 99.69% top-1 and perplexity 8.2529
    // against 8.2545 (shape floor 0.0000173, backend floor 0.00675). Only the
    // SHORT factor table was compared (the harness context is under 4096);
    // the long table is checked for coherence only. See docs/GGUF.md.
    ("phi3", ModelFamily::Llama),
    // Read off `Qwen/Qwen3-VL-4B-Instruct-GGUF`'s Q4_K_M header, 2026-11-14:
    // the TEXT trunk only (398 tensors: 11 per layer over 36 layers plus
    // `token_embd` and `output_norm`, tied head), with the vision tower in a
    // SEPARATE `mmproj-*.gguf` this row does not read. The names are the dense
    // `qwen3` table's, and the file adds `rope.dimension_sections` and
    // `n_deepstack_layers` metadata (the deepstack mergers live in the
    // mmproj). One word from `qwen3vlmoe`, which is the MoE family's row.
    ("qwen3vl", ModelFamily::Qwen3Vl),
];

/// HF `config.json -> model_type` -> family, for the architectures that run.
///
/// Two rows per family because the multimodal checkpoints wrap the language
/// model in `text_config`, which carries its own suffixed `model_type`. Both
/// were read off the pinned `mlx-community` checkpoints.
const SUPPORTED_HF: &[(&str, ModelFamily)] = &[
    // Recognition guards other parsers; catalog safetensors intake remains refused.
    ("minimax_m2", ModelFamily::MiniMaxM2),
    ("gemma4", ModelFamily::Gemma4),
    ("gemma4_text", ModelFamily::Gemma4),
    // The dense Gemma 4 12B "unified" naming. Read off
    // `cowWhySo/humanizer-12b-mlx-8bit` @ baea046b43eb77516e270ffea17869bbe9110fc8,
    // whose root `model_type` is `gemma4_unified` and whose
    // `text_config.model_type` is `gemma4_unified_text` (an
    // `enable_moe_block: false` DENSE trunk with `num_experts: null`; the
    // hybrid 5:1 sliding/full schedule and the per-kind `rope_parameters`
    // match the 26B-A4B rows above). Same prefix-match hazard as the
    // `qwen3_5` pair below: the lookup is exact equality, so `gemma4` never
    // absorbs these and these never absorb `gemma4`.
    ("gemma4_unified", ModelFamily::Gemma4),
    ("gemma4_unified_text", ModelFamily::Gemma4),
    ("qwen3_5_moe", ModelFamily::QwenGdnMoe),
    ("qwen3_5_moe_text", ModelFamily::QwenGdnMoe),
    // ROADMAP's 1-bit entry. Read off `prism-ml/Bonsai-27B-mlx-1bit`
    // @ ef22f239c670078e1507f9769bcaa66657332b96, whose root `model_type`
    // is `qwen3_5` and whose `text_config.model_type` is `qwen3_5_text`.
    //
    // **NOTE HOW CLOSE THESE ARE TO THE TWO ROWS ABOVE, and that the
    // lookup is exact equality rather than a prefix match.** Qwen 3.6
    // reports `qwen3_5_moe`; this reports `qwen3_5`. A `starts_with` here
    // would resolve every Bonsai checkpoint to the MoE family, which is a
    // different baseline and a decode flow with a router in it -- fluent
    // wrong output rather than an error. The two ARE separate families
    // for exactly this reason (`ModelFamily::QwenGdnDense`'s doc).
    ("qwen3_5", ModelFamily::QwenGdnDense),
    ("qwen3_5_text", ModelFamily::QwenGdnDense),
    // The SEVENTH family. Read off `mlx-community/Muse-Glimmer-30B-4bit`
    // @ 3e7677d7a40d348a3daba263a2b1c0aa41910710, whose root `model_type` is
    // `muse_glimmer` and whose `text_config.model_type` is
    // `muse_glimmer_text`. Its `architectures` says
    // `MuseGlimmerForConditionalGeneration`, which is the class-name scheme
    // this table deliberately does not consult.
    ("muse_glimmer", ModelFamily::MuseGlimmer),
    ("muse_glimmer_text", ModelFamily::MuseGlimmer),
    // The EIGHTH family, and the first of the Qwen 4 line. Read off
    // `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`, whose root `model_type`
    // is `qwen4_exp` and whose `text_config.model_type` is `qwen4_exp_text`.
    // `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit` reports the same pair.
    //
    // The prefix-match hazard the two rows above record does NOT apply here:
    // `qwen4_exp` shares no prefix with either `qwen3_5` string, so this pair
    // is separated from them by the first character of the version. What it
    // does share is almost every KEY inside the config, which is why
    // `parse_qwen_family_config` serves all three and why
    // `refuse_foreign_config` matters more for this family than the distance
    // between the strings suggests.
    ("qwen4_exp", ModelFamily::Qwen4Exp),
    ("qwen4_exp_text", ModelFamily::Qwen4Exp),
    // Qwen4-MoE. NOT read off a published checkpoint (none exists as of
    // 2026-12-03): taken from transformers PR 51678, whose `Qwen4Moe*`
    // classes are the `qwen4_exp` ones renamed and whose weight conversion
    // maps `qwen4_moe_text` onto `qwen4_exp_text`. The one structural
    // difference is that PLE is optional there (`ple_layer_ids: []`), which
    // `parse_qwen4_extensions` and the runtime both accept. Re-verify these
    // strings against the first real `config.json`.
    ("qwen4_moe", ModelFamily::Qwen4Exp),
    ("qwen4_moe_text", ModelFamily::Qwen4Exp),
    // Read off `mlx-community/Qwen2.5-7B-Instruct-4bit` @
    // c8e9187488f846965507bfc2b3957d59fd0d5a27. The root config is the
    // plain `qwen2` form used by this parser.
    ("qwen2", ModelFamily::Qwen2Dense),
    // The Qwen2.5-VL wrapper (`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`):
    // its trunk is a plain Qwen2 dense model whose config sits flat at the
    // root beside `vision_config`, so it resolves to the same family and the
    // tower is carried by `VisionConfig` (`VisionTowerKind::Qwen25Vl`).
    ("qwen2_5_vl", ModelFamily::Qwen2Dense),
    // Qwen2-VL, the pre-2.5 sibling of the row above. Read off
    // `mlx-community/Qwen2-VL-2B-Instruct-4bit` @
    // 01af461cdb9574acc09084a0ef94e216e142b085, whose root `model_type` is
    // `qwen2_vl` and whose flat trunk keys are the plain `qwen2` form this
    // family's parser reads (28 layers, hidden 1536, kv 2, rope_scaling
    // `mrope`). Exact equality, like every row here: `qwen2` must never
    // absorb this string or the reverse, and `qwen2_5_vl` never matches it
    // because the lookup compares whole strings. Its tower is
    // `VisionTowerKind::Qwen2Vl` (`docs/QWEN2VL_VISION_PHASE0.md`).
    ("qwen2_vl", ModelFamily::Qwen2Dense),
    // DeepSeek-VL2 (`mlx-community/deepseek-vl2-tiny-4bit`): the wrapper's
    // text model is a DeepSeekMoE trunk with plain attention, run by the
    // `deepseek2` flow's MHA arm (`ArchConfig::mla` inactive).
    ("deepseek_vl_v2", ModelFamily::Deepseek2),
    // DeepSeek-OCR (`mlx-community/DeepSeek-OCR-4bit`, `baidu/Unlimited-OCR-2`):
    // the same non-MLA DeepSeekMoE trunk as DeepSeek-VL2-tiny (12 layers,
    // hidden 1280, 64 routed experts) under a SAM + CLIP-L encoder. The root
    // `model_type` is `deepseekocr` on the MLX conversion and `unlimited-ocr`
    // on the Baidu one (`docs/DEEPSEEK_OCR_VISION_PHASE0.md`).
    ("deepseekocr", ModelFamily::Deepseek2),
    ("unlimited-ocr", ModelFamily::Deepseek2),
    // Qwen3-VL-30B-A3B (`mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit`): the
    // wrapper and its text config. Recognition only for the trunk, which has
    // no safetensors writer on the llama MoE flow (its routed experts are
    // GGUF K-quant blobs); the root string is what lets `pull-vision` read the
    // checkpoint's tower and pair it with the `qwen3moe` GGUF trunk.
    ("qwen3_vl_moe", ModelFamily::Qwen3Moe),
    ("qwen3_vl_moe_text", ModelFamily::Qwen3Moe),
    // The FIFTEENTH family. Read off
    // `mlx-community/Qwen3-VL-4B-Instruct-4bit` @
    // 2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b, whose root `model_type` is
    // `qwen3_vl`. The `_text` row follows the `qwen3_5`/`qwen3_5_text`
    // precedent for the trunk-only string the transformers config schema
    // uses; the pinned artifact carries `qwen3_vl` at the root and no
    // `model_type` inside `text_config`.
    // NOTE the prefix hazard these rows sit next to: `qwen3` (dense) and
    // `qwen3_vl` share their first six characters, and the lookup is exact
    // equality, so the two never collapse.
    ("qwen3_vl", ModelFamily::Qwen3Vl),
    ("qwen3_vl_text", ModelFamily::Qwen3Vl),
    // Plain dense Qwen3 (`Qwen/Qwen3-4B`, `Qwen3-4B-Instruct-2507`, and the
    // MLX conversions of them): flat config, root `model_type` `qwen3`. The
    // GGUF row above already carried this family; this is its safetensors
    // door, through `parse_qwen3_config`. Lookup is by exact equality, so
    // `qwen3_vl`, `qwen3_5`, `qwen3_moe` and `qwen3_next` (none of which this
    // row admits; the last two have no row at all) stay separate. The row
    // admits pre-quantized checkpoints and, through quantize-on-install
    // (`quantize_on_install::family_admits_quantize_on_install`, gated by
    // repack's `qwen3_quantize_parity_local` test), unquantized ones.
    ("qwen3", ModelFamily::Qwen3Dense),
    // Dense Llama 2/3.x through the llama flow (`llama_config.rs`). Read off
    // `unsloth/Llama-3.2-1B-Instruct` @ 5a8abab4a5d6f164389b1079fb721cfab8d7126c
    // and `mlx-community/Llama-3.2-1B-Instruct-4bit` @
    // 08231374eeacb049a0eade7922910865b8fce912. The parser admits only a ROOT
    // `llama`, so a wrapper whose `text_config.model_type` is `llama` (LLaVA)
    // resolves here and is then refused by the parser, not installed.
    ("llama", ModelFamily::Llama),
    // The Idefics3 / SmolVLM wrappers over a llama trunk, the one wrapper
    // the llama parser reads (`docs/IDEFICS3_VISION_PHASE0.md`). Every
    // published mlx-community build read says `idefics3` at the root with
    // `text_config.model_type` `llama`
    // (`mlx-community/SmolVLM-256M-Instruct-4bit`,
    // `mlx-community/Idefics3-8B-Llama3-4bit`); `smolvlm` is the string the
    // upstream config class registers.
    ("idefics3", ModelFamily::Llama),
    ("smolvlm", ModelFamily::Llama),
    // Mistral 7B v0.2+ is the llama graph under its own string. Read off
    // `mistralai/Mistral-7B-Instruct-v0.2` @
    // 63a8b081895390a26e140280378bc85ec8bce07a (`sliding_window: null`; v0.1's
    // live window is refused by the parser).
    ("mistral", ModelFamily::Llama),
    // The SIXTEENTH family. Read off `RecursiveSI/flint-int4` @
    // 3b93f9053b530488405ae9fca51d4900d6ce21f0, whose root `model_type` is
    // `flint` (`architectures: ["FlintForCausalLM"]`). The checkpoint ships
    // no modeling code, so the layer flow is cross-checked against the open
    // llama.cpp port instead (`docs/FLINT_PHASE0.md`). No `_text` row: the
    // config is flat, with no `text_config` wrapper to carry one.
    ("flint", ModelFamily::Flint),
    // Mistral 5 (NemoChonk). Read off
    // `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, whose root
    // and `text_config` both say `mistral_large5`
    // (`MistralLarge5ForConditionalGeneration`). Exact equality keeps the
    // `mistral` row (dense Mistral on the llama flow) apart from this one.
    ("mistral_large5", ModelFamily::MistralLarge5),
    // Nemotron-H MoE. Read off
    // `mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @
    // 4c140920741482913ea9cc9071387fba1395e226 (`NemotronHForCausalLM`, a flat
    // config). The dense Nemotron-H 1 models share the string and are refused
    // by the parser, which reads the layer pattern.
    ("nemotron_h", ModelFamily::NemotronH),
    // `mlx-community/Unlimited-OCR-2-4bit` spells `model_type` `unlimited-ocr`
    // like the row above, and is told apart by its `sparse_attention_config`
    // key. A bare model_type cannot see that key, so the split lives in
    // `config_json_resolution`, which has the whole config. This lookup is by
    // exact equality, so the Deepseek2 row above is the one a bare string gets.
    // Read off `LiquidAI/LFM3-1.7B` @ 40ebe0aa and
    // `LiquidAI/LFM3-1.7B-MLX-4bit` @ d0ca73dc, both `model_type: "lfm3"`
    // with no `text_config` wrapper. NOT `lfm2`: that is a different layer
    // graph (no sliding window, no sandwich norms, no output gate) and stays
    // unregistered.
    ("lfm3", ModelFamily::Lfm3),
    // The VL wrapper's own root string. Read off
    // `LiquidAI/LFM3-VL-2B-MLX-8bit` @ 6990b981e8235d1a41a3aa3c50b3402631659abb,
    // root `model_type` `lfm3_vl` with `text_config.model_type` `lfm3`. The
    // row does not change what resolves (the text_config fallback found the
    // trunk first, which is how every real VL install to date went through),
    // it makes the wrapper explicit instead of a fallback accident, and it
    // closes the open question the vision audit recorded about this string.
    ("lfm3_vl", ModelFamily::Lfm3),
    // The omni wrapper over that same trunk. Read off
    // `LiquidAI/LFM3-Omni-2B-MLX-8bit` @ 5901d16cbc5f1774243db907cd407f825591f743,
    // whose root `model_type` is `lfm3_omni` and whose `text_config.model_type`
    // is `lfm3` (the same 24-layer trunk fields the LFM3-VL-2B rows resolve);
    // the unquantized `LiquidAI/LFM3-Omni-2B` @ c01718a568e53ae936e6b5e1ff5ab2de7d7f388b
    // reports the same pair. Its `vision_config` is the `lfm3_vl_vision` tower
    // byte for byte, so the IMAGE half installs through the existing `lfm3`
    // trunk and `VisionTowerKind::Lfm3Vl` reader. The AUDIO half
    // (`audio_encoder_config`, `depth_config`, and the `audio_tower.` /
    // `audio_projector.` / `depth_decoder.` / `codebook_embedding.` tensors)
    // is LFM3-Audio's and has no path here: the vision reader refuses an
    // audio section that is not the published shape, and the walk drops the
    // audio tensors by name rather than ingesting any of them. Exact
    // equality, like every row above: `lfm3` must never absorb this string
    // or the reverse.
    ("lfm3_omni", ModelFamily::Lfm3),
];

/// GGUF architectures this port recognizes and cannot run.
///
/// Ordered by value to THIS engine rather than by llama.cpp parity: the
/// engine's memory ceiling comes from streaming routed experts, so an MoE
/// architecture reuses the machinery that ceiling is made of while a dense
/// one makes every byte resident (AGENTS.md Gotcha 19). Hence `llama`'s
/// note naming its two halves separately.
const PLANNED_GGUF: &[(&str, PlannedArch)] = &[
    // ROADMAP M5 Phase 0 REWROTE THIS CLAUSE, and the correction is the
    // point: the original named a layer graph, and the binding obstacle is
    // arithmetic that has nothing to do with one. Scout is 16 experts of
    // 77.8 MiB over 48 layers, so its slot cache wants 58.4 GiB at the
    // default 16 slots -- Mixtral's dead end again and worse, because depth
    // multiplies it (AGENTS.md Gotcha 36). It also carries
    // `rope_freqs.weight`, which M4 made a refusal by name. Two independent
    // gates, neither of which a decode flow would fix.
    (
        "llama4",
        PlannedArch {
            needs: "an expert granularity this engine can stream (16 experts of 77.8 MiB \
                    is 58.4 GiB of slot cache at 16 slots), plus RoPE frequency scaling \
                    and its interleaved chunked-attention layer graph",
            witness: "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF/resolve/main/Llama-4-Scout-17B-16E-Instruct-Q2_K.gguf",
        },
    ),
    // Rows below were read off real headers on 2026-11-19 with a ranged fetch
    // (first ~40 MB, tokenizer arrays included). Slot arithmetic is Gotcha 36's
    // header multiplication at the Q4-ish rate, an ESTIMATE until a Phase 0 reads
    // the real expert tensors; none of these has an installed or run witness.
    //
    // 48 layers, 512 experts top-10 at ffn 512 over hidden 2048 (about 1.8 MiB
    // per expert, so streaming fits), `ssm.*` keys of the Gated-DeltaNet hybrid
    // layer family `qwen35moe` already runs, 16 q heads over 2 kv at head_dim
    // 256, rope dim 64, pre-tokenizer `qwen2`. Its OWN string despite the
    // shared layer graph, so it is NOT a `qwen35moe` alias (exact equality).
    // 47 layers (one leading dense), 128 experts top-8 at ffn 1408 over hidden
    // 4096 (about 9.9 MiB per expert), 96 q heads over 8 kv at head_dim 128,
    // rope dim 64 of 128, `expert_gating_func` 2 (sigmoid) with weight norm,
    // one shared expert, `nextn_predict_layers` 1, pre-tokenizer `glm4`.
    (
        "glm4moe",
        PlannedArch {
            needs: "the Llama flow plus a shared expert and a per-layer dense/MoE switch \
                    (block 0 is dense), q/k/v biases, 64-of-128 partial rope, MiniMax's \
                    sigmoid selection-only router bias, block 46 (the NextN layer) \
                    dropped from the layer count, and a cross-engine gate that needs a \
                    machine that holds the 35.6 GiB checkpoint (docs/GLM4MOE_PHASE0.md)",
            witness: "https://huggingface.co/unsloth/GLM-4.5-Air-GGUF/resolve/main/GLM-4.5-Air-UD-TQ1_0.gguf",
        },
    ),
];

/// Every planned GGUF row, for the network probe that re-reads each witness.
pub fn planned_gguf_architectures() -> impl Iterator<Item = (&'static str, PlannedArch)> {
    PLANNED_GGUF.iter().copied()
}

/// Resolve a GGUF `general.architecture` string. `None` means the string is
/// not recognized at all, which is a different message from `Planned`.
pub fn gguf_arch_support(architecture: &str) -> Option<ArchSupport> {
    if let Some((_, family)) = SUPPORTED_GGUF.iter().find(|(k, _)| *k == architecture) {
        return Some(ArchSupport::Supported(*family));
    }
    PLANNED_GGUF
        .iter()
        .find(|(k, _)| *k == architecture)
        .map(|(_, planned)| ArchSupport::Planned(*planned))
}

/// Resolve an HF `config.json -> model_type` string.
///
/// Deliberately carries only the SUPPORTED rows. Its one caller asks "is this
/// config a different family from the parser it was handed", which an unknown
/// string cannot answer either way, so a planned row here would buy nothing.
pub fn hf_family_for_model_type(model_type: &str) -> Option<ModelFamily> {
    SUPPORTED_HF
        .iter()
        .find(|(k, _)| *k == model_type)
        .map(|(_, family)| *family)
}

/// The family an HF `config.json` claims, or `None` when it claims nothing
/// this port recognizes.
///
/// Reads the root `model_type` and then `text_config.model_type`, because the
/// multimodal checkpoints carry both and disagree in suffix only (`gemma4` vs
/// `gemma4_text`). `architectures` is deliberately not consulted: it holds
/// class names (`Gemma4ForConditionalGeneration`), which is a third naming
/// scheme and would need a third table to buy nothing.
pub fn config_json_family(root: &serde_json::Value) -> Option<ModelFamily> {
    config_json_resolution(root).map(|(_, family)| family)
}

/// The recognized `model_type` string and family selected from a config.
fn config_json_resolution(root: &serde_json::Value) -> Option<(&str, ModelFamily)> {
    ["model_type"]
        .iter()
        .filter_map(|k| root.get(k).and_then(|v| v.as_str()))
        .chain(
            root.get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(|v| v.as_str()),
        )
        .find_map(|model_type| {
            hf_family_for_model_type(model_type).map(|family| {
                // Unlimited-OCR-2 (DASH block-sparse attention) shares the
                // `unlimited-ocr` spelling with the checkpoint the DeepSeek-OCR
                // arm recognizes; its `sparse_attention_config` is what
                // separates them, and `parse_unlimited_ocr2_config` still
                // refuses a file that lacks it.
                let family = if model_type == "unlimited-ocr"
                    && root.get("sparse_attention_config").is_some()
                {
                    ModelFamily::UnlimitedOcr2
                } else {
                    family
                };
                (model_type, family)
            })
        })
}

/// Root `model_type`s of VLM wrappers whose TEXT trunk is a family here but
/// whose vision tower is not the one this port runs.
///
/// Recognition only, and kept apart from [`SUPPORTED_HF`] on purpose: the
/// family still resolves through `text_config.model_type`, so a row there
/// would be a second, redundant route to it. What this list buys is the one
/// decision the family cannot make: a `qwen3_5_moe_text` trunk normally comes
/// with the SigLIP tower `classify_for_family` buckets as `VisionTower`, and
/// under these wrappers the `vision_tower.` prefix names a different tower.
///
/// Empty since 2026-11-01. `minicpmv4_7` was its only member (read off
/// `mlx-community/MiniCPM-V-4.7-35B-A3B-mxfp4` @
/// 810419dd09762d63aad6da5b6a418c4af8946e60: a 27-layer MiniCPM SigLIP under
/// `vision_tower.`, plus `vit_merger.` and `merger.`); it left when that tower
/// got its own reader (`VisionTowerKind::MiniCpmV`,
/// `docs/MINICPMV_VISION_PHASE0.md`). The mechanism stays for the next wrapper
/// whose tower this port cannot run.
const FOREIGN_VISION_WRAPPERS: &[&str] = &[];

/// True when `config.json`'s root `model_type` is a wrapper in
/// `FOREIGN_VISION_WRAPPERS`, whose tower must be dropped rather than
/// ingested as this port's own.
pub fn has_foreign_vision_tower(root: &serde_json::Value) -> bool {
    root.get("model_type")
        .and_then(|v| v.as_str())
        .is_some_and(|m| FOREIGN_VISION_WRAPPERS.contains(&m))
}

/// Root `model_type`s whose checkpoint carries a language-model trunk that
/// another model drives, with no LM head of its own.
///
/// Recognition only, and kept OUT of [`SUPPORTED_HF`] on purpose: a row
/// there would let the generic text intake build a chat install from the
/// trunk, which has no head and must never be offered as a chat model. Each
/// owner has its own intake (`fish_drama3`: `crate::fish_drama3`), and the
/// generic intake refuses these by name through
/// [`headless_tts_trunk_owner`].
///
/// - `fish_drama3`: read off `mlx-community/fish-audio-drama-3-4bit`
///   @ cc639e27aba7edb73429d3e3806f471dcd79d316 (`text_config.model_type`
///   `fish_omni_text`, a `QwenGdnMoe` trunk under `backbone.model.`).
const HEADLESS_TTS_TRUNKS: &[(&str, ModelFamily)] = &[("fish_drama3", ModelFamily::QwenGdnMoe)];

/// The root `model_type` when `config.json` names a model in
/// `HEADLESS_TTS_TRUNKS`, for a refusal that names it.
pub fn headless_tts_trunk_owner(root: &serde_json::Value) -> Option<&'static str> {
    let model_type = root.get("model_type").and_then(|v| v.as_str())?;
    HEADLESS_TTS_TRUNKS
        .iter()
        .find(|(owner, _)| *owner == model_type)
        .map(|(owner, _)| *owner)
}

/// The refusal the generic text intake gives a `HEADLESS_TTS_TRUNKS`
/// checkpoint: what it is, and where it installs instead.
pub fn describe_headless_tts_trunk(owner: &str) -> String {
    format!(
        "config.json model_type {owner:?} is a text-to-speech model whose language trunk has \
         no head of its own; it installs through the audio catalog, not as a chat model \
         (docs/FISH_DRAMA3_PHASE0.md)"
    )
}

/// Guards a family-specific `config.json` parser against being handed
/// another family's file.
///
/// Worth having because the failure it prevents is SILENT: every parser here
/// hardcodes `family:` on the way out, so feeding Qwen's config to
/// `parse_gemma4_config` produced a Gemma-labelled `ArchConfig` built from
/// whatever keys happened to match, with no complaint. A config claiming
/// nothing recognizable is ACCEPTED -- an unknown `model_type` is not
/// evidence of the wrong family, and the trimmed fixtures in `tests/` omit
/// the key entirely.
pub fn refuse_foreign_config(
    root: &serde_json::Value,
    expected: ModelFamily,
) -> Result<(), String> {
    match config_json_resolution(root) {
        Some((model_type, found)) if found != expected => Err(format!(
            // QUOTES THE FILE, then names the two families as families.
            //
            // This used to read "model_type says {found.as_str()}", which
            // printed a string no `config.json` contains: `as_str` is the
            // FAMILY WIRE STRING, a frozen on-disk format constant that
            // deliberately does not match anything upstream spells
            // (`ModelFamily::as_str`'s own doc -- `QwenGdnDense` writes
            // `qwen35` for a file that says `qwen3_5`, and `Qwen4Exp` writes
            // `qwen4exp` for one that says `qwen4_exp`). So the message
            // claimed to quote a key and reported something else, sending a
            // reader to grep a config for a token that is not in it.
            "model_type {} resolves to the {} family, not {}",
            model_type,
            found.as_str(),
            expected.as_str()
        )),
        _ => Ok(()),
    }
}

/// One sentence explaining what this port makes of an architecture string,
/// for an error message. Always names the string and, when there is a next
/// step, where it is written down.
pub fn describe_gguf_architecture(architecture: &str) -> String {
    match gguf_arch_support(architecture) {
        Some(ArchSupport::Supported(family)) => {
            format!("GGUF architecture {architecture:?} is {}", family.as_str())
        }
        Some(ArchSupport::Planned(planned)) => format!(
            "GGUF architecture {architecture:?} is recognized but has no complete ingest-and-run path here; \
             it needs {}. Bring-up checklist: docs/NEW_MODEL.md",
            planned.needs
        ),
        None => format!(
            "GGUF architecture {architecture:?} is not in this port's registry \
             (crates/repack/src/arch_registry.rs). Bring-up checklist: docs/NEW_MODEL.md"
        ),
    }
}
