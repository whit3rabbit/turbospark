use model_io::ModelFamily;

use crate::protocol::{PROTOCOL_MAX_CONTEXT, PROTOCOL_MAX_NEW};

/// The KV window and the generation budget the frozen protocol runs a given
/// family at. Both are PER-FAMILY parameters and neither is a knob: see
/// `open_model_runner_with_context` and `run_protocol_case_with_budget`
/// for why each one had to stop being a shared constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolParameters {
    /// The family these came from, so a caller can NAME it in a header
    /// without peeking `manifest.json` a second time. Both numbers below are
    /// meaningless without it.
    pub family: ModelFamily,
    /// KV window the runner is opened at, and the limit the generation loop
    /// enforces. MUST be the same number in both places.
    pub max_context: u32,
    /// New-token budget per case.
    pub max_new: u32,
}

/// The dense `llama` window (`mistral_memory_oracle.rs`'s). `long-synthesis`
/// is 3,444 tokens under Mistral's 32k vocab and `3444 + PROTOCOL_MAX_NEW`
/// does not fit 4,096, so the case does not run at all at the shared window.
const DENSE_LLAMA_MAX_CONTEXT: u32 = 8192;
/// The `gpt-oss` window (`gptoss_memory_oracle.rs`'s). Follows from the
/// budget below: `long-synthesis` is 2,839 tokens under o200k and
/// `2839 + 3072` does not fit 4,096.
/// `qwen4_exp`'s `indexer_budget`, read off its `config.json` and NOT chosen.
/// It is the largest context at which this port's dense attention reproduces
/// the checkpoint's sparse one exactly, because the reference's indexer
/// selects nothing at or below it. See the family's arm below for why a
/// protocol row taken here is not comparable to any other family's.
const QWEN4_EXP_MAX_CONTEXT: u32 = 2048;

const GPTOSS_MAX_CONTEXT: u32 = 8192;
/// The `gpt-oss` budget (`gptoss_memory_oracle.rs`'s). Harmony puts the
/// model's reasoning in an `analysis` channel BEFORE its answer, so the three
/// cases need 818 / 2,153 / 1,108 sampled tokens to reach `<|return|>`.
const GPTOSS_MAX_NEW: u32 = 3072;
/// The `muse_glimmer` window (`museglimmer_memory_oracle.rs`'s). Follows from
/// the budget below: `long-synthesis` is 2,820 tokens once the template's
/// system preamble is counted, and `2820 + 2048` does not fit 4,096.
const MUSE_GLIMMER_MAX_CONTEXT: u32 = 8192;
/// The `muse_glimmer` budget. The model reasons to a `to=self` message before
/// its `to=user` answer, so the three cases need 1,054 / 1,378 / 1,246
/// sampled tokens to reach `<|eot|>` -- the SHORT one already exceeds the
/// shared 1,024.
const MUSE_GLIMMER_MAX_NEW: u32 = 2048;
/// The `spark2_5` window (`spark_memory_oracle.rs`'s), on muse's arithmetic:
/// the think frame the generation prompt forces open means a reasoning budget
/// rides on top of `long-synthesis`, and `2,820 + 2,048` does not fit 4,096.
/// DERIVED rather than measured; see the family's arm below.
const SPARK_MAX_CONTEXT: u32 = 8192;
/// The `spark2_5` budget, muse's margin against an unmeasured reasoning
/// length: the think frame is forced open by the template, so completions can
/// be as long as muse's. UNVERIFIED until an install exists.
const SPARK_MAX_NEW: u32 = 2048;

/// Resolve the protocol's two per-family parameters from the install's own
/// declared family.
///
/// **The match is exhaustive with NO wildcard arm, and that is the guard
/// rather than a style choice.** A `_ =>` here would let a seventh family
/// silently inherit Gemma's window and budget, which is the shape of bug
/// AGENTS.md Gotchas 24, 37 and 39 are all instances of: a default is a
/// claim about what silence means, and a table keyed by X holding a property
/// of Y stays invisible for exactly as long as the mapping is injective.
/// Adding a family should not compile until someone has answered this.
///
/// The two moved rows are the oracles' own numbers, asserted equal by
/// `mistral_memory_oracle.rs` and `gptoss_memory_oracle.rs` so the binary and
/// the oracles cannot drift apart. Read a peak or a tok/s row WITH these two
/// numbers; a row taken at one window says nothing about another (crate
/// Gotchas 11 and 12).
///
/// `const` so the two oracle targets can assert agreement in a `const`
/// block, which fails the BUILD rather than only firing on the rare
/// occasions those `#[ignore]`d targets run with an install present.
pub const fn protocol_parameters(family: ModelFamily) -> ProtocolParameters {
    match family {
        // Provisional reasoning budget; freeze only after real completions.
        ModelFamily::MiniMaxM2 => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `flint`, provisional: its chat template carries a `<think>`
        // reasoning channel, so the shared 1,024-token budget is expected to
        // truncate it (the `muse_glimmer` lesson). Freeze only after real
        // completions are measured on an install.
        ModelFamily::Flint => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `inkling2_loop`, provisional: the chat template carries a
        // reasoning-effort system line and the model reasons before it
        // answers, so the shared 1,024 budget is expected to truncate it (the
        // `muse_glimmer` lesson). No decode flow yet; freeze only after real
        // completions are measured.
        ModelFamily::Inkling2Loop => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `lfm3`: the model reasons in a think block before answering, so the
        // shared 1,024 budget truncates. Measured 2026-10-27 on the MLX 4-bit
        // install: short-explanation ends at 419 tokens and long-synthesis at
        // 580, but medium-review runs past 4,096 (7,490 sampled), so
        // `lfm3_memory_oracle` drives the two that fit, on the qwen3_vl
        // precedent.
        ModelFamily::Lfm3 => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `mistral_large5`, provisional: the template defaults to
        // `reasoning_effort: high` and emits a `[THINK]` block first, so the
        // shared 1,024 budget is expected to truncate it (the `muse_glimmer`
        // lesson). No decode flow yet; freeze only after real completions.
        ModelFamily::MistralLarge5 => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `nemotron_h`: the template opens a think block by default, so the
        // shared 1,024 budget would truncate answers, as on `lfm3`.
        ModelFamily::NemotronH => ProtocolParameters {
            family,
            max_context: 8192,
            max_new: 4096,
        },
        // `ace_flash_loop` writes music tokens and cannot be opened as a chat
        // model, so no protocol run reaches this row.
        ModelFamily::AceFlashLoop => ProtocolParameters {
            family,
            max_context: PROTOCOL_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // The shared protocol, and what every frozen row in
        // `docs/BENCHMARKS.md` was measured at.
        // `qwen3_5` is here on the TOKENIZER's evidence rather than on a
        // measurement, and this comment is the answer the doc above asks
        // for. The window is decided by how many tokens the frozen prose
        // becomes, which belongs to the checkpoint's tokenizer -- and this
        // one declares `vocab_size: 248320`, Qwen 3.6's exactly, under the
        // same ChatML dialect. So the protocol's ~2.8k-token long case fits
        // 4,096 for the same reason it does there, and NOT for the reason
        // it fails on the dense `llama` half below (Mistral's 32k
        // sentencepiece vocab makes the same prose 3,444 tokens).
        // UNVERIFIED until an install exists: the first memory-oracle run
        // is what confirms it, and a `long-synthesis` that stops on
        // maxTokens is what would refute it.
        // Dense `qwen3` shares this row on the SAME tokenizer evidence as
        // `Qwen3Moe`, more literally than any other arm here: both declare
        // `vocab_size: 151936` under the same ChatML dialect, the identical
        // BPE tokenizer rather than merely a similarly-sized one
        // (`docs/QWEN3_PHASE0.md`). UNVERIFIED until an install exists, same
        // as every other row in this arm.
        ModelFamily::Gemma4
        // `gemma3` rides Gemma 4's row on tokenizer evidence only: both
        // declare a 262,144-entry vocab. UNVERIFIED until an install runs it.
        | ModelFamily::Gemma3
        // `gemma2` rides the same Gemma row (tokenizer evidence only: 256,000
        // entries against 262,144). UNVERIFIED until a quality row exists.
        | ModelFamily::Gemma2
        | ModelFamily::QwenGdnMoe
        | ModelFamily::QwenGdnDense
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen3Dense
        | ModelFamily::DeepseekV4Flash
        // `qwen3_vl` shares this row on the SAME tokenizer evidence dense
        // `qwen3` does: Qwen3-VL ships the Qwen3 BPE tokenizer, padded to
        // the same 151,936, under the same ChatML dialect. UNVERIFIED until
        // an install exists, like every row in this arm.
        | ModelFamily::Qwen3Vl => ProtocolParameters {
            family,
            max_context: PROTOCOL_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // Provisional dense Qwen2/Qwen2.5 parameters. The real artifact
        // gate has not frozen a benchmark row yet, but an exhaustive arm is
        // required so this family cannot silently inherit a neighbour's
        // workload when the benchmark harness is pointed at it.
        ModelFamily::Qwen2Dense => ProtocolParameters {
            family,
            max_context: DENSE_LLAMA_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // `deepseek2`, provisional like the row above. The window rides the
        // compressed KV cache: 1,152 bytes per token per layer over 27
        // layers is 243 MiB at 8,192 (`docs/DEEPSEEK2_PHASE0.md`), so the
        // dense-llama window costs an MLA family a quarter of what it costs
        // a full-cache one. The budget stays at the shared 1,024:
        // V2-Lite-Chat answers directly with no reasoning channel, and a
        // `maxTokens` stop on the frozen prose is what would say otherwise.
        // Provisional like `deepseek2`: no frozen row exists. A page prompt is
        // about 1,500 tokens, so the window must clear that plus its answer.
        ModelFamily::UnlimitedOcr2 => ProtocolParameters {
            family,
            max_context: DENSE_LLAMA_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        ModelFamily::Deepseek2 => ProtocolParameters {
            family,
            max_context: DENSE_LLAMA_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // ONE FAMILY, BOTH HALVES OF THE ARCHITECTURE STRING. The window is
        // the dense half's requirement, measured on Mistral-7B-Instruct-v0.3
        // (ROADMAP M4). Mixtral shares that checkpoint's 32k sentencepiece
        // tokenizer, so the same window is right for it by the same
        // arithmetic -- not measured there, and it will not be: Mixtral
        // cannot stream on this engine at any useful slot count and runs the
        // protocol at 0.16 tok/s (AGENTS.md Gotcha 36).
        ModelFamily::Llama => ProtocolParameters {
            family,
            max_context: DENSE_LLAMA_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // **THIS ROW PINS THE WINDOW ITS FROZEN ROWS WERE MEASURED AT, and
        // the constraint that chose it no longer exists.** Until 2026-09-05
        // `RealForwardRunner::open` refused this family above
        // `indexer_budget` (the reference's selector returns early at
        // `kv_len <= indexer_budget`, so at or below 2,048 attention is
        // exactly plain causal and running there was EXACT while above it
        // would have been dense where the checkpoint was trained sparse).
        // The QSA indexer is wired now (`families/qwen4/attn.rs`) and the
        // family opens at any window, but the memory oracle's and quality
        // gate's frozen rows were measured HERE, so moving this to
        // `PROTOCOL_MAX_CONTEXT` is a re-freeze of every one of them
        // (`docs/BENCHMARKS.md`), taken as its own decision.
        //
        // While it stays, `long-synthesis` (~2.8k tokens under this family's
        // 248,320-entry ChatML vocab, Qwen 3.6's exactly) DOES NOT FIT: a
        // protocol run covers the two short cases and stops, so its rows are
        // NOT comparable to any other family's. Do not paste a number
        // measured under this row beside one measured under that.
        ModelFamily::Qwen4Exp => ProtocolParameters {
            family,
            max_context: QWEN4_EXP_MAX_CONTEXT,
            max_new: PROTOCOL_MAX_NEW,
        },
        // THE SECOND FAMILY THAT MOVES BOTH, and it moves them for gpt-oss's
        // reason: it REASONS BEFORE ANSWERING. `muse_glimmer`'s system
        // preamble carries `Reasoning strength: high.` and the model emits a
        // `to=self` message before its `to=user` one, so the shared 1,024
        // budget truncates the SHORT case, never mind the long one.
        //
        // **AN EARLIER DRAFT OF THIS FILE PUT THIS FAMILY IN THE SHARED
        // GROUP, and the mistake is worth keeping written down.** The prompt
        // side was measured properly -- the three frozen prompts encode to
        // 46 / 408 / 2,764 tokens under this checkpoint's own
        // `tokenizer.json`, so `2764 + 1024` fits 4,096 -- and the OUTPUT
        // side was assumed, in a comment that said "the model emits no
        // reasoning channel, so the shared 1,024 budget stands". Measuring
        // the prompt and assuming the completion is exactly the shape of
        // AGENTS.md Gotchas 37 to 39: half the question answered from the
        // file and half from expectation.
        //
        // Measured end to end at 8,192 / 3,072, greedy, on the real install
        // (2026-08-15), all three stopping endOfTurn:
        //   short-explanation   102 prompt + 1,054 new = 1,156
        //   medium-review       464 prompt + 1,378 new = 1,842
        //   long-synthesis    2,820 prompt + 1,246 new = 4,066
        // Note the prompts are LONGER than the raw prose tokenizes to (102
        // against 46) because the rendered template adds ~56 tokens of
        // system preamble, which is the other half of what a raw
        // tokenization misses.
        //
        // 2,048 is 1.49x the largest observed completion, the same margin
        // gpt-oss's 3,072 takes over its 2,153. The WINDOW has to be 8,192
        // because `2,820 + 2,048` does not fit 4,096 -- and note the largest
        // total observed (4,066) fits 4,096 with 30 tokens to spare, which
        // is exactly the kind of margin that turns a frozen row red on a
        // checkpoint revision.
        ModelFamily::MuseGlimmer => ProtocolParameters {
            family,
            max_context: MUSE_GLIMMER_MAX_CONTEXT,
            max_new: MUSE_GLIMMER_MAX_NEW,
        },
        // The only family that moves BOTH.
        ModelFamily::GptOss => ProtocolParameters {
            family,
            max_context: GPTOSS_MAX_CONTEXT,
            max_new: GPTOSS_MAX_NEW,
        },
        // DERIVED, NOT MEASURED, and the first real run is what confirms it --
        // the same standing caveat the dense `qwen3_5` row carries, written
        // here so it cannot be forgotten. Spark-X2.5 REASONS BEFORE ANSWERING
        // (the generation prompt forces the think frame open, exactly muse's
        // reason for moving both), so the shared 1,024 budget is presumed to
        // truncate its thinking; and while the 131,072-entry BPE tokenizes
        // the frozen prose near Qwen's counts, the rendered template adds its
        // own preamble, so the window takes muse's arithmetic
        // (`long-synthesis` plus a reasoning budget does not fit 4,096)
        // rather than the shared row's. A `long-synthesis` that stops on
        // maxTokens, or an oracle run at a different pair, is what would move
        // this row -- re-freeze deliberately, never by inheritance.
        ModelFamily::Spark25 => ProtocolParameters {
            family,
            max_context: SPARK_MAX_CONTEXT,
            max_new: SPARK_MAX_NEW,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The families whose published rows were measured at the shared
    /// protocol. If one of these ever moves, every number in
    /// `docs/BENCHMARKS.md` for that family is at a different workload.
    #[test]
    fn four_families_run_the_shared_protocol_parameters() {
        for family in [
            ModelFamily::Gemma4,
            ModelFamily::QwenGdnMoe,
            ModelFamily::Qwen3Moe,
            ModelFamily::DeepseekV4Flash,
        ] {
            let params = protocol_parameters(family);
            assert_eq!(
                params.max_context,
                PROTOCOL_MAX_CONTEXT,
                "{} is measured at the shared window; moving it invalidates its frozen rows",
                family.as_str()
            );
            assert_eq!(
                params.max_new,
                PROTOCOL_MAX_NEW,
                "{} is measured at the shared budget; moving it invalidates its frozen rows",
                family.as_str()
            );
        }
    }

    /// The dense `llama` window, which `mistral_memory_oracle.rs` freezes a
    /// 1,300 MiB ceiling against.
    #[test]
    fn the_llama_family_runs_at_the_dense_window() {
        let params = protocol_parameters(ModelFamily::Llama);
        assert_eq!(params.max_context, 8192, "mistral_memory_oracle.rs's row");
        assert_eq!(params.max_new, PROTOCOL_MAX_NEW);
        assert!(
            params.max_context > PROTOCOL_MAX_CONTEXT,
            "the point of the row is that `long-synthesis` does not fit 4,096 \
             under a 32k-vocab tokenizer"
        );
    }

    #[test]
    fn qwen2_uses_provisional_dense_protocol_parameters() {
        let params = protocol_parameters(ModelFamily::Qwen2Dense);
        assert_eq!(params.max_context, 8192);
        assert_eq!(params.max_new, PROTOCOL_MAX_NEW);
    }

    /// The one family that moves BOTH parameters, which
    /// `gptoss_memory_oracle.rs` freezes a 5,700 MiB ceiling against.
    #[test]
    fn the_gptoss_family_moves_both_parameters() {
        let params = protocol_parameters(ModelFamily::GptOss);
        assert_eq!(params.max_context, 8192, "gptoss_memory_oracle.rs's row");
        assert_eq!(params.max_new, 3072, "gptoss_memory_oracle.rs's row");
        assert!(
            params.max_new > PROTOCOL_MAX_NEW,
            "Harmony's reasoning channel needs 2,153 sampled tokens on \
             `medium-review`; at the shared budget two of three cases stop on \
             maxTokens"
        );
    }
}
