//! Tokenizer wrapper and chat-dialect resolution. Ported from the loading
//! and special-token-resolution parts of `Tokenization/Tokenizer.swift`.
//!
//! The dialect resolved here decides SPECIAL TOKEN IDS and the stop set. It
//! does NOT decide chat framing: that is a property of the checkpoint, which
//! ships its own Jinja template (loaded below, in either of HF's two
//! conventions) and is preferred by `MfTokenizer::apply_chat_template`. See
//! `chat_template` for why the two came apart.

mod config;
mod minimax;
mod resolve;
mod resolvers;

use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use tokenizers::{ModelWrapper, Tokenizer};

use self::config::{EosTokenIds, GenerationConfig, TokenizerConfig, MAX_EOS_TOKEN_IDS};
pub(crate) use self::resolve::{
    DEEPSEEK_BOS_MARK, DEEPSEEK_EOS_MARK, GLM_SOP_MARK, HARMONY_END_MARK, HARMONY_MESSAGE_MARK,
    HARMONY_START_MARK, KIMI_IM_ASSISTANT_MARK, KIMI_IM_END_MARK, KIMI_IM_MIDDLE_MARK,
    KIMI_IM_USER_MARK, MISTRAL_ARGS_MARK, MUSE_EOT_MARK, MUSE_MESSAGE_MARK, MUSE_START_MARK,
    SPARK_BOS_MARK, SPARK_BOT_MARK, SPARK_EOS_MARK, SPARK_USER_MARK,
};
use crate::error::TokenizerError;
use crate::token_bound::TokenBound;

const MAX_GENERATION_CONFIG_BYTES: u64 = 1 << 20;
/// Bound for the other checkpoint sidecars (`tokenizer_config.json`, both
/// chat-template files). They come from an untrusted model directory and are
/// read whole, so an unbounded read lets a hostile checkpoint exhaust memory.
/// Higher than the generation-config cap because real `tokenizer_config.json`
/// files with a large `added_tokens_decoder` exceed 1 MiB (about 1.2 MB is the
/// largest known); installed templates are under 20 KB.
const MAX_SIDECAR_BYTES: u64 = 16 << 20;

/// Read at most `cap` bytes of `path`; `None` if absent, unreadable, or over
/// the cap, so an oversized sidecar is treated as if it were not shipped.
/// The `take` bound covers a file that grows after the metadata check.
fn read_capped(path: &Path, cap: u64) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    if file.metadata().ok()?.len() > cap {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(cap + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > cap {
        return None;
    }
    Some(bytes)
}

fn read_sidecar_string(path: &Path) -> Option<String> {
    String::from_utf8(read_capped(path, MAX_SIDECAR_BYTES)?).ok()
}

/// The template out of an HF `chat_template.json`: a bare string under
/// `chat_template`, or the list-of-named-templates form (`default` if present,
/// else the first).
fn read_chat_template_json(path: &Path) -> Option<String> {
    let value: serde_json::Value =
        serde_json::from_slice(&read_capped(path, MAX_SIDECAR_BYTES)?).ok()?;
    match value.get("chat_template")? {
        serde_json::Value::String(template) => Some(template.clone()),
        serde_json::Value::Array(named) => {
            let pick = named
                .iter()
                .find(|t| t.get("name").and_then(|n| n.as_str()) == Some("default"))
                .or_else(|| named.first())?;
            pick.get("template")?.as_str().map(str::to_string)
        }
        _ => None,
    }
}

fn read_generation_config(path: &Path) -> Option<GenerationConfig> {
    let config: GenerationConfig =
        serde_json::from_slice(&read_capped(path, MAX_GENERATION_CONFIG_BYTES)?).ok()?;
    // Dropping the stop list changes generation, so say so once at load
    // rather than letting it pass silently.
    if let Some(EosTokenIds::TooMany(count)) = config.eos_token_id {
        eprintln!(
            "warning: {} declares {count} eos_token_id entries, over the cap of \
             {MAX_EOS_TOKEN_IDS}; ignoring its EOS list",
            path.display()
        );
    }
    Some(config)
}

/// Chat framing dialect, resolved from the loaded tokenizer's special
/// tokens. `Deepseek` is detected by the presence of the `<|User|>` special
/// token (DeepSeek-V4), `ChatMl` by `<|im_end|>` (Qwen-style ChatML);
/// everything else uses the Gemma 4 contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDialect {
    Gemma,
    /// Gemma 3's frame: `<start_of_turn>user\ncontent<end_of_turn>\n`, with
    /// the assistant turn named `model`. **NOT [`ChatDialect::Gemma`]**: that
    /// is Gemma 4's `<|turn>`/`<turn|>` table, and a Gemma 3 table has none of
    /// those tokens, so the old fallback failed to load it. Tested by
    /// `<start_of_turn>` and `<end_of_turn>` together. No tool or channel
    /// markup exists in the table (every such id is [`NO_SUCH_TOKEN_ID`]) and
    /// there is no fallback renderer: the checkpoint ships its template.
    Gemma3,
    /// Microsoft Phi-3 / Phi-3.5 / Phi-4-mini:
    /// `<|user|>\ncontent<|end|>\n<|assistant|>\n`, a turn closed by `<|end|>`
    /// (id 32007 on Phi-3.5), with `<|endoftext|>` as eos. **`<|end|>` IS A
    /// STOP HERE and is deliberately not one for Harmony**, whose `<|end|>`
    /// closes a channel message inside one generation. Without this dialect a
    /// Phi table (which carries `<s>` and `</s>`) landed on Mistral, whose stop
    /// set is `</s>` alone, and the model ran on past its own turn end into an
    /// invented next user prompt. Shares `<|user|>`, `<|assistant|>` and
    /// `<|system|>` with GLM, so it is probed AFTER GLM (which requires
    /// `<|observation|>`), Flint, Harmony and Kimi. No tool or channel markup
    /// exists in the table and there is no fallback renderer: the checkpoint
    /// ships its template.
    Phi3,
    ChatMl,
    Deepseek,
    /// Mistral / Mixtral: `[INST] user [/INST] assistant</s>`, framed in
    /// PLAIN TEXT rather than special tokens (ROADMAP Phase M2). The only
    /// special tokens the probe and resolver require are `<s>` and `</s>`.
    ///
    /// The Tekken-era tables (Mistral 5, `NemoChonk-Nano-95B-A7B`) resolve
    /// here too: same `<s>`/`</s>` frame and stop, with `[INST]`,
    /// `[SYSTEM_PROMPT]` and `[MODEL_SETTINGS]` as special tokens that only
    /// the checkpoint's template writes. What they add is read OPTIONALLY so
    /// the old tables keep resolving: a `[THINK]`/`[/THINK]` reasoning pair
    /// (`think_start_id`/`think_end_id`) and the per-call tool format
    /// `[TOOL_CALLS]name[ARGS]{json}` beside the old JSON-array body.
    Mistral,
    /// `gpt-oss`'s Harmony format (ROADMAP M5):
    /// `<|start|>role<|message|>content<|end|>`, with an explicit
    /// `<|channel|>` for the analysis / final split.
    ///
    /// **THE RENDERER IS THE CHECKPOINT'S OWN 17 KB TEMPLATE, NOT A CASE IN
    /// `chat_template`.** Harmony carries a system preamble, a reasoning
    /// effort knob and a tool namespace written in TypeScript syntax; a
    /// hand-rolled renderer for it would be a large second implementation of
    /// something the checkpoint already ships, and Gotcha 1 makes the
    /// checkpoint's version win anyway. This variant therefore exists for
    /// what a dialect IS evidence for -- the ids and the STOP SET.
    Harmony,
    /// `muse_glimmer`'s frame:
    /// `<|start|>role<|message|>content<|eot|>`.
    ///
    /// **SHARES `<|start|>` AND `<|message|>` WITH HARMONY AND NOTHING
    /// ELSE**, which is why `detect_dialect` tests Harmony first and why
    /// Harmony's probe requires `<|channel|>`. This family has no channels,
    /// no `<|return|>` and no `<|call|>`; it closes a turn with `<|eot|>` and
    /// a handoff with `<|eom|>`, and frames tool calls as
    /// `<atem:function_calls>` PLAIN TEXT rather than as special tokens.
    ///
    /// Like [`ChatDialect::Harmony`] it has NO fallback renderer: the
    /// checkpoint's own template carries an image/video content macro and
    /// the ATEM tool DSL, so this variant exists for what a dialect IS
    /// evidence for -- the ids and the STOP SET.
    MuseGlimmer,
    /// Meta's Llama-3 family (base and Instruct):
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`,
    /// opened by a literal `<|begin_of_text|>`.
    ///
    /// **SHARES `<|begin_of_text|>` AND `<|end_of_text|>` WITH
    /// [`ChatDialect::MuseGlimmer`] AND NOTHING ELSE**, which is why
    /// `detect_dialect` keys on the header markers instead. No tool-calling
    /// or thinking markup: the base 8B-Instruct table this was built against
    /// carries none, so every such id resolves to [`NO_SUCH_TOKEN_ID`]. A
    /// 3.1-family checkpoint's `<|eom_id|>` / `<|python_tag|>` tool-calling
    /// pair is out of scope here and untested.
    Llama3,
    /// Spark-X2.5 (`XHToken/Spark-X2.5-4B`):
    /// `<｜start▁of▁sentence｜><|User|>...<｜end▁of▁sentence｜>` per turn,
    /// assistant turns opened by `<|Bot|>` with a FORCED-OPEN think block
    /// (the generation prompt ends `<think>` when thinking is on and
    /// `</think>` when it is off), so a turn always begins inside a frame
    /// the template already wrote.
    ///
    /// **THE FULLWIDTH TOKENS ARE DEEPSEEK'S SPELLING, THE HALFWIDTH TURN
    /// MARKERS ARE NOT.** BOS/EOS/pad use the fullwidth-bar DeepSeek forms
    /// (with `start` where DeepSeek writes `begin`), but the turn markers
    /// are plain ASCII `<|User|>` / `<|Bot|>` / `<|Tool|>` / `<|System|>`,
    /// and the fullwidth `<｜User｜>` / `<｜Assistant｜>` the DeepSeek
    /// probe keys on are ABSENT from this table -- which is what makes the
    /// two dialects separable and a separate variant rather than a DeepSeek
    /// reskin (`resolve.rs`'s probe comment).
    ///
    /// The checkpoint ships its own template and it is the renderer (same
    /// doctrine as Harmony and Muse Glimmer); this variant exists for the
    /// ids and the STOP SET. Tool calls are framed `<tool_call>` /
    /// `<arg_key>` / `<arg_value>` and are deliberately UNPARSED for now:
    /// every such id resolves to [`NO_SUCH_TOKEN_ID`] and the markup flows
    /// as ordinary content, where a rescue layer can reach it.
    Spark,
    /// MiniMax-M2 checkpoint framing and EOS; native tool parsing is deferred.
    MiniMax,
    /// GLM-4.7-Flash and siblings (`Glm4MoeLiteForCausalLM`, an MLA MoE that
    /// reports the same `deepseek2` GGUF architecture string as Kimi K2):
    /// `[gMASK]<sop>` opens the prompt, turns frame as the special tokens
    /// `<|system|>` / `<|user|>` / `<|assistant|>` / `<|observation|>`, and a
    /// generation prompt ends `<|assistant|>` plus a FORCED think frame
    /// (`<think>` with thinking on, `</think>` with it off), the Spark/Kimi
    /// arrangement.
    ///
    /// Every id here was read off `zai-org/GLM-4.7-Flash`'s `tokenizer.json`
    /// (2026-09-19), not recalled: `<|endoftext|>` 154820, `<|user|>` 154827,
    /// `<|assistant|>` 154828, `<|observation|>` 154829, the think pair 154841
    /// / 154842. `generation_config.json` declares THREE end-of-sequence ids
    /// -- `<|endoftext|>`, `<|user|>` and `<|observation|>` -- because a GLM
    /// turn ends by handing off to the caller, the observation request, or
    /// the next user turn, and all three must stop generation.
    ///
    /// **THE TOOL MARKUP IS ADDED BUT NOT SPECIAL** (`<tool_call>` 154843,
    /// `<arg_key>` 154847, `<arg_value>` 154849 and friends, `special:
    /// false`), so unlike Gemma's or ChatML's brackets it SURVIVES
    /// detokenization as literal text (the same finding the MiniMax entry
    /// records), and the decoder arm is a TEXT-MARKER arm like DeepSeek's
    /// DSML scan, not an id-bracket arm. Tool calls are
    /// `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`
    /// where a string argument's value is RAW text and every other value is
    /// JSON-encoded -- exactly what the checkpoint's own template renders and
    /// parses with `tojson`.
    Glm,
    /// Recursive Flint: turns frame as the special tokens `<|system|>` /
    /// `<|user|>` / `<|assistant|>` / `<|observation|>` / `<|developer|>`,
    /// with NO closing marker on a turn and a generation prompt that is just
    /// `<|assistant|>`. The model ends its own turn by emitting `<|end_of_text|>`
    /// (150001) or the next role marker, so the stop set is
    /// `generation_config.json`'s four ids: `<|end_of_text|>`, `<|user|>`,
    /// `<|observation|>` and `<|developer|>`.
    ///
    /// **SHARES THREE ROLE MARKERS WITH [`ChatDialect::Glm`] AND IS NOT IT.**
    /// GLM spells its end of text `<|endoftext|>` and opens with `<sop>`;
    /// Flint spells it `<|end_of_text|>`, opens with `<|begin_of_text|>` and
    /// writes neither itself. This table resolved as GLM and then died on the
    /// missing `<|endoftext|>` before this variant existed (AGENTS.md Gotcha
    /// 52), so the probe is tested BEFORE GLM and requires exactly what
    /// `resolve_flint` does.
    ///
    /// The think pair and the tool markup (`<think>`, `<tool_call>`,
    /// `<arg_key>`, ...) are added but NOT special, so they survive
    /// detokenization as literal text. The decoder still splits the think
    /// pair by id into the reasoning stream, as GLM's is. No tool parser is
    /// wired: the dialect is `Prompted` and the tool markup flows as content. Like Harmony and GLM it has no fallback renderer; the
    /// checkpoint's own template decides things a hand-rolled one would guess.
    Flint,
    /// Thinking Machines' Inkling 2 (`inkling2_loop`): a message is a role
    /// marker (`<|message_user|>` / `<|message_model|>` / `<|message_system|>`
    /// / `<|message_tool|>`) followed by typed segments, each opened by a
    /// content marker (`<|content_text|>`, `<|content_thinking|>`,
    /// `<|content_invoke_tool_json|>`, ...) and closed by `<|end_message|>`.
    /// A model turn ends with `<|content_model_end_sampling|>` (200006,
    /// `generation_config.json`'s only stop). The template writes no
    /// generation prompt and no BOS: the prompt ends after the last user
    /// segment and the model writes `<|message_model|>` itself.
    ///
    /// Reasoning is the `<|content_thinking|>` segment, so the thought span
    /// is `<|content_thinking|>` up to the next `<|end_message|>`. That close
    /// also ends text segments, where it leaves the channel visible, so the
    /// MiniMax/Flint id arm splits it as is. Tool calls are a JSON segment
    /// with no parser checked against real output: `Prompted`. No fallback
    /// renderer: the template's effort header and segment framing are the
    /// checkpoint's to decide.
    Inkling2,
    /// Moonshot's Kimi K2 line (`KimiK25ForConditionalGeneration` / the
    /// DeepSeek-V3-line MLA MoE behind it): turns frame as the special tokens
    /// `<|im_user|>` / `<|im_assistant|>` / `<|im_system|>` with a Kimi-owned
    /// `<|im_middle|>` ending each role header, and a generation prompt ends
    /// `<|im_assistant|>assistant<|im_middle|>` plus a FORCED think frame,
    /// the Spark/GLM arrangement.
    ///
    /// Every id here was read off `moonshotai/Kimi-K2.5`'s
    /// `tokenizer_config.json` (2026-09-19), not recalled: `[EOS]` 163585,
    /// `<|im_end|>` 163586, `<|im_assistant|>` 163588, `<|im_middle|>`
    /// 163601, the think pair 163606 / 163607. `<|im_end|>` is SPECIAL and
    /// ends every rendered turn, which is why this variant's probe must be
    /// tested BEFORE the ChatML arm -- a Kimi table carries `<|im_end|>` and
    /// would otherwise be probed as ChatML and fail to load.
    ///
    /// **THE ENTIRE K2 LINE IS TIKTOKEN-ONLY**: every Moonshot K2 checkpoint
    /// ships `tiktoken.model` and no `tokenizer.json` at all, so the table
    /// this dialect resolves from is the added-token list of
    /// `tokenizer_config.json`, and no K2 install is loadable by this engine
    /// today (the fixture that tests it carries the real added tokens and a
    /// disclosed synthetic BPE body). The tool markup
    /// (`<|tool_calls_section_begin|>` 163595 through `<|tool_call_end|>`
    /// 163599) is ADDED BUT NOT SPECIAL like GLM's, so the decoder arm is a
    /// TEXT-MARKER arm: a call is
    /// `<|tool_call_begin|>functions.NAME:IDX<|tool_call_argument_begin|>{json}<|tool_call_end|>`
    /// inside a `<|tool_calls_section_begin|>` / `<|tool_calls_section_end|>`
    /// wrapper, and the NAME lives inside the id string, Moonshot's own
    /// `functions.NAME:IDX` convention.
    Kimi,
    /// DeepSeek V2-line checkpoints whose tables predate the reasoning
    /// channel (`DeepSeek-V2-Lite` / `-Chat` and siblings): the same
    /// fullwidth `<｜User｜>` / `<｜Assistant｜>` marks and BOS/EOS the
    /// [`ChatDialect::Deepseek`] probe keys on, but NO `<think>` / `</think>`
    /// pair and a smaller table. That absence is the probe's split: a table
    /// WITH the think pair resolves Deepseek (V3/V4 semantics), one WITHOUT
    /// resolves this, so neither can pass where its own resolver would fail
    /// (AGENTS.md Gotcha 52).
    ///
    /// No renderer, on the Harmony/Muse/Spark doctrine: the checkpoint
    /// ships its template (`User: ... \n\nAssistant: ...` plain text) and
    /// `apply_chat_template` prefers it. This variant exists for the ids
    /// and the STOP SET (EOS only; no tool or reasoning markup, so every
    /// structured id is [`NO_SUCH_TOKEN_ID`] and the decoder passes plain
    /// content through).
    DeepseekV2,
}

/// Whether a dialect's own markup carries tool calls that this engine PARSES.
///
/// See [`ChatDialect::tool_call_support`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallSupport {
    /// [`crate::StructuredAssistantDecoder`] can emit
    /// `StructuredAssistantEvent::ToolCall` on this dialect.
    Native,
    /// It cannot. The model may still be PROMPTED into emitting a call as
    /// ordinary prose, which a caller's own parser or a guardrail rescue can
    /// recover -- but nothing in this engine's framing will hand one over.
    Prompted,
}

/// Sentinel for token roles a dialect frames as plain text rather than a
/// single special token (DeepSeek's tool markers). Never a valid token ID.
pub const NO_SUCH_TOKEN_ID: i32 = -1;

impl ChatDialect {
    /// Does this dialect's own markup carry tool calls this engine parses?
    ///
    /// **THE INVARIANT: this answers `Native` for exactly the dialects whose
    /// arm of [`crate::StructuredAssistantDecoder::consume`] can construct a
    /// `StructuredAssistantEvent::ToolCall`, and `Prompted` for the rest.**
    /// It is a MATCH with no default arm, so a new dialect cannot inherit a
    /// neighbour's answer (root Gotcha 37's shape: a table keyed by X holding
    /// a property of Y stays right for exactly as long as the mapping happens
    /// to be injective).
    ///
    /// The two are separate matches because they cannot be merged -- Muse
    /// Glimmer needs its decoder arm for the reasoning split while answering
    /// `Prompted` here -- so the tie is a `debug_assert!` at every site that
    /// builds a `ToolCall`, driven by the decoder's own test suite. Adding a
    /// dialect to one and not the other panics in debug rather than drifting
    /// quietly.
    ///
    /// **`Prompted` IS NOT "TOOLS DO NOT WORK"**, and a caller that reads it
    /// that way will hide the wrong control. `docs/FORGE_GUARDRAILS.md`'s
    /// whole first failure mode is a small model emitting a call in a syntax
    /// its own template never taught it, which is what a `Prompted` dialect
    /// does BY DEFAULT -- so this is the case a rescue helps most, not the
    /// case to refuse.
    pub fn tool_call_support(self) -> ToolCallSupport {
        match self {
            // `tool_call_start_id` / `tool_call_end_id` bracket a call, parsed
            // by the Gemma arm in `structured_decoder/mod.rs`.
            ChatDialect::Gemma => ToolCallSupport::Native,
            // Qwen's `<tool_call>` pair, parsed by `QwenToolCallParser`.
            ChatDialect::ChatMl => ToolCallSupport::Native,
            // `<|DSML|tool_calls>` in plain text, parsed by
            // `DeepseekToolCallParser`.
            ChatDialect::Deepseek => ToolCallSupport::Native,
            // Harmony's channel recipient plus `<|call|>`, parsed by the
            // harmony arm.
            ChatDialect::Harmony => ToolCallSupport::Native,
            // `[TOOL_CALLS]` plus a JSON-array body that runs to end of turn,
            // or (Tekken-era tables) one `[TOOL_CALLS]name[ARGS]{json}` per
            // call, parsed by `MistralToolCallParser` in the decoder.
            // Resolved OPTIONALLY: the earliest Mistral tables carry no such
            // token, and a checkpoint without it keeps this dialect's
            // passthrough behavior -- a call it cannot emit is also a call it
            // cannot parse.
            ChatDialect::Mistral => ToolCallSupport::Native,
            // GLM's `<tool_call>` / `<arg_key>` / `<arg_value>` XML, parsed
            // by `GlmToolCallParser` out of the TEXT stream -- the markup is
            // added-but-not-special, so the arm is a text scan and the
            // bracketing ids stay the sentinel (they exist in the table but
            // nothing reads them; carrying them would claim an id-bracket
            // arm this dialect does not have).
            ChatDialect::Glm => ToolCallSupport::Native,
            // Kimi K2's section/call markers around a
            // `functions.NAME:IDX` + JSON body, parsed by
            // `KimiToolCallParser` out of the TEXT stream for the same
            // added-but-not-special reason.
            ChatDialect::Kimi => ToolCallSupport::Native,
            // No tool markup in either table at all: every tool id resolves to
            // `NO_SUCH_TOKEN_ID` and the decoder's arm is a content-only
            // passthrough.
            ChatDialect::Llama3 => ToolCallSupport::Prompted,
            // Gemma 3 has no tool markup in its table; same answer as Llama-3.
            ChatDialect::Gemma3 => ToolCallSupport::Prompted,
            // Phi-3 has no tool markup in its table either.
            ChatDialect::Phi3 => ToolCallSupport::Prompted,
            // **NOT AN OVERSIGHT, AND NOT THE SAME AS THE TWO ABOVE.** This dialect DOES frame tool calls -- `<atem:function_calls>` on a
            // `to=<tool>` message -- and this engine has NO PARSER for that
            // block (`structured_decoder/muse.rs`'s `parse_header`). The
            // decoder routes it to the REASONING stream on purpose, since
            // unparseable markup is better hidden there than emitted as the
            // reply. So a caller never sees a `ToolCall` here, and a rescue
            // over the reply text will not see the markup either.
            ChatDialect::MuseGlimmer => ToolCallSupport::Prompted,
            // The markup EXISTS (`<tool_call>` / `<arg_key>` / `<arg_value>`,
            // all special tokens in the table) and this engine has NO PARSER
            // for it yet -- a deliberate descope recorded in DEVIATIONS.md.
            // The arm routes the markup as ordinary CONTENT, which is where
            // a rescue layer can parse it, rather than muse's reasoning
            // stream: unlike muse's header/body DSL, Spark's call syntax is
            // self-contained plain text a caller's parser can read.
            ChatDialect::Spark | ChatDialect::MiniMax => ToolCallSupport::Prompted,
            // No tool markup at all: every call id is NO_SUCH_TOKEN_ID and the
            // decoder passes plain content through, where a rescue layer can
            // reach a call the model attempts in prose.
            ChatDialect::DeepseekV2 => ToolCallSupport::Prompted,
            // The `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>`
            // markup EXISTS (plain text, not special) and no parser has been
            // checked against Flint's real output, so it flows as content
            // where a rescue layer can reach it.
            ChatDialect::Flint => ToolCallSupport::Prompted,
            // `<|content_invoke_tool_json|>{"name":..,"args":..}<|end_message|>`,
            // parsed by `structured_decoder/inkling2.rs`.
            ChatDialect::Inkling2 => ToolCallSupport::Native,
        }
    }

    /// Why [`ChatDialect::tool_call_support`] is not `Native`, or `None` when
    /// it is. One wording, so a GUI and a log cannot describe it differently.
    pub fn tool_call_unsupported_reason(self) -> Option<String> {
        match self.tool_call_support() {
            ToolCallSupport::Native => None,
            ToolCallSupport::Prompted => Some(match self {
                ChatDialect::MuseGlimmer => "this checkpoint frames tool calls as an \
                     <atem:function_calls> block, which this engine has no parser for, so \
                     calls are reported as reasoning rather than handed over. A tool call \
                     has to be prompted for and parsed by the caller."
                    .to_string(),
                ChatDialect::MiniMax => "MiniMax native tool-call parsing is not implemented; markup remains reply text for caller-side recovery.".to_string(),
                ChatDialect::Spark => "this checkpoint frames tool calls as <tool_call> / \
                     <arg_key> / <arg_value> markup, which this engine does not parse yet, \
                     so the markup is reported as ordinary content. A tool call has to be \
                     prompted for and recovered from the reply text."
                    .to_string(),
                _ => format!(
                    "the {self:?} dialect defines no tool-call markup, so nothing in this \
                     checkpoint's framing hands a call over. A tool call has to be prompted \
                     for and recovered from the reply text."
                ),
            }),
        }
    }
}

const END_OF_UTTERANCE_MARK: &str = "<end_of_utterance>";
const FAKE_IMAGE_MARK: &str = "<fake_token_around_image>";

/// Tokenizer wrapper combining Hugging Face's `tokenizers` backend with
/// chat dialect detection, special token ID mapping, and Jinja chat templates.
pub struct MfTokenizer {
    pub dialect: ChatDialect,
    pub bos_id: i32,
    pub eos_id: i32,
    pub pad_id: i32,
    pub end_of_turn_id: i32,
    pub tool_call_start_id: i32,
    pub tool_call_end_id: i32,
    pub tool_response_id: i32,
    pub tool_response_end_id: i32,
    /// The one member of this dialect's STOP SET that means "the model is
    /// invoking a tool" rather than "the turn is over", or
    /// [`NO_SUCH_TOKEN_ID`] where the dialect has none.
    ///
    /// Read by `run_raw_completion`'s stop ladder, and by nothing else: it
    /// answers a question about how a generation ENDED, which is separate from
    /// the markup ids the structured decoder reads. Two dialects have one and
    /// they are not the same shape of token -- Gemma's is the tool-RESPONSE
    /// marker it hands over with, Harmony's is `<|call|>` -- which is exactly
    /// why the ladder cannot derive it from `tool_response_id` alone.
    pub tool_call_stop_id: i32,
    pub channel_start_id: i32,
    pub channel_end_id: i32,
    /// The token that ends a channel HEADER and opens its body, and the one
    /// that closes that body. Harmony's frame is a header/body pair rather
    /// than the bracketing token pair `channel_start_id`/`channel_end_id`
    /// describes, so those two cannot express it: `<|channel|>` opens a
    /// header and `<|end|>` closes a whole message, with `<|message|>`
    /// between them. Both are [`NO_SUCH_TOKEN_ID`] for every other dialect
    /// here, whose channels either bracket (Gemma) or are plain text
    /// (DeepSeek). Read by `crate::structured_decoder`"'"s Harmony arm.
    pub message_start_id: i32,
    pub message_end_id: i32,
    pub think_start_id: Option<i32>,
    pub think_end_id: Option<i32>,
    pub stop_token_ids: BTreeSet<i32>,
    pub vocab_size: usize,
    /// BOS actually prepended by `encode(_, add_bos: true)`; `None` for
    /// dialects that never use a BOS prefix (ChatML).
    bos_prefix_id: Option<i32>,
    tokenizer: Tokenizer,
    /// The checkpoint's own chat-template source, from whichever of HF's
    /// two conventions the directory shipped it in. Rendered by
    /// [`crate::jinja_chat_template`] for BOTH tool chat and plain text
    /// chat; `None` means fall back to the per-dialect renderer.
    pub(crate) chat_template_source: Option<String>,
    /// Set by the host for a vision install whose template cannot render a
    /// content-part list ([`Self::set_image_part_marker`]).
    pub(crate) image_part_marker: Option<&'static str>,
    /// Set by the host for a vision install whose template only renders
    /// list-typed content ([`Self::set_string_content_as_parts`]).
    pub(crate) string_content_as_parts: bool,
    /// Special tokens other than [`VISIBLE_PROTOCOL_TOKENS`], filled only
    /// when this vocabulary carries at least one of those. `decode(_, true)`
    /// then drops exactly these and keeps the protocol tokens as text. Empty
    /// for every other checkpoint, which keeps their decode byte-identical.
    hidden_special_ids: BTreeSet<i32>,
    /// Built on the first [`Self::min_token_count`] call: it walks the whole
    /// vocabulary, and only a server asks. `None` inside means no bound holds
    /// for this tokenizer.
    token_bound: OnceLock<Option<TokenBound>>,
}

/// Special tokens that are a model's OUTPUT PROTOCOL rather than framing,
/// so `decode(_, skip_special_tokens = true)` must keep them as text.
///
/// Lumine2 (a Qwen3.5 game-agent fine-tune) writes every reply as
/// `<|thought_start|>..<|thought_end|><|action_start|>dx dy wheel<|action_sep|>
/// keys..<|action_end|>`. All five are flagged special in its tokenizer, so
/// the default skip would hand a client `0 0 0 W` with the slice boundaries
/// gone and nothing left to parse. Its upstream server and mlx-vlm both
/// decode with `skip_special_tokens=False` for this reason. Keyed on the
/// token strings, which no other checkpoint here defines.
pub const VISIBLE_PROTOCOL_TOKENS: [&str; 5] = [
    "<|action_start|>",
    "<|action_end|>",
    "<|action_sep|>",
    "<|thought_start|>",
    "<|thought_end|>",
];

/// Every special token except the protocol ones, or nothing when the
/// vocabulary has none of [`VISIBLE_PROTOCOL_TOKENS`].
fn hidden_special_ids(tokenizer: &Tokenizer) -> BTreeSet<i32> {
    let added = tokenizer.get_added_vocabulary();
    let visible: BTreeSet<u32> = VISIBLE_PROTOCOL_TOKENS
        .iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .filter(|&id| {
            added
                .get_added_tokens_decoder()
                .get(&id)
                .is_some_and(|t| t.special)
        })
        .collect();
    if visible.is_empty() {
        return BTreeSet::new();
    }
    added
        .get_added_tokens_decoder()
        .iter()
        .filter(|(id, t)| t.special && !visible.contains(id))
        .map(|(&id, _)| id as i32)
        .collect()
}

/// Reads a `tokenizer.json` with the BPE word cache off and the file's own
/// truncation and padding cleared.
///
/// Both are training leftovers that change what `encode` returns: a
/// `max_length` (simplescaling/s1.1-32B ships 20000) silently drops the end of
/// a long prompt, generation prompt included, and caps its token count.
///
/// `tokenizers` keeps that cache in a thread local keyed by model instance and
/// never removes a dropped instance's entries, so every model reload left up to
/// 10,000 words (about 3.5 MB) behind on every thread that had encoded. At
/// capacity 0 an instance leaves only an empty map. The ids do not change:
/// the cache only skips repeating the merge of a word.
fn read_tokenizer(path: &Path) -> Result<Tokenizer, tokenizers::Error> {
    let mut tokenizer = Tokenizer::from_file(path)?;
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None)?;
    // The model is reachable only by shared reference, hence the copy.
    let uncached = match tokenizer.get_model() {
        ModelWrapper::BPE(bpe) => {
            let mut bpe = bpe.clone();
            bpe.resize_cache(0);
            Some(bpe)
        }
        // Unigram's cache belongs to the instance and is freed with it.
        _ => None,
    };
    if let Some(bpe) = uncached {
        tokenizer.with_model(bpe);
    }
    Ok(tokenizer)
}

impl MfTokenizer {
    /// Load a `tokenizer.json` (and, if present alongside it,
    /// `tokenizer_config.json` for the Gemma dialect's BOS/EOS token names,
    /// plus `generation_config.json` for the checkpoint's full EOS set)
    /// from a directory.
    pub fn load_from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer = read_tokenizer(&tokenizer_path)
            .map_err(|e| TokenizerError::InvalidChatTemplate(e.to_string()))?;
        let config_path = dir.join("tokenizer_config.json");
        let config: TokenizerConfig = read_sidecar_string(&config_path)
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        // Two conventions, and which one a checkpoint uses is a matter of
        // its converter's vintage rather than of its family: HF moved the
        // template out of `tokenizer_config.json` into a standalone
        // `chat_template.jinja` partway through, and llama.cpp's GGUF
        // converter still writes the older embedded key. Reading only the
        // file made every pre-move checkpoint look template-less and fall
        // through to the dialect renderer, which is how TinyLlama-1.1B-Chat
        // (Zephyr framing) came to be fed Mistral's `[INST]`.
        // HF's precedence is `chat_template.jinja`, then `chat_template.json`,
        // then the config key. The middle one matters for Qwen2.5-VL: its
        // `tokenizer_config.json` keeps the text-only Qwen2.5 template, which
        // concatenates `message.content` as a string and fails on an image
        // part, while `chat_template.json` carries the one that renders
        // `<|vision_start|><|image_pad|><|vision_end|>`.
        let chat_template_source = read_sidecar_string(&dir.join("chat_template.jinja"))
            .or_else(|| read_chat_template_json(&dir.join("chat_template.json")))
            .or_else(|| config.chat_template_source());
        // `generation_config.json` is the authority for the checkpoint's
        // FULL end-of-sequence set: `tokenizer_config.json` only ever
        // carries one `eos_token` string, so a multi-stop checkpoint
        // looks single-stop without this. The real Gemma 4 26B-A4B
        // declares `eos_token_id: [1, 106, 50]` while its
        // tokenizer_config says only `<eos>`.
        let extra_eos = read_generation_config(&dir.join("generation_config.json"))
            .map(|g| g.eos_ids())
            .unwrap_or_default();
        Self::new(tokenizer, &config, chat_template_source, &extra_eos)
    }

    /// Load the `tokenizer.json` of a text encoder (BERT, XLM-RoBERTa) for
    /// counting tokens. Such a table frames no chat, so no dialect is
    /// probed: the Gemma fallback would demand turn tokens it does not
    /// have. Every chat token id is [`NO_SUCH_TOKEN_ID`].
    pub fn load_for_embeddings(dir: &Path) -> Result<Self, TokenizerError> {
        let invalid = |e: tokenizers::Error| TokenizerError::InvalidChatTemplate(e.to_string());
        let tokenizer = read_tokenizer(&dir.join("tokenizer.json")).map_err(invalid)?;
        let none = NO_SUCH_TOKEN_ID;
        let resolved = resolve::Resolved {
            bos_id: none,
            bos_prefix_id: None,
            eos_id: none,
            pad_id: none,
            end_of_turn_id: none,
            tool_call_start_id: none,
            tool_call_end_id: none,
            tool_response_id: none,
            tool_response_end_id: none,
            tool_call_stop_id: none,
            channel_start_id: none,
            channel_end_id: none,
            message_start_id: none,
            message_end_id: none,
            think_start_id: None,
            think_end_id: None,
            stop_token_ids: Default::default(),
            vocab_size: tokenizer.get_vocab_size(true),
        };
        Ok(Self::assemble(
            tokenizer,
            ChatDialect::Gemma,
            resolved,
            None,
        ))
    }

    fn new(
        tokenizer: Tokenizer,
        config: &TokenizerConfig,
        chat_template_source: Option<String>,
        extra_eos: &[i32],
    ) -> Result<Self, TokenizerError> {
        let dialect = resolve::detect_dialect(&tokenizer);
        let mut resolved = resolve::resolve_dialect(dialect, &tokenizer, config)?;
        resolved.stop_token_ids.extend(
            extra_eos
                .iter()
                .copied()
                .filter(|&id| id >= 0 && (id as usize) < resolved.vocab_size),
        );
        // The Idefics3 / SmolVLM turns end with `<end_of_utterance>`, which
        // their upstream PROCESSOR adds as a stop token: no sidecar of
        // theirs lists it as an EOS. Keyed on the template writing it AND the
        // family's own image-padding token being in the table.
        if chat_template_source
            .as_deref()
            .is_some_and(|t| t.contains(END_OF_UTTERANCE_MARK))
            && tokenizer.token_to_id(FAKE_IMAGE_MARK).is_some()
        {
            if let Some(id) = tokenizer.token_to_id(END_OF_UTTERANCE_MARK) {
                resolved.stop_token_ids.insert(id as i32);
            }
        }
        Ok(Self::assemble(
            tokenizer,
            dialect,
            resolved,
            chat_template_source,
        ))
    }

    fn assemble(
        tokenizer: Tokenizer,
        dialect: ChatDialect,
        resolved: resolve::Resolved,
        chat_template_source: Option<String>,
    ) -> Self {
        let hidden_special_ids = hidden_special_ids(&tokenizer);
        Self {
            dialect,
            bos_id: resolved.bos_id,
            bos_prefix_id: resolved.bos_prefix_id,
            eos_id: resolved.eos_id,
            pad_id: resolved.pad_id,
            end_of_turn_id: resolved.end_of_turn_id,
            tool_call_start_id: resolved.tool_call_start_id,
            tool_call_end_id: resolved.tool_call_end_id,
            tool_response_id: resolved.tool_response_id,
            tool_response_end_id: resolved.tool_response_end_id,
            tool_call_stop_id: resolved.tool_call_stop_id,
            channel_start_id: resolved.channel_start_id,
            channel_end_id: resolved.channel_end_id,
            message_start_id: resolved.message_start_id,
            message_end_id: resolved.message_end_id,
            think_start_id: resolved.think_start_id,
            think_end_id: resolved.think_end_id,
            stop_token_ids: resolved.stop_token_ids,
            vocab_size: resolved.vocab_size,
            tokenizer,
            chat_template_source,
            image_part_marker: None,
            string_content_as_parts: false,
            hidden_special_ids,
            token_bound: OnceLock::new(),
        }
    }

    /// Make every multimodal message render as a STRING, each image part
    /// spelled `marker`, for an install whose own template concatenates
    /// `content` (InternVL's `internvl_chat`). Which install needs it is a
    /// property of the vision tower, which this crate cannot see, so the host
    /// sets it once at open and every render path then agrees.
    pub fn set_image_part_marker(&mut self, marker: &'static str) {
        self.image_part_marker = Some(marker);
    }

    /// Hand a plain-string turn to the template as one text part, as the
    /// upstream multimodal processor does. LLaVA 1.6's templates iterate or
    /// index `content` as a list, so a bare string renders as an empty turn.
    /// Set by the host from the vision tower, like
    /// [`Self::set_image_part_marker`].
    pub fn set_string_content_as_parts(&mut self) {
        self.string_content_as_parts = true;
    }

    /// Encode UTF-8 text to token IDs. `add_bos = true` prepends the
    /// dialect's BOS token, when it has one.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let ids = self
            .tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().iter().map(|&id| id as i32).collect::<Vec<_>>())
            .unwrap_or_default();
        match (add_bos, self.bos_prefix_id) {
            (true, Some(bos)) => {
                let mut out = Vec::with_capacity(ids.len() + 1);
                out.push(bos);
                out.extend(ids);
                out
            }
            _ => ids,
        }
    }

    /// Fewest tokens [`Self::encode`] can return for `text`, without encoding
    /// it, so a host can refuse a prompt that cannot fit before paying for the
    /// encode. Never above the real count, usually far below it, and 0 for a
    /// tokenizer whose pipeline can shrink or drop text (see `token_bound`).
    pub fn min_token_count(&self, text: &str) -> usize {
        self.token_bound
            .get_or_init(|| TokenBound::of(&self.tokenizer))
            .as_ref()
            .map_or(0, |bound| bound.min_tokens(text))
    }

    /// Decode token IDs to text. `skip_special_tokens` strips BOS/EOS/turn
    /// markers from the output.
    ///
    /// The tokens in `VISIBLE_PROTOCOL_TOKENS` are kept even when skipping:
    /// every other special token is dropped and the rest decoded verbatim,
    /// which is what skipping means token by token.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        if skip_special_tokens && !self.hidden_special_ids.is_empty() {
            let kept: Vec<u32> = ids
                .iter()
                .filter(|id| !self.hidden_special_ids.contains(id))
                .map(|&id| id as u32)
                .collect();
            return self.tokenizer.decode(&kept, false).unwrap_or_default();
        }
        let ids_u32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tokenizer
            .decode(&ids_u32, skip_special_tokens)
            .unwrap_or_default()
    }

    /// Look up the token ID for a string token, or `None` if not in vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.tokenizer.token_to_id(token).map(|id| id as i32)
    }

    /// Look up the string token representation for a token ID, or `None` if invalid.
    pub fn id_to_token(&self, id: i32) -> Option<String> {
        self.tokenizer.id_to_token(id as u32)
    }
}
