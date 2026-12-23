//! `tslab-worker`: measures one arm once, in its own process, and writes one
//! JSON record. It decides nothing; the orchestrator does.
//!
//! It drives prefill and decode itself rather than through
//! `run_raw_completion*`, because the phase counters are cumulative and the
//! only way to separate a prefill breakdown from a decode breakdown is to
//! snapshot them at the boundary. The prefill walk is the chunked driver's
//! own (`foundation::prefill_chunk_spans` plus `prefill_chunk_with_status`),
//! and decode is greedy for a FIXED number of steps that ignores end-of-turn,
//! so two arms always do the same decode work.
//!
//! Exit codes: 0 measured, 3 the arm was refused or failed cleanly (the
//! reason is in the record), anything else a crash.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use foundation::{prefill_chunk_spans, LogitValue};
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use serde::{Deserialize, Serialize};
use tokenizer::{Message, MfTokenizer, Role};
use turbospark_bench::memory::{task_fault_counters, AppMemorySampler};
use turbospark_bench::protocol::PROTOCOL_CASES;

use crate::phases::{self, CacheClass, PhaseReport};
use crate::provenance::{self, Provenance};
use crate::workload::{Arm, Drafter, PromptSource, Residency, Slots, Speculation, Workload};

pub const EXIT_REFUSED: i32 = 3;

/// Printed to stderr once the warm pass is done and measured work begins.
pub const MEASURING_MARKER: &str = "[tslab-worker] measuring";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Time prefill and decode for every prompt.
    Timing,
    /// Prefill each prompt and store its final-position logits for the
    /// quality gate. Timing is recorded but not quotable.
    Quality,
    /// Prefill each plain prompt, then decode a FIXED token sequence and
    /// write every step's logits (LAB-01). Without `forced_ids` the run's own
    /// greedy ids become the sequence. Never a timing run.
    ForcedDecode,
    /// A speculative run under the runtime's probe (`runtime::spec_probe`):
    /// per round timings and expert reads, and the margin behind every
    /// committed token. Never a timing run.
    SpecProbe,
    /// Sleep between short decodes and time the first step after each gap
    /// (LAB-24): does an idle GPU cost the next token anything?
    IdleGap,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub run_id: String,
    pub model: String,
    pub arm: Arm,
    pub workload: Workload,
    pub mode: Mode,
    /// Where the quality mode writes its f16 logits (one row per prompt), and
    /// where the forced mode writes its trace (`logit_trace`, one row per
    /// decode step per prompt).
    #[serde(default)]
    pub logits_path: Option<PathBuf>,
    /// Forced mode: the token ids to decode, per prompt, from the reference
    /// arm's record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forced_ids: Option<Vec<Vec<i32>>>,
    /// `Mode::SpecProbe` only: accept each proposal with this chance instead
    /// of by the model (LAB-23). The output is wrong by design.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_accept: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptRecord {
    pub source: PromptSource,
    pub prompt_tokens: usize,
    pub prefill_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_end_footprint_bytes: Option<u64>,
    pub decode_tokens: usize,
    pub decode_s: f64,
    /// SHA-256 over the generated token ids (little-endian i32).
    pub decode_digest: String,
    /// SHA-256 over the final prefill logits' f16 bits.
    pub prefill_logits_digest: String,
    pub prefill_phases: PhaseReport,
    pub decode_phases: Option<PhaseReport>,
    pub cache_class: CacheClass,
    /// The generated (or forced) ids and their decoded text, for plain
    /// prompts. Token ids always come from this install's tokenizer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ids: Option<Vec<i32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_text: Option<String>,
    /// Dispatches and command buffers per window, under
    /// `TURBOSPARK_LAUNCH_COUNT=1` (LAB-26). Such a run is not a timing run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launches: Option<serde_json::Value>,
    /// `Mode::SpecProbe`'s rounds and margins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_probe: Option<serde_json::Value>,
    /// Quality mode: the token that follows each recorded prefill position
    /// (one per row of the `.positions` trace).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_targets: Option<Vec<i32>>,
    /// Per turn, for a chat prompt. The fields above then total the chat
    /// (`prompt_tokens` counting only the tokens prefilled, not the reused
    /// ones), and `decode_digest` covers every turn's tokens in order.
    #[serde(default)]
    pub turns: Option<Vec<TurnRecord>>,
}

/// One turn of a chat prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    pub prompt_tokens: usize,
    /// Leading prompt tokens the runtime continued from instead of
    /// prefilling (`RawDecodeResult::reused_prefix_tokens`).
    pub reused_tokens: usize,
    /// From the generation call to the first token's callback.
    pub ttft_s: f64,
    pub prefill_s: f64,
    pub decode_tokens: usize,
    pub decode_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Totals {
    pub prompt_tokens: usize,
    pub prefill_s: f64,
    pub prefill_tok_s: f64,
    pub decode_tokens: usize,
    pub decode_s: f64,
    pub decode_tok_s: Option<f64>,
    /// Mean time to first token over every chat turn after the first
    /// (`Metric::FollowupTtftS`). `None` without a chat follow-up.
    #[serde(default)]
    pub followup_ttft_s: Option<f64>,
    /// Modeled joules over the measured prefills and decodes (IOReport,
    /// whole machine, `energy::ENERGY_MODEL`). `None` without a meter, or
    /// when a reading failed; chat and speculative prompts meter one
    /// combined window into `run_j` only.
    #[serde(default)]
    pub prefill_j: Option<f64>,
    #[serde(default)]
    pub decode_j: Option<f64>,
    #[serde(default)]
    pub run_j: Option<f64>,
    #[serde(default)]
    pub j_per_prefill_token: Option<f64>,
    #[serde(default)]
    pub j_per_decode_token: Option<f64>,
    /// `cpu`, `gpu`, `ane`, `dram`, `other` over every metered window.
    #[serde(default)]
    pub energy_by_block: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub energy_model: Option<String>,
}

/// The worker's energy bookkeeping: one meter, three windows.
struct EnergyLog {
    meter: Option<crate::energy::EnergyMeter>,
    prefill_j: f64,
    decode_j: f64,
    run_j: f64,
    /// Tokens of the plain prompts behind `prefill_j` and `decode_j`.
    plain_prompt_tokens: usize,
    plain_decode_tokens: usize,
    by_block: BTreeMap<String, f64>,
    /// A reading or a delta failed: every energy field reads `None`.
    broken: bool,
}

impl EnergyLog {
    fn open() -> Self {
        let meter = match crate::energy::EnergyMeter::open() {
            Ok(m) => Some(m),
            Err(reason) => {
                eprintln!("[tslab-worker] no energy meter: {reason}");
                None
            }
        };
        Self {
            meter,
            prefill_j: 0.0,
            decode_j: 0.0,
            run_j: 0.0,
            plain_prompt_tokens: 0,
            plain_decode_tokens: 0,
            by_block: BTreeMap::new(),
            broken: false,
        }
    }

    fn mark(&mut self) -> Option<crate::energy::EnergyReading> {
        let r = self.meter.as_ref().and_then(|m| m.read().ok());
        if self.meter.is_some() && r.is_none() {
            self.broken = true;
        }
        r
    }

    /// Adds `to - from` to `window` (`prefill`, `decode` or `run`).
    fn account(
        &mut self,
        window: &str,
        from: &Option<crate::energy::EnergyReading>,
        to: &Option<crate::energy::EnergyReading>,
    ) {
        if self.meter.is_none() {
            return;
        }
        let Some(d) = from
            .as_ref()
            .zip(to.as_ref())
            .and_then(|(a, b)| crate::energy::delta(a, b))
        else {
            self.broken = true;
            return;
        };
        match window {
            "prefill" => self.prefill_j += d.total_j,
            "decode" => self.decode_j += d.total_j,
            _ => self.run_j += d.total_j,
        }
        for (k, v) in d.by_block {
            *self.by_block.entry(k).or_default() += v;
        }
    }

    fn fill(self, totals: &mut Totals, saw_plain_prompts: bool) {
        if self.meter.is_none() || self.broken {
            return;
        }
        if saw_plain_prompts {
            totals.prefill_j = Some(self.prefill_j);
            totals.decode_j = Some(self.decode_j);
            // Only plain prompts fill the prefill and decode windows (chat and
            // speculative prompts land in `run`), so divide by their tokens,
            // not by `totals`, which counts every prompt kind.
            totals.j_per_prefill_token =
                Some(self.prefill_j / self.plain_prompt_tokens.max(1) as f64);
            totals.j_per_decode_token = (self.plain_decode_tokens > 0)
                .then(|| self.decode_j / self.plain_decode_tokens as f64);
        }
        totals.run_j = Some(self.run_j + self.prefill_j + self.decode_j);
        totals.energy_by_block = Some(self.by_block);
        totals.energy_model = Some(crate::energy::ENERGY_MODEL.into());
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub arm: String,
    pub mode: Mode,
    /// `ok`, or `refused` with `refusal` set.
    pub status: String,
    pub refusal: Option<String>,
    pub family: Option<String>,
    pub model_dir: Option<String>,
    pub manifest_sha256: Option<String>,
    pub open_s: Option<f64>,
    pub warm_s: Option<f64>,
    pub resolved_slots: Option<usize>,
    pub resolved_residency: Option<String>,
    pub chunked: Option<bool>,
    pub prompts: Vec<PromptRecord>,
    pub totals: Option<Totals>,
    pub peak_footprint_bytes: Option<u64>,
    pub faults: Option<(u64, u64)>,
    /// `TURBOSPARK_DISPATCH_PROFILE=1`'s text report. Present only when that
    /// knob was on, which also makes the run unquotable.
    pub dispatch_profile: Option<String>,
    pub provenance: Provenance,
    /// An audio arm's result (`worker_audio.rs`): run_s, audio_s, rtf,
    /// stages in ms, output_digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    /// Compressor pages and swap growth across the install's open (LAB-15):
    /// a footprint reading beside heavy compression is a false green.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_pressure: Option<serde_json::Value>,
    /// `Mode::IdleGap`'s rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_gap: Option<serde_json::Value>,
}

fn refused(req: &WorkerRequest, reason: String) -> RunRecord {
    RunRecord {
        run_id: req.run_id.clone(),
        arm: req.arm.name.clone(),
        mode: req.mode,
        status: "refused".into(),
        refusal: Some(reason),
        family: None,
        model_dir: None,
        manifest_sha256: None,
        open_s: None,
        warm_s: None,
        resolved_slots: None,
        resolved_residency: None,
        chunked: None,
        prompts: Vec::new(),
        totals: None,
        peak_footprint_bytes: None,
        faults: None,
        dispatch_profile: None,
        provenance: provenance::collect(),
        audio: None,
        open_pressure: None,
        idle_gap: None,
    }
}

/// Render a prompt source to token ids.
pub fn prompt_ids(tokenizer: &MfTokenizer, source: &PromptSource) -> Result<Vec<i32>, String> {
    let templated = |messages: &[Message]| -> Result<Vec<i32>, String> {
        let rendered = tokenizer
            .apply_chat_template(messages)
            .map_err(|e| format!("chat template: {e}"))?;
        // The dialect template renders its own <bos>.
        Ok(tokenizer.encode(&rendered, false))
    };
    match source {
        PromptSource::Protocol(id) => {
            let case = PROTOCOL_CASES
                .iter()
                .find(|c| c.id == id)
                .ok_or_else(|| format!("unknown protocol case {id:?}"))?;
            templated(&[Message::new(Role::User, case.content)])
        }
        PromptSource::MessagesFile(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let rows: Vec<serde_json::Value> =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            templated(&parse_messages(&rows, path)?)
        }
        // The opening turn, which is what the warm pass and the fit check
        // see; the follow-ups are rendered as the chat runs.
        PromptSource::Chat(path) => templated(&ChatFile::load(path, tokenizer)?.opening),
        PromptSource::TextFile(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(tokenizer.encode(&text, false))
        }
        PromptSource::Corpus(_) => Err("corpus prompts are resolved per workload".into()),
    }
}

fn parse_messages(rows: &[serde_json::Value], path: &Path) -> Result<Vec<Message>, String> {
    let mut messages = Vec::new();
    for row in rows {
        let role = match row["role"].as_str() {
            Some("system") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            other => return Err(format!("{}: unsupported role {other:?}", path.display())),
        };
        let content = row["content"]
            .as_str()
            .ok_or_else(|| format!("{}: content must be a string here", path.display()))?;
        messages.push(Message::new(role, content));
    }
    Ok(messages)
}

/// A `chat:` prompt file:
///
/// ```json
/// {"opening": [{"role": "user", "content": "What does it solve?"}],
///  "document": "../../docs/MTP.md", "document_tokens": 6000,
///  "follow_ups": ["Summarize it.", "What would you change?"]}
/// ```
///
/// `opening` is a messages-file conversation. `document`, optional and
/// relative to the chat file, is cut to `document_tokens` (default 6000)
/// tokens and put before the first user message's content, which is how a
/// long chat is built without pasting the text into the file.
#[derive(Debug, Clone)]
pub struct ChatFile {
    pub opening: Vec<Message>,
    pub follow_ups: Vec<String>,
    /// Variants of one last user message (`"edit_variants"`, LAB-20): after
    /// the follow-ups the client edits that message back and forth, A B C C
    /// B A, each time from the same history.
    pub edit_variants: Vec<String>,
    /// Whether the model reasons before it replies, so a reply carries a
    /// `</think>` and the client sends back only what follows it. `false` for a
    /// template with no thinking channel, where the whole reply is the content.
    /// The chat file's `"reasoning"` key; absent means `true`.
    pub reasoning: bool,
}

/// The document the chat file at `path` puts in its first user message.
pub fn chat_document(path: &Path, chat: &serde_json::Value) -> Option<PathBuf> {
    let doc = chat["document"].as_str()?;
    Some(path.parent().unwrap_or(Path::new(".")).join(doc))
}

impl ChatFile {
    pub fn load(path: &Path, tokenizer: &MfTokenizer) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let rows = v["opening"]
            .as_array()
            .ok_or_else(|| format!("{}: \"opening\" must be a message array", path.display()))?;
        let mut opening = parse_messages(rows, path)?;
        let follow_ups = v["follow_ups"]
            .as_array()
            .ok_or_else(|| format!("{}: \"follow_ups\" must be an array", path.display()))?
            .iter()
            .map(|f| {
                f.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{}: a follow-up must be a string", path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(doc_path) = chat_document(path, &v) {
            let cap = v["document_tokens"].as_u64().unwrap_or(6000) as usize;
            let doc_text = std::fs::read_to_string(&doc_path)
                .map_err(|e| format!("{}: {e}", doc_path.display()))?;
            let ids = tokenizer.encode(&doc_text, false);
            let cut = tokenizer.decode(&ids[..ids.len().min(cap)], false);
            let first = opening
                .iter_mut()
                .find(|m| m.role == Role::User)
                .ok_or_else(|| format!("{}: a document needs a user message", path.display()))?;
            let content = first.content.clone().unwrap_or_default();
            *first = Message::new(Role::User, format!("{cut}\n\n{content}"));
        }
        let reasoning = match v.get("reasoning") {
            None => true,
            Some(r) => r.as_bool().ok_or_else(|| {
                format!("{}: \"reasoning\" must be true or false", path.display())
            })?,
        };
        let edit_variants = match v.get("edit_variants") {
            None => Vec::new(),
            Some(e) => serde_json::from_value::<Vec<String>>(e.clone())
                .ok()
                .filter(|e| e.len() >= 2)
                .ok_or_else(|| {
                    format!(
                        "{}: \"edit_variants\" must be two or more strings",
                        path.display()
                    )
                })?,
        };
        Ok(Self {
            opening,
            follow_ups,
            edit_variants,
            reasoning,
        })
    }
}

/// What the user says on turn `turn` of a chat: `None` for the opening,
/// then each follow-up, then the edit order over the variants (forward then
/// back, so every variant is also returned to).
pub fn chat_turn<'a>(
    follow_ups: &'a [String],
    variants: &'a [String],
    turn: usize,
) -> Option<(&'a str, bool)> {
    if turn == 0 {
        return None;
    }
    if turn <= follow_ups.len() {
        return Some((&follow_ups[turn - 1], false));
    }
    let i = turn - follow_ups.len() - 1;
    let n = variants.len();
    let v = if i < n { i } else { 2 * n - 1 - i };
    Some((&variants[v], true))
}

/// A reply as a client sends it back. With `reasoning` (a thinking template)
/// the client drops the reasoning: whatever follows the last `</think>`, or
/// nothing when the turn ended inside it. Without `reasoning` there is no
/// `</think>` to find and the whole reply is the content; dropping it would
/// send every assistant turn back empty.
pub fn visible_content(text: &str, reasoning: bool) -> String {
    if !reasoning {
        return text.trim().to_string();
    }
    text.rsplit_once("</think>")
        .map(|(_, after)| after.trim().to_string())
        .unwrap_or_default()
}

fn tile_ids_past(base: &[i32], longest: usize) -> Result<Vec<i32>, String> {
    if base.is_empty() {
        return Err("extended corpus produced 0 tokens".into());
    }
    if base.len() > longest {
        return Ok(base.to_vec());
    }
    let mut out = Vec::with_capacity(longest + base.len());
    while out.len() <= longest {
        out.extend_from_slice(base);
    }
    Ok(out)
}

/// Fallback for long-context `corpus:N` prompts (e.g. 262K QSA rungs) that
/// exceed the 12-file `quality_corpus` length: reads every sorted `docs/*.md`
/// file and tiles deterministically only if needed.
fn extended_corpus_ids(
    tokenizer: &MfTokenizer,
    repo_root: &Path,
    longest: usize,
) -> Result<Vec<i32>, String> {
    let docs = repo_root.join("docs");
    let mut files: Vec<_> = std::fs::read_dir(&docs)
        .map_err(|e| format!("{}: {e}", docs.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    let mut text = String::new();
    for f in files {
        text.push_str(&std::fs::read_to_string(f).unwrap_or_default());
        text.push_str("\n\n");
    }
    let ids = tokenizer.encode(&text, false);
    tile_ids_past(&ids, longest)
}

/// Every prompt of a workload as token ids. Corpus prompts are sliced
/// together so the k-th one gets the probes' k-th offset.
pub fn workload_ids(
    tokenizer: &MfTokenizer,
    prompts: &[PromptSource],
) -> Result<Vec<Vec<i32>>, String> {
    let corpus_lengths: Vec<usize> = prompts
        .iter()
        .filter_map(|p| match p {
            PromptSource::Corpus(n) => Some(*n),
            _ => None,
        })
        .collect();
    let mut corpus_slices = if corpus_lengths.is_empty() {
        Vec::new()
    } else {
        let root = provenance::source_root();
        let text = turbospark_bench::quality_corpus::corpus_text(root)?;
        let mut ids = tokenizer.encode(&text, false);
        let longest = corpus_lengths.iter().copied().max().unwrap_or(0);
        if ids.len() <= longest {
            ids = extended_corpus_ids(tokenizer, root, longest)?;
        }
        turbospark_bench::quality_corpus::slices(&ids, &corpus_lengths)?
    }
    .into_iter();
    prompts
        .iter()
        .map(|p| match p {
            PromptSource::Corpus(_) => corpus_slices
                .next()
                .ok_or_else(|| "corpus slice count mismatch".to_string()),
            other => prompt_ids(tokenizer, other),
        })
        .collect()
}

fn f16_bits(logits: &[LogitValue]) -> Vec<u8> {
    logits
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect()
}

fn argmax(logits: &[LogitValue]) -> Result<i32, String> {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, v) in logits.iter().enumerate() {
        let x = v.to_f32();
        if x.is_nan() {
            return Err(format!("NaN logit at vocab index {i}"));
        }
        if x > best.1 {
            best = (i, x);
        }
    }
    Ok(best.0 as i32)
}

/// Prefill `ids` from position 0, chunked when `chunk` is set.
fn prefill(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    chunk: Option<usize>,
    logits: &mut [LogitValue],
    sampler: &mut AppMemorySampler,
) -> Result<(), String> {
    match chunk {
        Some(chunk) => {
            let spans = prefill_chunk_spans(ids.len(), 0, chunk);
            let last = spans.len().saturating_sub(1);
            for (i, span) in spans.iter().enumerate() {
                let tokens = &ids[span.token_offset..span.token_offset + span.token_count];
                runner.prefill_chunk_with_status(tokens, span.start_position, logits, i == last)?;
                if let Some(bytes) = runner.take_prefill_experiment_footprint() {
                    sampler.observe(bytes);
                }
                sampler.sample();
            }
        }
        None => {
            for (pos, &t) in ids.iter().enumerate() {
                if pos + 1 == ids.len() {
                    runner.produce(t, pos, logits)?;
                } else {
                    runner.produce_prefill(t, pos, logits)?;
                }
            }
            sampler.sample();
        }
    }
    Ok(())
}

/// Chunked prefill that asks for the head after EVERY chunk and records the
/// logits at each chunk end but the last (the final row is the quality
/// mode's own). A family whose chunk driver skips the head leaves the buffer
/// as it was filled, and that position is not recorded. Returns the token
/// following each recorded position.
fn prefill_recording(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    chunk: usize,
    logits: &mut [LogitValue],
    sampler: &mut AppMemorySampler,
    out: &mut crate::logit_trace::TraceWriter,
) -> Result<Vec<i32>, String> {
    let spans = prefill_chunk_spans(ids.len(), 0, chunk);
    let mut targets = Vec::new();
    for (i, span) in spans.iter().enumerate() {
        let end = span.token_offset + span.token_count;
        logits.fill(LogitValue::from_f32(f32::NAN));
        runner.prefill_chunk_with_status(
            &ids[span.token_offset..end],
            span.start_position,
            logits,
            true,
        )?;
        sampler.sample();
        if i + 1 < spans.len() && !logits.iter().all(|v| v.to_f32().is_nan()) {
            out.row(&f16_bits(logits))?;
            targets.push(ids[end]);
        }
    }
    Ok(targets)
}

fn greedy_config(max_new: usize) -> Result<runtime::GenerationConfig, String> {
    Ok(runtime::GenerationConfig {
        // Temperature exactly 0: the speculative loop refuses anything else
        // as greedy, and acceptance is exact only there.
        shaping: selection::ShapingConfig::new(0.0, 1, None, 1.0, Some(0))
            .map_err(|e| e.to_string())?,
        max_new_tokens: max_new as u32,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    })
}

/// A chat prompt as a conversation, through the runtime's own loops (the
/// speculative one for a speculative arm, else the chunked or sequential
/// one), greedy, with prefix reuse ON so each follow-up continues from what
/// the runtime can keep. End-of-turn stops a reply, as it would for a client.
/// Returns the turns and every generated id in order.
#[allow(clippy::too_many_arguments)]
fn chat_once(
    runner: &mut RealForwardRunner,
    tokenizer: &MfTokenizer,
    chat: &ChatFile,
    sp: Option<&Speculation>,
    chunk: Option<usize>,
    max_context: u32,
    max_new: usize,
    sampler: &mut AppMemorySampler,
) -> Result<(Vec<TurnRecord>, Vec<i32>), String> {
    let config = greedy_config(max_new)?;
    let vocab = runner.vocab_size();
    runner.reset();
    runner.set_prefix_reuse(true);
    let mut history = chat.opening.clone();
    let mut turns = Vec::new();
    let mut all = Vec::new();
    let outcome = (|| {
        // The history every edit variant is asked from.
        let mut before_edits: Option<Vec<Message>> = None;
        let total = chat.follow_ups.len() + 2 * chat.edit_variants.len();
        for turn in 0..=total {
            if let Some((message, edit)) = chat_turn(&chat.follow_ups, &chat.edit_variants, turn) {
                if edit {
                    history = before_edits.get_or_insert_with(|| history.clone()).clone();
                }
                history.push(Message::new(Role::User, message.to_string()));
            }
            let rendered = tokenizer
                .apply_chat_template(&history)
                .map_err(|e| format!("chat template: {e}"))?;
            let ids = tokenizer.encode(&rendered, false);
            if ids.len() + max_new + 1 > max_context as usize {
                return Err(format!(
                    "chat turn {} is {} tokens; with {max_new} decode steps it does not fit \
                     max_context {max_context}",
                    turn + 1,
                    ids.len()
                ));
            }
            let started = Instant::now();
            let mut first: Option<f64> = None;
            let mut generated = Vec::new();
            let mut text = String::new();
            let progress = |event: runtime::RawDecodeProgress| match event {
                runtime::RawDecodeProgress::Token {
                    id, delta, index, ..
                } => {
                    if first.is_none() {
                        first = Some(started.elapsed().as_secs_f64());
                    }
                    generated.push(id);
                    text.push_str(&delta);
                    if index % 8 == 0 {
                        sampler.sample();
                    }
                }
                runtime::RawDecodeProgress::Tail(t) => text.push_str(&t),
                _ => {}
            };
            let result = match (sp, chunk) {
                (Some(sp), _) if sp.adaptive => runtime::run_raw_completion_speculative_adaptive(
                    runner,
                    tokenizer,
                    &ids,
                    &config,
                    max_context,
                    vocab,
                    sp.block,
                    runtime::AdaptiveDepth::DEFAULT_FLOOR.min(sp.block),
                    progress,
                ),
                (Some(sp), _) => runtime::run_raw_completion_speculative(
                    runner,
                    tokenizer,
                    &ids,
                    &config,
                    max_context,
                    vocab,
                    sp.block,
                    progress,
                ),
                (None, Some(chunk)) => runtime::run_raw_completion_chunked(
                    runner,
                    tokenizer,
                    &ids,
                    &config,
                    max_context,
                    vocab,
                    chunk,
                    progress,
                ),
                (None, None) => runtime::run_raw_completion(
                    runner,
                    tokenizer,
                    &ids,
                    &config,
                    max_context,
                    vocab,
                    progress,
                ),
            }
            .map_err(|e| e.to_string())?;
            turns.push(TurnRecord {
                prompt_tokens: ids.len(),
                reused_tokens: result.reused_prefix_tokens,
                ttft_s: first.ok_or_else(|| format!("chat turn {} produced no token", turn + 1))?,
                prefill_s: result.prefill_seconds,
                decode_tokens: result.new_tokens,
                decode_s: result.decode_seconds,
            });
            all.extend_from_slice(&generated);
            history.push(Message::new(
                Role::Assistant,
                visible_content(&text, chat.reasoning),
            ));
        }
        Ok(())
    })();
    // Leave the runner as every other prompt expects it: no reuse, nothing
    // carried into the next prompt.
    runner.set_prefix_reuse(false);
    runner.reset();
    outcome.map(|()| (turns, all))
}

/// One prompt through the runtime's speculative loop, greedy, at most
/// `max_new` tokens. Returns the result and the generated ids in order.
fn speculative_once(
    runner: &mut RealForwardRunner,
    tokenizer: &MfTokenizer,
    ids: &[i32],
    sp: &Speculation,
    max_context: u32,
    max_new: usize,
    sampler: &mut AppMemorySampler,
) -> Result<(runtime::RawDecodeResult, Vec<i32>), String> {
    let config = greedy_config(max_new)?;
    let vocab = runner.vocab_size();
    let mut generated = Vec::with_capacity(max_new);
    let progress = |event: runtime::RawDecodeProgress| {
        if let runtime::RawDecodeProgress::Token { index, id, .. } = event {
            generated.push(id);
            if index % 8 == 0 {
                sampler.sample();
            }
        }
    };
    let result = if sp.adaptive {
        runtime::run_raw_completion_speculative_adaptive(
            runner,
            tokenizer,
            ids,
            &config,
            max_context,
            vocab,
            sp.block,
            runtime::AdaptiveDepth::DEFAULT_FLOOR.min(sp.block),
            progress,
        )
    } else {
        runtime::run_raw_completion_speculative(
            runner,
            tokenizer,
            ids,
            &config,
            max_context,
            vocab,
            sp.block,
            progress,
        )
    }
    .map_err(|e| e.to_string())?;
    if result.reused_prefix_tokens != 0 {
        return Err(format!(
            "the runtime reused {} prompt tokens from a previous turn; a measured prompt must prefill in full",
            result.reused_prefix_tokens
        ));
    }
    Ok((result, generated))
}

fn open(
    req: &WorkerRequest,
    dir: &Path,
) -> Result<(RealForwardRunner, MfTokenizer, String), String> {
    let arch = repack::peek_manifest_arch(dir)?;
    let family = arch.family.as_str().to_string();
    let tokenizer = MfTokenizer::load_from_dir(dir)
        .map_err(|e| format!("tokenizer from {}: {e}", dir.display()))?;
    let slots = match req.arm.open.slots {
        Slots::Auto => runtime::ExpertCacheSlots::Auto,
        Slots::Fixed(n) => runtime::ExpertCacheSlots::Fixed(n),
    };
    let residency = match req.arm.open.residency {
        Residency::Auto => runtime::ExpertResidency::Auto,
        Residency::Streamed => runtime::ExpertResidency::Streamed,
        Residency::Mapped => runtime::ExpertResidency::Mapped,
        Residency::Resident => runtime::ExpertResidency::Resident,
    };
    let policies = match &req.arm.effective_speculation(&req.workload) {
        None => runtime::DraftPolicies::off(),
        Some(sp) => {
            let asked = match sp.drafter {
                Drafter::Auto => runtime::SpeculativeDrafter::Auto,
                Drafter::Mtp => runtime::SpeculativeDrafter::Mtp,
                Drafter::Dflash => runtime::SpeculativeDrafter::Dflash,
            };
            let choice = runtime::resolve_drafter(asked, dir);
            if let Some(note) = &choice.note {
                return Err(format!("drafter not enabled: {note}"));
            }
            let depth = runtime::Speculation::Block(sp.block as u32);
            runtime::draft_policies(&choice, depth)
        }
    };
    let kv_quant = runtime::kv_quant_from_env()?;
    let mut runner = RealForwardRunner::open_with_residency(
        dir,
        arch,
        req.workload.max_context as usize,
        slots,
        policies,
        runtime::SteeringPolicy::off(),
        1,
        kv_quant,
        residency,
    )
    .map_err(|e| e.to_string())?;
    pin_exact_qwen4_verify_unless_asked(&mut runner);
    Ok((runner, tokenizer, family))
}

/// The qwen4_exp verify takes the matrix-unit pair by default since
/// 2026-12-09 (docs/QWEN4_EXP.md). A lab open that does not set the
/// `qwen4_verify_mma` knob keeps the exact verify it measured before that
/// default, so `~mtp` and replay ledger rows stay comparable across it and
/// the matrix-unit verify is measured only when an arm asks for it. A no-op
/// on every other family.
pub(crate) fn pin_exact_qwen4_verify_unless_asked(runner: &mut RealForwardRunner) {
    if std::env::var_os("TURBOSPARK_QWEN4_VERIFY_MMA").is_none() {
        runner.set_qwen4_verify_mma(false);
    }
}

/// Swap read once a second while the install opens: a spike that is gone by
/// the end still moved pages.
struct PressureWatch {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<(Option<f64>, usize)>>,
}

impl PressureWatch {
    fn start() -> Self {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            let mut peak: Option<f64> = None;
            let mut samples = 0;
            let mut ticks = 0u32;
            while !flag.load(std::sync::atomic::Ordering::Relaxed) {
                if ticks % 10 == 0 {
                    if let Some(used) = crate::host::swap_used_mib() {
                        peak = Some(peak.map_or(used, |p: f64| p.max(used)));
                        samples += 1;
                    }
                }
                ticks += 1;
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            (peak, samples)
        });
        Self {
            stop,
            thread: Some(thread),
        }
    }

    /// The highest swap use seen and how many readings it came from.
    fn finish(mut self) -> (Option<f64>, usize) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.thread
            .take()
            .and_then(|t| t.join().ok())
            .unwrap_or((None, 0))
    }
}

fn probe_json(r: runtime::spec_probe::Record) -> serde_json::Value {
    serde_json::json!({
        "synthetic": r.synthetic,
        "margins": r.margins,
        "rounds": r.rounds.iter().map(|r| serde_json::json!({
            "at_s": r.at_s, "width": r.width, "accepted": r.accepted, "copy": r.copy,
            "verify_ms": r.verify_ms, "expert_requests": r.expert_requests,
            "expert_bytes": r.expert_bytes,
        })).collect::<Vec<_>>(),
    })
}

/// The idle gaps the probe sleeps, seconds.
pub const IDLE_GAPS_S: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
/// Decode steps timed after each gap.
const IDLE_STEPS: usize = 20;

/// The idle-gap arm, from `TURBOSPARK_LAB_IDLE_PRESTEP` (KERN-05 Steps 1a
/// and 1): what runs between the sleep and the timed first step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdlePrestep {
    /// Nothing: the baseline reading.
    None,
    /// One empty dispatch (GPU power or scheduling state).
    Wake,
    /// One read per page of the trunk (paging of the trunk only).
    Touch,
    /// The open-time prewarm, waited on: names every resident buffer, reads
    /// one element of each. Inkling 2 resident installs only.
    Prewarm,
    /// One read per page of the trunk and every resident expert buffer.
    TouchAll,
}

pub const IDLE_PRESTEP_ENV: &str = "TURBOSPARK_LAB_IDLE_PRESTEP";

impl IdlePrestep {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.unwrap_or("none") {
            "" | "none" => Ok(Self::None),
            "wake" => Ok(Self::Wake),
            "touch" => Ok(Self::Touch),
            "prewarm" => Ok(Self::Prewarm),
            "touch-all" => Ok(Self::TouchAll),
            other => Err(format!(
                "{IDLE_PRESTEP_ENV}={other:?}: expected none, wake, touch, prewarm or touch-all"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Wake => "wake",
            Self::Touch => "touch",
            Self::Prewarm => "prewarm",
            Self::TouchAll => "touch-all",
        }
    }

    /// The runner action, `None` for the baseline.
    pub fn action(self) -> Option<runtime::IdleProbeAction> {
        use runtime::IdleProbeAction as A;
        match self {
            Self::None => None,
            Self::Wake => Some(A::Wake),
            Self::Touch => Some(A::TouchWeights),
            Self::Prewarm => Some(A::Prewarm),
            Self::TouchAll => Some(A::TouchAll),
        }
    }
}

/// Keep-warm period, ms (KERN-05 Step 2). Set together with
/// [`IDLE_KEEPWARM_ENV`], or neither.
pub const IDLE_KEEPWARM_MS_ENV: &str = "TURBOSPARK_LAB_IDLE_KEEPWARM_MS";
/// Keep-warm action, one of the prestep names other than `none`.
pub const IDLE_KEEPWARM_ENV: &str = "TURBOSPARK_LAB_IDLE_KEEPWARM";

/// Shortest and longest keep-warm periods the probe accepts. Below 50 ms the
/// action itself dominates the gap; above 5 s no gap in [`IDLE_GAPS_S`]
/// but the last would see more than one.
pub const KEEPWARM_MS_RANGE: std::ops::RangeInclusive<u64> = 50..=5000;

/// Run `action` every `every_ms` during each gap, on the probe thread, so
/// the gap's last stretch of true idle is at most one period long. This
/// tests the mechanism a bounded background keep-warm would rely on, with
/// no thread and no engine change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeepWarm {
    pub every_ms: u64,
    pub action: IdlePrestep,
}

impl KeepWarm {
    pub fn parse(every_ms: Option<&str>, action: Option<&str>) -> Result<Option<Self>, String> {
        let (every_ms, action) = match (every_ms, action) {
            (None, None) => return Ok(None),
            (Some(ms), Some(a)) => (ms, a),
            _ => {
                return Err(format!(
                    "{IDLE_KEEPWARM_MS_ENV} and {IDLE_KEEPWARM_ENV} are set together or not at all"
                ))
            }
        };
        let every_ms: u64 = every_ms
            .parse()
            .ok()
            .filter(|ms| KEEPWARM_MS_RANGE.contains(ms))
            .ok_or_else(|| {
                format!(
                    "{IDLE_KEEPWARM_MS_ENV}={every_ms:?}: expected {}..={} ms",
                    KEEPWARM_MS_RANGE.start(),
                    KEEPWARM_MS_RANGE.end()
                )
            })?;
        let action = IdlePrestep::parse(Some(action))
            .ok()
            .filter(|a| *a != IdlePrestep::None)
            .ok_or_else(|| {
                format!(
                    "{IDLE_KEEPWARM_ENV}={action:?}: expected wake, touch, prewarm or touch-all"
                )
            })?;
        Ok(Some(Self { every_ms, action }))
    }

    /// Offsets into a gap of `gap_s` at which the action starts: every
    /// period, strictly inside the gap, so the gap always ends in idle.
    pub fn ticks(&self, gap_s: f64) -> Vec<f64> {
        let period = self.every_ms as f64 / 1e3;
        (1..)
            .map(|k| k as f64 * period)
            .take_while(|t| *t < gap_s)
            .collect()
    }
}

/// GPU P-state readings for arm P, or the reason there are none. Every
/// window it brackets is read on this thread, so the meter never moves.
struct PstateLog(Result<crate::gpu_pstate::GpuPstateMeter, String>);

impl PstateLog {
    fn read(&self) -> Option<crate::gpu_pstate::PstateReading> {
        self.0.as_ref().ok().and_then(|m| m.read().ok())
    }

    fn window(
        a: &Option<crate::gpu_pstate::PstateReading>,
        b: &Option<crate::gpu_pstate::PstateReading>,
    ) -> serde_json::Value {
        match (a, b) {
            (Some(a), Some(b)) => crate::gpu_pstate::shares(a, b)
                .map_or(serde_json::Value::Null, |s| serde_json::json!(s)),
            _ => serde_json::Value::Null,
        }
    }
}

/// Modeled joules (IOReport Energy Model, machine-wide) over the gap, by
/// block, or null when the meter is missing or the interval unreadable.
struct GapEnergy(Result<crate::energy::EnergyMeter, String>);

impl GapEnergy {
    fn read(&self) -> Option<crate::energy::EnergyReading> {
        self.0.as_ref().ok().and_then(|m| m.read().ok())
    }

    fn window(
        a: &Option<crate::energy::EnergyReading>,
        b: &Option<crate::energy::EnergyReading>,
    ) -> serde_json::Value {
        match (a, b) {
            (Some(a), Some(b)) => crate::energy::delta(a, b).map_or(
                serde_json::Value::Null,
                |d| serde_json::json!({"total_j": d.total_j, "by_block": d.by_block}),
            ),
            _ => serde_json::Value::Null,
        }
    }
}

/// Sleeps `gap_s`, running the keep-warm action at each tick when there is
/// one. Returns how many actions ran and their summed wall time, ms.
fn idle_gap_sleep(
    runner: &mut RealForwardRunner,
    probe: Option<&gpu::touch::IdleProbe>,
    keepwarm: Option<KeepWarm>,
    gap_s: f64,
) -> Result<(usize, f64), String> {
    let start = Instant::now();
    let until = |t: f64| {
        let left = t - start.elapsed().as_secs_f64();
        if left > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(left));
        }
    };
    let (mut count, mut spent_ms) = (0usize, 0.0f64);
    if let (Some(kw), Some(probe)) = (keepwarm, probe) {
        let action = kw.action.action().ok_or("keep-warm action is none")?;
        for tick in kw.ticks(gap_s) {
            until(tick);
            let t = Instant::now();
            runner
                .run_idle_probe(probe, action)
                .map_err(|e| e.to_string())?;
            spent_ms += t.elapsed().as_secs_f64() * 1e3;
            count += 1;
        }
    }
    until(gap_s);
    Ok((count, spent_ms))
}

/// Busy steps reported one by one after each gap, to show any ramp.
const IDLE_BUSY_HEAD: usize = 5;

/// Prefill the first prompt, then for each gap: sleep (running the keep-warm
/// action between slices, when set), run the arm's prestep, time one step,
/// then time the following steps as the busy reading. Each row also carries
/// the GPU P-state shares of the gap, the prestep, the first step and the
/// busy steps (arm P), the gap's modeled energy, the footprint, swap and
/// compressor movement over the row, and the digest of the gap's tokens,
/// which every arm must reproduce.
fn idle_gap_probe(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    chunk: Option<usize>,
    logits: &mut [LogitValue],
    sampler: &mut AppMemorySampler,
) -> Result<serde_json::Value, String> {
    let prestep = IdlePrestep::parse(std::env::var(IDLE_PRESTEP_ENV).ok().as_deref())?;
    let keepwarm = KeepWarm::parse(
        std::env::var(IDLE_KEEPWARM_MS_ENV).ok().as_deref(),
        std::env::var(IDLE_KEEPWARM_ENV).ok().as_deref(),
    )?;
    // Built before any timing so compiling never lands in a window.
    let probe = match (prestep, keepwarm) {
        (IdlePrestep::None, None) => None,
        _ => Some(runner.idle_probe().map_err(|e| e.to_string())?),
    };
    let pstate = PstateLog(crate::gpu_pstate::GpuPstateMeter::open());
    let energy = GapEnergy(crate::energy::EnergyMeter::open());
    runner.reset();
    prefill(runner, ids, chunk, logits, sampler)?;
    let mut pos = ids.len();
    let mut tokens: Vec<i32> = Vec::new();
    let mut step =
        |runner: &mut RealForwardRunner, logits: &mut [LogitValue], tokens: &mut Vec<i32>| {
            let t = argmax(logits)?;
            tokens.push(t);
            let started = Instant::now();
            runner.produce(t, pos, logits).map_err(|e| e.to_string())?;
            pos += 1;
            Ok::<f64, String>(started.elapsed().as_secs_f64() * 1e3)
        };
    let mut rows = Vec::new();
    for gap in IDLE_GAPS_S {
        tokens.clear();
        for _ in 0..IDLE_STEPS {
            step(runner, logits, &mut tokens)?;
        }
        // Subprocess readings go before the gap and after the busy steps,
        // never inside a timed window.
        let swap_before = crate::host::swap_used_mib();
        let compressions_before = crate::host::compressor_counters().0;
        let before_gap = pstate.read();
        let energy_before = energy.read();
        let runner_kw_before = runner.keep_warm_stats();
        let (keepwarm_count, keepwarm_ms) = idle_gap_sleep(runner, probe.as_ref(), keepwarm, gap)?;
        let energy_after = energy.read();
        // The runner's own keep-warm thread (TURBOSPARK_INKLING2_KEEPWARM_MS),
        // counted over the gap alone.
        let runner_kw = runner_kw_before
            .zip(runner.keep_warm_stats())
            .map(|(a, b)| {
                serde_json::json!({
                    "fired": b.fired - a.fired,
                    "paused": b.paused - a.paused,
                    "failed": b.failed - a.failed,
                })
            });
        let after_gap = pstate.read();
        let started = Instant::now();
        let pages = match (&probe, prestep.action()) {
            (Some(p), Some(action)) => runner
                .run_idle_probe(p, action)
                .map_err(|e| e.to_string())?,
            _ => 0,
        };
        let prestep_ms = started.elapsed().as_secs_f64() * 1e3;
        let after_prestep = pstate.read();
        // Installed after the prestep, so the waits are the timed step's own.
        runtime::submit_probe::install();
        let first_ms = step(runner, logits, &mut tokens)?;
        let after_first = pstate.read();
        // The first buffer after the gap is the one an idle GPU delays; the
        // sum covers a stall that lands on a later buffer of the same step.
        let first_waits = runtime::submit_probe::take();
        let mut busy = Vec::with_capacity(IDLE_STEPS);
        let mut busy_submit = Vec::with_capacity(IDLE_STEPS);
        for _ in 0..IDLE_STEPS {
            busy.push(step(runner, logits, &mut tokens)?);
            busy_submit.extend(runtime::submit_probe::take().first().copied());
        }
        runtime::submit_probe::remove();
        let after_busy = pstate.read();
        let footprint = sampler.sample();
        let swap_growth = crate::host::swap_used_mib()
            .zip(swap_before)
            .map(|(b, a)| b - a);
        let compressions = crate::host::compressor_counters()
            .0
            .zip(compressions_before)
            .map(|(b, a)| b.saturating_sub(a));
        let busy_head: Vec<f64> = busy.iter().take(IDLE_BUSY_HEAD).copied().collect();
        busy_submit.sort_by(f64::total_cmp);
        busy.sort_by(f64::total_cmp);
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        rows.push(serde_json::json!({"gap_s": gap, "first_ms": first_ms,
                                     "busy_median_ms": busy[busy.len() / 2],
                                     "busy_head_ms": busy_head,
                                     "first_submit_ms": first_waits.first().copied(),
                                     "first_submit_total_ms": first_waits.iter().sum::<f64>(),
                                     "first_submit_buffers": first_waits.len(),
                                     "busy_submit_median_ms": busy_submit.get(busy_submit.len() / 2),
                                     "prestep": prestep.name(),
                                     "prestep_ms": prestep_ms,
                                     "prestep_pages": pages,
                                     "keepwarm": keepwarm.map(|k| serde_json::json!({
                                         "every_ms": k.every_ms,
                                         "action": k.action.name(),
                                         "count": keepwarm_count,
                                         "spent_ms": keepwarm_ms,
                                     })),
                                     "runner_keep_warm": runner_kw,
                                     "gap_energy": GapEnergy::window(&energy_before, &energy_after),
                                     "energy_error": energy.0.as_ref().err(),
                                     "footprint_bytes": footprint,
                                     "swap_growth_mib": swap_growth,
                                     "compressions_delta": compressions,
                                     "decode_digest": model_io::hash_data(&token_bytes),
                                     "pstate": {
                                         "gap": PstateLog::window(&before_gap, &after_gap),
                                         "prestep": PstateLog::window(&after_gap, &after_prestep),
                                         "first_step": PstateLog::window(&after_prestep, &after_first),
                                         "busy": PstateLog::window(&after_first, &after_busy),
                                     },
                                     "pstate_error": pstate.0.as_ref().err()}));
    }
    sampler.sample();
    Ok(serde_json::Value::Array(rows))
}

/// Steps the probe needs room for beyond the prompt.
pub fn idle_gap_steps() -> usize {
    IDLE_GAPS_S.len() * (2 * IDLE_STEPS + 1)
}

/// A forced decode drives plain prompts only, and given ids must cover
/// every prompt for the whole decode.
fn check_forced(req: &WorkerRequest) -> Result<(), String> {
    if req.arm.effective_speculation(&req.workload).is_some()
        || req.workload.prompts.iter().any(PromptSource::is_chat)
    {
        return Err("a forced decode takes plain prompts: no speculation or chat".into());
    }
    if req.workload.decode_tokens == 0 {
        return Err("a forced decode needs decode_tokens".into());
    }
    if let Some(forced) = &req.forced_ids {
        if forced.len() != req.workload.prompts.len()
            || forced.iter().any(|f| f.len() != req.workload.decode_tokens)
        {
            return Err(format!(
                "forced ids must give {} tokens for each of {} prompts",
                req.workload.decode_tokens,
                req.workload.prompts.len()
            ));
        }
    }
    Ok(())
}

fn launches_json(c: &runtime::launch_count::LaunchCounts) -> serde_json::Value {
    serde_json::json!({
        "dispatches": c.dispatches,
        "command_buffers": c.command_buffers,
        "routes": c.routes,
    })
}

/// The environment the orchestrator built must be the arm's, exactly. A
/// stray inherited variable would silently make this a different arm.
/// Location variables pass through for alias resolution, and the
/// orchestrator's own (`ORCHESTRATOR_ENV`) are accepted at their one value
/// unless the arm sets them itself.
pub fn env_matches_arm(
    mut seen: std::collections::BTreeMap<String, String>,
    arm: &Arm,
) -> Result<(), String> {
    for location in crate::orchestrate::PASSTHROUGH_TURBOSPARK {
        seen.remove(*location);
    }
    for (k, v) in crate::orchestrate::ORCHESTRATOR_ENV {
        if !arm.env.contains_key(*k) && seen.get(*k).map(String::as_str) == Some(*v) {
            seen.remove(*k);
        }
    }
    if seen != arm.env {
        return Err(format!(
            "worker environment {seen:?} does not match arm {} {:?}",
            arm.name, arm.env
        ));
    }
    Ok(())
}

/// Run the request. `Err` is a refusal or clean failure (exit 3); a panic is
/// a crash.
pub fn run(req: &WorkerRequest) -> RunRecord {
    match run_inner(req) {
        Ok(r) => r,
        Err(reason) => refused(req, reason),
    }
}

fn run_inner(req: &WorkerRequest) -> Result<RunRecord, String> {
    // The environment the orchestrator built must be the arm's, exactly.
    // A stray inherited variable would silently make this a different arm.
    // Location variables are passed through for alias resolution and are
    // not knobs.
    env_matches_arm(provenance::turbospark_env(), &req.arm)?;
    if let Some(job) = &req.workload.audio {
        return crate::worker_audio::run(req, job);
    }
    // Without the feature the runtime never reads TURBOSPARK_ANE_PREFILL, so
    // such an arm would measure Steel under an ANE label.
    if !cfg!(feature = "ane-prefill")
        && req
            .arm
            .env
            .get("TURBOSPARK_ANE_PREFILL")
            .is_some_and(|v| !matches!(v.as_str(), "0" | "off" | ""))
    {
        return Err(
            "this tslab-worker was built without the ane-prefill feature; build it with \
             cargo build --release -p turbospark-lab --features ane-prefill"
                .into(),
        );
    }
    let dir = catalog::resolve_model_arg(&req.model);
    let mut sampler = AppMemorySampler::new();
    sampler.sample();
    let manifest_sha256 = provenance::sha256_file(&dir.join("manifest.json"));

    let pressure_before = (
        crate::host::compressor_counters(),
        crate::host::swap_used_mib(),
    );
    let watch = PressureWatch::start();
    let t_open = Instant::now();
    let (mut runner, tokenizer, family) = open(req, &dir)?;
    let open_s = t_open.elapsed().as_secs_f64();
    let open_pressure = {
        let (c, _) = crate::host::compressor_counters();
        let delta = c
            .zip(pressure_before.0 .0)
            .map(|(b, a)| b.saturating_sub(a));
        let swap = crate::host::swap_used_mib()
            .zip(pressure_before.1)
            .map(|(b, a)| b - a);
        let (swap_peak, samples) = watch.finish();
        let peak = swap_peak.zip(pressure_before.1).map(|(p, a)| p - a);
        Some(
            serde_json::json!({"compressions_delta": delta, "swap_growth_mib": swap,
                                "swap_peak_growth_mib": peak, "samples": samples}),
        )
    };
    sampler.sample();

    // The speculative loop owns its prefill, so the chunk size does not
    // apply to it.
    let speculation = req.arm.effective_speculation(&req.workload);
    if speculation.is_none()
        && req.workload.prefill_chunk.is_some()
        && !runner.supports_chunked_prefill()
    {
        return Err(format!(
            "{family} install does not support chunked prefill here; use `--chunk off` (in a spec: \
             \"prefill_chunk\": null) rather than measuring the sequential path under a chunked \
             label. An experiment that adds a chunk driver behind a switch should give the OFF arm \
             a chunk entry point that runs the old per-token loop, so both arms share the label"
        ));
    }
    let vocab = runner.vocab_size();
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    let all_ids = workload_ids(&tokenizer, &req.workload.prompts)?;
    for (ids, p) in all_ids.iter().zip(&req.workload.prompts) {
        if ids.is_empty() {
            return Err(format!("{p:?} tokenized to nothing"));
        }
        if ids.len() + req.workload.decode_tokens + 1 > req.workload.max_context as usize {
            return Err(format!(
                "{p:?} is {} tokens; with {} decode steps it does not fit max_context {}",
                ids.len(),
                req.workload.decode_tokens,
                req.workload.max_context
            ));
        }
    }

    // In-process warm pass: absorbs Metal pipeline JIT and first-touch
    // allocation so the first measured prompt does not pay for them.
    let t_warm = Instant::now();
    if let Some(sp) = &speculation {
        let warm: Vec<i32> = all_ids[0].iter().copied().take(64).collect();
        runner.reset();
        speculative_once(
            &mut runner,
            &tokenizer,
            &warm,
            sp,
            req.workload.max_context,
            8,
            &mut sampler,
        )?;
    } else {
        let warm: Vec<i32> = all_ids[0].iter().copied().take(64).collect();
        runner.reset();
        prefill(
            &mut runner,
            &warm,
            req.workload.prefill_chunk,
            &mut logits,
            &mut sampler,
        )?;
        for pos in warm.len()..warm.len() + 4 {
            let t = argmax(&logits)?;
            runner.produce(t, pos, &mut logits)?;
        }
    }
    let warm_s = t_warm.elapsed().as_secs_f64();
    // Energy is metered over the measured windows only, like the tok/s.
    let mut energy = EnergyLog::open();
    let mut saw_plain_prompts = false;
    // `tslab trace` attaches its recorder when it reads this line, so the
    // trace covers measured work, not the model load or the warm pass.
    eprintln!("{MEASURING_MARKER}");

    let idle_gap = match req.mode {
        Mode::IdleGap => {
            let ids = &all_ids[0];
            if ids.len() + idle_gap_steps() + 1 > req.workload.max_context as usize {
                return Err("the idle-gap probe does not fit max_context".into());
            }
            Some(idle_gap_probe(
                &mut runner,
                ids,
                req.workload.prefill_chunk,
                &mut logits,
                &mut sampler,
            )?)
        }
        _ => None,
    };
    let measured_prompts: &[Vec<i32>] = if idle_gap.is_some() { &[] } else { &all_ids };
    let mut prompts = Vec::new();
    let mut logits_out: Vec<u8> = Vec::new();
    if req.mode == Mode::SpecProbe && speculation.is_none() {
        return Err("the speculative probe needs a speculative arm (~mtp:N or ~dflash:N)".into());
    }
    if req.synthetic_accept.is_some() && req.mode != Mode::SpecProbe {
        return Err("synthetic acceptance is a probe-only mode".into());
    }
    // Quality mode also keeps the logits at every chunk end (LAB-02): the
    // prefill kernels hand them out, only the head is asked for each time.
    let mut positions = match (req.mode, &req.logits_path) {
        (Mode::Quality, Some(path)) => Some(crate::logit_trace::TraceWriter::create(
            &path.with_extension("positions"),
            vocab,
        )?),
        _ => None,
    };
    let mut trace = match (req.mode, &req.logits_path) {
        (Mode::ForcedDecode, Some(path)) => {
            check_forced(req)?;
            Some(crate::logit_trace::TraceWriter::create(path, vocab)?)
        }
        (Mode::ForcedDecode, None) => return Err("a forced decode needs a trace path".into()),
        _ => None,
    };
    for (index, (ids, source)) in measured_prompts
        .iter()
        .zip(&req.workload.prompts)
        .enumerate()
    {
        let forced = req.forced_ids.as_ref().map(|f| f[index].as_slice());
        if let PromptSource::Chat(path) = source {
            let chat = ChatFile::load(path, &tokenizer)?;
            let e0 = energy.mark();
            let p0 = runner.phase_counters();
            let (turns, generated) = chat_once(
                &mut runner,
                &tokenizer,
                &chat,
                speculation.as_ref(),
                req.workload.prefill_chunk,
                req.workload.max_context,
                req.workload.decode_tokens,
                &mut sampler,
            )?;
            let p1 = runner.phase_counters();
            let e1 = energy.mark();
            energy.account("run", &e0, &e1);
            let all = phases::report(&phases::delta(&p0, &p1));
            let token_bytes: Vec<u8> = generated.iter().flat_map(|t| t.to_le_bytes()).collect();
            prompts.push(PromptRecord {
                source: source.clone(),
                // Tokens actually PREFILLED, so `prefill_tok_s` stays a
                // prefill rate: a reused prefix is not work the prefill did.
                // Each turn keeps its full prompt length and reuse.
                prompt_tokens: turns
                    .iter()
                    .map(|t| t.prompt_tokens - t.reused_tokens)
                    .sum(),
                prefill_s: turns.iter().map(|t| t.prefill_s).sum(),
                first_token_s: None,
                prefill_end_footprint_bytes: None,
                decode_tokens: turns.iter().map(|t| t.decode_tokens).sum(),
                decode_s: turns.iter().map(|t| t.decode_s).sum(),
                decode_digest: model_io::hash_data(&token_bytes),
                prefill_logits_digest: String::new(),
                cache_class: phases::cache_class(&all),
                prefill_phases: all,
                decode_phases: None,
                turns: Some(turns),
                decode_ids: None,
                decode_text: None,
                launches: None,
                spec_probe: None,
                position_targets: None,
            });
            continue;
        }
        if let Some(sp) = &speculation {
            runner.reset();
            let e0 = energy.mark();
            let p0 = runner.phase_counters();
            if req.mode == Mode::SpecProbe {
                runtime::spec_probe::install(req.synthetic_accept);
            }
            let (result, generated) = speculative_once(
                &mut runner,
                &tokenizer,
                ids,
                sp,
                req.workload.max_context,
                req.workload.decode_tokens,
                &mut sampler,
            )?;
            let p1 = runner.phase_counters();
            let e1 = energy.mark();
            energy.account("run", &e0, &e1);
            let all = phases::report(&phases::delta(&p0, &p1));
            let token_bytes: Vec<u8> = generated.iter().flat_map(|t| t.to_le_bytes()).collect();
            prompts.push(PromptRecord {
                source: source.clone(),
                prompt_tokens: result.prompt_tokens,
                prefill_s: result.prefill_seconds,
                first_token_s: None,
                prefill_end_footprint_bytes: None,
                decode_tokens: result.new_tokens,
                decode_s: result.decode_seconds,
                decode_digest: model_io::hash_data(&token_bytes),
                // The speculative loop does not hand back its prefill logits.
                prefill_logits_digest: String::new(),
                cache_class: phases::cache_class(&all),
                prefill_phases: all,
                decode_phases: None,
                turns: None,
                decode_ids: Some(generated.clone()),
                decode_text: Some(tokenizer.decode(&generated, false)),
                launches: None,
                spec_probe: runtime::spec_probe::take().map(probe_json),
                position_targets: None,
            });
            continue;
        }
        runner.reset();
        saw_plain_prompts = true;
        let e0 = energy.mark();
        let p0 = runner.phase_counters();
        let counting = runtime::launch_count::enabled();
        if counting {
            runtime::launch_count::take();
        }
        let t0 = Instant::now();
        let mut position_targets = None;
        match (&mut positions, req.workload.prefill_chunk) {
            (Some(out), Some(chunk)) => {
                position_targets = Some(prefill_recording(
                    &mut runner,
                    ids,
                    chunk,
                    &mut logits,
                    &mut sampler,
                    out,
                )?);
            }
            _ => prefill(
                &mut runner,
                ids,
                req.workload.prefill_chunk,
                &mut logits,
                &mut sampler,
            )?,
        }
        let prefill_s = t0.elapsed().as_secs_f64();
        let prefill_launches = counting.then(runtime::launch_count::take);
        let prefill_end_footprint_bytes = sampler.sample();
        let p1 = runner.phase_counters();
        let e1 = energy.mark();
        energy.account("prefill", &e0, &e1);
        let bits = f16_bits(&logits);
        let prefill_logits_digest = model_io::hash_data(&bits);
        if req.mode == Mode::Quality {
            logits_out.extend_from_slice(&bits);
        }

        let mut generated: Vec<i32> = Vec::with_capacity(req.workload.decode_tokens);
        let mut first_token_s = None;
        let t1 = Instant::now();
        for step in 0..req.workload.decode_tokens {
            // Row `step` predicts decode token `step`: in the forced mode the
            // token is given, and the row is what the arm would have chosen
            // from.
            if let Some(trace) = &mut trace {
                trace.row(&f16_bits(&logits))?;
            }
            let t = match forced {
                Some(f) => f[step],
                None => argmax(&logits)?,
            };
            if step == 0 {
                first_token_s = Some(t0.elapsed().as_secs_f64());
            }
            generated.push(t);
            runner.produce(t, ids.len() + step, &mut logits)?;
            if step % 8 == 0 {
                sampler.sample();
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        let p2 = runner.phase_counters();
        let e2 = energy.mark();
        if req.workload.decode_tokens > 0 {
            energy.account("decode", &e1, &e2);
        }
        energy.plain_prompt_tokens += ids.len();
        energy.plain_decode_tokens += generated.len();
        sampler.sample();
        let launches = prefill_launches.map(|prefill| {
            let decode = runtime::launch_count::take();
            let steps = generated.len().max(1) as f64;
            serde_json::json!({
                "prefill": launches_json(&prefill),
                "decode": launches_json(&decode),
                "decode_dispatches_per_token": decode.dispatches as f64 / steps,
                "decode_command_buffers_per_token": decode.command_buffers as f64 / steps,
            })
        });

        let prefill_phases = phases::report(&phases::delta(&p0, &p1));
        let decode_phases =
            (req.workload.decode_tokens > 0).then(|| phases::report(&phases::delta(&p1, &p2)));
        let cache_class = phases::cache_class(&prefill_phases);
        let token_bytes: Vec<u8> = generated.iter().flat_map(|t| t.to_le_bytes()).collect();
        prompts.push(PromptRecord {
            source: source.clone(),
            prompt_tokens: ids.len(),
            prefill_s,
            first_token_s,
            prefill_end_footprint_bytes,
            decode_tokens: generated.len(),
            decode_s,
            decode_digest: model_io::hash_data(&token_bytes),
            prefill_logits_digest,
            prefill_phases,
            decode_phases,
            cache_class,
            turns: None,
            decode_text: Some(tokenizer.decode(&generated, false)),
            decode_ids: Some(generated),
            launches,
            spec_probe: None,
            position_targets,
        });
    }
    if let Some(trace) = trace.take() {
        trace.finish()?;
    }
    if let Some(positions) = positions.take() {
        positions.finish()?;
    }

    if let Some(path) = &req.logits_path {
        if req.mode == Mode::Quality {
            crate::atomic::write_new(path, &logits_out)?;
        }
    }

    let prompt_tokens: usize = prompts.iter().map(|p| p.prompt_tokens).sum();
    let prefill_s: f64 = prompts.iter().map(|p| p.prefill_s).sum();
    let decode_tokens: usize = prompts.iter().map(|p| p.decode_tokens).sum();
    let decode_s: f64 = prompts.iter().map(|p| p.decode_s).sum();
    let followups: Vec<f64> = prompts
        .iter()
        .filter_map(|p| p.turns.as_ref())
        .flat_map(|t| t.iter().skip(1).map(|t| t.ttft_s))
        .collect();
    let followup_ttft_s =
        (!followups.is_empty()).then(|| followups.iter().sum::<f64>() / followups.len() as f64);
    let calls = runner.phase_counters().calls;
    let dispatch_profile = (std::env::var("TURBOSPARK_DISPATCH_PROFILE").as_deref() == Ok("1"))
        .then(|| runtime::dispatch_profile_report(calls))
        .flatten();
    let mut totals = Totals {
        prompt_tokens,
        prefill_s,
        prefill_tok_s: prompt_tokens as f64 / prefill_s.max(f64::MIN_POSITIVE),
        decode_tokens,
        decode_s,
        decode_tok_s: (decode_tokens > 0).then(|| decode_tokens as f64 / decode_s),
        followup_ttft_s,
        prefill_j: None,
        decode_j: None,
        run_j: None,
        j_per_prefill_token: None,
        j_per_decode_token: None,
        energy_by_block: None,
        energy_model: None,
    };
    energy.fill(&mut totals, saw_plain_prompts);
    Ok(RunRecord {
        run_id: req.run_id.clone(),
        arm: req.arm.name.clone(),
        mode: req.mode,
        status: "ok".into(),
        refusal: None,
        family: Some(family),
        model_dir: Some(dir.display().to_string()),
        manifest_sha256,
        open_s: Some(open_s),
        warm_s: Some(warm_s),
        resolved_slots: Some(runner.expert_cache_slots()),
        resolved_residency: Some(format!("{:?}", runner.resolved_expert_residency())),
        chunked: Some(req.workload.prefill_chunk.is_some()),
        totals: Some(totals),
        prompts,
        peak_footprint_bytes: sampler.peak_bytes(),
        faults: task_fault_counters(),
        dispatch_profile,
        provenance: provenance::collect(),
        audio: None,
        open_pressure,
        idle_gap,
    })
}

/// `tslab-worker --hog N`: N threads of integer arithmetic until stdin
/// reaches end of file, then exit 0. The orchestrator closes the pipe when
/// the measured run ends.
fn hog(threads: &str) -> i32 {
    use std::sync::atomic::{AtomicBool, Ordering};
    let n: usize = match threads.parse() {
        Ok(n) if n > 0 => n,
        _ => {
            eprintln!("usage: tslab-worker --hog <threads>, threads positive");
            return 2;
        }
    };
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..n)
        .map(|i| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut x = i as u64;
                while !stop.load(Ordering::Relaxed) {
                    for _ in 0..(1u32 << 16) {
                        x = x
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                    }
                    std::hint::black_box(x);
                }
            })
        })
        .collect();
    eprintln!("[tslab-worker] hog: {n} busy threads until stdin closes");
    let mut sink = Vec::new();
    let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
    stop.store(true, Ordering::Relaxed);
    for w in workers {
        let _ = w.join();
    }
    0
}

/// Allocate `bytes` and write one non-compressible word per page, so the
/// pages are really resident rather than reserved or compressed away.
fn touched_ballast(bytes: usize) -> Vec<u64> {
    let mut words = vec![0u64; bytes / 8];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for w in words.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *w = x;
    }
    words
}

/// `tslab-worker --ballast GIB`: hold GIB of touched memory until stdin
/// closes (`~ballast:GIB` arms, LAB-21). Prints `ready` once it is held.
fn ballast(gib: &str) -> i32 {
    let n: u32 = match gib.parse() {
        Ok(n) if (1..=crate::workload::MAX_BALLAST_GIB).contains(&n) => n,
        _ => {
            eprintln!(
                "usage: tslab-worker --ballast <1..={}>",
                crate::workload::MAX_BALLAST_GIB
            );
            return 2;
        }
    };
    let held = touched_ballast(n as usize * (1usize << 30));
    println!("ready");
    let mut sink = Vec::new();
    let _ = std::io::Read::read_to_end(&mut std::io::stdin(), &mut sink);
    std::hint::black_box(&held);
    0
}

/// The `tslab-worker` binary body: `--request <json> --out <json>`.
pub fn main_entry() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    // `--hog N`: the controlled-contention load (`~hog:N` arms), N busy
    // threads until stdin closes. Not a measurement, so no request.
    if let Some(threads) = get("--hog") {
        return hog(&threads);
    }
    if let Some(gib) = get("--ballast") {
        return ballast(&gib);
    }
    let (Some(request), Some(out)) = (get("--request"), get("--out")) else {
        eprintln!(
            "usage: tslab-worker --request <request.json> --out <record.json> | --hog <threads> | --ballast <gib>"
        );
        return 2;
    };
    let req: WorkerRequest = match std::fs::read_to_string(&request)
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("tslab-worker: {request}: {e}");
            return 2;
        }
    };
    let record = gpu::autorelease_pool(|| run(&req));
    let code = if record.status == "ok" {
        0
    } else {
        EXIT_REFUSED
    };
    let value = match serde_json::to_value(&record) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("tslab-worker: serialize: {e}");
            return 1;
        }
    };
    if let Err(e) = crate::atomic::write_new_json(Path::new(&out), &value) {
        eprintln!("tslab-worker: {e}");
        return 1;
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn arm(env: &[(&str, &str)]) -> Arm {
        Arm {
            name: "a".into(),
            env: env
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            open: Default::default(),
            speculation: None,
            expect_engaged: Vec::new(),
            contention: None,
            ballast_gib: None,
            cold: false,
        }
    }

    fn seen(env: &[(&str, &str)]) -> BTreeMap<String, String> {
        env.iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn edit_variants_run_forward_then_back_after_the_follow_ups() {
        let f = vec!["f1".to_string()];
        let v: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        assert_eq!(chat_turn(&f, &v, 0), None);
        assert_eq!(chat_turn(&f, &v, 1), Some(("f1", false)));
        let edits: Vec<&str> = (2..=7).map(|t| chat_turn(&f, &v, t).unwrap().0).collect();
        assert_eq!(edits, ["a", "b", "c", "c", "b", "a"]);
        assert!(chat_turn(&f, &v, 2).unwrap().1);
    }

    #[test]
    fn the_pressure_watch_reads_at_least_once_and_stops() {
        let watch = PressureWatch::start();
        std::thread::sleep(std::time::Duration::from_millis(250));
        let (peak, samples) = watch.finish();
        // A host where swap is unreadable records nothing, never zero.
        assert_eq!(peak.is_some(), samples > 0);
    }

    #[test]
    fn ballast_pages_are_written_and_not_compressible_zeros() {
        let b = touched_ballast(1 << 20);
        assert_eq!(b.len(), 1 << 17);
        // Every 16 KiB page holds distinct nonzero words.
        for page in b.chunks(2048) {
            assert!(page.iter().all(|&w| w != 0));
            assert!(page.windows(2).all(|w| w[0] != w[1]));
        }
    }

    /// The bug this exists for: the orchestrator's own engagement variable
    /// made every worker refuse its arm.
    #[test]
    fn the_orchestrators_variables_are_not_a_stray() {
        let base = [("TURBOSPARK_ENGAGEMENT", "1"), ("TURBOSPARK_HOME", "/x")];
        assert!(env_matches_arm(seen(&base), &arm(&[])).is_ok());
        let with_knob = [
            ("TURBOSPARK_ENGAGEMENT", "1"),
            ("TURBOSPARK_INT4_MMA8", "1"),
        ];
        assert!(env_matches_arm(seen(&with_knob), &arm(&[("TURBOSPARK_INT4_MMA8", "1")])).is_ok());
        // A stray knob, or the variable at another value, still refuses.
        assert!(env_matches_arm(seen(&with_knob), &arm(&[])).is_err());
        assert!(env_matches_arm(seen(&[("TURBOSPARK_ENGAGEMENT", "0")]), &arm(&[])).is_err());
    }

    #[test]
    fn extended_corpus_tiling_covers_long_context_rungs() {
        let base: Vec<i32> = (1..=100).collect();
        let tiled = tile_ids_past(&base, 250).unwrap();
        assert!(tiled.len() > 250);
        let slices = turbospark_bench::quality_corpus::slices(&tiled, &[250]).unwrap();
        assert_eq!(slices[0].len(), 250);
        assert!(tile_ids_past(&[], 10).is_err());
    }
}
