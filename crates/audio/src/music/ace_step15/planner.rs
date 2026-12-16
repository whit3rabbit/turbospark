//! The ACE-Step 1.5 5 Hz LM planner, codes phase.
//!
//! Port of upstream's codes generation (`llm_inference.py` at the pinned
//! commit, `generate_with_stop_condition` with `use_cot_metas=False` and
//! `_generate_with_cfg_custom`): the user's metadata becomes the YAML
//! `<think>` block (`_format_metadata_as_cot`), the conditional prompt
//! carries caption and lyrics, the unconditional one "NO USER INPUT" with
//! an empty `<think>`, and each step samples one `<|audio_code_N|>` from
//!
//! - CFG `uncond + s * (cond - uncond)` over the allowed ids only (codes
//!   0..63999 and `<|im_end|>`), every other id excluded;
//! - the constrained processor's length rule: EOS barred until the target
//!   count (`int(duration * 5)`), then forced;
//! - top-p on the guided logits (descending sort, the token that crosses
//!   `p` kept), then temperature, softmax and one multinomial draw.
//!
//! Upstream's metadata phase (the LM writing missing BPM, key, meter or
//! caption) is not ported; see `DEVIATIONS.md`. The draws come from a
//! seeded SplitMix64, not torch's generator, so codes for a seed differ
//! from upstream's while each step's distribution matches.

use std::path::Path;
use std::rc::Rc;

use tokenizers::Tokenizer;

use crate::backend::ComputeBackend;
use crate::lm::engine::{Backbone, Input};
use crate::lm::{make_prompt_cache, qwen3, LayerCaches, Weights};
use crate::ops;
use crate::{Result, SpeechError};

/// Upstream's `MAX_AUDIO_CODE + 1`: the FSQ codebook (8*8*8*5*5*5).
pub const CODEBOOK: usize = 64_000;
/// Allowed columns: EOS first, then codes 0..63999 (ascending id order).
pub const COLUMNS: usize = CODEBOOK + 1;
/// Codes per second of audio.
pub const CODE_RATE: f64 = 5.0;

/// Upstream's defaults (`inference.py` and the handler).
pub const DEFAULT_TEMPERATURE: f32 = 0.85;
pub const DEFAULT_CFG_SCALE: f32 = 2.0;
pub const DEFAULT_TOP_P: f32 = 0.9;

const SYSTEM: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";
const NEGATIVE: &str = "NO USER INPUT";

/// What the plan is conditioned on: the metadata the user set.
#[derive(Clone, Debug)]
pub struct PlanRequest<'a> {
    pub caption: &'a str,
    pub lyrics: &'a str,
    pub bpm: Option<u32>,
    /// "F# minor" form, or empty.
    pub key_scale: &'a str,
    /// "4" or "6/8" form, or empty.
    pub time_signature: &'a str,
    pub duration_seconds: f64,
    pub temperature: f32,
    pub cfg_scale: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// The `<think>` block for the request's metadata, byte for byte as
/// `_format_metadata_as_cot` writes it (PyYAML, sorted keys). Only the
/// value forms PyYAML leaves unquoted are accepted, so the YAML needs no
/// quoting rules: a key such as "F# minor", a meter of digits with an
/// optional "/digits".
pub fn cot(req: &PlanRequest<'_>) -> Result<String> {
    let mut lines = Vec::new();
    if let Some(bpm) = req.bpm {
        lines.push(format!("bpm: {bpm}"));
    }
    if !req.duration_seconds.is_finite() || req.duration_seconds <= 0.0 {
        return Err(input(format!("duration {} s", req.duration_seconds)));
    }
    // `int(float(duration))`.
    lines.push(format!("duration: {}", req.duration_seconds.trunc() as u64));
    let key = req.key_scale.trim();
    if !key.is_empty() {
        if !is_plain_key(key) {
            return Err(input(format!(
                "key {key:?}: the planner takes a note A-G, an optional # or b, then major or minor"
            )));
        }
        lines.push(format!("keyscale: {key}"));
    }
    let meter = req.time_signature.trim();
    if !meter.is_empty() {
        let value = meter.strip_suffix("/4").unwrap_or(meter);
        let (num, den) = value.split_once('/').unwrap_or((value, ""));
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(num) || !(den.is_empty() || digits(den)) {
            return Err(input(format!("time signature {meter:?}")));
        }
        // A digit string becomes an int: leading zeros drop.
        let shown = if den.is_empty() {
            num.parse::<u64>()
                .map_err(|_| input(format!("time signature {meter:?}")))?
                .to_string()
        } else {
            value.to_string()
        };
        lines.push(format!("timesignature: {shown}"));
    }
    Ok(format!("<think>\n{}\n</think>", lines.join("\n")))
}

fn is_plain_key(key: &str) -> bool {
    let Some((note, mode)) = key.split_once(' ') else {
        return false;
    };
    let mut chars = note.chars();
    let letter = chars.next().is_some_and(|c| ('A'..='G').contains(&c));
    let accidental = chars.as_str();
    letter && matches!(accidental, "" | "#" | "b") && matches!(mode, "major" | "minor")
}

fn chat(user: &str, think: &str) -> String {
    format!(
        "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n{think}\n\n"
    )
}

/// The conditional and unconditional prompt texts
/// (`build_formatted_prompt_with_cot` with the chat template applied).
pub fn prompts(req: &PlanRequest<'_>) -> Result<(String, String)> {
    let cond = chat(
        &format!("# Caption\n{}\n\n# Lyric\n{}\n", req.caption, req.lyrics),
        &cot(req)?,
    );
    Ok((cond, chat(NEGATIVE, "<think>\n\n</think>")))
}

/// Codes for a duration: upstream's `int(duration * 5)`.
pub fn target_codes(duration_seconds: f64) -> usize {
    (duration_seconds * CODE_RATE) as usize
}

/// One step's sampling logits over [`COLUMNS`] from the raw cond and
/// uncond logits at the allowed columns: CFG, the length rule (`emitted`
/// codes so far against `target`), then top-p. Removed columns are -inf.
pub fn filter(
    cond: &[f32],
    uncond: &[f32],
    scale: f32,
    emitted: usize,
    target: usize,
    top_p: f32,
) -> Vec<f32> {
    let mut logits: Vec<f32> = cond
        .iter()
        .zip(uncond)
        .map(|(&c, &u)| u + scale * (c - u))
        .collect();
    if emitted < target {
        logits[0] = f32::NEG_INFINITY;
    } else {
        let eos = logits[0];
        logits.fill(f32::NEG_INFINITY);
        logits[0] = eos;
    }
    if top_p > 0.0 && top_p < 1.0 {
        top_p_filter(&mut logits, top_p);
    }
    logits
}

/// `_apply_top_p_filter`: sort descending, softmax, cumulative sum; drop
/// the tokens after the one whose cumulative probability first exceeds `p`.
fn top_p_filter(logits: &mut [f32], p: f32) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Stable, as torch's CPU sort is for these sizes; ties keep id order.
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let max = logits[order[0]];
    let exp: Vec<f64> = order
        .iter()
        .map(|&i| ((logits[i] - max) as f64).exp())
        .collect();
    let total: f64 = exp.iter().sum();
    let mut cumulative = 0.0f64;
    let mut cut = order.len();
    for (rank, e) in exp.iter().enumerate() {
        cumulative += e / total;
        if cumulative > p as f64 {
            cut = rank + 1;
            break;
        }
    }
    for &i in &order[cut..] {
        logits[i] = f32::NEG_INFINITY;
    }
}

/// `_sample_tokens`: temperature, softmax, then the column whose
/// cumulative probability first exceeds the uniform draw `u` in [0, 1).
pub fn sample(filtered: &[f32], temperature: f32, u: f64) -> usize {
    let max = filtered.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = filtered
        .iter()
        .map(|&l| (((l - max) / temperature) as f64).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut cumulative = 0.0;
    let mut last = 0;
    for (i, w) in weights.iter().enumerate() {
        if *w > 0.0 {
            last = i;
            cumulative += w / total;
            if u < cumulative {
                return i;
            }
        }
    }
    last
}

/// SplitMix64 uniforms in [0, 1), the pipeline's noise generator.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The running cond and uncond sequences and their last logits at the
/// allowed columns.
pub struct PlanState {
    cond: LayerCaches,
    uncond: LayerCaches,
    pub cond_logits: Vec<f32>,
    pub uncond_logits: Vec<f32>,
}

/// The loaded planner LM (`acestep-5Hz-lm-*`).
pub struct Planner {
    backbone: Backbone,
    tokenizer: Tokenizer,
    eos: i32,
    code0: i32,
}

impl Planner {
    /// Loads `config.json`, the weights and `tokenizer.json` from `dir`.
    /// The code and EOS ids are resolved from the tokenizer.
    pub fn load(dir: &Path, backend: Option<Rc<dyn ComputeBackend>>) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| {
            SpeechError::BadConfig {
                field: "tokenizer.json".into(),
                why: e.to_string(),
            }
        })?;
        let id = |t: &str| {
            tokenizer
                .token_to_id(t)
                .map(|v| v as i32)
                .ok_or_else(|| SpeechError::BadConfig {
                    field: "tokenizer.json".into(),
                    why: format!("no {t} token"),
                })
        };
        let (eos, code0) = (id("<|im_end|>")?, id("<|audio_code_0|>")?);
        if id(&format!("<|audio_code_{}|>", CODEBOOK - 1))? != code0 + CODEBOOK as i32 - 1 {
            return Err(SpeechError::BadConfig {
                field: "tokenizer.json".into(),
                why: "audio code tokens are not contiguous".into(),
            });
        }
        let weights = Weights::open(dir)?;
        let config = weights.config();
        if config.get("model_type").and_then(|v| v.as_str()) != Some("qwen3") {
            return Err(SpeechError::BadConfig {
                field: "model_type".into(),
                why: "the planner is a qwen3 LM".into(),
            });
        }
        // The head below reads the embed table's rows.
        if config.get("tie_word_embeddings").and_then(|v| v.as_bool()) != Some(true) {
            return Err(SpeechError::BadConfig {
                field: "tie_word_embeddings".into(),
                why: "the planner head must be tied".into(),
            });
        }
        let backbone = qwen3::load(&weights, config)?.with_backend(backend);
        let vocab = backbone.config.vocab_size;
        if (code0 as usize + CODEBOOK).max(eos as usize + 1) > vocab {
            return Err(SpeechError::BadConfig {
                field: "vocab_size".into(),
                why: format!("{vocab} is short of the audio code ids"),
            });
        }
        Ok(Self {
            backbone,
            tokenizer,
            eos,
            code0,
        })
    }

    /// Token ids of a prompt text (special tokens parsed, none added).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let encoded = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| SpeechError::Input {
                why: format!("planner tokenizer failed: {e}"),
            })?;
        Ok(encoded.get_ids().iter().map(|&i| i as i32).collect())
    }

    /// The token id of an allowed column.
    pub fn token(&self, column: usize) -> i32 {
        if column == 0 {
            self.eos
        } else {
            self.code0 + column as i32 - 1
        }
    }

    /// The tied head at the allowed rows for the last position of `hidden`.
    fn head(&self, hidden: &[f32]) -> Vec<f32> {
        let h = self.backbone.config.hidden_size;
        let last = &hidden[hidden.len() - h..];
        let table = self.backbone.embed_table();
        let eos = self.eos as usize;
        let eos_row = &table[eos * h..(eos + 1) * h];
        let mut out = Vec::with_capacity(COLUMNS);
        out.push(last.iter().zip(eos_row).map(|(a, b)| a * b).sum());
        let start = self.code0 as usize * h;
        out.extend(ops::linear(
            last,
            &table[start..start + CODEBOOK * h],
            None,
            1,
            h,
            CODEBOOK,
        ));
        out
    }

    /// Prefills both prompts on their own caches (no batch padding).
    pub fn start(&mut self, cond: &[i32], uncond: &[i32]) -> Result<PlanState> {
        let layers = self.backbone.config.num_hidden_layers;
        let (mut c, mut u) = (make_prompt_cache(layers), make_prompt_cache(layers));
        let hc = self
            .backbone
            .forward_hidden(Input::Tokens(cond), Some(&mut c))?;
        let hu = self
            .backbone
            .forward_hidden(Input::Tokens(uncond), Some(&mut u))?;
        Ok(PlanState {
            cond_logits: self.head(&hc),
            uncond_logits: self.head(&hu),
            cond: c,
            uncond: u,
        })
    }

    /// Appends `token` to both sequences, as upstream feeds the sampled
    /// token to the cond and uncond rows alike.
    pub fn advance(&mut self, state: &mut PlanState, token: i32) -> Result<()> {
        let hc = self
            .backbone
            .forward_hidden(Input::Tokens(&[token]), Some(&mut state.cond))?;
        let hu = self
            .backbone
            .forward_hidden(Input::Tokens(&[token]), Some(&mut state.uncond))?;
        state.cond_logits = self.head(&hc);
        state.uncond_logits = self.head(&hu);
        Ok(())
    }

    /// Writes the plan: `target_codes(duration)` FSQ indices. `progress`
    /// sees (codes so far, target) after each code and returns false to
    /// cancel, which returns `Ok(None)`.
    pub fn plan(
        &mut self,
        req: &PlanRequest<'_>,
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Option<Vec<i32>>> {
        let target = target_codes(req.duration_seconds);
        if target == 0 {
            return Err(input(format!(
                "duration {} s is under one code",
                req.duration_seconds
            )));
        }
        if !(req.temperature > 0.0 && req.temperature.is_finite()) {
            return Err(input(format!("temperature {}", req.temperature)));
        }
        if !(req.cfg_scale >= 1.0 && req.cfg_scale.is_finite()) {
            return Err(input(format!("cfg scale {}", req.cfg_scale)));
        }
        if !(req.top_p > 0.0 && req.top_p <= 1.0) {
            return Err(input(format!("top-p {}", req.top_p)));
        }
        let (cond, uncond) = prompts(req)?;
        let (cond, uncond) = (self.encode(&cond)?, self.encode(&uncond)?);
        let mut state = self.start(&cond, &uncond)?;
        let mut rng = Uniform(req.seed);
        let mut codes = Vec::with_capacity(target);
        while codes.len() < target {
            let filtered = filter(
                &state.cond_logits,
                &state.uncond_logits,
                req.cfg_scale,
                codes.len(),
                target,
                req.top_p,
            );
            let column = sample(&filtered, req.temperature, rng.next());
            // The length rule bars EOS until the target, so a column here
            // is always a code.
            debug_assert_ne!(column, 0);
            codes.push(column as i32 - 1);
            if !progress(codes.len(), target) {
                return Ok(None);
            }
            if codes.len() < target {
                self.advance(&mut state, self.token(column))?;
            }
        }
        Ok(Some(codes))
    }
}

fn input(why: String) -> SpeechError {
    SpeechError::Input { why }
}
