//! From scores to a song: the sampling rule, the guard against a stuck
//! sampler, and the two stages (a plan, then music tokens).
//!
//! Transcribed from upstream `acemusic/backend/mlx/sampled_round.py`,
//! `acemusic/lm/stages.py` and `acemusic/options.py`. The ABC score stage is
//! not ported. Draws use one threefry word per token, so a seed repeats a
//! song here but does not repeat upstream's.

use std::ops::Range;
use std::path::Path;

use tokenizers::Tokenizer;

use super::plan::{Request, TOKENS_PER_SECOND};
use super::prompt::Condition;
use crate::music::minimax_music3::rng::{random_word, uniform_word, Key};
use crate::{Result, SpeechError};

/// Music tokens are `<|00000|>` to `<|32767|>`, one contiguous id range.
pub const MUSIC_VOCABULARY: i32 = 32_768;
const PLAN_TOKENS: usize = 1024;
const PLAN_ATTEMPTS: u64 = 5;
const PLAN_SEED_STRIDE: u64 = 1_000_003;
/// A run of one id this long despite a penalty means a stuck sampler.
const REPEATS: usize = 16;
/// Without a penalty a held note is allowed ten seconds.
const REPEATS_UNPENALIZED: usize = 10 * TOKENS_PER_SECOND;
const RECOVERIES: u64 = 3;

/// How a stage picks a token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Applied once per occurrence among the stage's last `window` tokens.
    pub penalty: f32,
    pub window: usize,
}

impl Sampling {
    pub const PLAN: Sampling = Sampling {
        temperature: 1.0,
        top_k: 30,
        top_p: 0.9,
        penalty: 1.0,
        window: 0,
    };
    pub const MUSIC: Sampling = Sampling {
        temperature: 1.0,
        top_k: 100,
        top_p: 0.95,
        penalty: 1.2,
        window: 50,
    };

    fn check(&self) -> Result<()> {
        let ok = (0.05..=2.0).contains(&self.temperature)
            && (1..=1000).contains(&self.top_k)
            && (0.01..=1.0).contains(&self.top_p)
            && (1.0..=2.0).contains(&self.penalty)
            && self.window <= 100;
        ok.then_some(()).ok_or_else(|| SpeechError::Input {
            why: format!("sampling out of range: {self:?}"),
        })
    }

    /// The candidates left after penalty, softmax and truncation, most
    /// likely first (ties: lowest id), with probabilities that sum to one.
    ///
    /// `scores` holds raw logits by token id, `allowed` the ids this stage
    /// may write in ascending order, `history` the stage's tokens so far (never the prompt).
    pub fn distribution(
        &self,
        scores: &[f32],
        allowed: &[Range<i32>],
        history: &[i32],
    ) -> Result<Vec<(i32, f32)>> {
        let window = &history[history.len().saturating_sub(self.window)..];
        let mut rows: Vec<(i32, f32)> = allowed
            .iter()
            .flat_map(|ids| ids.clone().map(|id| (id, scores[id as usize])))
            .collect();
        if self.penalty != 1.0 {
            for (i, id) in window.iter().enumerate() {
                // Once per distinct token: at its first occurrence.
                let row = rows.binary_search_by_key(id, |r| r.0);
                let (Ok(row), false) = (row, window[..i].contains(id)) else {
                    continue;
                };
                let count = window.iter().filter(|t| *t == id).count();
                let by = self.penalty.powi(count as i32);
                let score = &mut rows[row].1;
                *score = if *score < 0.0 {
                    *score * by
                } else {
                    *score / by
                };
            }
        }
        let inverse = 1.0 / self.temperature;
        let top = rows.iter().fold(f32::NEG_INFINITY, |m, r| m.max(r.1));
        // `max` drops NaN, so a bad score has to be looked for.
        if rows.iter().any(|r| !r.1.is_finite()) || rows.is_empty() {
            return Err(SpeechError::Input {
                why: "the language model's scores are not finite".into(),
            });
        }
        let mut total = 0.0f64;
        for row in &mut rows {
            row.1 = ((row.1 - top) * inverse).exp();
            total += f64::from(row.1);
        }
        for row in &mut rows {
            row.1 = (f64::from(row.1) / total) as f32;
        }
        let order = |a: &(i32, f32), b: &(i32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k < rows.len() {
            rows.select_nth_unstable_by(self.top_k - 1, order);
            rows.truncate(self.top_k);
        }
        rows.sort_unstable_by(order);
        // The nucleus is measured on what top-k left, and the token that
        // crosses it stays.
        let sum = |rows: &[(i32, f32)]| rows.iter().map(|r| f64::from(r.1)).sum::<f64>();
        if self.top_p < 1.0 {
            let limit = f64::from(self.top_p) * sum(&rows);
            let mut before = 0.0;
            let kept = rows.iter().take_while(|row| {
                let inside = before < limit;
                before += f64::from(row.1);
                inside
            });
            let kept = kept.count();
            rows.truncate(kept);
        }
        let mass = sum(&rows);
        for row in &mut rows {
            row.1 = (f64::from(row.1) / mass) as f32;
        }
        Ok(rows)
    }
}

/// The id at `u` in `[0, 1)` of a distribution.
fn pick(rows: &[(i32, f32)], u: f32) -> i32 {
    let mut below = 0.0f64;
    for (id, p) in rows {
        below += f64::from(*p);
        if f64::from(u) < below {
            return *id;
        }
    }
    rows[rows.len() - 1].0 // the probabilities rounded to just under one
}

/// Holds back a trailing run of one id until another follows, so that a run
/// that turns out to be a stuck sampler was never handed on.
#[derive(Debug, Default)]
pub struct RepeatGuard {
    held: Vec<i32>,
    limit: usize,
}

impl RepeatGuard {
    pub fn new(sampling: &Sampling) -> Self {
        let penalized = sampling.penalty > 1.0 && sampling.window > 0;
        RepeatGuard {
            held: Vec::new(),
            limit: if penalized {
                REPEATS
            } else {
                REPEATS_UNPENALIZED
            },
        }
    }

    /// Takes one token: the tokens now safe to hand on, or `Err` with the
    /// length of the run to cut when it has grown too long.
    pub fn push(&mut self, token: i32) -> std::result::Result<Vec<i32>, usize> {
        let mut free = Vec::new();
        if self.held.last().is_some_and(|last| *last != token) {
            free = std::mem::take(&mut self.held);
        }
        self.held.push(token);
        if self.held.len() >= self.limit {
            return Err(std::mem::take(&mut self.held).len());
        }
        Ok(free)
    }

    /// The stage ended by itself: the run it ended on is music too.
    pub fn finish(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.held)
    }
}

/// A language model as the stages use it: raw logits over its vocabulary.
pub trait Scores {
    /// Forgets everything, feeds `tokens`, and gives the last one's logits.
    fn restart(&mut self, tokens: &[i32]) -> Result<&[f32]>;
    /// Feeds one token and gives its logits.
    fn next(&mut self, token: i32) -> Result<&[f32]>;
}

/// `lm-mlx-4bit/tokenizer.json` and the ids the stages need from it.
pub struct LmTokenizer {
    tokenizer: Tokenizer,
    music: Range<i32>,
    think: i32,
    stops: [i32; 2],
}

impl LmTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let bad = |why: String| SpeechError::BadConfig {
            field: "tokenizer.json".into(),
            why: format!("{}: {why}", path.display()),
        };
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| bad(e.to_string()))?;
        let id = |token: &str| {
            let id = tokenizer
                .token_to_id(token)
                .and_then(|id| i32::try_from(id).ok());
            id.ok_or_else(|| bad(format!("no {token} token")))
        };
        let first = id("<|00000|>")?;
        for raw in [1, 17, 1024, MUSIC_VOCABULARY - 1] {
            if id(&format!("<|{raw:05}|>"))? != first + raw {
                return Err(bad("the music tokens are not one range".into()));
            }
        }
        Ok(LmTokenizer {
            music: first..first + MUSIC_VOCABULARY,
            think: id("</think>")?,
            stops: [id("<|endoftext|>")?, id("<|im_end|>")?],
            tokenizer,
        })
    }

    /// Token ids of `text`, without a wrapper.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let encoded = self.tokenizer.encode(text, false);
        let encoded = encoded.map_err(|e| SpeechError::Input {
            why: format!("tokenizer failed: {e}"),
        })?;
        Ok(encoded.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Text of `ids`, special tokens included.
    pub fn decode(&self, ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let text = self.tokenizer.decode(&ids, false);
        text.map_err(|e| SpeechError::Input {
            why: format!("tokenizer failed: {e}"),
        })
    }

    /// Ids of the music tokens.
    pub fn music(&self) -> Range<i32> {
        self.music.clone()
    }
}

/// What the language model wrote.
#[derive(Debug, Clone)]
pub struct Song {
    /// The plan, `<think>` to `</think>`.
    pub plan: String,
    /// What the diffusion transformer is told.
    pub condition: Condition,
    /// Music tokens, 0 to 32767, 25 per second.
    pub tokens: Vec<i32>,
    /// Whether the model ended the song; `false` when it ran out of length.
    pub ended: bool,
}

/// What [`write()`] hands on while it works.
pub enum Progress<'a> {
    /// The finished plan, before any music token.
    Plan(&'a Condition),
    /// The next music tokens. A run of one token arrives once it is over.
    Tokens(&'a [i32]),
}

/// Writes one song. An error from `progress` stops it.
pub fn write(
    lm: &mut dyn Scores,
    tokenizer: &LmTokenizer,
    request: &Request,
    sampling: [Sampling; 2],
    progress: &mut dyn FnMut(Progress<'_>) -> Result<()>,
) -> Result<Song> {
    sampling.iter().try_for_each(Sampling::check)?;
    let limit = request.token_limit()?;
    let prompt = request.prompt()?;
    let (plan, condition) = write_plan(lm, tokenizer, request, &prompt, &sampling[0])?;
    // Upstream guesses a missing language here. Better to ask now than after
    // the music is written.
    condition.language()?;
    progress(Progress::Plan(&condition))?;

    let prefix = tokenizer.encode(&format!("{prompt}{plan}\n\n"))?;
    let music = tokenizer.music();
    let single = |id: i32| id..id + 1;
    let allowed = [
        single(tokenizer.stops[0]),
        single(tokenizer.stops[1]),
        tokenizer.music(),
    ];
    let rule = &sampling[1];
    let mut ids: Vec<i32> = Vec::new();
    let mut release = |free: Vec<i32>| -> Result<()> {
        if free.is_empty() {
            return Ok(());
        }
        let codes: Vec<i32> = free.iter().map(|id| id - music.start).collect();
        progress(Progress::Tokens(&codes))
    };
    for recovery in 0..=RECOVERIES {
        let key = Key::new(request.seed.wrapping_add(1 + recovery));
        let mut guard = RepeatGuard::new(rule);
        let mut scores = lm.restart(&[&prefix[..], &ids].concat())?;
        let ended = loop {
            if ids.len() == limit {
                break Some(false);
            }
            let rows = rule.distribution(scores, &allowed, &ids)?;
            let token = pick(&rows, uniform_word(random_word(key, limit, ids.len())));
            if tokenizer.stops.contains(&token) {
                break Some(true);
            }
            ids.push(token);
            match guard.push(token) {
                Ok(free) => release(free)?,
                Err(run) => {
                    ids.truncate(ids.len() - run);
                    break None;
                }
            }
            if ids.len() < limit {
                scores = lm.next(token)?;
            }
        };
        let Some(ended) = ended else { continue };
        release(guard.finish())?;
        if ids.is_empty() {
            break;
        }
        return Ok(Song {
            plan,
            condition,
            tokens: ids.iter().map(|id| id - tokenizer.music.start).collect(),
            ended,
        });
    }
    Err(SpeechError::Input {
        why: match ids.len() {
            0 => "the language model wrote no music".into(),
            n => format!("the language model got stuck on one token after {n} music tokens"),
        },
    })
}

fn write_plan(
    lm: &mut dyn Scores,
    tokenizer: &LmTokenizer,
    request: &Request,
    prompt: &str,
    rule: &Sampling,
) -> Result<(String, Condition)> {
    let prefix = tokenizer.encode(prompt)?;
    let mut failure = None;
    for attempt in 0..PLAN_ATTEMPTS {
        let key = Key::new(request.seed.wrapping_add(attempt * PLAN_SEED_STRIDE));
        let mut ids = tokenizer.encode(&request.opening())?;
        // Each pass puts at least one given field right.
        for _ in 0..=request.given_fields() {
            let mut scores = lm.restart(&[&prefix[..], &ids].concat())?;
            let vocabulary = scores.len() as i32;
            let allowed = [0..tokenizer.music.start, tokenizer.music.end..vocabulary];
            while ids.len() < PLAN_TOKENS {
                let rows = rule.distribution(scores, &allowed, &ids)?;
                let token = pick(
                    &rows,
                    uniform_word(random_word(key, PLAN_TOKENS, ids.len())),
                );
                if tokenizer.stops.contains(&token) {
                    break;
                }
                ids.push(token);
                if token == tokenizer.think {
                    break;
                }
                scores = lm.next(token)?;
            }
            let text = tokenizer.decode(&ids)?;
            let closed = text.contains("</think>");
            match request.correction(&text).filter(|_| closed) {
                Some(forced) => ids = tokenizer.encode(&forced)?,
                None => {
                    match request.read(&text) {
                        Ok(plan) => return Ok(plan),
                        Err(e) => failure = Some(e),
                    }
                    break;
                }
            }
        }
    }
    Err(failure.unwrap_or_else(|| SpeechError::Input {
        why: "the language model did not keep the requested plan fields".into(),
    }))
}
