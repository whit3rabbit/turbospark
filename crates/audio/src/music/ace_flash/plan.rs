//! The language model's text: its prompts, and the plan it writes before the
//! music.
//!
//! Transcribed from upstream `acemusic/lm/contract.py` and the plan stage of
//! `acemusic/lm/stages.py`. A plan is a short YAML mapping between `<think>`
//! and `</think>`. [`fields`] reads the part of YAML such a mapping uses
//! (plain and quoted scalars, folded over lines) and refuses the rest, which
//! the stage treats like any malformed plan: it draws another one.

use std::ops::Range;

use super::prompt::Condition;
use crate::{Result, SpeechError};

/// Music tokens per second of song.
pub const TOKENS_PER_SECOND: usize = 25;
/// Longest song the model was trained to write.
pub const MAX_SECONDS: f64 = 600.0;
/// Shortest song when the model picks the length.
const MIN_AUTOMATIC_SECONDS: f64 = 30.0;
/// Longest user message, in characters. Upstream cuts here without a word;
/// [`Request::prompt`] refuses instead, since the cut loses lyrics.
const MAX_USER_CHARS: usize = 4096;

const SYSTEM: &str = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
/// The plan's fields in the order the model was trained to write them.
const FIELDS: [&str; 6] = [
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
];
/// Marks around text that Python's `str.strip` leaves in place.
const MARKS: &str = "\u{feff}\u{200b}\u{200c}\u{200d}\u{200e}\u{200f}\u{61c}\u{202a}\u{202b}\
                     \u{202c}\u{202d}\u{202e}\u{2066}\u{2067}\u{2068}\u{2069}";

fn malformed(why: impl std::fmt::Display) -> SpeechError {
    SpeechError::Input {
        why: format!("the language model's plan: {why}"),
    }
}

/// One song to write. `None` leaves a field to the model.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub caption: String,
    pub lyrics: String,
    /// Length in seconds, at most [`MAX_SECONDS`].
    pub duration_seconds: Option<f64>,
    pub bpm: Option<String>,
    pub key_scale: Option<String>,
    pub time_signature: Option<String>,
    /// Language code of the vocals.
    pub language: Option<String>,
    pub seed: u64,
}

/// Whether `line` holds section tags, time stamps or nothing.
fn is_tag_line(line: &str) -> bool {
    let marks = |c: char| MARKS.contains(c);
    let mut rest = line.trim().trim_matches(marks).trim();
    // Each turn drops one non-empty `[...]` and the space after it.
    while let Some(tail) = rest.strip_prefix('[') {
        match tail.split_once(']') {
            Some((name, after)) if !name.is_empty() => rest = after.trim_start(),
            _ => return false,
        }
    }
    rest.is_empty()
}

fn chat(user: &str) -> String {
    format!(
        "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

impl Request {
    /// The prompt of the plan stage.
    pub fn prompt(&self) -> Result<String> {
        let refuse = |why: String| Err(SpeechError::Input { why });
        let caption = self.caption.trim_start_matches('\u{feff}').trim();
        if caption.is_empty() {
            return refuse("a song needs a description".into());
        }
        let lyrics = self.lyrics.trim_start_matches('\u{feff}');
        let lyrics = lyrics.replace("\r\n", "\n").replace('\r', "\n");
        let lines: Vec<&str> = lyrics.lines().map(str::trim).collect();
        let lyrics = if lines.iter().all(|line| is_tag_line(line)) {
            "[Instrumental]".to_string()
        } else {
            lines.join("\n")
        };
        let user = format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n");
        if user.chars().count() > MAX_USER_CHARS {
            return refuse(format!(
                "the description and lyrics must fit {MAX_USER_CHARS} characters with their headings"
            ));
        }
        Ok(chat(&format!(
            "{user}\n\n# Reference\nnone\nuse_abc: false"
        )))
    }

    /// Most music tokens this song may take.
    pub fn token_limit(&self) -> Result<usize> {
        let seconds = self.duration_seconds.unwrap_or(MAX_SECONDS);
        let tokens = (seconds * TOKENS_PER_SECOND as f64).floor();
        if !seconds.is_finite() || seconds > MAX_SECONDS || tokens < 2.0 {
            return Err(SpeechError::Input {
                why: format!("a song lasts up to {MAX_SECONDS} seconds, not {seconds}"),
            });
        }
        Ok(tokens as usize)
    }

    /// The text of a field the caller decided, as the plan writes it.
    fn given(&self, field: &str) -> Option<String> {
        match field {
            "bpm" => self.bpm.clone(),
            "duration" => self.duration_seconds.map(number),
            "keyscale" => self.key_scale.clone(),
            "timesignature" => self.time_signature.clone(),
            // Bare `no` (Norwegian) reads back as a boolean.
            "language" => self.language.as_ref().map(|code| match code.as_str() {
                "no" => "'no'".into(),
                code => code.to_string(),
            }),
            _ => None,
        }
    }

    /// What the plan starts with before the model writes: the tempo is its
    /// first field, so a given one has to be there already.
    pub fn opening(&self) -> String {
        match &self.bpm {
            Some(bpm) => format!("{OPEN}\nbpm: {bpm}\n"),
            None => String::new(),
        }
    }

    /// How many fields the caller decided.
    pub fn given_fields(&self) -> usize {
        FIELDS.iter().filter(|f| self.given(f).is_some()).count()
    }

    /// The plan cut at the first given field that is missing or written
    /// differently, with that field as given, for the model to go on from.
    /// `None` when every given field reads as given.
    pub fn correction(&self, plan: &str) -> Option<String> {
        let mut written = Vec::new();
        let mut at = 0;
        for line in plan.split_inclusive('\n') {
            let key = line.split_once(':');
            let key = key.filter(|(k, _)| {
                !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_')
            });
            if let Some((key, value)) = key {
                written.push((at, key, value.trim()));
            }
            at += line.len();
        }
        for (order, field) in FIELDS.iter().enumerate() {
            let Some(value) = self.given(field) else {
                continue;
            };
            let cut = match written.iter().find(|w| w.1 == *field) {
                Some(found) if found.2 == value => continue,
                Some(found) => found.0,
                // Before the first field that follows it in the plan.
                None => {
                    let later = |w: &&(usize, &str, &str)| FIELDS[order + 1..].contains(&w.1);
                    let next = written.iter().filter(later).map(|w| w.0).min();
                    next.or_else(|| plan.find(CLOSE)).unwrap_or(plan.len())
                }
            };
            return Some(format!("{}{field}: {value}\n", &plan[..cut]));
        }
        None
    }

    /// Reads a finished plan: its text as the music stage sees it, and what
    /// the diffusion transformer is told. An error means a malformed plan.
    pub fn read(&self, written: &str) -> Result<(String, Condition)> {
        let end = written.find(CLOSE).ok_or_else(|| malformed("not closed"))?;
        let mut plan = written[..end + CLOSE.len()].to_string();
        let fields = fields(&plan)?;
        let text = |key: &str| -> String {
            let field = fields.iter().rev().find(|f| f.key == key);
            let value = field.and_then(|f| f.value.clone()).unwrap_or_default();
            if value == "N/A" {
                String::new()
            } else {
                value
            }
        };
        let seconds: f64 = text("duration").parse().unwrap_or(f64::NAN);
        if !seconds.is_finite() {
            return Err(malformed("no duration in seconds"));
        }
        let duration = match self.duration_seconds {
            Some(_) => seconds,
            None => seconds.max(MIN_AUTOMATIC_SECONDS),
        };
        let duration = duration.min(MAX_SECONDS);
        if duration <= 0.0 {
            return Err(malformed("no duration above zero"));
        }
        if duration != seconds {
            let line = format!("duration: {}", number(duration));
            let mut spans = fields.iter().filter(|f| f.key == "duration");
            match (spans.next(), spans.next()) {
                (Some(field), None) => plan.replace_range(field.span.clone(), &line),
                _ => return Err(malformed("two durations")),
            }
        }
        let caption = text("caption");
        let caption = match caption.trim() {
            "" => self.caption.clone(),
            c if ["n/a", "none", "null"].contains(&c.to_lowercase().as_str()) => {
                self.caption.clone()
            }
            c => c.to_string(),
        };
        let condition = Condition {
            caption,
            lyrics: self.lyrics.clone(),
            duration_seconds: duration,
            bpm: text("bpm"),
            time_signature: text("timesignature"),
            key_scale: text("keyscale"),
            vocal_language: text("language"),
        };
        Ok((plan, condition))
    }
}

/// `format(value, ".15g")` for the lengths a song can have.
fn number(value: f64) -> String {
    let whole = value.abs().max(1.0).log10().floor() as usize + 1;
    let text = format!("{value:.*}", 15 - whole.min(15));
    match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => text,
    }
}

/// One `key: value` of a plan; `None` is YAML's null.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub key: String,
    pub value: Option<String>,
    /// Where it stands in the plan, without its last line break.
    pub span: Range<usize>,
}

/// The fields of a plan, `<think>` to `</think>`.
pub fn fields(plan: &str) -> Result<Vec<Field>> {
    let begin = plan.find(OPEN).ok_or_else(|| malformed("not opened"))? + OPEN.len();
    let end = plan.find(CLOSE).ok_or_else(|| malformed("not closed"))?;
    if end < begin {
        return Err(malformed("closed before it opens"));
    }
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut at = begin;
    for line in plan[begin..end].split_inclusive('\n') {
        let text = at..at + line.trim_end().len();
        at += line.len();
        if text.is_empty() {
            continue;
        }
        if line.starts_with([' ', '\t']) {
            // A continuation; blank lines between stay inside the span.
            spans
                .last_mut()
                .ok_or_else(|| malformed("text before the first field"))?
                .end = text.end;
        } else {
            spans.push(text);
        }
    }
    if spans.is_empty() {
        return Err(malformed("no fields"));
    }
    spans
        .into_iter()
        .map(|span| {
            let (key, value) = plan[span.clone()]
                .split_once(':')
                .filter(|(_, v)| v.is_empty() || v.starts_with([' ', '\n']))
                .ok_or_else(|| malformed("a line that is no field"))?;
            let name = |c: char| c.is_ascii_alphanumeric() || c == '_';
            if key.is_empty() || !key.chars().all(name) {
                return Err(malformed("a line that is no field"));
            }
            Ok(Field {
                key: key.into(),
                value: scalar(value.trim())?,
                span,
            })
        })
        .collect()
}

fn scalar(text: &str) -> Result<Option<String>> {
    if let Some(body) = text.strip_prefix('\'') {
        let body = body.strip_suffix('\'').ok_or_else(|| malformed("quote"))?;
        // Every quote inside is written twice.
        if body.replace("''", "").contains('\'') {
            return Err(malformed("text after a closing quote"));
        }
        return Ok(Some(fold(body, false).replace("''", "'")));
    }
    if let Some(body) = text.strip_prefix('"') {
        let body = body.strip_suffix('"').ok_or_else(|| malformed("quote"))?;
        return unescape(&fold(body, true)).map(Some);
    }
    if matches!(text, "" | "~" | "null" | "Null" | "NULL") {
        return Ok(None);
    }
    let indicator = text.starts_with([
        '[', ']', '{', '}', '&', '*', '!', '|', '>', '%', '@', '`', ',', '#',
    ]);
    let line = fold(text, false);
    let dash = ["- ", "? ", ": "].iter().any(|p| line.starts_with(p));
    if indicator || dash || line.contains(": ") || line.ends_with(':') || line.contains(" #") {
        return Err(malformed("a value that is no plain text"));
    }
    Ok(Some(line))
}

/// YAML line folding: a break is a space, and `n` blank lines are `n` breaks.
fn fold(text: &str, escapes: bool) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for (i, line) in text.split('\n').enumerate() {
        if i == 0 {
            out.push_str(line);
            continue;
        }
        let line = line.trim_start_matches([' ', '\t']);
        if line.is_empty() {
            blank += 1;
            continue;
        }
        let slashes = out.len() - out.trim_end_matches('\\').len();
        if escapes && slashes % 2 == 1 {
            out.pop(); // an escaped break joins the lines
        } else {
            out.truncate(out.trim_end_matches([' ', '\t']).len());
            match blank {
                0 => out.push(' '),
                n => out.push_str(&"\n".repeat(n)),
            }
        }
        blank = 0;
        out.push_str(line);
    }
    out
}

fn unescape(text: &str) -> Result<String> {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Err(malformed("text after a closing quote"));
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        let simple = |c| {
            Some(match c {
                '0' => '\0',
                'a' => '\x07',
                'b' => '\x08',
                't' => '\t',
                'n' => '\n',
                'v' => '\x0b',
                'f' => '\x0c',
                'r' => '\r',
                'e' => '\x1b',
                '"' | '\\' | '/' | ' ' => c,
                _ => return None,
            })
        };
        let escape = chars.next();
        if let Some(c) = escape.and_then(simple) {
            out.push(c);
            continue;
        }
        let digits = match escape {
            Some('x') => 2,
            Some('u') => 4,
            Some('U') => 8,
            _ => return Err(malformed("an unknown escape")),
        };
        let code: String = chars.by_ref().take(digits).collect();
        let code = u32::from_str_radix(&code, 16)
            .ok()
            .filter(|_| code.len() == digits);
        let c = code.and_then(char::from_u32);
        out.push(c.ok_or_else(|| malformed("an unknown escape"))?);
    }
    Ok(out)
}
