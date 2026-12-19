//! Caption and lyric text for the two encoders.
//!
//! Transcribed from upstream `acemusic/lm/conditions.py`. Upstream guesses a
//! missing lyric language with py3langid; this port asks the caller for it.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::music::ace_step15::prompt::{encode, with_cap, Encoded};
use crate::{Result, SpeechError};

/// Token limits of the caption and lyric encoders.
const CAPTION_TOKENS: usize = 512;
const LYRIC_TOKENS: usize = 2048;

/// What the language model hands to the diffusion transformer. Metadata
/// fields are its text; empty or placeholder values print as `N/A`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Condition {
    pub caption: String,
    pub lyrics: String,
    pub duration_seconds: f64,
    pub bpm: String,
    pub time_signature: String,
    pub key_scale: String,
    /// A language code such as `en`; only the first of a comma list counts.
    pub vocal_language: String,
}

fn meta(value: &str) -> &str {
    match value.trim() {
        "" | "-1" | "None" | "none" | "null" => "N/A",
        text => text,
    }
}

/// Whether any word sits outside `[section]` tags.
fn has_words(lyrics: &str) -> bool {
    let mut rest = lyrics;
    // Upstream removes `\[[^\]]*\]`: an opening bracket without a closing
    // one stays, and counts as a word.
    while let Some(open) = rest.find('[') {
        if !rest[..open].trim().is_empty() {
            return true;
        }
        let Some(close) = rest[open..].find(']') else {
            return true;
        };
        rest = &rest[open + close + 1..];
    }
    !rest.trim().is_empty()
}

impl Condition {
    /// The language line: `zxx` without sung words, else the given code.
    pub fn language(&self) -> Result<&str> {
        if !has_words(&self.lyrics) {
            return Ok("zxx");
        }
        match self.vocal_language.split(',').next().unwrap_or("").trim() {
            "" | "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A" => {
                Err(SpeechError::Input {
                    why: "lyrics with words need a vocal language code".into(),
                })
            }
            code => Ok(code),
        }
    }

    pub fn caption_text(&self) -> Result<String> {
        if !self.duration_seconds.is_finite() || self.duration_seconds < 0.0 {
            return Err(SpeechError::Input {
                why: "duration must be a finite number of seconds".into(),
            });
        }
        let signature = meta(&self.time_signature).replace("time signature", "");
        Ok(format!(
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n\
             # Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n\
             - duration: {} seconds\n<|endoftext|>\n",
            self.caption,
            meta(&self.bpm),
            match signature.trim() {
                "" => "N/A",
                text => text,
            },
            meta(&self.key_scale),
            self.duration_seconds.ceil() as u64,
        ))
    }

    pub fn lyric_text(&self) -> Result<String> {
        Ok(format!(
            "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n",
            self.language()?,
            self.lyrics
        ))
    }
}

/// `dit/tokenizer/tokenizer.json` with each encoder's limit.
pub struct TextTokenizer {
    caption: Tokenizer,
    lyrics: Tokenizer,
}

impl TextTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        Ok(Self {
            caption: with_cap(&path, CAPTION_TOKENS)?,
            lyrics: with_cap(&path, LYRIC_TOKENS)?,
        })
    }

    /// Caption and lyric ids.
    pub fn encode(&self, condition: &Condition) -> Result<(Encoded, Encoded)> {
        Ok((
            encode(&self.caption, &condition.caption_text()?)?,
            encode(&self.lyrics, &condition.lyric_text()?)?,
        ))
    }
}
