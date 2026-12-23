//! A lower bound on a text's token count, read off its bytes.
//!
//! Tokenizing costs hundreds of bytes of memory per byte of text, so a host
//! that only wants to know "can this possibly fit?" must not find out by
//! encoding tens of megabytes. Dividing the text by the longest token gives a
//! bound, but only where every counted byte is sure to end up inside some
//! token. Real tokenizers break that in several ways: a normalizer that
//! shortens text, a splitter that removes its delimiter, an unknown-token
//! fusion that swallows any length, an added token that strips the whitespace
//! beside it, a truncation setting. So this accepts only the shapes whose
//! accounting is known, and gives no bound (zero) for everything else.

use std::collections::HashMap;

use serde_json::Value;
use tokenizers::{ModelWrapper, Tokenizer};

const SPACE_MARK: &str = "\u{2581}";

/// No normalizer accepted here makes a string more than three times longer
/// in UTF-8 (NFC's worst case, and a space becoming [`SPACE_MARK`]).
const MAX_NORMALIZED_GROWTH: usize = 3;

pub(crate) struct TokenBound {
    /// The most bytes one token can stand for.
    longest: usize,
    /// Bytes that always reach a token. An uncovered byte can be dropped or
    /// fused into one unknown token, so it counts for nothing.
    covered: [bool; 256],
    nfc: bool,
    /// An added token strips neighbouring whitespace, in any amount.
    strips_whitespace: bool,
}

/// The character the byte-level alphabet spells `byte` as.
fn byte_level_char(byte: u8) -> char {
    let code = match byte {
        0..=32 => 256 + u32::from(byte),
        127..=160 => 256 + 33 + u32::from(byte - 127),
        173 => 256 + 67,
        _ => u32::from(byte),
    };
    char::from_u32(code).expect("the byte-level alphabet is below U+0144")
}

/// Bytes that occur in no UTF-8 string, which some vocabularies leave out.
fn never_in_utf8(byte: u8) -> bool {
    matches!(byte, 0xC0 | 0xC1 | 0xF5..=0xFF)
}

/// The steps of a serialized normalizer or pre-tokenizer, sequences flattened.
fn steps(value: &Value, out: &mut Vec<Value>) {
    let nested = ["normalizers", "pretokenizers"]
        .iter()
        .find_map(|key| value.get(key).and_then(Value::as_array));
    match nested {
        Some(list) => list.iter().for_each(|step| steps(step, out)),
        None if value.is_null() => {}
        None => out.push(value.clone()),
    }
}

impl TokenBound {
    /// `None` when any part of the pipeline is one this cannot account for.
    pub(crate) fn of(tokenizer: &Tokenizer) -> Option<Self> {
        let ModelWrapper::BPE(bpe) = tokenizer.get_model() else {
            return None;
        };
        // An affix changes the lookup key of a first or last character, so
        // the coverage test below would ask the wrong question.
        let affix = |a: &Option<String>| a.as_deref().is_some_and(|a| !a.is_empty());
        if tokenizer.get_truncation().is_some()
            || affix(&bpe.continuing_subword_prefix)
            || affix(&bpe.end_of_word_suffix)
        {
            return None;
        }

        let mut normalizers = Vec::new();
        steps(
            &serde_json::to_value(tokenizer.get_normalizer()).ok()?,
            &mut normalizers,
        );
        let (mut nfc, mut marks_spaces) = (false, false);
        for step in &normalizers {
            match step["type"].as_str()? {
                "NFC" => nfc = true,
                "Prepend" if step["prepend"] == SPACE_MARK => {}
                "Replace" if step["pattern"]["String"] == " " && step["content"] == SPACE_MARK => {
                    marks_spaces = true
                }
                _ => return None,
            }
        }

        let mut splitters = Vec::new();
        steps(
            &serde_json::to_value(tokenizer.get_pre_tokenizer()).ok()?,
            &mut splitters,
        );
        let mut byte_level = false;
        for step in &splitters {
            match step["type"].as_str()? {
                "ByteLevel" => byte_level = true,
                "Metaspace" if step["replacement"] == SPACE_MARK => marks_spaces = true,
                "Digits" => {}
                "Split"
                    if matches!(
                        step["behavior"].as_str(),
                        Some("Isolated" | "MergedWithPrevious" | "MergedWithNext" | "Contiguous")
                    ) => {}
                _ => return None,
            }
        }
        if byte_level && marks_spaces {
            return None;
        }

        let vocab = bpe.get_vocab();
        let covered = covered_bytes(&vocab, byte_level, marks_spaces, bpe.byte_fallback);
        // NFC rewrites characters before the model sees them, so one missing
        // byte could take characters that were counted as something else.
        let complete = (0..=255u8).all(|b| covered[usize::from(b)] || never_in_utf8(b));
        if nfc && !complete {
            return None;
        }

        // A byte-level vocabulary spells one byte per character.
        let in_model = vocab
            .keys()
            .map(|t| {
                if byte_level {
                    t.chars().count()
                } else {
                    t.len()
                }
            })
            .max()?;
        let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        let in_added = added
            .values()
            .map(|t| {
                if t.normalized && !normalizers.is_empty() {
                    // Matched against its normalized spelling, plus the mark
                    // a `Prepend` step puts in front.
                    MAX_NORMALIZED_GROWTH * t.content.len() + SPACE_MARK.len()
                } else {
                    t.content.len()
                }
            })
            .max()
            .unwrap_or(0);
        let strips_whitespace = added.values().any(|t| t.lstrip || t.rstrip);
        if strips_whitespace && nfc {
            return None;
        }
        Some(Self {
            longest: in_model.max(in_added).max(1),
            covered,
            nfc,
            strips_whitespace,
        })
    }

    /// Fewest tokens `text` can encode to.
    pub(crate) fn min_tokens(&self, text: &str) -> usize {
        let count = |s: &str| s.bytes().filter(|&b| self.covered[usize::from(b)]).count();
        let bytes = if self.nfc {
            // Every ASCII character survives NFC as at least one byte: a
            // canonical decomposition holds at most one, so no two merge. And
            // one composed character stands for at most four input characters,
            // the longest canonical decomposition there is.
            let ascii = text.bytes().filter(u8::is_ascii).count();
            ascii.max(text.chars().count() / 4)
        } else if self.strips_whitespace {
            text.split(char::is_whitespace).map(count).sum()
        } else {
            count(text)
        };
        bytes.div_ceil(self.longest)
    }
}

fn covered_bytes(
    vocab: &HashMap<String, u32>,
    byte_level: bool,
    marks_spaces: bool,
    byte_fallback: bool,
) -> [bool; 256] {
    let mut covered = [false; 256];
    let has = |c: char| vocab.contains_key(c.encode_utf8(&mut [0; 4]) as &str);
    if byte_level {
        for byte in 0..=255u8 {
            covered[usize::from(byte)] = has(byte_level_char(byte));
        }
        return covered;
    }
    let falls_back = |byte: u8| byte_fallback && vocab.contains_key(&format!("<{byte:#04X}>"));
    for byte in 0..128u8 {
        covered[usize::from(byte)] = if byte == b' ' && marks_spaces {
            has('\u{2581}') || SPACE_MARK.bytes().all(falls_back)
        } else {
            has(char::from(byte)) || falls_back(byte)
        };
    }
    // The fallback is taken per character and only when all of its bytes have
    // a token, so one gap uncovers the whole non-ASCII range.
    let non_ascii = (128..=255u8).all(|b| never_in_utf8(b) || falls_back(b));
    covered[128..].fill(non_ascii);
    covered
}

#[cfg(test)]
#[path = "token_bound_tests.rs"]
mod tests;
