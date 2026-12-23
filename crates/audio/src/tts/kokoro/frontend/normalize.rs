// Tokenization/normalization adapted around the pinned Misaki lexicon contract.
// The Rust fork's integer-only recursive G2P split decimal/ordinal tokens and
// dropped unsupported symbols. This strict scanner keeps each token accountable.
use super::{input, Result, SpeechError};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Punctuation {
    SentenceEnd,
    Pause,
    Opening,
    Closing,
    Quote,
}

impl Punctuation {
    // Scanning and chunking share this classification so an accepted pause
    // cannot be forgotten when reserving a bounded word/punctuation group.
    fn from_char(ch: char) -> Option<Self> {
        Some(match ch {
            '.' | '!' | '?' => Self::SentenceEnd,
            ';' | ':' | ',' | '\u{2014}' | '\u{2026}' => Self::Pause,
            '(' => Self::Opening,
            ')' => Self::Closing,
            '"' => Self::Quote,
            _ => return None,
        })
    }

    pub(super) fn attaches_to_previous(self) -> bool {
        self != Self::Opening
    }

    pub(super) fn ends_sentence(self) -> bool {
        self == Self::SentenceEnd
    }
}

pub(super) struct Token {
    pub word: String,
    pub start: usize,
    pub end: usize,
    pub spoken: Option<String>,
    /// The word is followed by an audible possessive that `word` and `spoken`
    /// leave out.
    pub possessive: bool,
    pub punctuation: Option<Punctuation>,
    pub tag: String,
    pub phones: String,
}

impl Token {
    pub(super) fn opens_group(&self) -> bool {
        self.punctuation == Some(Punctuation::Opening)
            || (self.punctuation == Some(Punctuation::Quote) && self.phones == "\u{201c}")
    }
}

pub(super) fn validate_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(input(
            "text must contain a US English word, number or punctuation",
        ));
    }
    if text.len() > 65_536 {
        return Err(input(
            "text exceeds 65536 UTF-8 bytes; submit shorter requests",
        ));
    }
    for (offset, ch) in text.char_indices() {
        if !(ch.is_ascii_alphanumeric()
            || matches!(
                ch,
                ' ' | '\t'
                    | '\n'
                    | '\r'
                    | '\''
                    | '"'
                    | '('
                    | ')'
                    | '.'
                    | ','
                    | '!'
                    | '?'
                    | ';'
                    | ':'
                    | '-'
                    | '$'
                    | '%'
                    | '&'
                    | '+'
                    | '@'
                    | '/'
                    | '\u{2018}'
                    | '\u{2019}'
                    | '\u{201c}'
                    | '\u{201d}'
                    | '\u{2013}'
                    | '\u{2014}'
                    | '\u{2026}'
                    | '\u{a0}'
            ))
        {
            return Err(SpeechError::Unsupported {why:format!("input character U+{:04X} at byte {offset} is unsupported; use US English ASCII letters and supported punctuation",ch as u32)});
        }
    }
    Ok(())
}
pub(super) fn text(text: &str) -> String {
    let normalized: String = text
        .chars()
        .map(|ch| match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2013}' => '\u{2014}',
            '\u{a0}' => ' ',
            ch => ch,
        })
        .collect();
    normalized.trim().to_string()
}
pub(super) fn tokens(text: &str) -> Result<Vec<Token>> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        let mut spoken = None;
        let mut punctuation = None;
        // End of the word proper, and whether a sounded 's follows it.
        let mut possessive = None;
        if bytes[i].is_ascii_alphabetic() {
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphabetic()
                    || (bytes[i] == b'\''
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_alphabetic())
                    || (bytes[i] == b'-'
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_alphabetic()))
            {
                i += 1;
            }
            if bytes.get(i) == Some(&b'\'') {
                // A trailing possessive apostrophe is part of the lexical word.
                i += 1;
            }
            if i == start + 1 && bytes.get(i) == Some(&b'.') {
                let mut dotted_end = i;
                while dotted_end + 2 < bytes.len()
                    && bytes[dotted_end] == b'.'
                    && bytes[dotted_end + 1].is_ascii_alphabetic()
                    && bytes[dotted_end + 2] == b'.'
                {
                    dotted_end += 2;
                }
                if dotted_end > i {
                    i = dotted_end + 1;
                }
            }
            // Keep abbreviations atomic; the period is not a boundary. The
            // dictionary holds the titles with their period and none of the
            // others, so those are spoken as the word they stand for.
            if bytes.get(i) == Some(&b'.') {
                let expansion = match &text[start..i] {
                    "Dr" | "Mr" | "Mrs" | "Ms" => Some(None),
                    "Prof" => Some(Some("professor")),
                    "Sr" => Some(Some("senior")),
                    "Jr" => Some(Some("junior")),
                    "vs" => Some(Some("versus")),
                    // "St. Louis" against "Main St. is".
                    "St" if text[i + 1..]
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_uppercase()) =>
                    {
                        Some(Some("saint"))
                    }
                    "St" => Some(Some("street")),
                    _ => None,
                };
                if &text[start..i] == "St" && opens_sentence(&text[i + 1..]) {
                    // "Main St. Then he left": the period also ends the
                    // sentence, so it stays a token of its own.
                    spoken = Some("street".to_string());
                } else if let Some(word) = expansion {
                    spoken = word.map(str::to_string);
                    i += 1;
                }
            }
            // An abbreviation keeps its period before a possessive ("Jr.'s",
            // "the U.S.'s", "Apple Inc.'s"), and no sentence ends there.
            let dotted = bytes[i - 1] == b'.';
            if dotted || bytes.get(i) == Some(&b'.') {
                let mark = i + usize::from(!dotted);
                if let Some((end, sounded)) = possessive_end(bytes, mark, dotted) {
                    possessive = Some((i, sounded));
                    i = end;
                }
            }
        } else if bytes[i].is_ascii_digit()
            || bytes[i] == b'$'
            || (bytes[i] == b'-'
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
                && starts_number(&text[..i]))
        {
            let currency = bytes[i] == b'$';
            let negative = bytes[i] == b'-';
            if currency || negative {
                i += 1;
            }
            let num_start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_digit()
                    || (matches!(bytes[i], b',' | b'.')
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_digit()))
            {
                i += 1;
            }
            if num_start == i {
                return Err(input("$ must be followed by a numeric dollar amount"));
            }
            if i < bytes.len()
                && bytes[i] == b':'
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
            {
                return Err(SpeechError::Unsupported {why:"numeric time notation is unsupported; spell the time in US English (for example three forty-five)".into()});
            }
            let number = &text[num_start..i];
            let mut ordinal = false;
            if matches!(bytes.get(i..i + 2), Some(b"st" | b"nd" | b"rd" | b"th")) {
                i += 2;
                ordinal = true;
            }
            if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                return Err(input(
                    "number suffix is unsupported; separate the number and word",
                ));
            }
            let scale_end = if currency && !ordinal {
                scale_words_end(text, i)
            } else {
                i
            };
            let mut scale = text[i..scale_end].to_ascii_lowercase();
            i = scale_end;
            if !scale.is_empty() {
                // "$1.5 million" is 1.5 million dollars. The writer may have
                // named the currency already ("a $5 million-dollar house").
                let (unit, end) = currency_word(text, i).unwrap_or(("dollars", i));
                scale = format!("{scale} {unit}");
                if end > i {
                    i = end;
                    if let Some((end, sounded)) = possessive_end(bytes, i, true) {
                        possessive = Some((i, sounded));
                        i = end;
                    }
                }
            }
            spoken = Some(number_words(number, ordinal, currency, &scale, negative)?);
        } else {
            let ch = text[i..]
                .chars()
                .next()
                .expect("scanner is at a character boundary");
            i += ch.len_utf8();
            match ch {
                ch if Punctuation::from_char(ch).is_some() => {
                    punctuation = Punctuation::from_char(ch)
                }
                '-' => {
                    // Hyphen is a word separator, represented by a supported pause.
                    spoken = Some(String::new());
                }
                '%' | '&' | '+' | '@' => {}
                '/' => {
                    return Err(SpeechError::Unsupported {why:"slash notation is unsupported; write slash or use separate US English words".into()});
                }
                '\'' => {
                    return Err(input(
                        "apostrophe must belong to an English word or contraction",
                    ));
                }
                _ => return Err(input("unrecognized text token")),
            }
        }
        let (word_end, possessive) = possessive.unwrap_or((i, false));
        let mut word = text[start..word_end].to_string();
        if word == "-" {
            word = "\u{2014}".into();
            punctuation = Some(Punctuation::Pause);
            spoken = None;
        }
        out.push(Token {
            word,
            start,
            end: i,
            spoken,
            possessive,
            punctuation,
            tag: String::new(),
            phones: String::new(),
        });
    }
    Ok(out)
}

/// Whether a hyphen after `before` can be a sign. After a word or a number
/// ("COVID-19", "10-20") it is a separator.
fn starts_number(before: &str) -> bool {
    before.chars().next_back().is_none_or(|previous| {
        previous.is_whitespace()
            || matches!(
                Punctuation::from_char(previous),
                Some(Punctuation::Opening | Punctuation::Quote | Punctuation::Pause)
            )
    })
}

/// Whether `rest` begins with a capitalized word that starts sentences and is
/// never a saint's name.
fn opens_sentence(rest: &str) -> bool {
    let rest = rest.trim_start();
    let len = rest
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(rest.len());
    matches!(
        &rest[..len],
        "A" | "An"
            | "And"
            | "As"
            | "At"
            | "But"
            | "By"
            | "For"
            | "From"
            | "He"
            | "Her"
            | "His"
            | "I"
            | "If"
            | "In"
            | "It"
            | "Its"
            | "My"
            | "On"
            | "Our"
            | "She"
            | "So"
            | "That"
            | "The"
            | "Their"
            | "Then"
            | "There"
            | "These"
            | "They"
            | "This"
            | "Those"
            | "To"
            | "We"
            | "When"
            | "With"
            | "You"
            | "Your"
    )
}

/// The end of a possessive whose apostrophe is at `at`, and whether it is
/// sounded ('s). The silent form is a bare apostrophe, taken when `silent`.
fn possessive_end(bytes: &[u8], at: usize, silent: bool) -> Option<(usize, bool)> {
    let word_follows = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_alphanumeric);
    if bytes.get(at) != Some(&b'\'') {
        None
    } else if matches!(bytes.get(at + 1), Some(b's' | b'S')) && !word_follows(at + 2) {
        Some((at + 2, true))
    } else {
        (silent && !word_follows(at + 1)).then_some((at + 1, false))
    }
}

/// The currency word that follows a scaled dollar amount ending at `end`,
/// after a hyphen or whitespace, and where it ends.
fn currency_word(text: &str, end: usize) -> Option<(&'static str, usize)> {
    let rest = &text[end..];
    let word = rest
        .strip_prefix('-')
        .unwrap_or_else(|| rest.trim_start_matches(|c: char| c.is_ascii_whitespace()));
    let len = word
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(word.len());
    let unit = ["dollar", "dollars"]
        .into_iter()
        .find(|unit| word[..len].eq_ignore_ascii_case(unit))?;
    (word.len() < rest.len()).then_some((unit, end + rest.len() - word.len() + len))
}

/// End of the scale words ("million", "hundred thousand") that follow a
/// dollar amount ending at `end`, or `end` when there are none.
fn scale_words_end(text: &str, mut end: usize) -> usize {
    loop {
        let rest = &text[end..];
        let word = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
        let len = word
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(word.len());
        let is_scale = ["hundred", "thousand", "million", "billion", "trillion"]
            .iter()
            .any(|scale| word[..len].eq_ignore_ascii_case(scale));
        if !is_scale || word.len() == rest.len() {
            return end;
        }
        end += rest.len() - word.len() + len;
    }
}

/// `scale` holds the scale words and currency of a dollar amount ("million
/// dollars"), or is empty.
fn number_words(
    number: &str,
    ordinal: bool,
    currency: bool,
    scale: &str,
    negative: bool,
) -> Result<String> {
    let parts: Vec<_> = number.split('.').collect();
    if parts.len() > 2 || (ordinal && (currency || parts.len() != 1)) {
        return Err(input(
            "unsupported numeric format; spell the number in English",
        ));
    }
    let integer = parts[0];
    let groups: Vec<_> = integer.split(',').collect();
    if groups.len() > 1
        && (groups[0].is_empty()
            || groups[0].len() > 3
            || groups.iter().skip(1).any(|g| g.len() != 3))
    {
        return Err(input("numeric commas must separate groups of three digits"));
    }
    let digits = integer.replace(',', "");
    let n: u64 = digits
        .parse()
        .map_err(|_| input("number is outside the supported range"))?;
    if n > 999_999_999 {
        return Err(input("numbers above 999999999 must be written in English"));
    }
    let mut spoken = if ordinal {
        ordinal_words(n)
    } else if !currency
        && parts.len() == 1
        && digits.len() == 4
        && groups.len() == 1
        && (1000..=9999).contains(&n)
    {
        let high = n / 100;
        let low = n % 100;
        if high % 10 == 0 && low < 10 {
            cardinal(n)
        } else if low == 0 {
            format!("{} hundred", cardinal(high))
        } else if low < 10 {
            format!("{} oh {}", cardinal(high), cardinal(low))
        } else {
            format!("{} {}", cardinal(high), cardinal(low))
        }
    } else {
        cardinal(n)
    };
    if currency && scale.is_empty() {
        let cents = if parts.len() == 2 {
            let s = parts[1];
            if s.is_empty() || s.len() > 2 {
                return Err(input("US dollar amounts support one or two decimal places"));
            }
            let c: u64 = s.parse().map_err(|_| input("invalid dollar cents"))?;
            if s.len() == 1 {
                c * 10
            } else {
                c
            }
        } else {
            0
        };
        spoken = format!("{} {}", spoken, if n == 1 { "dollar" } else { "dollars" });
        if cents != 0 {
            let cents = format!(
                "{} {}",
                cardinal(cents),
                if cents == 1 { "cent" } else { "cents" }
            );
            if n == 0 {
                spoken = cents;
            } else {
                spoken.push_str(&format!(" and {cents}"));
            }
        }
    } else if parts.len() == 2 {
        let fraction = parts[1];
        if fraction.is_empty()
            || fraction.len() > 9
            || !fraction.bytes().all(|c| c.is_ascii_digit())
        {
            return Err(input("decimal fractions support one through nine digits"));
        }
        spoken.push_str(" point");
        for digit in fraction.bytes() {
            spoken.push(' ');
            spoken.push_str(&cardinal((digit - b'0') as u64));
        }
    }
    if !scale.is_empty() {
        spoken = format!("{spoken} {scale}");
    }
    if negative {
        spoken = format!("minus {spoken}");
    }
    Ok(spoken)
}
fn cardinal(n: u64) -> String {
    const SMALL: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        return SMALL[n as usize].into();
    }
    if n < 100 {
        return if n % 10 == 0 {
            TENS[(n / 10) as usize].into()
        } else {
            format!("{} {}", TENS[(n / 10) as usize], cardinal(n % 10))
        };
    }
    for (unit, name) in [(1_000_000, "million"), (1000, "thousand"), (100, "hundred")] {
        if n >= unit {
            return if n % unit == 0 {
                format!("{} {name}", cardinal(n / unit))
            } else {
                format!("{} {name} {}", cardinal(n / unit), cardinal(n % unit))
            };
        }
    }
    unreachable!("all integers covered")
}
fn ordinal_words(n: u64) -> String {
    let cardinal = cardinal(n);
    let (prefix, last) = cardinal.rsplit_once(' ').unwrap_or(("", &cardinal));
    let word = match last {
        "zero" => "zeroth".into(),
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        s if s.ends_with('y') => format!("{}ieth", &s[..s.len() - 1]),
        s => format!("{s}th"),
    };
    if prefix.is_empty() {
        word
    } else {
        format!("{prefix} {word}")
    }
}
