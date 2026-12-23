//! Removes the words two neighbouring windows both heard.
//!
//! Each window decodes on its own and begins with the last second of the one
//! before, so a word spoken there is in both texts. The decode has no word
//! times, so the repeat is found in the text: the longest run that ends the
//! earlier window and begins the later one. A word the cut itself changed does
//! not compare equal and stays, because removing words that were said is worse
//! than repeating one.

use std::ops::RangeInclusive;

/// How many words a repeat can have. One word alone is often really said
/// twice, and one second holds no more than this many.
const WORDS: RangeInclusive<usize> = 2..=8;
/// The same for a script written without spaces, compared by character. Two
/// characters are one common word there.
const CHARACTERS: RangeInclusive<usize> = 3..=12;

/// A word, or one character of a script written without spaces.
struct Unit {
    /// Lowercase letters and digits only: a cut sentence ends its copy with a
    /// period the other copy lacks.
    folded: String,
    character: bool,
    /// Byte offset after the unit and the punctuation that follows it.
    end: usize,
}

fn is_unspaced(c: char) -> bool {
    matches!(c,
        '\u{3005}'..='\u{3007}' // Han repeat mark, closing mark and zero
        | '\u{3040}'..='\u{30ff}' // Hiragana, Katakana
        | '\u{31f0}'..='\u{31ff}'
        | '\u{ff66}'..='\u{ff9f}'
        | '\u{3400}'..='\u{4dbf}' // Han
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{3134f}')
}

fn units(text: &str) -> Vec<Unit> {
    let mut units: Vec<Unit> = Vec::new();
    let mut in_word = false;
    let mut after_space = true;
    for (at, c) in text.char_indices() {
        let end = at + c.len_utf8();
        if c.is_whitespace() {
            in_word = false;
            after_space = true;
            continue;
        }
        if c.is_alphanumeric() {
            let character = is_unspaced(c);
            if character || !in_word {
                units.push(Unit {
                    folded: String::new(),
                    character,
                    end,
                });
            }
            in_word = !character;
            let unit = units.last_mut().expect("a unit was just added or is open");
            unit.folded.extend(c.to_lowercase());
            unit.end = end;
            after_space = false;
        } else if !after_space {
            // Punctuation goes with what it follows. An opening mark follows
            // a space, and so stays with the text after it.
            if let Some(unit) = units.last_mut() {
                unit.end = end;
            }
        }
    }
    units
}

/// `next` without the words it repeats from the end of `previous`.
pub(super) fn without_repeat<'a>(previous: &str, next: &'a str) -> &'a str {
    let (left, right) = (units(previous), units(next));
    let longest = left.len().min(right.len()).min(*CHARACTERS.end());
    for count in (1..=longest).rev() {
        let (tail, head) = (&left[left.len() - count..], &right[..count]);
        let allowed = if head.iter().all(|unit| unit.character) {
            CHARACTERS
        } else {
            WORDS
        };
        if allowed.contains(&count)
            && tail
                .iter()
                .map(|u| &u.folded)
                .eq(head.iter().map(|u| &u.folded))
        {
            return next[head[count - 1].end..].trim_start();
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::without_repeat;

    #[test]
    fn words_heard_by_both_windows_are_kept_once() {
        for (previous, next, want) in [
            // The cut ends the earlier copy with a period the later one lacks.
            (
                "we went to The Store.",
                "the store was closed",
                "was closed",
            ),
            ("one two three four", "three, four, five", "five"),
            ("it said \"don't stop\"", "don't stop now", "now"),
            ("and then he left", "then he left", ""),
            // No spaces, so the characters are compared.
            (
                "\u{6211}\u{4eec}\u{53bb}\u{4e86}\u{5546}\u{5e97}\u{3002}",
                "\u{53bb}\u{4e86}\u{5546}\u{5e97}\u{ff0c}\u{5173}\u{95e8}",
                "\u{5173}\u{95e8}",
            ),
            // The longest match, not the first: "a b a b" ends in both.
            ("x a b a b", "a b a b c", "c"),
        ] {
            assert_eq!(
                without_repeat(previous, next),
                want,
                "{previous:?} {next:?}"
            );
        }
    }

    #[test]
    fn text_that_may_be_spoken_twice_is_kept() {
        for (previous, next) in [
            ("we went to the store", "it was closed"),
            // One word, or a two-character one, is too weak to call a repeat.
            ("he said no", "no she did not"),
            ("\u{8c22}\u{8c22}", "\u{8c22}\u{8c22}\u{4f60}"),
            // The repeat mark is a character of the word, not a word itself.
            ("\u{6642}\u{3005}", "\u{6642}\u{3005}\u{96e8}"),
            // Equal words that do not touch the boundary.
            ("the store was open", "the store was closed"),
            ("", "the store"),
            // Punctuation alone matches nothing.
            ("- -", "- - so"),
            // Far more than the one second both windows heard.
            ("a b c d e f g h i j k l", "a b c d e f g h i j k l m"),
        ] {
            assert_eq!(without_repeat(previous, next), next, "{previous:?}");
        }
    }
}
