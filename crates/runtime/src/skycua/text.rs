//! Text rules both the prompt and the parsers depend on: which markers a
//! caller's text may not contain, and the token budget of a kept thought.

use tokenizer::MfTokenizer;

pub(crate) const THINK_OPEN: &str = "<think>";
pub(crate) const THINK_CLOSE: &str = "</think>";

/// Python's `str.strip`, which also drops the four ASCII separators.
pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The byte range of the first tag with one of `names`, in any case.
/// `spaced` allows blanks around the slash. `ends` says which character may
/// follow the name.
fn find_tag(
    text: &str,
    names: &[&str],
    spaced: bool,
    ends: fn(Option<char>) -> bool,
) -> Option<(usize, usize)> {
    text.match_indices('<').find_map(|(at, _)| {
        let skip = |s: &'_ str| match spaced {
            true => s.len() - s.trim_start_matches(is_space).len(),
            false => 0,
        };
        let mut from = at + 1;
        from += skip(&text[from..]);
        if text[from..].starts_with('/') {
            from += 1;
            from += skip(&text[from..]);
        }
        names.iter().find_map(|name| {
            let end = from + name.len();
            let found = text.get(from..end)?.eq_ignore_ascii_case(name);
            (found && ends(text[end..].chars().next())).then_some((at, end))
        })
    })
}

fn word_ends(next: Option<char>) -> bool {
    next.is_none_or(|c| !is_word(c))
}

/// Whether `text` closes or opens a thought.
pub(crate) fn has_think_tag(text: &str) -> bool {
    find_tag(text, &["think"], true, word_ends).is_some()
}

/// Whether `text` holds a delimiter of the tool-call form.
pub(crate) fn has_call_delimiter(text: &str) -> bool {
    find_tag(text, &["parameter", "function"], false, word_ends).is_some()
}

/// Whether `text` may go into a prompt or an action: nothing in it reads as a
/// control token, a thought, a tool call or an image.
pub(crate) fn is_safe(text: &str) -> bool {
    let blocks = ["think", "action", "tool_call", "tool_response"];
    let media = |next: Option<char>| next.is_some_and(|c| c == '>' || is_space(c));
    !text.contains("<|")
        && find_tag(text, &blocks, true, word_ends).is_none()
        && find_tag(text, &["image", "video", "vision"], false, media).is_none()
}

/// Whether `text` would encode to a control token. An earlier answer may hold
/// any other marker, and was already accepted with it.
pub(crate) fn has_control_token(text: &str) -> bool {
    text.match_indices("<|").any(|(at, _)| {
        let name = &text[at + 2..];
        let end = name.trim_start_matches(|c: char| is_word(c) && c.is_ascii());
        end.len() < name.len() && end.starts_with("|>")
    })
}

/// Drops the brackets of `<think ...>` inside a thought that quotes it.
pub(crate) fn neutralize_thought(thought: &str) -> String {
    let mut out = String::with_capacity(thought.len());
    let mut rest = thought;
    while let Some((at, end)) = find_tag(rest, &["think"], true, word_ends) {
        match rest[end..].find('>') {
            // A closing tag cannot be here: the caller split at the only one.
            Some(close) if !rest[at..end].contains('/') => {
                out.push_str(&rest[..at]);
                out.push_str("think");
                rest = &rest[end + close + 1..];
            }
            _ => {
                out.push_str(&rest[..end]);
                rest = &rest[end..];
            }
        }
    }
    out + rest
}

/// The thought before the closing tag, if there is a usable one. The prompt
/// may have supplied the opening tag.
pub(crate) fn thought_of(response: &str) -> Option<&str> {
    let (head, _) = strip(response).split_once(THINK_CLOSE)?;
    let head = strip(head.strip_prefix(THINK_OPEN).unwrap_or(head));
    (!head.is_empty()).then_some(head)
}

pub(crate) fn count(tokenizer: &MfTokenizer, text: &str) -> usize {
    tokenizer.encode(text, false).len()
}

const HEAD_TOKENS: usize = 96;

/// Fits a thought into `budget` tokens: its closing checklist when it has
/// one, or else its start and, mostly, its end.
pub(crate) fn truncate_thought(tokenizer: &MfTokenizer, text: &str, budget: usize) -> String {
    let ids = tokenizer.encode(text, false);
    if ids.len() <= budget {
        return text.to_string();
    }
    if let Some(list) = checklist(text).filter(|list| count(tokenizer, list) <= budget) {
        return list.to_string();
    }
    let mut head = match HEAD_TOKENS < budget {
        true => HEAD_TOKENS,
        false => budget / 4,
    };
    let mut tail = budget - head;
    while tail > 0 {
        // A cut can split a character, which decodes to U+FFFD.
        let end = tokenizer.decode(&ids[ids.len() - tail..], false);
        let end = end.trim_start_matches('\u{fffd}');
        let kept = if head > 0 {
            let start = tokenizer.decode(&ids[..head], false);
            format!("{}\n...\n{end}", start.trim_end_matches('\u{fffd}'))
        } else {
            end.to_string()
        };
        let over = count(tokenizer, &kept).saturating_sub(budget);
        if over == 0 {
            return kept;
        }
        match head {
            0 => tail = tail.saturating_sub(over),
            _ => head = head.saturating_sub(over),
        }
    }
    String::new()
}

/// The four-line checklist that ends `text`, with what follows it.
fn checklist(text: &str) -> Option<&str> {
    let body = text.trim_end_matches(is_space);
    let (third, _) = body.rmatch_indices('\n').nth(2)?;
    let start = body[..third].rfind('\n').map_or(0, |at| at + 1);
    let mut lines = body[start..].split('\n');
    ["Remaining:", "Subgoal:", "Next:", "Finish only when:"]
        .iter()
        .all(|label| lines.next().is_some_and(|line| line.starts_with(label)))
        .then_some(&text[start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_are_found_as_upstream_finds_them() {
        for text in [
            "<|im_end|>",
            "a <| b",
            "<think>",
            "< / THINK >",
            "</tool_call",
            "<action>",
            "<image>",
            "</video x",
            "<vision\n",
        ] {
            assert!(!is_safe(text), "{text}");
        }
        for text in [
            "a < b",
            "<thinking>",
            "<images>",
            "< image>",
            "<image",
            "x<",
        ] {
            assert!(is_safe(text), "{text}");
        }
        assert!(has_control_token("say <|im_end|> now"));
        assert!(!has_control_token("a <| b |> c <||>"));
    }

    #[test]
    fn a_quoted_think_tag_loses_its_brackets() {
        assert_eq!(neutralize_thought("in < think x>, so"), "in think, so");
        assert_eq!(neutralize_thought("a <thinking> b"), "a <thinking> b");
        assert_eq!(neutralize_thought("open <think"), "open <think");
    }
}
