//! The humanizer rewrite flow: the byte-exact completion wrapper, the
//! model's sampling recipe, and the post-generation audit.
//!
//! Lives in `foundation` rather than beside its first caller (the CLI's
//! humanize mode) because the bench gates that freeze the model's quality
//! and memory rows need the same wrapper bytes, and because the FFI surface
//! a later Swift "humanizing" section will call is this crate's dependency
//! direction too. Pure: no IO, no Metal, no tokenizer.
//!
//! The model (`cowWhySo/humanizer-12b-mlx-8bit`, a dense Gemma 4 12B) is a
//! RAW COMPLETION rewriter, not a chat model: it takes
//! `instruction + "\n\n" + draft + separator` and ends at EOS. Its
//! publisher is explicit that a chat template breaks it and that `###`
//! must never be a stop string, so the wrapper below is byte-exact and
//! fingerprint-checked, and the stop set stays the tokenizer default
//! (EOS only).

/// The instruction, byte-for-byte from the pinned
/// `prompt_format.json` (`instr` field) at
/// `cowWhySo/humanizer-12b-mlx-8bit` @ baea046b. The embedded newlines are
/// part of the instruction; changing a single byte moves the model off the
/// distribution it was trained with, which is what the fingerprint test
/// below exists to catch.
pub const HUMANIZER_INSTRUCTION: &str = "Rewrite the text below so it reads like a person wrote it, not a language model.\n\nReorganize it as you see fit. Vary sentence length on purpose. Cut hedging,\nthroat-clearing, and any sentence that only announces what comes next.\nPrefer the concrete word over the abstract one. It is fine to sound uneven.\n\nEvery fact, number, unit, date, name and quotation must survive unchanged.";

/// The completion prompt's closing separator, from the same file's `sep`.
pub const HUMANIZER_SEPARATOR: &str = "\n\n### Rewritten:\n\n";

/// The publisher's own integrity check: SHA-256 of the wrapper built around
/// the one-character draft `X`, hex-prefixed. Mirrors
/// `humanizer_support.check_prompt` so a transcription slip cannot ship.
pub const PROMPT_FINGERPRINT: &str = "cc51d66b4c593fbe";

/// Builds the rewrite prompt: instruction, blank line, the draft
/// trimmed of surrounding whitespace, then the separator. Raw completion:
/// the caller encodes this verbatim WITH the tokenizer's BOS, and never
/// through a chat template.
pub fn build_humanize_prompt(draft: &str) -> String {
    format!(
        "{}\n\n{}{}",
        HUMANIZER_INSTRUCTION,
        draft.trim(),
        HUMANIZER_SEPARATOR
    )
}

/// The publisher's recipe, verified against their MLX runner
/// (`humanize_mlx.py`'s `make_sampler(temp=1.0, top_p=0.95, top_k=0,
/// min_p=0.0)`) and `generation_config.json`. The CLI defaults differ in
/// every field that matters (temperature 0.2, top_k 64), so the humanize
/// flow FORCES these rather than inheriting the CLI's.
pub const HUMANIZER_TEMPERATURE: f64 = 1.0;
pub const HUMANIZER_TOP_K: u32 = 0;
pub const HUMANIZER_TOP_P: f64 = 0.95;
pub const HUMANIZER_REPETITION_PENALTY: f64 = 1.0;

/// The model's context window; the publisher's runner refuses any request
/// where prompt + output budget exceeds it.
pub const HUMANIZER_CONTEXT: usize = 8192;

/// The default output budget: about 2.5 rewrites' worth of tokens per
/// draft token, floored and capped per the publisher's usage guide
/// (256..=2048), and always clampable by the caller via `--max-new`.
pub fn default_max_new(draft_tokens: usize) -> u32 {
    // Saturate so an absurd count lands on the cap, not a wrapped floor.
    (draft_tokens.saturating_mul(5) / 2).clamp(256, 2048) as u32
}

// ---------------------------------------------------------------------------
// The audit: what the publisher's own tooling checks after a rewrite.
// ---------------------------------------------------------------------------

/// Which script dominates a text. Latin and CJK are the two the model
/// actually serves (the publisher documents English and Chinese drafts);
/// anything else, or a genuine tie, reports as `Mixed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    Latin,
    Cjk,
    Mixed,
}

/// The rewrite audit: fact (digit) drift, language drift, and verbatim
/// reuse. Every field is a WARNING for the reader, never a correction --
/// the publisher's own numbers say fact slips still happen (44/420 English
/// rewrites flagged, mostly single-word), so the audit's job is to point a
/// proofreader at the right sentences, not to pretend the rewrite is safe.
#[derive(Debug, Clone, PartialEq)]
pub struct RewriteAudit {
    /// Digit runs present in the draft whose count dropped in the rewrite
    /// (each missing OCCURRENCE, so `"37"` dropped twice reports twice).
    pub dropped_numbers: Vec<String>,
    /// Digit runs in the rewrite that the draft does not contain at all.
    pub invented_numbers: Vec<String>,
    /// `Some` when the rewrite's dominant script differs from the draft's
    /// (an English draft rewritten in Chinese, or the reverse).
    pub language_drift: bool,
    /// The share of the rewrite's 5-grams that appear verbatim in the draft.
    /// The unit is a word, or one ideograph in Chinese.
    pub reuse_ratio: f64,
    /// The `reuse_ratio` above which this rewrite is flagged. It depends on
    /// the rewrite's script, so read [`RewriteAudit::reuse_flagged`] rather
    /// than comparing against a constant.
    pub reuse_threshold: f64,
}

/// The reuse level above which the audit flags verbatim copying. The model
/// was RL-penalized above 0.22 (median 0.165).
pub const REUSE_FLAG_THRESHOLD: f64 = 0.22;

/// The same level for a rewrite that is mostly Chinese. Five ideographs are
/// only two or three words, so honest rewrites share more of them. This is
/// the publisher's own resample level for this 5-gram unit (`--max-copy` in
/// their `USAGE.md` batch script).
pub const REUSE_FLAG_THRESHOLD_CJK: f64 = 0.35;

/// Extracts the maximal runs of ASCII digits ("Arabic numerals") from a
/// document. Runs, not individual digits, because `37` vs `3` `7` is the
/// fact slip that matters; the count of each run is what the audit diffs.
fn digit_runs(text: &str) -> Vec<String> {
    let mut runs = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_ascii_digit() {
            current.push(c);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs
}

/// Counts each distinct run.
fn count_runs(runs: &[String]) -> std::collections::HashMap<String, usize> {
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for run in runs {
        *counts.entry(run.clone()).or_insert(0) += 1;
    }
    counts
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF      // CJK Unified Ideographs
        | 0x3400..=0x4DBF    // Extension A
        | 0x20000..=0x2A6DF  // Extension B
        | 0x3000..=0x303F    // CJK punctuation
        | 0xFF00..=0xFFEF    // fullwidth forms
    )
}

/// Dominant script by letter count. Only letters vote (digits and
/// punctuation are script-neutral); fewer than 4 voting characters is
/// undecidable and reports `Mixed`.
fn dominant_script(text: &str) -> Script {
    let mut latin = 0usize;
    let mut cjk = 0usize;
    for c in text.chars() {
        if c.is_ascii_alphabetic() {
            latin += 1;
        } else if is_cjk(c) {
            cjk += 1;
        }
    }
    if latin + cjk < 4 {
        return Script::Mixed;
    }
    match latin.cmp(&cjk) {
        std::cmp::Ordering::Greater => Script::Latin,
        std::cmp::Ordering::Less => Script::Cjk,
        std::cmp::Ordering::Equal => Script::Mixed,
    }
}

/// Whether `c` is a Chinese character proper. Narrower than [`is_cjk`],
/// whose fullwidth forms include letters and digits that belong to a word.
fn is_ideograph(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0x20000..=0x2A6DF)
}

/// Lowercased word tokens: the units the 5-gram reuse check compares. Each
/// ideograph is a token of its own, because Chinese has no spaces and a whole
/// clause would otherwise count as one word.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for run in text.split(|c: char| !c.is_alphanumeric()) {
        let mut rest = run;
        while let Some(at) = rest.find(is_ideograph) {
            let end = at + rest[at..].chars().next().map_or(0, char::len_utf8);
            out.extend([&rest[..at], &rest[at..end]].map(str::to_lowercase));
            rest = &rest[end..];
        }
        out.push(rest.to_lowercase());
    }
    out.retain(|w| !w.is_empty());
    out
}

/// The share of the rewrite's 5-grams (see [`words`]) that appear verbatim in
/// the draft. A rewrite with fewer than 5 words scores 0.0 (nothing to
/// copy yet).
fn reuse_ratio(draft: &str, rewrite: &str) -> f64 {
    let draft_grams: std::collections::HashSet<[String; 5]> = {
        let w = words(draft);
        if w.len() < 5 {
            return 0.0;
        }
        (0..=w.len() - 5)
            .map(|i| {
                [
                    w[i].clone(),
                    w[i + 1].clone(),
                    w[i + 2].clone(),
                    w[i + 3].clone(),
                    w[i + 4].clone(),
                ]
            })
            .collect()
    };
    let rw = words(rewrite);
    if rw.len() < 5 {
        return 0.0;
    }
    let total = rw.len() - 4;
    let copied = (0..=rw.len() - 5)
        .filter(|&i| {
            draft_grams.contains(&[
                rw[i].clone(),
                rw[i + 1].clone(),
                rw[i + 2].clone(),
                rw[i + 3].clone(),
                rw[i + 4].clone(),
            ])
        })
        .count();
    copied as f64 / total as f64
}

/// Audits a rewrite against its draft. Pure: no IO, no allocation beyond
/// the report, so the CLI, a test, and later the FFI can all call it.
pub fn audit_rewrite(draft: &str, rewrite: &str) -> RewriteAudit {
    let (draft_counts, rewrite_counts) = (
        count_runs(&digit_runs(draft)),
        count_runs(&digit_runs(rewrite)),
    );
    let mut dropped_numbers = Vec::new();
    for (run, want) in &draft_counts {
        let got = rewrite_counts.get(run).copied().unwrap_or(0);
        for _ in got..*want {
            dropped_numbers.push(run.clone());
        }
    }
    let mut invented_numbers = Vec::new();
    for (run, got) in &rewrite_counts {
        // Repeating a number the draft has is not inventing one.
        if !draft_counts.contains_key(run) {
            invented_numbers.extend(std::iter::repeat_n(run.clone(), *got));
        }
    }
    dropped_numbers.sort();
    invented_numbers.sort();
    RewriteAudit {
        dropped_numbers,
        invented_numbers,
        language_drift: dominant_script(draft) != dominant_script(rewrite),
        reuse_ratio: reuse_ratio(draft, rewrite),
        reuse_threshold: match dominant_script(rewrite) {
            Script::Cjk => REUSE_FLAG_THRESHOLD_CJK,
            Script::Latin | Script::Mixed => REUSE_FLAG_THRESHOLD,
        },
    }
}

impl RewriteAudit {
    /// Whether the rewrite copies enough of the draft to say so.
    pub fn reuse_flagged(&self) -> bool {
        self.reuse_ratio > self.reuse_threshold
    }

    /// The stderr report lines. Empty when the rewrite is clean; one line
    /// per finding otherwise, so stdout can stay pipeable rewritten text.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.dropped_numbers.is_empty() {
            out.push(format!(
                "numbers dropped from the draft: {}",
                self.dropped_numbers.join(", ")
            ));
        }
        if !self.invented_numbers.is_empty() {
            out.push(format!(
                "numbers not in the draft: {}",
                self.invented_numbers.join(", ")
            ));
        }
        if self.language_drift {
            out.push(
                "language drift: the rewrite's dominant script differs from the draft's; \
                 consider resampling"
                    .to_string(),
            );
        }
        if self.reuse_flagged() {
            out.push(format!(
                "verbatim reuse {:.3} above the {:.2} flag level; the rewrite leans on the \
                 draft's own phrasing",
                self.reuse_ratio, self.reuse_threshold
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapper_matches_the_publisher_fingerprint() {
        // sha256(build_prompt(pf, "X")) must start with the pinned prefix.
        // `sha2` is a dev-dependency; the fingerprint is the whole reason
        // the instruction is vendored as a const rather than read from a
        // file that could drift.
        use sha2::{Digest, Sha256};
        let prompt = build_humanize_prompt("X");
        let digest = Sha256::digest(prompt.as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert!(
            hex.starts_with(PROMPT_FINGERPRINT),
            "wrapper fingerprint {hex} does not start with {PROMPT_FINGERPRINT}"
        );
    }

    #[test]
    fn wrapper_trims_the_draft_and_keeps_inner_whitespace() {
        let prompt = build_humanize_prompt("  hello\nworld  \n");
        assert!(prompt.starts_with(HUMANIZER_INSTRUCTION));
        assert!(prompt.ends_with(HUMANIZER_SEPARATOR));
        assert!(
            prompt.contains("\n\nhello\nworld\n\n### Rewritten:"),
            "unexpected wrapper: {prompt:?}"
        );
    }

    #[test]
    fn default_budget_floors_caps_and_scales() {
        assert_eq!(default_max_new(1), 256);
        assert_eq!(default_max_new(100), 256);
        assert_eq!(default_max_new(1000), 2048);
        assert_eq!(default_max_new(4000), 2048);
        assert_eq!(default_max_new(400), 1000);
    }

    #[test]
    fn default_budget_saturates_instead_of_wrapping() {
        // A wrapping `* 5` turns a huge count into a small one, which
        // clamps to the 256 floor in release (and panics in debug) rather
        // than the 2048 cap the input deserves.
        assert_eq!(default_max_new(usize::MAX), 2048);
        assert_eq!(default_max_new(usize::MAX / 5 + 1), 2048);
    }

    #[test]
    fn digit_audit_reports_dropped_and_invented() {
        let audit = audit_rewrite(
            "37 complaints and 12 emails in 2024, cost $5,000",
            "There were complaints and emails in 2024, about $5,000 overall, maybe 9 files",
        );
        assert_eq!(audit.dropped_numbers, vec!["12", "37"]);
        assert_eq!(audit.invented_numbers, vec!["9"]);
        assert!(!audit.language_drift);
    }

    #[test]
    fn digit_audit_is_quiet_when_numbers_survive() {
        let audit = audit_rewrite(
            "37 complaints and 12 emails",
            "12 emails arrived; 37 complaints followed",
        );
        assert!(audit.dropped_numbers.is_empty());
        assert!(audit.invented_numbers.is_empty());
        assert!(audit.warnings().is_empty());
    }

    #[test]
    fn language_drift_fires_on_script_flip() {
        assert!(audit_rewrite("Hello there, friend.", "你好，朋友。").language_drift);
        assert!(audit_rewrite("你好，朋友。", "Hello there, friend.").language_drift);
        assert!(!audit_rewrite("Bonjour l'ami.", "Hello there, friend.").language_drift);
    }

    #[test]
    fn reuse_ratio_flags_verbatim_spans() {
        let draft =
            "the committee reviewed the quarterly budget projections and then adjourned for lunch";
        // Identical text: everything is a copied 5-gram.
        let same = audit_rewrite(draft, draft);
        assert!(
            same.reuse_ratio > REUSE_FLAG_THRESHOLD,
            "{}",
            same.reuse_ratio
        );
        // A real rewrite shares almost no 5-grams.
        let fresh = audit_rewrite(
            draft,
            "lunch came after the committee finished going over budget numbers for the quarter",
        );
        assert!(
            fresh.reuse_ratio <= REUSE_FLAG_THRESHOLD,
            "{}",
            fresh.reuse_ratio
        );
        // Short texts have nothing to flag.
        assert_eq!(
            audit_rewrite("one two three", "one two three").reuse_ratio,
            0.0
        );
    }

    /// Chinese has no spaces, so a clause used to count as one "word": a
    /// four-clause paragraph had four of them and could never reach a 5-gram.
    #[test]
    fn reuse_ratio_counts_each_ideograph_as_a_word() {
        let draft = "\u{516c}\u{53f8}\u{4e0a}\u{5b63}\u{5ea6}\u{6536}\u{5165}\u{589e}\
                     \u{957f}\u{4e86}\u{4e24}\u{6210}\u{3002}\u{65b0}\u{4ea7}\u{54c1}\
                     \u{5356}\u{5f97}\u{5f88}\u{597d}\u{ff0c}\u{5ba2}\u{6237}\u{4e5f}\
                     \u{5f88}\u{6ee1}\u{610f}\u{ff0c}\u{6211}\u{4eec}\u{660e}\u{5e74}\
                     \u{4f1a}\u{7ee7}\u{7eed}\u{6295}\u{5165}\u{3002}";
        let same = audit_rewrite(draft, draft);
        assert_eq!(same.reuse_ratio, 1.0);
        assert!(same.warnings().iter().any(|w| w.contains("verbatim reuse")));

        let paraphrase = "\u{4e0a}\u{4e2a}\u{5b63}\u{5ea6}\u{8425}\u{6536}\u{6da8}\u{4e86}\
                          \u{767e}\u{5206}\u{4e4b}\u{4e8c}\u{5341}\u{3002}\u{65b0}\u{54c1}\
                          \u{9500}\u{8def}\u{4e0d}\u{9519}\u{ff0c}\u{987e}\u{5ba2}\u{53cd}\
                          \u{9988}\u{79ef}\u{6781}\u{ff0c}\u{660e}\u{5e74}\u{6295}\u{5165}\
                          \u{53ea}\u{589e}\u{4e0d}\u{51cf}\u{3002}";
        let fresh = audit_rewrite(draft, paraphrase);
        assert_eq!(fresh.reuse_ratio, 0.0);
        assert!(fresh.warnings().is_empty(), "{:?}", fresh.warnings());

        // Latin words and ideographs in one text: both kinds of token count.
        let mixed = "\u{6211}\u{4eec}\u{7528} Slack \u{548c} Notion \u{540c}\u{6b65}\
                     \u{8fdb}\u{5ea6}\u{ff0c}\u{6bcf}\u{5468} review \u{4e00}\u{6b21}\
                     \u{3002}";
        assert_eq!(words(mixed).len(), 15);
        assert_eq!(audit_rewrite(mixed, mixed).reuse_ratio, 1.0);
    }

    /// The flag level follows the script: 0.22 for words, 0.35 for ideographs.
    #[test]
    fn the_reuse_flag_level_follows_the_script() {
        let zh = |ratio| RewriteAudit {
            reuse_ratio: ratio,
            ..audit_rewrite("", "\u{4f60}\u{597d}\u{670b}\u{53cb}\u{4eec}")
        };
        let en = |ratio| RewriteAudit {
            reuse_ratio: ratio,
            ..audit_rewrite("", "plain English words")
        };
        assert!(!zh(0.35).reuse_flagged() && zh(0.36).reuse_flagged());
        assert!(!en(0.22).reuse_flagged() && en(0.23).reuse_flagged());
        assert!(zh(0.36)
            .warnings()
            .iter()
            .any(|w| w.contains("above the 0.35 flag level")));
    }

    #[test]
    fn a_repeated_draft_number_is_not_invented() {
        let audit = audit_rewrite(
            "Revenue grew 15 percent in 2026.",
            "In 2026 revenue rose. Fifteen? Yes, 15 percent, the best of 2026.",
        );
        assert!(audit.invented_numbers.is_empty(), "{audit:?}");
        assert!(audit.dropped_numbers.is_empty(), "{audit:?}");
        // An absent run is still reported, once per occurrence.
        let audit = audit_rewrite("15 percent in 2026", "15 percent in 2026, or 7 or 7");
        assert_eq!(audit.invented_numbers, vec!["7", "7"]);
        // A repeat does not hide a dropped number.
        let audit = audit_rewrite("Between 3 and 5 files", "5 files, or 5 of them");
        assert_eq!(audit.dropped_numbers, vec!["3"]);
        assert!(audit.invented_numbers.is_empty());
    }
}
