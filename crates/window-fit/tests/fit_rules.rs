//! Integration tests for the conversation-window fitting rules.

use turbospark_window_fit::fit_conversation_window;

fn char_count_measure(turns: &[&str]) -> u64 {
    turns.iter().map(|t| t.len() as u64).sum()
}

fn turn_count_measure<T>(turns: &[T]) -> u64 {
    turns.len() as u64
}

#[test]
fn a_conversation_already_within_bound_is_left_untouched() {
    let turns = ["system", "hello", "hi there"];
    let outcome = fit_conversation_window(&turns, true, 1_000, char_count_measure);
    assert_eq!(outcome.retained_turns(), turns);
    assert_eq!(outcome.removed_turn_count(), 0);
    assert!(outcome.has_room_for_generation());
}

#[test]
fn a_short_conversation_is_measured_no_more_than_once_per_removal() {
    let turns = ["a", "b", "c", "d"];
    let mut call_count = 0usize;
    let outcome = fit_conversation_window(&turns, false, 2, |t: &[&str]| {
        call_count += 1;
        turn_count_measure(t)
    });
    assert_eq!(outcome.removed_turn_count(), 3);
    assert!(call_count <= 1 + outcome.removed_turn_count());
}

#[test]
fn removal_takes_the_oldest_eligible_turn_first() {
    let turns = ["oldest", "middle-1", "middle-2", "newest"];
    let outcome = fit_conversation_window(&turns, false, 3, turn_count_measure);
    assert_eq!(outcome.retained_turns(), &["middle-2", "newest"]);
}

#[test]
fn a_leading_instruction_turn_and_the_newest_turn_are_never_removed() {
    let turns = ["instruction", "turn1", "turn2", "turn3", "newest"];
    let outcome = fit_conversation_window(&turns, true, 1, turn_count_measure);
    assert_eq!(outcome.retained_turns(), &["instruction", "newest"]);
    assert_eq!(outcome.removed_turn_count(), 3);
}

#[test]
fn an_outcome_still_at_or_over_the_bound_is_returned_when_nothing_eligible_remains() {
    let turns = ["persistent instruction", "final reply"];
    let outcome = fit_conversation_window(&turns, true, 0, char_count_measure);
    assert_eq!(outcome.retained_turns(), turns);
    assert_eq!(outcome.removed_turn_count(), 0);
    assert!(!outcome.has_room_for_generation());
}

#[test]
fn a_single_newest_turn_with_no_leading_instruction_is_never_removed() {
    let turns = ["only turn"];
    let outcome = fit_conversation_window(&turns, false, 0, char_count_measure);
    assert_eq!(outcome.retained_turns(), turns);
    assert_eq!(outcome.removed_turn_count(), 0);
}

#[test]
fn an_empty_conversation_is_returned_unchanged() {
    let turns: [&str; 0] = [];
    let outcome = fit_conversation_window(&turns, false, 0, char_count_measure);
    assert!(outcome.retained_turns().is_empty());
    assert_eq!(outcome.removed_turn_count(), 0);
    assert_eq!(outcome.measured_length(), 0);
}

#[test]
fn an_unmeasurable_sentinel_of_u64_max_fails_closed() {
    // The FFI caller returns u64::MAX when a slice cannot be rendered.
    let turns = ["a", "b", "c"];
    let outcome = fit_conversation_window(&turns, false, u64::MAX, |_: &[&str]| u64::MAX);
    assert_eq!(outcome.retained_turns(), &["c"]);
    assert_eq!(outcome.removed_turn_count(), 2);
    assert_eq!(outcome.measured_length(), u64::MAX);
    assert!(!outcome.has_room_for_generation());
}

/// Each measurement renders the whole conversation through the model's chat
/// template, so one per dropped turn took tens of seconds on a long tool chat.
#[test]
fn a_long_conversation_is_measured_a_handful_of_times() {
    let turns: Vec<usize> = (0..2_000).collect();
    for bound in [2, 300, 1_000, 1_999] {
        let mut calls = 0;
        let outcome = fit_conversation_window(&turns, true, bound, |t: &[usize]| {
            calls += 1;
            turn_count_measure(t)
        });
        let removed = turns.len() + 1 - bound as usize;
        assert_eq!(outcome.removed_turn_count(), removed.min(1_998));
        assert!(calls <= 24, "{calls} measurements at bound {bound}");
    }
}

/// The rule the search has to reproduce: drop one more turn until it fits.
/// Returns the drop, its length, and the last length that was no sentinel.
fn one_turn_at_a_time(lengths: &[u64], bound: u64) -> (usize, u64, Option<u64>) {
    let mut measured = None;
    for (drop, &length) in lengths.iter().enumerate() {
        if length != u64::MAX {
            measured = Some(length);
        }
        if length < bound || drop + 1 == lengths.len() {
            return (drop, length, measured);
        }
    }
    unreachable!("there is always the whole conversation")
}

/// Every length and refusal pattern of a short conversation. A slice the
/// template refuses must not hide a longer one that fits.
#[test]
fn the_search_drops_what_dropping_one_turn_at_a_time_would() {
    const DROPS: usize = 9;
    let turns: Vec<usize> = (0..DROPS).collect();
    for refused in 0u32..(1 << DROPS) {
        let lengths: Vec<u64> = (0..DROPS)
            .map(|drop| match refused >> drop & 1 {
                1 => u64::MAX,
                _ => (DROPS - drop) as u64 * 10,
            })
            .collect();
        for bound in (5..=95).step_by(10) {
            let mut last_measured = None;
            let outcome = fit_conversation_window(&turns, false, bound, |t: &[usize]| {
                let length = lengths[DROPS - t.len()];
                if length != u64::MAX {
                    last_measured = Some(length);
                }
                length
            });
            let (drop, length, measured) = one_turn_at_a_time(&lengths, bound);
            assert_eq!(
                (outcome.removed_turn_count(), outcome.measured_length()),
                (drop, length),
                "refused {refused:b}, bound {bound}"
            );
            assert_eq!(outcome.retained_turns(), &turns[drop..]);
            // The C ABI reports this one when no slice fits.
            if length >= bound {
                assert_eq!(
                    last_measured, measured,
                    "refused {refused:b}, bound {bound}"
                );
            }
        }
    }
}
