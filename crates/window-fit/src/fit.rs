//! The conversation-window fitting operation.

use crate::outcome::WindowFitOutcome;

/// Fit a conversation into a measured length bound.
///
/// `turns` is the conversation in order, oldest first. `has_leading_instruction`
/// marks whether `turns[0]` is an optional leading instruction turn.
/// `bound` is the length that the retained conversation must measure under
/// to leave room for at least one generated unit. `measure` is a
/// caller-supplied callback that measures the whole remaining conversation
/// as a single value; it is never asked to measure a single turn in
/// isolation.
///
/// The outcome drops the fewest turns, oldest first, that bring the measured
/// length under the bound, or every eligible turn when none does. An optional
/// leading instruction turn and the newest turn are never removed, so an
/// outcome that is still at or over the bound is a normal result, not an
/// error.
///
/// `measure` usually renders and tokenizes the whole slice, so it is not
/// called for every possible drop: the drop doubles until a slice fits, then
/// the gap is halved. That relies on a longer slice never measuring shorter.
/// Where a caller breaks it the outcome still fits, but may drop more turns
/// than it had to.
///
/// A measurement of `u64::MAX` is always at or over any bound, so a caller
/// that cannot measure a slice (for example a render failure) may return
/// `u64::MAX` to fail closed: the slice is treated as too long, trimming
/// continues, and the outcome reports no room for generation unless a
/// later slice measures under the bound. Such a slice says nothing about its
/// neighbours (a slice that opens on a tool result may fail between two that
/// render), so each one that could be the answer is measured, once.
///
/// This operation performs no input or output, holds no state between
/// calls, and depends on nothing but its arguments: the same arguments
/// always produce the same outcome.
pub fn fit_conversation_window<T, M>(
    turns: &[T],
    has_leading_instruction: bool,
    bound: u64,
    mut measure: M,
) -> WindowFitOutcome<T>
where
    T: Clone,
    M: FnMut(&[T]) -> u64,
{
    let first_removable = usize::from(has_leading_instruction).min(turns.len());
    let most = turns.len().saturating_sub(first_removable + 1);
    let without = |drop: usize| -> Vec<T> {
        [
            &turns[..first_removable],
            &turns[(first_removable + drop).min(turns.len())..],
        ]
        .concat()
    };
    let outcome = |drop: usize, length: u64| {
        WindowFitOutcome::new(without(drop), length, drop, length < bound)
    };

    let full_length = measure(turns);
    if full_length < bound || most == 0 {
        return outcome(0, full_length);
    }

    // Every drop below `low` is ruled out, and `high` fits once it is set.
    let mut low = 1;
    let mut high = None;
    let mut unmeasurable = vec![false; most + 1];
    let mut drop = 1;
    let shortest_length = loop {
        let length = measure(&without(drop));
        if length < bound {
            high = Some((drop, length));
            break length;
        }
        if length == u64::MAX {
            unmeasurable[drop] = true;
        } else {
            low = drop + 1;
        }
        if drop == most {
            break length;
        }
        drop = (drop * 2).min(most);
    };

    loop {
        let end = high.map_or(most + 1, |(drop, _)| drop);
        let middle = low + end.saturating_sub(low) / 2;
        let Some(drop) = (low..end)
            .filter(|&drop| !unmeasurable[drop])
            .min_by_key(|&drop| drop.abs_diff(middle))
        else {
            break;
        };
        let length = measure(&without(drop));
        if length < bound {
            high = Some((drop, length));
        } else if length == u64::MAX {
            unmeasurable[drop] = true;
        } else {
            low = drop + 1;
        }
    }

    let (drop, length) = high.unwrap_or((most, shortest_length));
    outcome(drop, length)
}
