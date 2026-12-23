//! What a streaming request holds while it waits for the generation gate.
//!
//! A handler plans before it reserves a queue place, so a bad request is a
//! 400 rather than a broken stream. The plan of an image request carries its
//! preprocessed pixels, up to 128 MiB, and up to `--max-queued` requests wait
//! at once: held through the wait, they cost gigabytes beside the model.

use anyllm_translate::openai::ChatCompletionRequest;
use runtime::{CancelFlag, RawDecodeResult, RuntimeError};
use tokenizer::ReasoningEffort;

use super::exec::{stream_blocking, Piece};
use super::plan::{plan, AppState, Planned, ToolSet};
use crate::queue::QueueTicket;

/// A planned turn on its way to the gate.
pub(crate) enum QueuedTurn {
    Ready(Box<Planned>),
    /// The pixels were dropped for the wait. Planning is a pure function of
    /// the request, so the same turn is rebuilt once the gate admits it, which
    /// is what `run_guarded` does for every non-streaming request.
    Replan(Box<ChatCompletionRequest>),
}

impl QueuedTurn {
    /// Only a turn that has images AND has to wait pays for a second
    /// preprocessing pass. At most one waiter at a time can be told it will
    /// not wait (`QueueTicket::would_wait`), so at most one keeps its pixels.
    pub(crate) fn new(
        planned: Planned,
        request: &ChatCompletionRequest,
        ticket: Option<&QueueTicket>,
    ) -> Self {
        if planned.images.is_some() && ticket.is_some_and(QueueTicket::would_wait) {
            return Self::Replan(Box::new(request.clone()));
        }
        Self::Ready(Box::new(planned))
    }

    /// The planned turn. Call with the generation permit held.
    pub(crate) fn admit(self, model: &AppState) -> Result<Planned, RuntimeError> {
        match self {
            Self::Ready(planned) => Ok(*planned),
            // The first plan of this same request succeeded, so a failure
            // here is this server's, not the caller's.
            Self::Replan(request) => plan(model, &request)
                .map_err(|e| RuntimeError::Producer(format!("replanning after the queue: {e}"))),
        }
    }
}

/// `stream_blocking` over a turn that waited at the gate.
pub(crate) fn stream_turn(
    model: &AppState,
    turn: QueuedTurn,
    tools: &ToolSet,
    effort: ReasoningEffort,
    cancel: CancelFlag<'_>,
    on_piece: &mut dyn FnMut(Piece),
) -> Result<(RawDecodeResult, String), RuntimeError> {
    let planned = turn.admit(model)?;
    stream_blocking(
        model,
        &planned.prompt_ids,
        &planned.config,
        planned.images.as_ref(),
        tools,
        effort,
        cancel,
        on_piece,
    )
}
