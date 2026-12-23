//! The FIFO generation gate (ROADMAP P1 item 5): admission ordering for the
//! one-generation-at-a-time server.
//!
//! # What problem this solves that the runner mutex did not
//!
//! `RealChatModel` serializes generation on a `std::sync::Mutex`, which
//! gives NO fairness guarantee: a waiter that just arrived can barge past
//! one that has been waiting, so under client concurrency the queue order
//! is arbitrary. Worse, every waiter parks a tokio BLOCKING thread while it
//! spins on that mutex, because the generation itself runs under
//! `spawn_blocking` and blocks on the lock from inside it. Enough
//! concurrent requests pin every blocking thread and the async executor
//! starves.
//!
//! The gate fixes both: admission is a `tokio::sync::Semaphore` of ONE
//! permit whose waiters are granted in the order they arrived (pinned by
//! test, not assumed), and the wait is an ASYNC wait -- a queued request
//! holds no thread at all until its permit arrives, and only then enters
//! `spawn_blocking`, where the runner mutex (kept: it guards the runner,
//! not the order) is uncontended by construction.
//!
//! # Cancellation, and why `acquire` takes the cancel flag
//!
//! A request that disconnects while queued must not wake up into a
//! generation nobody will read. `acquire` checks the flag during the wait and
//! AFTER the permit arrives, and returns `None` when it is set: the permit drops
//! immediately and the caller folds into the same silent-discard path a
//! mid-generation cancel already uses. This is the queued half of
//! `cancel.rs`'s contract; the in-flight half (the lock is held until the
//! cancelled generation actually stops) is unchanged.
//!
//! # Who is gated
//!
//! The gate is reached through [`crate::model::ChatModel::generation_queue`],
//! which defaults to `None`: scripted backends stay exactly as concurrent
//! as they are today (they serialize on nothing, and the integration suite
//! keeps its timing), and `RealChatModel` constructs one at open -- one per
//! RUNNER, so a future multi-runner registry serializes each runner's
//! traffic on its own gate rather than one global one. Each embedding
//! backend owns one too; the CPU encoder's admits a few batches at once
//! ([`GenerationQueue::with_permits`]). The acquisition
//! points are a closed, NON-NESTED set: `run_guarded` (which wraps the
//! guardrail retry loop, so a retry keeps its queue position rather than
//! going back to the tail), the five live-stream spawn sites that bypass
//! it, ollama's `run`, `completions::run_full`, and the embeddings pass.
//! `handler::exec::run_full` itself NEVER acquires -- every caller above it
//! already holds the gate, and a nested acquire on a one-permit semaphore
//! would deadlock.
//!
//! # Depth limit
//!
//! Each request handler reserves a [`QueueTicket`] with [`reserve`] before
//! it plans the request, so a refusal costs no rendering or tokenizing, and
//! the acquisition points above wait on that ticket. Reserving is synchronous
//! and bounded by `--max-queued` ([`DEFAULT_MAX_QUEUED`]), so a flood gets
//! 429 with `Retry-After` while a status line can still say so; checking
//! inside the spawned stream task would come after a 200 was already sent.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::cancel::Cancel;

/// One permit's worth of admission. Holds the semaphore permit for as long
/// as it lives, so dropping it (end of request, abort of the awaiting task)
/// is what admits the next waiter.
#[derive(Clone)]
pub struct GenerationPermit {
    // The async request and detached blocking body can each own a clone. The
    // semaphore slot returns only after the last owner exits, so cancellation
    // cannot admit another model run while this body is still using it.
    _permit: Arc<OwnedSemaphorePermit>,
}

/// How many requests may WAIT behind the active one per runner by default
/// (`--max-queued`). Each waiter holds its parsed request and a connection,
/// so an unbounded queue lets one client pin memory without limit. 64 is far
/// past any interactive use of a one-at-a-time runner, so only a flood is
/// refused.
pub const DEFAULT_MAX_QUEUED: usize = 64;

/// How soon a waiting request notices that its client is gone.
const CANCEL_POLL: std::time::Duration = std::time::Duration::from_millis(250);

/// A FIFO admission gate, one at a time unless built with
/// [`GenerationQueue::with_permits`]. See the module docs.
pub struct GenerationQueue {
    permits: Arc<Semaphore>,
    /// How many permits exist, so the ones in use can be counted.
    slots: usize,
    queued: AtomicUsize,
    /// Waiters allowed at once; 0 means unbounded.
    max_queued: AtomicUsize,
}

/// The queue already holds its `--max-queued` waiters. Callers answer 429
/// with `Retry-After`, before any response body is started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFull;

/// A reserved place in the queue, counted in [`GenerationQueue::queued`]
/// from the moment it is taken. Reserving is synchronous so a handler can
/// refuse with 429 before it commits to a streaming 200; dropping the ticket
/// unused gives the place back.
pub struct QueueTicket {
    queue: Arc<GenerationQueue>,
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.queue.queued.fetch_sub(1, Ordering::Release);
    }
}

impl QueueTicket {
    /// Whether this request has to wait, as far as can be told now: the
    /// requests ahead of it fill every permit. A request between its permit
    /// and its ticket's drop counts twice, so this can say `true` for one that
    /// would have run at once, never `false` for a second one that waits.
    pub(crate) fn would_wait(&self) -> bool {
        self.queue.load() > self.queue.slots
    }

    /// Waits for admission in ARRIVAL order, or returns `None` when the
    /// request was cancelled while queued (client gone: fold into the
    /// silent-discard path rather than starting a generation nobody will
    /// read).
    ///
    /// The cancel check is AFTER the wait, deliberately: checking before
    /// would race a disconnect that lands during the wait, which is exactly
    /// the window the check exists for. The flag is also read DURING the
    /// wait, so an abandoned request gives back its place, prompt and images
    /// without waiting for the generation ahead of it.
    pub async fn acquire(self, cancel: &Cancel) -> Option<GenerationPermit> {
        // One future for the whole wait: a second one would rejoin at the tail.
        let mut admitted = std::pin::pin!(self.queue.permits.clone().acquire_owned());
        let permit = loop {
            tokio::select! {
                biased;
                permit = &mut admitted => break permit,
                // Polled because the flag is a plain bool the decode loop
                // reads; this is a few loads a second per waiter.
                _ = tokio::time::sleep(CANCEL_POLL) => {
                    if cancel.load(Ordering::Acquire) {
                        return None;
                    }
                }
            }
        };
        // The waiter count drops as the permit arrives (or the wait is
        // aborted), so `load()` never counts the active request twice.
        drop(self);
        match permit {
            // The semaphore is never closed here, so the `Err` arm is
            // unreachable in practice; treating it as "no admission" keeps
            // this total rather than propagating an invariant nothing can
            // trigger.
            Ok(permit) if !cancel.load(Ordering::Acquire) => Some(GenerationPermit {
                _permit: Arc::new(permit),
            }),
            _ => None,
        }
    }
}

impl GenerationQueue {
    /// A fresh gate with one permit and [`DEFAULT_MAX_QUEUED`] waiters,
    /// behind an `Arc` because tickets and permits are OWNED (they must
    /// outlive `&self` across a `spawn_blocking` move).
    pub fn shared() -> Arc<Self> {
        Self::with_permits(1)
    }

    /// A gate that admits `slots` requests at once, for a backend whose calls
    /// are independent (the CPU encoder). A backend that owns one runner needs
    /// exactly one.
    pub fn with_permits(slots: usize) -> Arc<Self> {
        let slots = slots.max(1);
        Arc::new(Self {
            permits: Arc::new(Semaphore::new(slots)),
            slots,
            queued: AtomicUsize::new(0),
            max_queued: AtomicUsize::new(DEFAULT_MAX_QUEUED),
        })
    }

    /// Sets how many requests may wait at once; 0 removes the bound. Takes
    /// effect for the next reservation; waiters already queued stay.
    pub fn set_max_queued(&self, max: usize) {
        self.max_queued.store(max, Ordering::Release);
    }

    /// Takes a place in the queue now, or refuses when it already holds its
    /// limit. The compare-exchange loop keeps a burst of concurrent
    /// reservations from overshooting the limit.
    pub fn try_reserve(self: &Arc<Self>) -> Result<QueueTicket, QueueFull> {
        let max = self.max_queued.load(Ordering::Acquire);
        let mut current = self.queued.load(Ordering::Acquire);
        loop {
            if max != 0 && current >= max {
                return Err(QueueFull);
            }
            match self.queued.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(QueueTicket {
                        queue: Arc::clone(self),
                    })
                }
                Err(seen) => current = seen,
            }
        }
    }

    /// Reserves without the limit and waits. For internal callers that are
    /// not admitting a new client request (pool tests, fixtures); request
    /// handlers go through [`Self::try_reserve`] so a full queue is a 429.
    pub async fn acquire(self: &Arc<Self>, cancel: &Cancel) -> Option<GenerationPermit> {
        self.queued.fetch_add(1, Ordering::Release);
        QueueTicket {
            queue: Arc::clone(self),
        }
        .acquire(cancel)
        .await
    }

    /// How many requests are waiting for admission right now. For tests
    /// (deterministic arrival ordering) and for an operator reading a
    /// future metrics surface; not asserted on by production code.
    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }

    /// Requests holding a permit now.
    fn active(&self) -> usize {
        self.slots.saturating_sub(self.permits.available_permits())
    }

    /// How many requests either hold the generation permit or are waiting
    /// for it. This is the pool dispatcher's advisory load metric; unlike
    /// [`Self::queued`], it does not mistake an active runner for an idle one.
    pub fn load(&self) -> usize {
        self.queued.load(Ordering::Acquire) + self.active()
    }
}

/// The live-stream sites' wrap: wait for admission (an ASYNC wait, holding
/// no blocking thread), re-check cancellation, then run the blocking body
/// with the permit held for its whole duration -- matching how long the
/// runner mutex underneath is held, which is the hold the fairness is about.
///
/// Returns `None` when the request was cancelled while queued (the caller
/// does nothing: the client is gone, and an unsent event is the correct
/// silence), `Some(Err)` when the blocking task itself died, and
/// `Some(Ok(v))` with the body's value otherwise. The UNGATED arm (a
/// backend with no queue, i.e. the scripted one) still runs the body under
/// `spawn_blocking` -- these bodies can run for a whole generation, and
/// moving them onto the async executor would park a worker instead of a
/// blocking thread, which is the starvation this module exists to end.
pub(crate) async fn run_gated<T, F>(
    ticket: Option<QueueTicket>,
    cancel: &Cancel,
    body: F,
) -> Option<std::result::Result<T, tokio::task::JoinError>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let permit = match ticket {
        // The `?` is the cancelled-while-queued case: fold to the caller's
        // silence rather than starting a generation nobody will read.
        Some(ticket) => Some(ticket.acquire(cancel).await?),
        None => None,
    };
    Some(run_blocking(permit, body).await)
}

/// The request handlers' admission check: reserve a place on the model's
/// gate (`Ok(None)` for an ungated backend), synchronously, so a full queue
/// is refused before any response, streaming or not, has been started.
pub(crate) fn reserve(
    model: &dyn crate::model::ChatModel,
) -> Result<Option<QueueTicket>, QueueFull> {
    model
        .generation_queue()
        .map(|queue| queue.try_reserve())
        .transpose()
        .inspect_err(|_| model.queue_rejected())
}

/// Waits on a reserved ticket; an ungated backend admits at once.
pub(crate) async fn admit(
    ticket: Option<QueueTicket>,
    cancel: &Cancel,
) -> Option<Option<GenerationPermit>> {
    match ticket {
        Some(ticket) => ticket.acquire(cancel).await.map(Some),
        None => Some(None),
    }
}

/// The message every wire format's 429 carries for [`QueueFull`].
pub(crate) const QUEUE_FULL_MESSAGE: &str = "the generation queue is full; retry shortly";

/// Adds `Retry-After: 2` to a 429 built in a wire format's own error shape,
/// matching the audio and image queues.
pub(crate) fn with_retry_after(mut response: axum::response::Response) -> axum::response::Response {
    response.headers_mut().insert(
        axum::http::header::RETRY_AFTER,
        axum::http::HeaderValue::from_static("2"),
    );
    response
}

/// Runs blocking model work while retaining any permit acquired by an outer
/// request flow. Cloned permits let a guardrail retry loop keep its FIFO place
/// while each detached generation body independently protects active work.
pub(crate) async fn run_blocking<T, F>(
    permit: Option<GenerationPermit>,
    body: F,
) -> std::result::Result<T, tokio::task::JoinError>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    // A dropped JoinHandle does not stop spawn_blocking work that has
    // already started. Keep queue load and admission blocked until that
    // work exits, even if the async response waiter is cancelled.
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        body()
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::{run_blocking, run_gated, GenerationQueue};
    use crate::cancel::new_cancel;

    #[tokio::test]
    async fn dropping_a_waiter_decrements_queue_load() {
        let queue = GenerationQueue::shared();
        let cancel = new_cancel();
        let active = queue
            .acquire(&cancel)
            .await
            .expect("queue admits first work");

        let waiting_queue = queue.clone();
        let waiting_cancel = cancel.clone();
        let waiter = tokio::spawn(async move { waiting_queue.acquire(&waiting_cancel).await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while queue.queued() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("second request reaches the queue");
        assert_eq!(queue.queued(), 1);

        waiter.abort();
        assert!(matches!(waiter.await, Err(error) if error.is_cancelled()));
        assert_eq!(queue.queued(), 0, "cancellation releases its queued count");
        assert_eq!(queue.load(), 1, "the active request still owns the permit");

        drop(active);
        assert_eq!(queue.load(), 0, "the idle queue has no stale load");
    }

    #[tokio::test]
    async fn dropping_run_gated_waiter_keeps_permit_until_blocking_body_exits() {
        let queue = GenerationQueue::shared();
        let cancel = new_cancel();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let waiting_queue = queue.clone();
        let waiter = tokio::spawn(async move {
            run_gated(
                Some(waiting_queue.try_reserve().expect("room")),
                &cancel,
                move || {
                    let _ = started_tx.send(());
                    let _ = release_rx.recv_timeout(Duration::from_secs(10));
                    let _ = finished_tx.send(());
                },
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), started_rx)
            .await
            .expect("blocking body starts")
            .expect("start signal arrives");
        assert_eq!(queue.load(), 1, "body owns the generation permit");

        waiter.abort();
        assert!(waiter.await.expect_err("waiter was aborted").is_cancelled());
        let load_while_body_is_held = queue.load();

        release_tx.send(()).expect("blocking body is still waiting");
        tokio::time::timeout(Duration::from_secs(5), finished_rx)
            .await
            .expect("blocking body exits")
            .expect("finish signal arrives");
        tokio::time::timeout(Duration::from_secs(5), async {
            while queue.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("permit is released after the body exits");

        assert_eq!(
            load_while_body_is_held, 1,
            "dropping the waiter must not release capacity used by a still-running blocking body"
        );
        assert_eq!(queue.load(), 0, "body exit releases the permit");
    }

    #[tokio::test]
    async fn dropping_direct_waiter_keeps_cloned_permit_until_blocking_body_exits() {
        let queue = GenerationQueue::shared();
        let cancel = new_cancel();
        let permit = queue
            .acquire(&cancel)
            .await
            .expect("queue should admit work");
        let blocking_permit = permit.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let waiter = tokio::spawn(async move {
            run_blocking(Some(blocking_permit), move || {
                let _ = started_tx.send(());
                let _ = release_rx.recv_timeout(Duration::from_secs(10));
                let _ = finished_tx.send(());
            })
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), started_rx)
            .await
            .expect("blocking body starts")
            .expect("start signal arrives");
        waiter.abort();
        assert!(waiter.await.expect_err("waiter was aborted").is_cancelled());
        drop(permit);
        assert_eq!(queue.load(), 1, "blocking body still owns the last clone");

        release_tx.send(()).expect("blocking body is still waiting");
        tokio::time::timeout(Duration::from_secs(5), finished_rx)
            .await
            .expect("blocking body exits")
            .expect("finish signal arrives");
        tokio::time::timeout(Duration::from_secs(5), async {
            while queue.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("permit is released after the body exits");
    }
}
