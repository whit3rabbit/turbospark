//! The opaque session handle, and the one piece of this crate whose SHAPE is
//! load-bearing rather than incidental.
//!
//! **THE CANCEL FLAG LIVES OUTSIDE THE MUTEX, AND THAT IS THE WHOLE DESIGN.**
//! A GUI runs generation on a background thread, which holds the engine lock
//! for the entire turn, and presses Stop on the main thread. If the flag were
//! inside the lock, `ts_session_cancel` would block until the generation it
//! is trying to stop had finished -- a Stop button that works only once the
//! model is done, i.e. a deadlock the user experiences as a frozen window.
//! The `AtomicBool` is reachable without the lock, so cancelling is
//! wait-free.
//!
//! The corollary is that `Session` must be `Sync` while `RealForwardRunner`
//! is not. `Mutex` supplies that, and it is the same arrangement
//! `crates/server`'s `RealChatModel` uses for the same reason: one runner per
//! process, `&mut self` to decode, so callers queue rather than run.
//!
//! **`Session` IS A THIN, CLONEABLE HANDLE OVER `SessionCore`, AND THAT SPLIT
//! IS WHAT LETS `ts_server_start` SHARE THE MODEL WITHOUT OPENING A SECOND
//! ONE.** `SessionCore` carries the engine, the tokenizer and everything
//! resolved at open; `Session` is an `Arc<SessionCore>` newtype. Field access
//! through `Session` reaches `SessionCore` by ordinary `Deref` autoref, so
//! every existing `session.tokenizer` / `session.engine` / ... call site
//! needed no change. What the split buys: `Session::core` hands out an
//! `Arc<SessionCore>` clone that `crate::server::Server` can hold on its own
//! background thread, independent of the opaque `TsSession *`'s lifetime --
//! `ts_session_close` drops the caller's `Arc` reference, and the underlying
//! engine stays alive for as long as a running server (or any other clone)
//! still holds one. Opening a SECOND `RealForwardRunner` to serve the same
//! install through HTTP was considered and declined: it would double the
//! resident mapping and the Metal pipeline compile for an install that can
//! already be double-digit gigabytes, on a machine the GUI itself is running
//! on.

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use selection::ShapingConfig;
use tokenizer::MfTokenizer;

use crate::wire::SessionInfo;

/// What a session decodes through.
///
/// `Scripted` is NOT in `turbospark.h` and is deliberately not reachable
/// from C. It exists so this crate's own tests can drive the whole generate
/// path -- the channel split, the cancel plumbing, the event callback,
/// the result JSON -- on any platform and with no multi-gigabyte install.
/// The alternative was testing the FFI layer only against a real model,
/// which would mean the threading contract above was covered by nothing.
pub(crate) enum Engine {
    #[cfg(target_os = "macos")]
    Real(Box<runtime::RealForwardRunner>),
    Scripted(Box<runtime::ScriptedLogitProducer>),
}

/// Everything one opened model needs. Shared, never mutated by value after
/// construction -- interior mutability (`Mutex`, the cancel `AtomicBool`) is
/// how a clone reaches the live state.
///
/// `pub` rather than `pub(crate)` only because `Session`'s `Deref::Target`
/// must be at least as visible as `Session` itself; every FIELD stays
/// `pub(crate)`, so nothing outside this crate can actually read one.
pub struct SessionCore {
    /// The engine, serialized. A turn holds this for its whole duration.
    pub(crate) engine: Mutex<Engine>,
    pub(crate) tokenizer: MfTokenizer,
    /// Read by the decode loop's predicate, set by `ts_session_cancel` from
    /// any thread. `Arc` because the predicate closure outlives the borrow
    /// of the session inside `ts_generate`.
    pub(crate) cancel: Arc<AtomicBool>,
    /// Resolved sampling defaults are per CALL, so nothing is cached here;
    /// what IS cached is everything resolved at open, which a later call
    /// must not re-derive.
    pub(crate) info: SessionInfo,
    /// The RESOLVED context window. Read from here and never from a
    /// request: under `auto` the request carries no number, and the KV cache
    /// was allocated at this one.
    pub(crate) max_context: u32,
    /// Resolved once at open, because resolving per turn would let Low Power
    /// Mode toggling mid-conversation change the pace for reasons the caller
    /// never asked about.
    pub(crate) rate: runtime::RateControl,
    /// How many tokens a speculative round proposes, or `None` when this
    /// session does not draft ahead. Resolved at open, where the drafter's
    /// state is allocated.
    ///
    /// **A block here is necessary and not sufficient**: `generate` also
    /// gates on the TURN (`generate::turn_block`): a block drafter serves
    /// temperature 0 only, and a rate-capped turn decodes sequentially. A
    /// plain `usize`
    /// rather than a `runtime::SpeculationPlan` because that type is
    /// macOS-only and this struct is not; the human-readable half of the
    /// plan is already carried in `info.speculation`.
    pub(crate) speculation_block: Option<usize>,
    /// Whether `speculation_block` is a CAP the adaptive depth controller
    /// moves under rather than a fixed round size. Meaningful only when the
    /// block is `Some`; kept beside it as a plain `bool` for the same reason
    /// the block is a plain `usize`.
    pub(crate) speculation_adaptive: bool,
    /// Whether `speculation_block` drafts with the STEP drafter (an MTP
    /// head), whose sampled rounds are exact rejection sampling, so a
    /// sampled turn speculates too. `false` for a block drafter (temperature
    /// 0 only) and when there is no block. A plain `bool` for the same
    /// reason the block is a plain `usize`.
    pub(crate) speculation_step_drafter: bool,
    /// The guard tier this session actually opened under (vision memory
    /// sidecar Part B3). Carried so a later image's pixel-budget clamp
    /// resolves against the SAME tier `maxContext` did, never a second,
    /// possibly different one (Gotcha 12's rule, applied to a third call).
    pub(crate) load_policy: runtime::LoadPolicy,
    /// What this install already commits before KV --
    /// `runtime::committed_bytes(dir)`, the same value `maxContext`
    /// resolved against.
    pub(crate) committed_bytes: u64,
    /// This session's own KV cache at [`Self::max_context`], i.e.
    /// `ContextPlan::kv_bytes`.
    pub(crate) kv_bytes: u64,
    /// What an in-process server answers for `ChatModel::vision`, resolved at
    /// open. Outside `engine` because the server asks from an async worker
    /// while a turn holds that lock (`server_model::resolve_vision`).
    pub(crate) server_vision: Option<turbospark_server::vision::VisionInfo>,
}

impl SessionCore {
    /// Raises the cancel flag. Wait-free, and safe from any thread.
    pub(crate) fn cancel(&self) {
        // `Release` pairs with the decode loop's `Acquire`: everything this
        // thread did before pressing Stop is visible to the thread that
        // observes the flag. Nothing here depends on that today, but a
        // `Relaxed` store would be a promise this type should not make.
        self.cancel.store(true, Ordering::Release);
    }

    /// Clears the flag. Called once at the entry of every generation, BEFORE
    /// any wait (the process-wide heavy-work gate, the engine lock), so a
    /// Stop pressed after the last turn ended cannot cancel the next one,
    /// while a Stop pressed WHILE this call is queued still sticks.
    pub(crate) fn arm(&self) {
        self.cancel.store(false, Ordering::Release);
    }

    /// Overrides the prefix-reuse decision this session opened with, on the
    /// terms `ts_server_start` resolved.
    ///
    /// **WHY THIS EXISTS.** `ts_session_open` resolves prefix reuse to `true`
    /// by default, because a bare session is one owner's and is multi-turn by
    /// construction. That is the wrong default for the same session once a
    /// server is attached to it: from that moment the KV cache is reachable
    /// by every client of that server, it is not partitioned by API key, and
    /// a match against ANOTHER client's prompt becomes observable through
    /// response timing. `turbospark-server` therefore defaults the same
    /// setting OFF, and a host that starts an in-process server had no way to
    /// reach that posture -- the session was already open and already on.
    ///
    /// Takes the engine lock, so it is ordered against a generation like any
    /// other mutation. Called at attach, where no turn is in flight.
    pub(crate) fn set_prefix_reuse_for_server(&self, enabled: bool) {
        #[cfg(target_os = "macos")]
        if let Ok(mut engine) = self.engine.lock() {
            if let Engine::Real(runner) = &mut *engine {
                runner.set_prefix_reuse(enabled);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = enabled;
    }

    /// The flag the decode loop polls, without clearing it. Re-arming here
    /// would discard a Stop that arrived during the queue wait.
    pub(crate) fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    /// A validated sampling configuration from the per-call options.
    pub(crate) fn shaping(
        &self,
        o: &crate::wire::GenerateOptions,
    ) -> Result<ShapingConfig, String> {
        shaping_config(o)
    }
}

/// Builds the sampling config from per-call options. A free function so the
/// option-to-config mapping is testable without opening a model.
pub(crate) fn shaping_config(o: &crate::wire::GenerateOptions) -> Result<ShapingConfig, String> {
    ShapingConfig::new(
        o.temperature,
        o.top_k,
        Some(o.top_p),
        o.repetition_penalty,
        o.seed,
    )
    .and_then(|c| c.with_min_p(o.min_p))
    .and_then(|c| c.with_presence_penalty(o.presence_penalty))
    .and_then(|c| c.with_frequency_penalty(o.frequency_penalty))
    .map_err(|e| e.to_string())
}

/// The opaque handle `TsSession *` points at. See the module doc for why
/// this is a thin `Arc` wrapper rather than the state itself.
pub struct Session(pub(crate) Arc<SessionCore>);

impl Session {
    pub(crate) fn new(core: SessionCore) -> Self {
        Session(Arc::new(core))
    }

    /// Clones the shared core out from under this handle's own lifetime, for
    /// `ts_server_start` to hold on a background thread. The clone keeps the
    /// engine alive even after `ts_session_close` drops this `Session`.
    pub(crate) fn core(&self) -> Arc<SessionCore> {
        Arc::clone(&self.0)
    }
}

impl Deref for Session {
    type Target = SessionCore;

    fn deref(&self) -> &SessionCore {
        &self.0
    }
}

/// Turns a `TsSession *` back into a borrow.
///
/// # Safety
/// `ptr` must be null, or a pointer returned by `ts_session_open` and not
/// yet closed.
pub(crate) unsafe fn borrow<'a>(ptr: *const Session) -> Result<&'a Session, String> {
    ptr.as_ref()
        .ok_or_else(|| "session must not be null".to_string())
}

#[cfg(test)]
mod shaping_tests {
    use super::shaping_config;
    use crate::wire::GenerateOptions;

    fn opts(json: &str) -> GenerateOptions {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn defaults_leave_the_new_knobs_disabled() {
        let c = shaping_config(&GenerateOptions::default()).unwrap();
        assert_eq!(c.min_p(), None);
        assert_eq!(c.presence_penalty(), 0.0);
        assert_eq!(c.frequency_penalty(), 0.0);
    }

    #[test]
    fn camel_case_keys_reach_the_config() {
        let c = shaping_config(&opts(
            r#"{"minP":0.05,"presencePenalty":0.5,"frequencyPenalty":-0.25}"#,
        ))
        .unwrap();
        assert_eq!(c.min_p(), Some(0.05));
        assert_eq!(c.presence_penalty(), 0.5);
        assert_eq!(c.frequency_penalty(), -0.25);
    }

    #[test]
    fn out_of_range_values_are_refused_by_name() {
        let e = shaping_config(&opts(r#"{"minP":1.0}"#)).unwrap_err();
        assert!(e.contains("min_p"), "{e}");
        let e = shaping_config(&opts(r#"{"presencePenalty":3.0}"#)).unwrap_err();
        assert!(e.contains("presence_penalty"), "{e}");
        let e = shaping_config(&opts(r#"{"frequencyPenalty":-2.5}"#)).unwrap_err();
        assert!(e.contains("frequency_penalty"), "{e}");
    }
}
