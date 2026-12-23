//! The C entry points, driven through the same function bodies the header
//! exposes (this crate is `rlib` as well as `staticlib` for exactly that).
//!
//! Portable and model-free: everything here runs on any platform in
//! milliseconds. What it covers is the plumbing a real-model test cannot
//! isolate -- ownership, error propagation, the panic guard, and above all
//! **cancellation observed from a second thread**, which is the one property
//! of this crate's design that a manual click of a Stop button would be the
//! only other way to check.
//!
//! The tokenizer fixture is borrowed from `crates/tokenizer` by relative
//! path rather than copied. A copy would be a second thing to keep in step
//! with the loader's added-token renumbering for no benefit.

use std::ffi::{CStr, CString};
use std::io::Write;
use std::net::TcpStream;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use foundation::LogitValue;
use tokenizer::MfTokenizer;
use turbospark_ffi::{
    abi, session_for_testing, session_for_testing_named, ts_cosine_similarity,
    ts_embedding_encode_json, ts_generate, ts_hf_endpoint_get, ts_hf_endpoint_set,
    ts_hf_token_clear, ts_hf_token_get, ts_hf_token_set, ts_hf_token_validate_json,
    ts_hub_check_json, ts_hub_search_json, ts_image_buffer_free, ts_image_session_open,
    ts_last_error, ts_model_delete, ts_probe_json, ts_recommend_json, ts_recommend_progress_json,
    ts_repo_variants_json, ts_server_attach_audio_model, ts_server_attach_embedding_model,
    ts_server_attach_session, ts_server_complete_audio_speech_request,
    ts_server_detach_audio_model, ts_server_detach_model, ts_server_info_json,
    ts_server_poll_events_json, ts_server_set_idle_unload, ts_server_start, ts_server_stop,
    ts_session_cancel, ts_session_count_text_tokens, ts_session_count_tokens,
    ts_session_count_tokens_with_tools, ts_session_detokenize_json, ts_session_fit_window_json,
    ts_session_fit_window_with_tools_json, ts_session_info_json, ts_session_open,
    ts_session_render_prompt, ts_session_tokenize_json, ts_store_root_set, ts_string_free,
    ts_stt_close, ts_stt_open, ts_stt_stream_append, ts_stt_stream_cancel, ts_stt_stream_close,
    ts_stt_stream_finish, ts_stt_stream_open, ts_system_info_json, ts_tokenizer_close,
    ts_tokenizer_count_text_tokens, ts_tokenizer_detokenize_json, ts_tokenizer_open,
    ts_tokenizer_tokenize_json, Server, Session, TsImageSession, TsSttModel, TsSttStream,
    TS_EVENT_CONTENT, TS_EVENT_FINISH, TS_EVENT_PREFILL, TS_EVENT_REASONING, TS_EVENT_TOOL,
};

fn fixture() -> MfTokenizer {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tokenizer/tests/fixtures/ChatMLTokenizer");
    MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load")
}

fn one_hot(vocab: usize, index: usize) -> Vec<LogitValue> {
    let mut v = vec![LogitValue::from_f32(0.0); vocab];
    v[index] = LogitValue::from_f32(1.0);
    v
}

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// Reads and frees a `char **` out-parameter.
unsafe fn take(out: *mut c_char) -> String {
    assert!(!out.is_null(), "a successful call must write its out-param");
    let s = CStr::from_ptr(out).to_str().unwrap().to_string();
    ts_string_free(out);
    s
}

fn last_error() -> String {
    unsafe {
        // Ask for the length first, exactly as the header tells a caller to.
        let len = ts_last_error(ptr::null_mut(), 0);
        let mut buf = vec![0u8; len + 1];
        let wrote = ts_last_error(buf.as_mut_ptr() as *mut c_char, buf.len());
        assert_eq!(
            wrote, len,
            "the reported length must not depend on the buffer"
        );
        CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_str()
            .unwrap()
            .to_string()
    }
}

/// A session that decodes `token` forever, so a test controls exactly when a
/// generation ends.
fn endless_session(tokenizer: MfTokenizer, token: &str, steps: usize) -> Session {
    let vocab = tokenizer.vocab_size;
    let id = tokenizer.token_to_id(token).unwrap() as usize;
    session_for_testing(tokenizer, vec![one_hot(vocab, id); steps], vocab, 4096)
}

// ---------------------------------------------------------------- ownership

#[test]
fn a_null_argument_is_an_error_rather_than_a_crash() {
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_session_open(ptr::null(), ptr::null(), ptr::null_mut()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(last_error().contains("null"), "got {:?}", last_error());

    // And the same for a required string, reached past the out-param check.
    let mut session: *mut Session = ptr::null_mut();
    let code = unsafe { ts_session_open(ptr::null(), ptr::null(), &mut session) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(session.is_null(), "a failed open must not write a handle");
    let _ = &mut out;

    // `ts_generate` can run for minutes; a null `result_json` must be caught
    // before anything happens, not after a whole turn ran for nothing.
    let session = endless_session(fixture(), "h", 8);
    let sink = Sink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            ptr::null(),
            Some(collect),
            &sink as *const Sink as *mut c_void,
            ptr::null_mut(),
        )
    };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(
        sink.events.lock().unwrap().is_empty(),
        "no generation should have run before the out-pointer was checked"
    );
}

#[test]
fn image_open_and_buffer_ownership_have_the_same_c_guard_contract() {
    let mut session: *mut TsImageSession = ptr::null_mut();
    let code = unsafe { ts_image_session_open(ptr::null(), &mut session) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(session.is_null());
    assert!(last_error().contains("modelDir"));

    let missing = c("/definitely/not/a/turbospark-image-install");
    let code = unsafe { ts_image_session_open(missing.as_ptr(), &mut session) };
    assert_eq!(code, abi::TS_ERR_OPEN);
    assert!(session.is_null());

    let boxed = vec![1_u8, 2, 3].into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    unsafe { ts_image_buffer_free(ptr, len) };
}

#[test]
fn the_error_slot_reports_its_own_length_and_truncates_safely() {
    unsafe { ts_session_open(ptr::null(), ptr::null(), ptr::null_mut()) };
    let full = last_error();
    assert!(!full.is_empty());

    // A buffer far too small still produces a valid C string, and the return
    // value still names the length the caller would need.
    let mut tiny = [0u8; 4];
    let reported = unsafe { ts_last_error(tiny.as_mut_ptr() as *mut c_char, tiny.len()) };
    assert_eq!(reported, full.len());
    let truncated = unsafe { CStr::from_ptr(tiny.as_ptr() as *const c_char) };
    assert_eq!(
        truncated.to_bytes().len(),
        3,
        "one byte reserved for the NUL"
    );
    assert!(full.as_bytes().starts_with(truncated.to_bytes()));
}

#[test]
fn a_successful_call_clears_a_previous_error() {
    unsafe { ts_session_open(ptr::null(), ptr::null(), ptr::null_mut()) };
    assert!(!last_error().is_empty());

    let session = endless_session(fixture(), "h", 8);
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_session_info_json(&session, &mut out) };
    assert_eq!(code, abi::TS_OK);
    let _ = unsafe { take(out) };
    assert!(
        last_error().is_empty(),
        "a stale message must not survive a successful call"
    );
}

#[test]
fn session_info_is_json_the_swift_side_can_decode() {
    let session = endless_session(fixture(), "h", 8);
    let mut out: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { ts_session_info_json(&session, &mut out) },
        abi::TS_OK
    );
    let json: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    // camelCase, so a Codable needs no CodingKeys.
    assert_eq!(json["maxContext"], 4096);
    assert_eq!(json["moePrefillBankSupported"], false);
    assert_eq!(json["moePrefillBankEnabled"], false);
    assert!(json["vocabSize"].as_u64().unwrap() > 0);
    assert!(json.get("reasoningSupport").is_some());
    assert_eq!(json["prefixRewind"], false);
    // The menu a GUI draws. Non-empty, because an empty array would hide the
    // control, and opening at "off" for a template that can stop thinking or
    // reads no reasoning key, as here. Levels rendering the same
    // prompt are collapsed before they get here, so this is also the guard
    // that the field carries offerable choices rather than five spellings.
    let levels = json["reasoningLevels"]
        .as_array()
        .expect("reasoningLevels is reported as an array");
    assert_eq!(levels[0], "off");
    assert!(levels
        .iter()
        .all(|l| ["off", "low", "medium", "high", "xhigh"].contains(&l.as_str().unwrap())));
    // The speculation block is PRESENT AND NULL rather than absent, which
    // is the difference between "this session does not speculate" and "this
    // build predates the field". A scripted engine implements no drafter,
    // so null is the right answer here and there is no reason to report.
    let speculation = json.get("speculation").expect("speculation is reported");
    assert!(speculation["block"].is_null());
    assert!(speculation["drafter"].is_null());
    assert!(speculation["reason"].is_null());

    let steering = json.get("steering").expect("steering is reported");
    assert_eq!(steering["active"], false);
    assert!(steering["mode"].is_null());
    assert!(steering["scale"].is_null());
    assert!(steering["summary"].is_null());
}

// ------------------------------------------------------------- generation

/// Collects streamed events into `(kind, text)` pairs.
struct Sink {
    events: Mutex<Vec<(c_int, String)>>,
}

unsafe extern "C" fn collect(
    ud: *mut c_void,
    kind: c_int,
    text: *const c_char,
    len: usize,
    _a: u32,
    _b: u32,
) {
    let sink = &*(ud as *const Sink);
    let text = if text.is_null() || len == 0 {
        String::new()
    } else {
        std::str::from_utf8(std::slice::from_raw_parts(text as *const u8, len))
            .unwrap()
            .to_string()
    };
    sink.events.lock().unwrap().push((kind, text));
}

#[test]
fn a_generation_streams_events_and_reports_a_result() {
    let session = endless_session(fixture(), "h", 32);
    let sink = Sink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"maxNewTokens":4,"temperature":0.0,"topK":0,"topP":1.0}"#);
    let mut out: *mut c_char = ptr::null_mut();

    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            Some(collect),
            &sink as *const Sink as *mut c_void,
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();

    assert_eq!(result["stopReason"], "maxTokens");
    assert_eq!(result["newTokens"], 4);
    let events = sink.events.lock().unwrap();
    assert!(events.iter().any(|(k, _)| *k == TS_EVENT_PREFILL));
    // The accumulated content in the result must equal what was streamed, or
    // a caller that trusted one of the two would be wrong about the other.
    let streamed: String = events
        .iter()
        .filter(|(k, _)| *k == TS_EVENT_CONTENT)
        .map(|(_, t)| t.as_str())
        .collect();
    assert_eq!(result["content"].as_str().unwrap(), streamed);
}

/// Regression guard for `split.finish()` (`crates/ffi/src/generate/mod.rs`,
/// mirroring `crates/server/src/handler/exec.rs`). `generate` always passes
/// `TurnSplitter::new` an empty tool set, but ChatML's fixture template
/// carries only `enable_thinking` (`ReasoningSupport::ToggleOnly`), and a
/// request that asks for a reasoning level still builds a decoder for it
/// independent of tools (`crates/runtime/src/turn_stream.rs`'s `wanted`
/// check, AGENTS.md Gotcha 56) -- the one path in this file that reaches
/// `finish()`'s decoder arm rather than its `None` no-op. The rendered
/// prompt opens `<think>` itself, and this scripted run never emits the
/// token that would close it, so `finish()` runs against a still-open
/// reasoning span at the end of the turn and must not error.
#[test]
fn a_reasoning_level_on_chatml_builds_a_decoder_and_finish_does_not_error() {
    // A `<think>`-opening prompt renders longer than a plain one, and
    // `ScriptedLogitProducer` consumes one step per prefill token as well as
    // per decode token, so this needs more headroom than the 4 new tokens
    // asked for below.
    let session = endless_session(fixture(), "h", 64);
    let sink = Sink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options =
        c(r#"{"maxNewTokens":4,"temperature":0.0,"topK":0,"topP":1.0,"reasoning":"low"}"#);
    let mut out: *mut c_char = ptr::null_mut();

    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            Some(collect),
            &sink as *const Sink as *mut c_void,
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    assert_eq!(result["stopReason"], "maxTokens");

    // Every decoded token reads as reasoning rather than content, which is
    // only true if the decoder actually ran (a pass-through split would
    // have reported "h" x4 as content instead).
    let events = sink.events.lock().unwrap();
    let streamed_reasoning: String = events
        .iter()
        .filter(|(k, _)| *k == TS_EVENT_REASONING)
        .map(|(_, t)| t.as_str())
        .collect();
    assert!(!streamed_reasoning.is_empty());
    assert!(!events.iter().any(|(k, _)| *k == TS_EVENT_CONTENT));
    assert_eq!(result["reasoning"].as_str().unwrap(), streamed_reasoning);
    assert_eq!(result["content"].as_str().unwrap(), "");
}

/// A sink that records the full callback payload, not just the text.
struct FullSink {
    events: Mutex<Vec<(i32, String, u32, u32)>>,
}

extern "C" fn collect_full(
    ud: *mut c_void,
    kind: c_int,
    text: *const c_char,
    len: usize,
    a: u32,
    b: u32,
) {
    let sink = unsafe { &*(ud as *const FullSink) };
    let text = if text.is_null() || len == 0 {
        String::new()
    } else {
        unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(text as *const u8, len))
                .unwrap()
                .to_string()
        }
    };
    sink.events.lock().unwrap().push((kind, text, a, b));
}

#[test]
fn the_finish_event_terminates_a_successful_event_stream_exactly_once() {
    let session = endless_session(fixture(), "h", 32);
    let sink = FullSink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"maxNewTokens":5,"temperature":0.0,"topK":0,"topP":1.0}"#);
    let mut out: *mut c_char = ptr::null_mut();

    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            Some(collect_full),
            &sink as *const FullSink as *mut c_void,
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();

    let events = sink.events.lock().unwrap();
    // Exactly one FINISH, and it is the LAST event: a callback-driven host
    // learns the turn ended on the same channel that carried it.
    let finishes: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, (k, ..))| *k == TS_EVENT_FINISH)
        .collect();
    assert_eq!(finishes.len(), 1, "{events:?}");
    assert_eq!(finishes[0].0, events.len() - 1);
    let (_, text, a, b) = finishes[0].1;
    // The stop reason spelled as result_json spells it, and the same counts
    // the result reports, so neither side can drift from the other.
    assert_eq!(*text, result["stopReason"]);
    assert_eq!(*a as usize, result["newTokens"]);
    assert_eq!(*b as usize, result["promptTokens"]);
    // No tools were offered, so no TOOL event can exist and `toolCalls` is
    // an empty array rather than a missing key.
    assert!(!events.iter().any(|(k, ..)| *k == TS_EVENT_TOOL));
    assert_eq!(result["toolCalls"], serde_json::json!([]));
}

#[test]
fn a_null_callback_still_generates() {
    // A caller that only wants the finished turn passes no callback, and the
    // header promises that works.
    let session = endless_session(fixture(), "h", 32);
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"maxNewTokens":3,"temperature":0.0,"topK":0,"topP":1.0}"#);
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            None,
            ptr::null_mut(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    assert_eq!(result["newTokens"], 3);
}

#[test]
fn malformed_json_arguments_are_reported_rather_than_defaulted() {
    let session = endless_session(fixture(), "h", 8);
    let messages = c("not json at all");
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            ptr::null(),
            None,
            ptr::null_mut(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_ERR_JSON);
    assert!(
        last_error().contains("messagesJson"),
        "got {:?}",
        last_error()
    );
}

#[test]
fn an_unknown_reasoning_level_names_itself() {
    let session = endless_session(fixture(), "h", 8);
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"reasoning":"enormous"}"#);
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            None,
            ptr::null_mut(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_ERR_GENERATE);
    assert!(last_error().contains("enormous"), "got {:?}", last_error());
}

// ----------------------------------------------------------- cancellation

/// Cancels from a SECOND THREAD while the generation runs.
///
/// **The property this crate's whole session shape exists for.** The cancel
/// flag lives outside the engine mutex, so a Stop pressed on another thread
/// does not queue behind the turn it is trying to stop. If it were inside,
/// this test would not fail -- it would HANG, which is exactly what a user
/// would experience as a frozen window.
#[test]
fn cancelling_from_another_thread_stops_a_running_generation() {
    // Only a few dozen steps, not a budget's worth: the run is meant to stop
    // at token 8, and one scripted step is a whole vocabulary of logits, so
    // sizing this to `maxNewTokens` allocates ~100 MB and costs ten seconds
    // to prove nothing extra.
    let session = Arc::new(endless_session(fixture(), "h", 64));

    struct Counter {
        seen: AtomicUsize,
        session: Arc<Session>,
    }
    unsafe extern "C" fn tick(
        ud: *mut c_void,
        kind: c_int,
        _t: *const c_char,
        _l: usize,
        _a: u32,
        _b: u32,
    ) {
        if kind != TS_EVENT_CONTENT {
            return;
        }
        let counter = &*(ud as *const Counter);
        // On the 8th token, cancel from a DIFFERENT thread and wait for it.
        // Cancelling inline would prove nothing: the interesting claim is
        // that a thread which does not hold the engine lock can do this.
        if counter.seen.fetch_add(1, Ordering::SeqCst) == 7 {
            let session = Arc::clone(&counter.session);
            std::thread::spawn(move || ts_session_cancel(Arc::as_ptr(&session)))
                .join()
                .unwrap();
        }
    }

    let counter = Counter {
        seen: AtomicUsize::new(0),
        session: Arc::clone(&session),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    // A budget far larger than the cancel point, so finishing early can only
    // be the cancel.
    let options = c(r#"{"maxNewTokens":100000,"temperature":0.0,"topK":0,"topP":1.0}"#);
    let mut out: *mut c_char = ptr::null_mut();

    let code = unsafe {
        ts_generate(
            Arc::as_ptr(&session),
            messages.as_ptr(),
            options.as_ptr(),
            Some(tick),
            &counter as *const Counter as *mut c_void,
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "a cancelled run is not an error");
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();

    assert_eq!(result["stopReason"], "cancelled");
    let produced = result["newTokens"].as_u64().unwrap();
    assert!(
        (8..=9).contains(&produced),
        "should have stopped at the cancel point, produced {produced}"
    );
    // The partial turn is kept, so a GUI can leave it on screen.
    assert!(!result["content"].as_str().unwrap().is_empty());
}

#[test]
fn a_cancel_between_turns_does_not_cancel_the_next_one() {
    let session = endless_session(fixture(), "h", 64);
    // Pressed while nothing is running.
    unsafe { ts_session_cancel(&session) };

    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"maxNewTokens":5,"temperature":0.0,"topK":0,"topP":1.0}"#);
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            None,
            ptr::null_mut(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    // The flag is cleared on entry, so the stale press is discarded.
    assert_eq!(result["stopReason"], "maxTokens");
    assert_eq!(result["newTokens"], 5);
}

/// A Stop pressed while `ts_generate` is queued behind another heavyweight
/// job must survive until the decode loop sees it. The flag is armed before
/// the queue wait, not after it.
#[test]
fn a_cancel_while_queued_behind_the_heavy_gate_still_cancels() {
    let session = Arc::new(endless_session(fixture(), "h", 64));
    let gate = runtime::heavy::HeavyWorkGuard::acquire();

    let generating = {
        let session = Arc::clone(&session);
        std::thread::spawn(move || {
            let messages = c(r#"[{"role":"user","content":"hi"}]"#);
            // Small, like the between-turns test: the scripted session has
            // only a few dozen steps, and an uncancelled run must finish
            // with "maxTokens" rather than run the script dry.
            let options = c(r#"{"maxNewTokens":5,"temperature":0.0,"topK":0,"topP":1.0}"#);
            let mut out: *mut c_char = ptr::null_mut();
            let code = unsafe {
                ts_generate(
                    Arc::as_ptr(&session),
                    messages.as_ptr(),
                    options.as_ptr(),
                    None,
                    ptr::null_mut(),
                    &mut out,
                )
            };
            (code, unsafe { take(out) })
        })
    };

    // Press Stop repeatedly while the gate is held. The first presses may
    // land before the spawned call has armed (and are then discarded, which
    // is the between-turns contract); any press after it is the one under
    // test. Stopping the loop before the gate is released keeps the
    // between-turns rule from masking a regression.
    for _ in 0..40 {
        unsafe { ts_session_cancel(Arc::as_ptr(&session)) };
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(gate);

    let (code, json) = generating.join().unwrap();
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(result["stopReason"], "cancelled");
}

/// The same Stop has to END the queued call, not wait out the job in front of
/// it: that job can be a long audio or image run.
#[test]
fn a_cancel_while_queued_returns_before_the_other_job_ends() {
    let session = Arc::new(endless_session(fixture(), "h", 64));
    let sink = Arc::new(Sink {
        events: Mutex::new(Vec::new()),
    });
    let gate = runtime::heavy::HeavyWorkGuard::acquire();
    let (done, returned) = mpsc::channel();
    let generating = {
        let (session, sink) = (Arc::clone(&session), Arc::clone(&sink));
        std::thread::spawn(move || {
            let messages = c(r#"[{"role":"user","content":"hi"}]"#);
            let options = c(r#"{"maxNewTokens":5,"temperature":0.0,"topK":0,"topP":1.0}"#);
            let mut out: *mut c_char = ptr::null_mut();
            let code = unsafe {
                ts_generate(
                    Arc::as_ptr(&session),
                    messages.as_ptr(),
                    options.as_ptr(),
                    Some(collect),
                    Arc::as_ptr(&sink) as *mut c_void,
                    &mut out,
                )
            };
            done.send((code, unsafe { take(out) })).unwrap();
        })
    };
    // Pressed until it answers: the first presses may land before the call.
    let mut answer = None;
    for _ in 0..250 {
        unsafe { ts_session_cancel(Arc::as_ptr(&session)) };
        if let Ok(result) = returned.recv_timeout(Duration::from_millis(20)) {
            answer = Some(result);
            break;
        }
    }
    drop(gate);
    generating.join().unwrap();

    let (code, json) = answer.expect("the cancel waited for the other job");
    assert_eq!(code, abi::TS_OK);
    let result: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(result["stopReason"], "cancelled");
    assert_eq!(result["newTokens"], 0);
    let events = sink.events.lock().unwrap();
    let kinds: Vec<_> = events.iter().map(|event| event.0).collect();
    assert_eq!(kinds, [TS_EVENT_FINISH], "a cancelled turn still ends once");
}

// ----------------------------------------------------------- panic guard

#[test]
fn a_panic_is_caught_and_becomes_an_error_code() {
    // Reaches `guard` directly, since nothing in the shipped surface panics
    // on purpose. The point is that the mechanism works and that the payload
    // survives into the message, so a bug report has something in it.
    let code = abi::guard(|| panic!("deliberate test panic"));
    assert_eq!(code, abi::TS_ERR_PANIC);
    let message = last_error();
    assert!(message.contains("deliberate test panic"), "got {message:?}");
}

#[test]
fn a_panicking_drop_in_teardown_is_caught_by_guard_value() {
    // Models the close/stop/free entry points: they drop an owned handle, and
    // a panic in that Drop must come back as a recorded error rather than
    // unwinding across `extern "C"`.
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("deliberate drop panic");
        }
    }
    let boxed = Box::new(PanicOnDrop);
    abi::guard_value((), || drop(boxed));
    assert!(
        last_error().contains("deliberate drop panic"),
        "got {:?}",
        last_error()
    );
}

#[test]
fn teardown_entry_points_accept_null_and_every_extern_c_fn_is_guarded() {
    // Null stays a documented no-op through the guarded bodies.
    unsafe {
        turbospark_ffi::ts_session_close(ptr::null_mut());
        turbospark_ffi::ts_session_cancel(ptr::null());
        turbospark_ffi::ts_image_session_close(ptr::null_mut());
        turbospark_ffi::ts_image_session_cancel(ptr::null());
        turbospark_ffi::ts_image_buffer_free(ptr::null_mut(), 0);
        turbospark_ffi::ts_server_stop(ptr::null_mut());
        turbospark_ffi::ts_string_free(ptr::null_mut());
    }
    // Structural check: a Rust test cannot make a real handle's Drop panic,
    // so assert the guard is present in every exported body. Intentionally
    // unguarded entry points are listed with the reason.
    let allow = [
        // Must not clear the slot it reads.
        "ts_last_error",
        // Reads a counter; nothing can panic.
        "ts_peak_footprint_bytes",
        // Thin wrappers over `recommend_json_impl`, which is guarded.
        "ts_recommend_json",
        "ts_recommend_progress_json",
    ];
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut stack = vec![root];
    let mut unguarded = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                for (at, _) in text.match_indices("extern \"C\" fn ") {
                    let rest = &text[at + "extern \"C\" fn ".len()..];
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    // Body ends at the first column-0 closing brace.
                    let body = rest.split("\n}\n").next().unwrap_or(rest);
                    if !body.contains("guard") && !allow.contains(&name.as_str()) {
                        unguarded.push(name);
                    }
                }
            }
        }
    }
    assert!(
        unguarded.is_empty(),
        "unguarded extern \"C\" fns: {unguarded:?}"
    );
}

// ------------------------------------------------------- model management

#[test]
fn a_malformed_repository_is_rejected_before_any_network_call() {
    // No network: the shape check runs first, which is what makes this test
    // safe to keep in the standing suite.
    for bad in ["nameonly", "too/many/parts", "/leading", "trailing/"] {
        let repo = c(bad);
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe {
            ts_probe_json(
                repo.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut out,
            )
        };
        assert_eq!(code, abi::TS_ERR_JSON, "{bad} should be refused");
        assert!(
            last_error().contains("owner/name"),
            "{bad}: got {:?}",
            last_error()
        );

        // Same shape check, same wording, on the variant listing -- which is
        // the other entry point that takes a bare repository string.
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_repo_variants_json(repo.as_ptr(), &mut out) };
        assert_eq!(code, abi::TS_ERR_JSON, "{bad} should be refused");
        assert!(
            last_error().contains("owner/name"),
            "{bad}: got {:?}",
            last_error()
        );
    }
}

/// The two Hub entry points fail a malformed call from the header alone, with
/// no request: a NULL or too-short query, an unknown option spelling, a bad
/// repository shape and an out-of-set slot count. (A short query returning a
/// "no results" success would read as the Hub having nothing for "a".)
#[test]
fn the_hub_entry_points_refuse_a_malformed_call_before_any_network_call() {
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hub_search_json(ptr::null(), ptr::null(), &mut out) };
    assert_eq!(
        code,
        abi::TS_ERR_INVALID_ARGUMENT,
        "a NULL query is refused"
    );

    for short in ["", " ", "a"] {
        let query = c(short);
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_hub_search_json(query.as_ptr(), ptr::null(), &mut out) };
        assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT, "{short:?} is too short");
        assert!(last_error().contains("at least 2"), "{:?}", last_error());
    }

    let query = c("qwen");
    for (options, needle) in [
        (r#"{"sort":"newest"}"#, "sort"),
        (r#"{"format":"onnx"}"#, "format"),
    ] {
        let options = c(options);
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_hub_search_json(query.as_ptr(), options.as_ptr(), &mut out) };
        assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT, "{needle}");
        assert!(last_error().contains(needle), "{:?}", last_error());
    }

    for bad in ["nameonly", "too/many/parts", "/leading", "trailing/"] {
        let repo = c(bad);
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_hub_check_json(repo.as_ptr(), ptr::null(), &mut out) };
        assert_eq!(code, abi::TS_ERR_JSON, "{bad} should be refused");
        assert!(last_error().contains("owner/name"), "{:?}", last_error());
    }

    // A bad hint is the same shape error, and a bad slot count is refused
    // before the repository is read.
    let repo = c("owner/name");
    let hint = c(r#"{"sidecarHint":"nameonly"}"#);
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hub_check_json(repo.as_ptr(), hint.as_ptr(), &mut out) };
    assert_eq!(code, abi::TS_ERR_JSON);
    let slots = c(r#"{"expertCacheSlots":12}"#);
    let code = unsafe { ts_hub_check_json(repo.as_ptr(), slots.as_ptr(), &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT, "{:?}", last_error());
    assert!(
        last_error().contains("expertCacheSlots"),
        "{:?}",
        last_error()
    );
}

/// **AN OUT-OF-SET SLOT COUNT IS AN ERROR AND NOT A PANIC, ON EVERY ENTRY
/// POINT THAT TAKES ONE.** The setters panic outside `ALLOWED_CACHE_SLOTS`
/// (`crates/core` Gotcha 1) and this engine is linked INTO its host, so an
/// unvalidated count aborts the whole app rather than raising something a GUI
/// can show. `ts_session_open` learned that once; these two took the same
/// knob afterwards, and the check is shared rather than restated.
///
/// No network: the option bag is parsed before anything is fetched, which is
/// also the property being asserted -- a caller who sent both a bad repo and
/// a bad slot count hears about the one they can fix from the header alone.
#[test]
fn an_out_of_set_slot_count_is_refused_before_any_network_call() {
    // 12 is not in ALLOWED_CACHE_SLOTS; 999 is not either and is not a typo
    // for anything in it.
    for bad in ["12", "999", "0"] {
        let repo = c("owner/name");
        let opts = c(&format!(r#"{{"expertCacheSlots":{bad}}}"#));

        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
        assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT, "recommend, slots {bad}");
        assert!(
            last_error().contains("expertCacheSlots"),
            "recommend, slots {bad}: got {:?}",
            last_error()
        );

        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe {
            ts_probe_json(
                repo.as_ptr(),
                ptr::null(),
                ptr::null(),
                opts.as_ptr(),
                &mut out,
            )
        };
        assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT, "probe, slots {bad}");
        assert!(
            last_error().contains("expertCacheSlots"),
            "probe, slots {bad}: got {:?}",
            last_error()
        );
    }
}

/// A legal count and `"auto"` both reach the ranking. Paired with the case
/// above so the refusal is not passing for the wrong reason: a validator that
/// rejected EVERYTHING would satisfy that test alone.
#[test]
fn recommend_json_accepts_every_allowed_slot_count() {
    let mut spellings: Vec<String> = vec![r#""auto""#.to_string()];
    spellings.extend(
        foundation::runtime_config::ALLOWED_CACHE_SLOTS
            .iter()
            .map(|n| n.to_string()),
    );
    for slots in spellings {
        let mut out: *mut c_char = ptr::null_mut();
        let opts = c(&format!(r#"{{"expertCacheSlots":{slots}}}"#));
        let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
        assert_ne!(
            code,
            abi::TS_ERR_INVALID_ARGUMENT,
            "{slots} should be a legal slot count"
        );
        if code == abi::TS_OK {
            let _ = unsafe { take(out) };
        }
    }
}

/// Every ranked row says how much is known about it and whether it looks
/// mislabelled. Asserts the SHAPE of a real ranking, so it runs only where the
/// ranking can (a machine that reports physical memory).
#[test]
fn recommendation_rows_carry_evidence_and_suspicion() {
    let mut out: *mut c_char = ptr::null_mut();
    let opts = c("{}");
    let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
    if code != abi::TS_OK {
        // The only legitimate reason to have nothing to inspect.
        assert!(
            last_error().contains("physical memory"),
            "recommend failed for another reason: {}",
            last_error()
        );
        return;
    }
    let rows: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    let rows = rows.as_array().unwrap();
    eprintln!("recommendation_rows: inspected {} rows", rows.len());
    assert!(
        !rows.is_empty(),
        "the embedded catalog always ranks something"
    );
    for row in rows {
        let evidence = row["evidence"].as_str().expect("evidence is a string");
        assert!(
            ["discovered", "caveat", "runs", "verified"].contains(&evidence),
            "unexpected evidence {evidence:?}"
        );
        assert!(row["suspicious"].is_boolean(), "{row}");
    }
}

#[test]
fn session_counts_prompt_tokens_correctly() {
    let session = endless_session(fixture(), "h", 10);
    let messages = c(r#"[{"role":"user","content":"Hello world"}]"#);
    let mut count: u32 = 0;
    let code =
        unsafe { ts_session_count_tokens(&session, messages.as_ptr(), ptr::null(), &mut count) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    assert!(count > 0, "token count should be positive");
}

#[test]
fn session_counts_raw_text_tokens_correctly() {
    let session = endless_session(fixture(), "h", 10);
    let text = c("The quick brown fox jumps over the lazy dog.");
    let mut count: u32 = 0;
    let code = unsafe { ts_session_count_text_tokens(&session, text.as_ptr(), false, &mut count) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    assert!(count > 0, "text token count should be positive");
}

#[test]
fn session_fits_conversation_window_correctly() {
    let session = endless_session(fixture(), "h", 10);
    // Multiple messages: system + older user/assistant turns + newest user turn
    let messages = c(r#"[
        {"role":"system","content":"You are a helpful assistant."},
        {"role":"user","content":"First question that is quite detailed and takes some token space."},
        {"role":"assistant","content":"First detailed answer that also occupies substantial token space."},
        {"role":"user","content":"Second question?"}
    ]"#);
    let mut out: *mut c_char = ptr::null_mut();
    // Use a bound that fits system + newest user, but not all 4 messages
    let code = unsafe {
        ts_session_fit_window_json(&session, messages.as_ptr(), ptr::null(), 40, &mut out)
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let json_str = unsafe { take(out) };
    let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert!(parsed.get("retained").is_some());
    assert!(parsed["removedTurnCount"].as_u64().unwrap() > 0);
    let retained = parsed["retained"].as_array().unwrap();
    // System message should be preserved
    assert_eq!(retained.first().unwrap()["role"], "system");
    // Newest user turn should be preserved
    assert_eq!(retained.last().unwrap()["role"], "user");
}

fn fit_window(
    session: &Session,
    messages: &str,
    max_tokens: u32,
) -> Result<serde_json::Value, (i32, String)> {
    let mut out: *mut c_char = ptr::null_mut();
    let messages = c(messages);
    let code = unsafe {
        ts_session_fit_window_json(
            session,
            messages.as_ptr(),
            ptr::null(),
            max_tokens,
            &mut out,
        )
    };
    if code != abi::TS_OK {
        return Err((code, last_error()));
    }
    Ok(serde_json::from_str(&unsafe { take(out) }).unwrap())
}

/// A conversation no trimming can render is an error naming the render's own
/// reason, not a success that counts u64::MAX tokens.
#[test]
fn fitting_a_conversation_that_never_renders_is_an_error() {
    let session = endless_session(fixture(), "h", 8);
    let refused = fit_window(
        &session,
        r#"[{"role":"user","content":"hi"},{"role":"bogus","content":"there"}]"#,
        0,
    );
    let (code, message) = refused.expect_err("an unrenderable conversation fitted");
    assert_eq!(code, abi::TS_ERR_GENERATE);
    assert!(message.contains("bogus"), "{message}");
}

/// Trimming may still remove the one turn that does not render.
#[test]
fn fitting_drops_an_old_turn_that_does_not_render() {
    let session = endless_session(fixture(), "h", 8);
    let fitted = fit_window(
        &session,
        r#"[{"role":"bogus","content":"hi"},{"role":"user","content":"there"}]"#,
        0,
    )
    .unwrap();
    assert_eq!(fitted["removedTurnCount"], 1);
    assert_eq!(fitted["hasRoomForGeneration"], true);
}

/// This template refuses a conversation with no user turn, so trimming an
/// overlong one down to its assistant turn stops rendering. The conversation
/// did render, so the answer is "no room" with a count that was measured.
#[test]
fn fitting_reports_the_last_measured_count_when_trimming_stops_rendering() {
    let session = endless_session(fixture(), "h", 8);
    let conversation = r#"[
        {"role":"user","content":"a question with some length"},
        {"role":"assistant","content":"an answer with some length"}
    ]"#;
    let messages = c(conversation);
    let mut whole: u32 = 0;
    let code =
        unsafe { ts_session_count_tokens(&session, messages.as_ptr(), ptr::null(), &mut whole) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());

    let fitted = fit_window(&session, conversation, 5).unwrap();
    assert_eq!(fitted["hasRoomForGeneration"], false);
    assert_eq!(fitted["removedTurnCount"], 1);
    assert_eq!(fitted["measuredTokens"], whole);
}

#[test]
fn system_info_json_is_valid_json() {
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_system_info_json(&mut out) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let json_str = unsafe { take(out) };
    let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert!(parsed.get("physicalMemoryBytes").is_some());
    assert!(parsed.get("thermalLevel").is_some());
}

#[test]
fn deleting_nonexistent_model_returns_error() {
    let alias = c("nonexistent_alias_12345");
    let code = unsafe { ts_model_delete(alias.as_ptr()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(last_error().contains("not installed"));
}

#[test]
fn recommend_json_returns_ranked_catalog_rows() {
    let mut out: *mut c_char = ptr::null_mut();
    // NULL options means every default, which is the `relaxed` tier.
    let code = unsafe { ts_recommend_json(4096, ptr::null(), &mut out) };
    // On platforms without memory probe (or CI), it returns an error or JSON array
    if code == abi::TS_OK {
        let json_str = unsafe { take(out) };
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert!(parsed.is_array());
    }
}

/// The probe option was added after the recommendation ABI shipped. Existing
/// callers send an options object without that field, so omission must keep
/// selecting the offline path rather than turning into a JSON error.
#[test]
fn recommend_json_keeps_probe_optional() {
    let mut out: *mut c_char = ptr::null_mut();
    let opts = c("{}");
    let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
    assert_ne!(code, abi::TS_ERR_INVALID_ARGUMENT, "{}", last_error());
    if code == abi::TS_OK {
        let _ = unsafe { take(out) };
    }
}

unsafe extern "C" fn count_recommendation_progress(userdata: *mut c_void, done: u32, total: u32) {
    assert!(done <= total);
    let calls = unsafe { &*(userdata as *const AtomicUsize) };
    calls.fetch_add(1, Ordering::SeqCst);
}

/// The progress entry point preserves the old offline behavior. Header
/// progress belongs only to the explicit probe arm, so a cheap recommendation
/// must neither touch the network nor fabricate progress events.
#[test]
fn recommend_progress_entrypoint_keeps_the_offline_path_quiet() {
    let calls = AtomicUsize::new(0);
    let mut out: *mut c_char = ptr::null_mut();
    let opts = c("{}");
    let code = unsafe {
        ts_recommend_progress_json(
            4096,
            opts.as_ptr(),
            Some(count_recommendation_progress),
            (&calls as *const AtomicUsize).cast_mut().cast(),
            &mut out,
        )
    };
    assert_ne!(code, abi::TS_ERR_INVALID_ARGUMENT, "{}", last_error());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    if code == abi::TS_OK {
        let _ = unsafe { take(out) };
    }
}

#[derive(Default)]
struct RecommendationProgressState {
    calls: AtomicUsize,
    completed: AtomicUsize,
    total: AtomicUsize,
}

unsafe extern "C" fn record_recommendation_progress(userdata: *mut c_void, done: u32, total: u32) {
    let state = unsafe { &*(userdata as *const RecommendationProgressState) };
    let previous = state.completed.swap(done as usize, Ordering::SeqCst);
    assert!(done as usize >= previous);
    assert!(done <= total);
    state.total.store(total as usize, Ordering::SeqCst);
    state.calls.fetch_add(1, Ordering::SeqCst);
}

/// The real network arm begins at zero, advances monotonically, and reaches
/// the curated model count. Kept ignored because it reads every published
/// checkpoint header and therefore depends on Hugging Face availability.
#[test]
#[ignore = "network: reads every curated model header"]
fn recommend_progress_reports_live_header_completion() {
    let state = RecommendationProgressState::default();
    let mut out: *mut c_char = ptr::null_mut();
    let opts = c(r#"{"probe":true}"#);
    let code = unsafe {
        ts_recommend_progress_json(
            4096,
            opts.as_ptr(),
            Some(record_recommendation_progress),
            (&state as *const RecommendationProgressState)
                .cast_mut()
                .cast(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let _ = unsafe { take(out) };
    let total = state.total.load(Ordering::SeqCst);
    assert!(total > 0);
    assert_eq!(state.completed.load(Ordering::SeqCst), total);
    assert!(state.calls.load(Ordering::SeqCst) >= 2);
}

/// The guard reaches the ranking, and a misspelling is REFUSED rather than
/// quietly honoured as the default -- the rule `sized` already follows for
/// `"atuo"`, and the one that matters most here: silently ranking under
/// `relaxed` when the caller asked for `strict` is the exact disagreement
/// between a recommendation and the open it recommends that this option
/// exists to prevent.
#[test]
fn recommend_json_accepts_a_load_guard_and_refuses_a_misspelling() {
    for tier in ["off", "relaxed", "balanced", "strict"] {
        let mut out: *mut c_char = ptr::null_mut();
        let opts = c(&format!(r#"{{"loadGuard":"{tier}"}}"#));
        let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
        assert_ne!(
            code,
            abi::TS_ERR_INVALID_ARGUMENT,
            "{tier} should be a recognized tier"
        );
        if code == abi::TS_OK {
            let _ = unsafe { take(out) };
        }
    }

    // A byte ceiling is the `Custom` tier and is equally legal.
    let mut out: *mut c_char = ptr::null_mut();
    let opts = c(r#"{"loadGuard":3221225472}"#);
    let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
    assert_ne!(code, abi::TS_ERR_INVALID_ARGUMENT);
    if code == abi::TS_OK {
        let _ = unsafe { take(out) };
    }

    let mut out: *mut c_char = ptr::null_mut();
    let opts = c(r#"{"loadGuard":"strcit"}"#);
    let code = unsafe { ts_recommend_json(4096, opts.as_ptr(), &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(last_error().contains("loadGuard"), "{}", last_error());
}

#[test]
fn session_renders_formatted_chat_prompt() {
    let session = endless_session(fixture(), "h", 10);
    let messages = c(r#"[
        {"role":"system","content":"You are a helpful assistant."},
        {"role":"user","content":"Hello world"}
    ]"#);
    let mut out: *mut c_char = ptr::null_mut();
    let code =
        unsafe { ts_session_render_prompt(&session, messages.as_ptr(), ptr::null(), &mut out) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let prompt = unsafe { take(out) };
    assert!(prompt.contains("<|im_start|>system"));
    assert!(prompt.contains("You are a helpful assistant."));
    assert!(prompt.contains("<|im_start|>user"));
    assert!(prompt.contains("Hello world"));
    assert!(prompt.contains("<|im_start|>assistant"));
}

#[test]
fn session_tokenizes_and_detokenizes_roundtrip() {
    let session = endless_session(fixture(), "h", 10);
    let text = c("The quick brown fox jumps over the lazy dog.");
    let mut out_tokens: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_session_tokenize_json(&session, text.as_ptr(), false, &mut out_tokens) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let tokens_json = unsafe { take(out_tokens) };
    let tokens: Vec<i32> = serde_json::from_str(&tokens_json).unwrap();
    assert!(!tokens.is_empty());

    let tokens_c = c(&tokens_json);
    let mut out_text: *mut c_char = ptr::null_mut();
    let decode_code =
        unsafe { ts_session_detokenize_json(&session, tokens_c.as_ptr(), false, &mut out_text) };
    assert_eq!(decode_code, abi::TS_OK, "{}", last_error());
    let decoded_text = unsafe { take(out_text) };
    assert_eq!(decoded_text, "The quick brown fox jumps over the lazy dog.");
}

#[test]
fn session_info_includes_special_tokens() {
    let session = endless_session(fixture(), "h", 8);
    let mut out: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { ts_session_info_json(&session, &mut out) },
        abi::TS_OK
    );
    let json: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    let special = json
        .get("specialTokens")
        .expect("specialTokens must be present in SessionInfo");
    assert!(special.get("stopTokenIds").is_some());
    let stop_ids = special["stopTokenIds"].as_array().unwrap();
    assert!(!stop_ids.is_empty());
}

// ----------------------------------------------------- in-process server

/// Starts a server over `session` and asserts success, returning the handle.
unsafe fn start_server(session: *const Session, options: &str) -> *mut Server {
    let opts = c(options);
    let mut server: *mut Server = ptr::null_mut();
    let code = ts_server_start(session, opts.as_ptr(), &mut server);
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    assert!(!server.is_null(), "a successful start must write a handle");
    server
}

/// Reads back the ACTUALLY bound address (`port: 0` in the options asks the
/// OS to choose the port) and builds a base URL from it.
///
/// **BOTH HALVES COME OUT OF `ServerInfo`, INCLUDING THE HOST.** This helper
/// used to interpolate a `127.0.0.1` literal beside the read-back port, which
/// made every server case here pass unchanged under any bind change -- the
/// same restatement the app and the CLI were making, in the one file that
/// could have caught it.
fn server_base_url(server: *const Server) -> String {
    let json = server_info(server);
    let host = json["host"].as_str().expect("info reports a host");
    let port = json["port"].as_u64().unwrap();
    assert_ne!(port, 0, "port 0 must resolve to the actually bound port");
    format!("http://{host}:{port}")
}

/// `ts_server_info_json` as parsed JSON, asserting the call itself succeeded.
fn server_info(server: *const Server) -> serde_json::Value {
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_info_json(server, &mut out) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    serde_json::from_str(&unsafe { take(out) }).unwrap()
}

/// **THE `guardrails` OPTION IS ACTUALLY READ, and an unrecognized spelling
/// is refused rather than silently defaulted.**
///
/// This is the assertion that says the field is WIRED, not merely declared:
/// a `ts_server_start` that ignored the key entirely would start happily on
/// every input here, and the unit tests over `guardrails_config` would still
/// pass because they call the parser directly. The refusal is the observable
/// that can only happen if the option reached the validator.
///
/// It matters because the failure it guards against is invisible: a host that
/// asked for guardrails off and got them on has no way to tell from the
/// outside, which is exactly the state `swift/TurboSparkApp` was in before
/// this option existed.
#[test]
fn the_server_guardrails_option_is_read_rather_than_ignored() {
    let session = endless_session(fixture(), "h", 4);

    for good in ["{}", r#"{"guardrails":"on"}"#, r#"{"guardrails":"off"}"#] {
        let server = unsafe { start_server(&session, good) };
        unsafe { ts_server_stop(server) };
    }

    // Case matters, and so does an empty string: `crates/server/src/args.rs`
    // matches these two literals and nothing else, so accepting more here
    // would make the ABI looser than the flag it mirrors.
    for bad in [
        r#"{"guardrails":"disabled"}"#,
        r#"{"guardrails":"OFF"}"#,
        r#"{"guardrails":""}"#,
    ] {
        let opts = c(bad);
        let mut server: *mut Server = ptr::null_mut();
        let code = unsafe { ts_server_start(&session, opts.as_ptr(), &mut server) };
        assert_ne!(code, abi::TS_OK, "{bad} must be refused");
        assert!(server.is_null(), "a refused start must write no handle");
        let err = last_error();
        assert!(err.contains("guardrails"), "{bad}: {err}");
    }
}

/// **THE `prefixReuse` OPTION IS ACCEPTED, AND A WRONG-typed VALUE IS
/// REFUSED rather than silently dropped.** Same reasoning as the guardrails
/// test above: acceptance alone cannot tell a wired field from a declared
/// one, because serde drops an unknown key without complaint and the server
/// would start happily either way. The refusal is the observable that can
/// only happen if the key reached the parser at all.
///
/// Both spellings matter because the two directions are the two postures:
/// `false` is the one a multi-client server needs (and the one no host could
/// previously reach on the in-process path, since `ts_session_open` resolves
/// to on), and `true` is the single-trusted-client case.
#[test]
fn the_server_prefix_reuse_option_is_wired_rather_than_ignored() {
    let session = endless_session(fixture(), "h", 4);

    for good in [
        "{}",
        r#"{"prefixReuse":true}"#,
        r#"{"prefixReuse":false}"#,
        r#"{"prefixReuse":null}"#,
    ] {
        let server = unsafe { start_server(&session, good) };
        unsafe { ts_server_stop(server) };
    }

    // A JSON string here is the shape a host writing `"false"` (the CLI's
    // spelling) would produce. Accepting it would silently invert the
    // setting's meaning for exactly the caller this field exists to serve.
    for bad in [
        r#"{"prefixReuse":"false"}"#,
        r#"{"prefixReuse":"on"}"#,
        r#"{"prefixReuse":1}"#,
    ] {
        let opts = c(bad);
        let mut server: *mut Server = ptr::null_mut();
        let code = unsafe { ts_server_start(&session, opts.as_ptr(), &mut server) };
        assert_ne!(code, abi::TS_OK, "{bad} must be refused");
        assert!(server.is_null(), "a refused start must write no handle");
    }
}

/// A real HTTP round trip through the server this session started, proving
/// `ts_server_start` actually serves requests rather than merely building a
/// `Router` nothing is listening on.
#[tokio::test]
async fn a_server_started_from_a_session_serves_that_sessions_model() {
    let session = endless_session(fixture(), "h", 32);
    let server = unsafe { start_server(&session, "{}") };
    let base = server_base_url(server);

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "m", "max_tokens": 4, "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .expect("a chat completion response carries message.content");
    assert!(!content.is_empty());

    unsafe { ts_server_stop(server) };
}

/// **THE PROPERTY THE `SessionCore` SPLIT EXISTS FOR.** Dropping the
/// `Session` handle that started a server must not take the engine down
/// with it: the server holds its own `Arc<SessionCore>` clone
/// (`session.rs`'s module doc), independent of the handle a caller passed to
/// `ts_server_start`. If this regressed to a borrow, this test would not
/// compile; if it regressed to sharing state without a true clone, the
/// request below would fail against a dropped engine instead of succeeding.
#[tokio::test]
async fn closing_the_session_does_not_stop_a_server_still_serving_it() {
    let session = endless_session(fixture(), "h", 32);
    let server = unsafe { start_server(&session, "{}") };
    let base = server_base_url(server);

    drop(session);

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "m", "max_tokens": 2, "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        200,
        "the server's own Arc<SessionCore> clone must keep the engine alive \
         after the session handle that started it was dropped"
    );

    unsafe { ts_server_stop(server) };
}

/// `ts_server_stop` blocks until the background thread has actually exited
/// (`Server::stop`'s doc), so a connection attempt afterward must fail to
/// connect at all rather than merely time out waiting on a reply.
#[tokio::test]
async fn ts_server_stop_actually_stops_serving() {
    let session = endless_session(fixture(), "h", 4);
    let server = unsafe { start_server(&session, "{}") };
    let base = server_base_url(server);

    unsafe { ts_server_stop(server) };

    let result = reqwest::Client::new()
        .get(format!("{base}/health"))
        .send()
        .await;
    assert!(
        result.is_err(),
        "a request after ts_server_stop should fail to connect, got {result:?}"
    );
}

#[test]
fn ts_server_stop_is_bounded_when_a_request_body_stalls() {
    let session = endless_session(fixture(), "h", 4);
    let server = unsafe { start_server(&session, "{}") };
    let address = server_base_url(server)
        .trim_start_matches("http://")
        .to_string();
    let mut client = TcpStream::connect(address).unwrap();
    client
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
              Content-Type: application/json\r\nContent-Length: 1000000\r\n\r\n{",
        )
        .unwrap();
    std::thread::sleep(Duration::from_millis(50));

    let (done_tx, done_rx) = mpsc::channel();
    let server_address = server as usize;
    let stopper = std::thread::spawn(move || {
        unsafe { ts_server_stop(server_address as *mut Server) };
        let _ = done_tx.send(());
    });

    if done_rx.recv_timeout(Duration::from_secs(3)).is_err() {
        drop(client);
        stopper.join().unwrap();
        panic!("ts_server_stop did not force a stalled request to close");
    }
    stopper.join().unwrap();
}

#[test]
fn server_options_accept_an_api_key_and_report_it_enabled() {
    let session = endless_session(fixture(), "h", 4);
    let server = unsafe { start_server(&session, r#"{"apiKey":"sk-test"}"#) };
    let json = server_info(server);
    assert_eq!(json["authEnabled"], true);
    assert_eq!(json["modelId"], "<scripted>");
    unsafe { ts_server_stop(server) };
}

#[test]
fn server_options_reject_plaintext_wildcard_bind_even_with_an_api_key() {
    let session = endless_session(fixture(), "h", 4);
    let opts = c(r#"{"host":"0.0.0.0","apiKey":"sk-test"}"#);
    let mut server: *mut Server = ptr::null_mut();
    let code = unsafe { ts_server_start(&session, opts.as_ptr(), &mut server) };
    assert_eq!(code, abi::TS_ERR_OPEN);
    assert!(server.is_null());
    assert_eq!(
        last_error(),
        "Host must be loopback or a Tailscale IPv4 address in 100.64.0.0/10"
    );
}

/// **THE HOST IS AN OBSERVATION, AND THIS IS WHAT MAKES IT ONE.**
/// `server.rs` binds a `127.0.0.1` literal and reads the result back out of
/// `local_addr`; nothing else in this workspace can tell whether the reported
/// host came from the read or from the literal. `server_base_url`'s round
/// trips are NOT that check on their own -- a `0.0.0.0` bind still answers a
/// request addressed to `0.0.0.0` on this platform, so they would stay green
/// while the field reported something no caller should copy into a URL.
#[test]
fn the_reported_host_is_the_address_actually_bound() {
    let session = endless_session(fixture(), "h", 4);
    let server = unsafe { start_server(&session, "{}") };
    let json = server_info(server);
    assert_eq!(
        json["host"], "127.0.0.1",
        "this library binds loopback, and info must REPORT that rather than \
         leave a caller to assume it"
    );
    unsafe { ts_server_stop(server) };
}

// ------------------------------------------- attaching, detaching, polling

/// An `endless_session` under a chosen install path, which is what the
/// server derives a model id from.
fn named_session(path: &str, steps: usize) -> Session {
    let tokenizer = fixture();
    let vocab = tokenizer.vocab_size;
    let id = tokenizer.token_to_id("h").unwrap() as usize;
    session_for_testing_named(
        tokenizer,
        vec![one_hot(vocab, id); steps],
        vocab,
        4096,
        path,
    )
}

unsafe fn attach(server: *const Server, session: &Session) -> String {
    let mut out: *mut c_char = ptr::null_mut();
    let code = ts_server_attach_session(server, session, &mut out);
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    take(out)
}

fn poll_events(server: *const Server, max: u32) -> serde_json::Value {
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_poll_events_json(server, max, &mut out) };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    serde_json::from_str(&unsafe { take(out) }).unwrap()
}

async fn chat(base: &str, model: &str) -> (u16, serde_json::Value) {
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model, "max_tokens": 2, "temperature": 0.0,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    (response.status().as_u16(), response.json().await.unwrap())
}

/// **A NULL SESSION IS A RUNNING SERVER WITH NOTHING TO SERVE**, which is
/// the state a GUI starts one in before its user has chosen a model. The
/// socket is bound and `/health` answers. Request-triggered loading is OFF
/// by default, so a named request resolves exactly as the pre-loader server
/// resolved: an empty server answers 503 and nothing a request says can
/// open an installed model.
#[tokio::test]
async fn a_server_started_with_no_session_binds_and_reports_itself_empty() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);

    let info = server_info(server);
    assert_eq!(info["models"].as_array().unwrap().len(), 0);
    assert_eq!(info["modelId"], "");

    let health: serde_json::Value = reqwest::get(format!("{base}/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["state"], "empty");

    let (status, body) = chat(&base, "turbospark-review-nonexistent-model-78ba2035").await;
    assert_eq!(
        status, 503,
        "an empty server is a configuration state, not a missing model"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no model capable"),
        "{body}"
    );

    unsafe { ts_server_stop(server) };
}

/// The opt-in counterpart: with `allowRequestModelLoad` the loader runs on
/// an unattached name, finds no installed match, and answers the documented
/// 404 with suggestions -- without opening anything, which a nonexistent
/// identity cannot.
#[tokio::test]
async fn opt_in_request_loading_reports_an_unknown_name_with_suggestions() {
    let server = unsafe { start_server(ptr::null(), r#"{"allowRequestModelLoad":true}"#) };
    let base = server_base_url(server);

    let (status, body) = chat(&base, "turbospark-review-nonexistent-model-78ba2035").await;
    assert_eq!(
        status, 404,
        "an unknown installed identity should be missing"
    );
    assert_eq!(body["error"]["code"], "model_not_found");
    assert_eq!(body["error"]["available"], serde_json::json!([]));
    assert!(body["error"]["suggestions"].is_array());

    unsafe { ts_server_stop(server) };
}

/// **THE MODEL-COUNT CAP BINDS HOST ATTACHES TOO, AT THE ABI BOUNDARY.**
/// `maxAttachedModels` is a residency ceiling over everything the server
/// holds, so a second attach over the cap is refused with the limit named
/// rather than admitted and left for memory pressure to discover.
#[test]
fn max_attached_models_refuses_an_attach_over_the_cap() {
    let server = unsafe { start_server(ptr::null(), r#"{"maxAttachedModels":1}"#) };
    let first = named_session("/models/alpha.gturbo", 32);
    let second = named_session("/models/beta.gturbo", 32);

    let id = unsafe { attach(server, &first) };
    assert_eq!(id, "alpha.gturbo");

    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_attach_session(server, &second, &mut out) };
    assert_ne!(code, abi::TS_OK, "the second attach must be refused");
    assert!(out.is_null(), "a refused attach must not write an id");
    assert!(last_error().contains("limit of 1"), "{}", last_error());

    // The refused attach left nothing half-attached.
    assert_eq!(server_info(server)["models"].as_array().unwrap().len(), 1);

    unsafe { ts_server_stop(server) };
}

/// Attaching takes effect on a RUNNING server: no rebind, and the port the
/// caller already handed out keeps working.
#[tokio::test]
async fn a_model_attached_to_a_running_server_is_served_on_the_same_port() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let session = named_session("/models/alpha.gturbo", 32);

    let id = unsafe { attach(server, &session) };
    assert_eq!(id, "alpha.gturbo", "the id is the install directory's name");

    let (status, body) = chat(&base, "alpha.gturbo").await;
    assert_eq!(status, 200, "{body}");

    let alias = "claude-turbospark-alpha.gturbo";
    let (status, body) = chat(&base, alias).await;
    assert_eq!(status, 200, "{body}");

    let listed: serde_json::Value = reqwest::get(format!("{base}/v1/models"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        listed["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["alpha.gturbo", alias]
    );
    assert_eq!(server_info(server)["models"][0], "alpha.gturbo");

    unsafe { ts_server_stop(server) };
}

/// Two models, addressed by id, on one server and one port.
#[tokio::test]
async fn two_attached_models_are_both_addressable_and_an_unknown_name_is_not() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let alpha = named_session("/models/alpha.gturbo", 32);
    let beta = named_session("/models/beta.gturbo", 32);
    unsafe {
        attach(server, &alpha);
        attach(server, &beta);
    }

    assert_eq!(
        server_info(server)["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["alpha.gturbo", "beta.gturbo"],
        "reported in attachment order"
    );

    for id in ["alpha.gturbo", "beta.gturbo"] {
        assert_eq!(chat(&base, id).await.0, 200, "{id}");
    }
    // With two attached there is a real ambiguity, so the fallback that
    // serves any name on a one-model server does not apply.
    assert_eq!(chat(&base, "neither-of-them").await.0, 404);

    unsafe { ts_server_stop(server) };
}

/// **A DUPLICATE ID IS REFUSED BY NAME.** Both scripted sessions here take
/// the default `<scripted>` path, so both derive the same id -- which is the
/// shape of a caller opening one install twice. Renaming the second would
/// make it addressable under a name the caller never learned, and would then
/// make a detach under the name they DO know remove the wrong one.
#[test]
fn attaching_a_second_model_under_the_same_id_is_refused() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let first = endless_session(fixture(), "h", 4);
    let second = endless_session(fixture(), "h", 4);
    unsafe { attach(server, &first) };

    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_attach_session(server, &second, &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(out.is_null(), "a refused attach must not write an id");
    assert!(
        last_error().contains("already attached"),
        "the error must say why: {:?}",
        last_error()
    );
    assert_eq!(
        server_info(server)["models"].as_array().unwrap().len(),
        1,
        "the refused attach must not have half-added anything"
    );

    unsafe { ts_server_stop(server) };
}

/// A canonical id must not steal another model's Claude discovery alias. The
/// FFI registry is mutable, so this is the live-server counterpart to the
/// static registry's identity-collision checks.
#[test]
fn attaching_a_model_under_an_existing_claude_alias_is_refused() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let first = named_session("/models/alpha.gturbo", 32);
    let colliding = named_session("/models/claude-turbospark-alpha.gturbo", 32);
    unsafe { attach(server, &first) };

    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_attach_session(server, &colliding, &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(out.is_null(), "a refused attach must not write an id");
    assert!(
        last_error().contains("already attached"),
        "{:?}",
        last_error()
    );
    assert_eq!(server_info(server)["models"].as_array().unwrap().len(), 1);

    unsafe { ts_server_stop(server) };
}

/// Detaching removes the model from routing, and detaching one that is not
/// there is reported rather than silently succeeding.
///
/// **WHICH MODEL ANSWERED IS READ OFF THE EVENT STREAM, because the response
/// cannot say.** An OpenAI response echoes the request's own `model` field,
/// so a chat that returns 200 with `"model": "alpha.gturbo"` is equally
/// consistent with alpha having served it and with beta having served it
/// under the fallback -- which is exactly the pair this test has to tell
/// apart. `requestRouted.served` is the only place the answer exists.
#[tokio::test]
async fn detaching_removes_a_model_from_routing() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let alpha = named_session("/models/alpha.gturbo", 32);
    let beta = named_session("/models/beta.gturbo", 32);
    unsafe {
        attach(server, &alpha);
        attach(server, &beta);
    }

    let id = c("alpha.gturbo");
    assert_eq!(
        unsafe { ts_server_detach_model(server, id.as_ptr()) },
        abi::TS_OK
    );
    assert_eq!(
        server_info(server)["models"].as_array().unwrap(),
        &vec![serde_json::json!("beta.gturbo")]
    );
    let _ = poll_events(server, 0);

    // **A REQUEST FOR THE DETACHED ID IS STILL ANSWERED, BY THE SURVIVOR.**
    // Down to one model, the single-model fallback applies again and serves
    // any name -- the same rule that keeps a client sending its own default
    // name working. It is worth knowing rather than assuming a 404: a host
    // that detaches a model does NOT stop that name from being accepted, it
    // stops that ENGINE from answering.
    assert_eq!(chat(&base, "alpha.gturbo").await.0, 200);
    let routed = poll_events(server, 0);
    let served = routed["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == "requestRouted")
        .expect("a routed event");
    assert_eq!(served["requested"], "alpha.gturbo");
    assert_eq!(
        served["served"], "beta.gturbo",
        "the detached engine must not be the one that answered"
    );

    let again = unsafe { ts_server_detach_model(server, id.as_ptr()) };
    assert_eq!(
        again,
        abi::TS_ERR_INVALID_ARGUMENT,
        "a detach of something absent means the caller's list and the \
         server's have gone out of step, which is worth saying"
    );

    unsafe { ts_server_stop(server) };
}

/// A model that is answering a request stays attached. Saying "not attached"
/// for it would make a host drop the row while the weights stay in memory.
#[tokio::test(flavor = "multi_thread")]
async fn detaching_a_model_in_use_is_refused_as_busy() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let alpha = named_session("/models/alpha.gturbo", 32);
    unsafe { attach(server, &alpha) };
    let _ = poll_events(server, 0);
    let detach = |id: &str| {
        let id = c(id);
        let code = unsafe { ts_server_detach_model(server, id.as_ptr()) };
        (code, last_error())
    };

    // Holding the gate keeps the request running for as long as needed.
    let gate = runtime::heavy::HeavyWorkGuard::acquire();
    let request = tokio::spawn(async move { chat(&base, "alpha.gturbo").await.0 });
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let events = poll_events(server, 0);
        let events = events["events"].as_array().unwrap();
        if events.iter().any(|e| e["kind"] == "requestRouted") {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "never routed");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (code, message) = detach("alpha.gturbo");
    drop(gate);
    assert_eq!(request.await.unwrap(), 200);
    assert_eq!(code, abi::TS_ERR_BUSY, "{message}");
    assert!(message.contains("alpha.gturbo"), "{message}");
    assert_eq!(server_info(server)["models"][0], "alpha.gturbo");

    // The lease goes a moment after the response does.
    while detach("alpha.gturbo").0 == abi::TS_ERR_BUSY {
        assert!(std::time::Instant::now() < deadline, "still busy");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(detach("alpha.gturbo").0, abi::TS_ERR_INVALID_ARGUMENT);
    unsafe { ts_server_stop(server) };
}

/// A host attaches an install under its folder's name, and the server's own
/// suggestions name it by store alias. Asking for the alias has to reach the
/// attached model, not open the install a second time.
#[tokio::test]
async fn a_host_attached_install_answers_to_its_store_alias() {
    let home = std::env::temp_dir().join(format!("ts-ffi-alias-{}", std::process::id()));
    let install = home.join("models").join("folder-name.gturbo");
    std::fs::create_dir_all(&install).unwrap();
    let row: catalog::InstalledModel = serde_json::from_value(serde_json::json!({
        "alias": "store-alias", "repo": "fixture/model", "revision": "fixture",
        "path": install, "family": "qwen3", "install_bytes": 0,
        "installed_on": "2026-12-23", "status": "unlisted",
    }))
    .unwrap();
    catalog::Store::new(&home).record(&row).unwrap();
    let root = c(home.to_str().unwrap());
    assert_eq!(unsafe { ts_store_root_set(root.as_ptr()) }, abi::TS_OK);

    let server = unsafe { start_server(ptr::null(), r#"{"allowRequestModelLoad":true}"#) };
    let base = server_base_url(server);
    let session = named_session(install.to_str().unwrap(), 32);
    let other = named_session("/models/other.gturbo", 32);
    let id = unsafe { attach(server, &session) };
    // A second model, so the single-model fallback cannot answer.
    unsafe { attach(server, &other) };
    let _ = poll_events(server, 0);
    let (status, body) = chat(&base, "store-alias").await;
    let events = poll_events(server, 0);
    unsafe { ts_server_stop(server) };
    unsafe { ts_store_root_set(ptr::null()) };
    std::fs::remove_dir_all(&home).unwrap();

    assert_eq!(
        id, "folder-name.gturbo",
        "the id is still the folder's name"
    );
    assert_eq!(status, 200, "{body}");
    let served = events["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == "requestRouted")
        .expect("a routed event");
    assert_eq!(served["served"], "folder-name.gturbo");
}

/// The idle-unload policy is reachable from the C surface: as a start option,
/// and as a setter on a running server. The sweep itself is covered in
/// `server_idle`; this proves the ABI reaches it and refuses a null handle.
#[test]
fn idle_unload_is_settable_at_start_and_while_running() {
    let server = unsafe { start_server(ptr::null(), r#"{"idleUnloadSeconds":120}"#) };
    assert_eq!(unsafe { ts_server_set_idle_unload(server, 60) }, abi::TS_OK);
    assert_eq!(unsafe { ts_server_set_idle_unload(server, 0) }, abi::TS_OK);
    assert_eq!(
        unsafe { ts_server_set_idle_unload(ptr::null(), 60) },
        abi::TS_ERR_INVALID_ARGUMENT
    );
    unsafe { ts_server_stop(server) };
}

/// **THE EVENTS ARE WHAT A HOST'S CONSOLE AND GRAPHS ARE BUILT ON.** Asserted
/// as a SEQUENCE rather than a set: a console renders them in order, and the
/// generation counters arriving before the request was routed would be
/// unreadable.
#[tokio::test]
async fn polling_drains_the_events_of_a_served_request_in_order() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let session = named_session("/models/alpha.gturbo", 32);
    unsafe { attach(server, &session) };

    // The attach itself is an event, and draining it here leaves the next
    // poll showing only the request.
    let attached = poll_events(server, 0);
    assert_eq!(attached["events"][0]["kind"], "modelAttached");
    assert_eq!(attached["events"][0]["model"], "alpha.gturbo");
    assert_eq!(attached["dropped"], 0);

    assert_eq!(chat(&base, "alpha.gturbo").await.0, 200);

    let drained = poll_events(server, 0);
    let kinds: Vec<&str> = drained["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        vec![
            "requestStarted",
            "requestRouted",
            "generated",
            "requestFinished"
        ]
    );

    let events = drained["events"].as_array().unwrap();
    assert_eq!(events[0]["path"], "/v1/chat/completions");
    assert_eq!(events[1]["served"], "alpha.gturbo");
    assert_eq!(events[2]["newTokens"], 2, "max_tokens was 2");
    assert_eq!(events[3]["status"], 200);
    // One request, so every event carries the same id -- which is what ties
    // them together in a console.
    let id = events[0]["id"].as_u64().unwrap();
    assert!(events[..4]
        .iter()
        .all(|e| e["id"] == id || e["id"].is_null()));

    unsafe { ts_server_stop(server) };
}

/// A drain returns each event exactly once. A host polling on a timer
/// appends what it gets, so a peek would duplicate every row.
#[tokio::test]
async fn a_second_poll_returns_nothing_already_drained() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let session = named_session("/models/alpha.gturbo", 4);
    unsafe { attach(server, &session) };

    assert_eq!(
        poll_events(server, 0)["events"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        poll_events(server, 0)["events"].as_array().unwrap().len(),
        0
    );

    unsafe { ts_server_stop(server) };
}

/// `max` bounds one CALL, not the buffer: the remainder stays queued rather
/// than being discarded, so a burst arrives late and never silently short.
#[tokio::test]
async fn a_bounded_poll_leaves_the_rest_queued() {
    let server = unsafe { start_server(ptr::null(), "{}") };
    let base = server_base_url(server);
    let session = named_session("/models/alpha.gturbo", 32);
    unsafe { attach(server, &session) };
    assert_eq!(chat(&base, "alpha.gturbo").await.0, 200);

    // 1 attach + 4 request events.
    let first = poll_events(server, 2);
    assert_eq!(first["events"].as_array().unwrap().len(), 2);
    let rest = poll_events(server, 0);
    assert_eq!(rest["events"].as_array().unwrap().len(), 3);

    unsafe { ts_server_stop(server) };
}

/// The pre-registry spelling still works: a non-null session at start is
/// exactly an immediate attach, so every caller written against the
/// one-model shape is unaffected.
#[test]
fn starting_with_a_session_is_the_same_as_starting_empty_and_attaching() {
    let session = endless_session(fixture(), "h", 4);
    let server = unsafe { start_server(&session, "{}") };
    let info = server_info(server);
    assert_eq!(info["modelId"], "<scripted>");
    assert_eq!(info["models"][0], "<scripted>");
    unsafe { ts_server_stop(server) };
}

#[test]
fn generation_with_custom_stop_tokens() {
    let tok = fixture();
    let h_id = tok.token_to_id("h").unwrap();
    let session = endless_session(tok, "h", 32);
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(&format!(
        r#"{{"maxNewTokens":10,"temperature":0.0,"stopTokens":[{h_id}]}}"#
    ));
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            None,
            ptr::null_mut(),
            &mut out,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(out) }).unwrap();
    // It stopped on the first token because it is in stop_tokens
    assert!(result["newTokens"].as_u64().unwrap() <= 1);
}

/// A slot count outside `ALLOWED_CACHE_SLOTS` must be REFUSED at the boundary
/// rather than reaching `ExpertCacheSlots::Fixed`.
///
/// This engine is linked into its host -- `swift/TurboSparkApp` has no server
/// and no IPC -- so a value the engine will not honour is not an error a GUI
/// can display: `crates/streaming`'s expert cache panics and the abort takes
/// the whole app with it (root `CLAUDE.md` Gotcha 64 is the concrete case, at
/// `slots == top_k` on the first multi-token prompt). Every other front end
/// validated already; this binding did not, and it is the one whose caller is
/// a picker rather than a typed flag.
///
/// The model path here does not exist ON PURPOSE. Options are mapped before
/// anything is read from disk, which is what makes this reachable with no
/// install on the machine -- and asserting the error names the OPTION rather
/// than the path is what proves the check runs where that comment says.
#[test]
fn an_out_of_set_expert_cache_slot_count_is_refused_before_the_model_is_read() {
    for bad in ["4", "60", "200", "0", "7"] {
        let model = CString::new("/nonexistent/model.gturbo").unwrap();
        let options = CString::new(format!("{{\"expertCacheSlots\":{bad}}}")).unwrap();
        let mut session: *mut Session = ptr::null_mut();
        let code = unsafe { ts_session_open(model.as_ptr(), options.as_ptr(), &mut session) };

        assert_ne!(code, abi::TS_OK, "slots={bad} must not open");
        assert!(session.is_null(), "a failed open must not write a handle");
        let err = last_error();
        assert!(
            err.contains("expertCacheSlots"),
            "the refusal must name the option, not the path: got {err:?} for slots={bad}"
        );
    }

    // And the legal set still gets past the option check -- otherwise the
    // guard above would pass by refusing everything, which is the shape of a
    // gate that cannot fail.
    for good in ["8", "16", "24", "32", "48", "64", "96", "128"] {
        let model = CString::new("/nonexistent/model.gturbo").unwrap();
        let options = CString::new(format!("{{\"expertCacheSlots\":{good}}}")).unwrap();
        let mut session: *mut Session = ptr::null_mut();
        unsafe { ts_session_open(model.as_ptr(), options.as_ptr(), &mut session) };
        let err = last_error();
        assert!(
            !err.contains("expertCacheSlots"),
            "slots={good} is in ALLOWED_CACHE_SLOTS and must reach the model read: got {err:?}"
        );
    }

    // `auto` is not a number and must stay accepted.
    let model = CString::new("/nonexistent/model.gturbo").unwrap();
    let options = CString::new("{\"expertCacheSlots\":\"auto\"}").unwrap();
    let mut session: *mut Session = ptr::null_mut();
    unsafe { ts_session_open(model.as_ptr(), options.as_ptr(), &mut session) };
    assert!(
        !last_error().contains("expertCacheSlots"),
        "automatic sizing must not be caught by the allowed-set check"
    );
}

/// `sized` proves only "a non-negative integer", and 0 is one: an open at it
/// used to succeed and every subsequent `ts_generate` then failed with
/// "resolved window is 0", after the multi-GB open already ran. Refused here
/// instead, before anything is read from disk -- same shape and same reason
/// as the slot-count check above, and the model path is nonexistent for the
/// identical reason: options are mapped first, so this is reachable with no
/// install on the machine.
#[test]
fn a_zero_max_context_is_refused_before_the_model_is_read() {
    let model = CString::new("/nonexistent/model.gturbo").unwrap();
    let options = CString::new("{\"maxContext\":0}").unwrap();
    let mut session: *mut Session = ptr::null_mut();
    let code = unsafe { ts_session_open(model.as_ptr(), options.as_ptr(), &mut session) };

    assert_ne!(code, abi::TS_OK, "maxContext=0 must not open");
    assert!(session.is_null(), "a failed open must not write a handle");
    let err = last_error();
    assert!(
        err.contains("maxContext"),
        "the refusal must name the option, not the path: got {err:?}"
    );

    // The gate-that-cannot-fail check: a legal window must still reach the
    // model read rather than being caught by this guard.
    let model = CString::new("/nonexistent/model.gturbo").unwrap();
    let options = CString::new("{\"maxContext\":1}").unwrap();
    let mut session: *mut Session = ptr::null_mut();
    unsafe { ts_session_open(model.as_ptr(), options.as_ptr(), &mut session) };
    assert!(
        !last_error().contains("maxContext"),
        "maxContext=1 is legal and must reach the model read: got {:?}",
        last_error()
    );
}

#[test]
fn hf_token_c_surface_lifecycle() {
    let tmp = std::env::temp_dir().join(format!("ts_hf_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let old_home = std::env::var_os("TURBOSPARK_HOME");
    let old_hf_token = std::env::var_os("HF_TOKEN");
    let old_hub_token = std::env::var_os("HUGGING_FACE_HUB_TOKEN");
    let old_hf_home = std::env::var_os("HF_HOME");

    std::env::set_var("TURBOSPARK_HOME", &tmp);
    std::env::set_var("HF_HOME", tmp.join("hf_home"));
    std::env::remove_var("HF_TOKEN");
    std::env::remove_var("HUGGING_FACE_HUB_TOKEN");

    // Null check
    let code = unsafe { ts_hf_token_get(ptr::null_mut()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    let code = unsafe { ts_hf_token_set(ptr::null()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    // Initial get: should be null pointer and TS_OK
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hf_token_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    assert!(out.is_null());

    // Set token
    let token_c = CString::new("hf_testtoken12345").unwrap();
    let code = unsafe { ts_hf_token_set(token_c.as_ptr()) };
    assert_eq!(code, abi::TS_OK);

    // Get token
    let code = unsafe { ts_hf_token_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    assert!(!out.is_null());
    let token_read = unsafe { take(out) };
    assert_eq!(token_read, "hf_testtoken12345");

    // Clear token
    let code = unsafe { ts_hf_token_clear() };
    assert_eq!(code, abi::TS_OK);

    // Get again
    out = ptr::null_mut();
    let code = unsafe { ts_hf_token_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    assert!(out.is_null());

    // Validate invalid token
    let invalid_c = CString::new("hf_dummy_bad_token").unwrap();
    let mut val_out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hf_token_validate_json(invalid_c.as_ptr(), &mut val_out) };
    assert_eq!(code, abi::TS_OK);
    assert!(!val_out.is_null());
    let json_str = unsafe { take(val_out) };
    let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert!(parsed.get("status").is_some());

    if let Some(h) = old_home {
        std::env::set_var("TURBOSPARK_HOME", h);
    } else {
        std::env::remove_var("TURBOSPARK_HOME");
    }
    if let Some(t) = old_hf_token {
        std::env::set_var("HF_TOKEN", t);
    }
    if let Some(t) = old_hub_token {
        std::env::set_var("HUGGING_FACE_HUB_TOKEN", t);
    }
    if let Some(h) = old_hf_home {
        std::env::set_var("HF_HOME", h);
    } else {
        std::env::remove_var("HF_HOME");
    }
}

#[test]
fn hf_endpoint_c_surface_lifecycle() {
    let old_ep = std::env::var_os("HF_ENDPOINT");

    // Null out check
    let code = unsafe { ts_hf_endpoint_get(ptr::null_mut()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    // Initial get: should be default https://huggingface.co
    std::env::remove_var("HF_ENDPOINT");
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hf_endpoint_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    assert!(!out.is_null());
    let default_val = unsafe { take(out) };
    assert_eq!(default_val, "https://huggingface.co");

    // Set custom mirror endpoint
    let custom_c = CString::new("https://hf-mirror.com").unwrap();
    let code = unsafe { ts_hf_endpoint_set(custom_c.as_ptr()) };
    assert_eq!(code, abi::TS_OK);

    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hf_endpoint_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    let custom_read = unsafe { take(out) };
    assert_eq!(custom_read, "https://hf-mirror.com");

    // Reset via null pointer
    let code = unsafe { ts_hf_endpoint_set(ptr::null()) };
    assert_eq!(code, abi::TS_OK);

    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_hf_endpoint_get(&mut out) };
    assert_eq!(code, abi::TS_OK);
    let reset_read = unsafe { take(out) };
    assert_eq!(reset_read, "https://huggingface.co");

    if let Some(ep) = old_ep {
        std::env::set_var("HF_ENDPOINT", ep);
    } else {
        std::env::remove_var("HF_ENDPOINT");
    }
}

#[test]
fn cosine_similarity_c_surface() {
    // Null checks
    let sim = unsafe { ts_cosine_similarity(ptr::null(), ptr::null(), 0) };
    assert_eq!(sim, 0.0);

    let v1 = [1.0f32, 0.0f32, 0.0f32];
    let v2 = [1.0f32, 0.0f32, 0.0f32];
    let v3 = [0.0f32, 1.0f32, 0.0f32];

    let sim_same = unsafe { ts_cosine_similarity(v1.as_ptr(), v2.as_ptr(), 3) };
    assert!((sim_same - 1.0).abs() < 1e-5);

    let sim_ortho = unsafe { ts_cosine_similarity(v1.as_ptr(), v3.as_ptr(), 3) };
    assert!(sim_ortho.abs() < 1e-5);

    // The entry point normalizes, so an arbitrary magnitude gets an honest
    // angle rather than a raw dot product.
    let v4 = [5.0f32, 0.0f32, 0.0f32];
    let sim_scaled = unsafe { ts_cosine_similarity(v4.as_ptr(), v2.as_ptr(), 3) };
    assert!((sim_scaled - 1.0).abs() < 1e-5);
    let zero = [0.0f32, 0.0f32, 0.0f32];
    assert_eq!(
        unsafe { ts_cosine_similarity(v1.as_ptr(), zero.as_ptr(), 3) },
        0.0
    );
}

#[test]
fn server_attach_embedding_model_null_and_missing_checks() {
    let code =
        unsafe { ts_server_attach_embedding_model(ptr::null(), ptr::null(), ptr::null_mut()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    // Start an empty server
    let mut server_ptr: *mut Server = ptr::null_mut();
    let opts = CString::new(r#"{"port":0}"#).unwrap();
    let code = unsafe { ts_server_start(ptr::null(), opts.as_ptr(), &mut server_ptr) };
    assert_eq!(code, abi::TS_OK);
    assert!(!server_ptr.is_null());

    // Null path
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_server_attach_embedding_model(server_ptr, ptr::null(), &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    // Missing path
    let missing_path = CString::new("/nonexistent/model/path").unwrap();
    let code =
        unsafe { ts_server_attach_embedding_model(server_ptr, missing_path.as_ptr(), &mut out) };
    assert_eq!(code, abi::TS_ERR_OPEN);

    unsafe { ts_server_stop(server_ptr) };
}

#[test]
fn embedding_encode_null_and_invalid_checks() {
    let code = unsafe { ts_embedding_encode_json(ptr::null(), ptr::null(), ptr::null_mut()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    let dummy_path = CString::new("/nonexistent/path").unwrap();
    let mut out: *mut c_char = ptr::null_mut();
    let code = unsafe { ts_embedding_encode_json(dummy_path.as_ptr(), ptr::null(), &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);

    let bad_json = CString::new("not valid json").unwrap();
    let code =
        unsafe { ts_embedding_encode_json(dummy_path.as_ptr(), bad_json.as_ptr(), &mut out) };
    #[cfg(target_os = "macos")]
    assert_eq!(code, abi::TS_ERR_JSON);
    #[cfg(not(target_os = "macos"))]
    assert_eq!(code, abi::TS_ERR_UNSUPPORTED);
}

#[test]
#[cfg(target_os = "macos")]
fn embedding_encoder_cache_real_model_measurement() {
    let Ok(model_path) = std::env::var("TURBOSPARK_ENCODER_TEST_MODEL") else {
        return;
    };
    let path = c(&model_path);
    let texts = c(r#"["A short memory about local models"]"#);
    let rss_kib = || {
        std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|text| text.trim().parse::<u64>().ok())
    };
    let encode = || {
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe { ts_embedding_encode_json(path.as_ptr(), texts.as_ptr(), &mut out) };
        assert_eq!(code, abi::TS_OK, "{}", last_error());
        let json = unsafe { take(out) };
        serde_json::from_str::<Vec<Vec<f32>>>(&json).unwrap()
    };
    let rss_before = rss_kib();
    let cold_start = std::time::Instant::now();
    let first = encode();
    let cold = cold_start.elapsed();
    let rss_after_cold = rss_kib();
    let warm_start = std::time::Instant::now();
    let second = encode();
    let warm = warm_start.elapsed();
    let rss_after_warm = rss_kib();
    assert_eq!(first, second);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].len(), 384);
    eprintln!(
        "encoder cache: cold={cold:?}, repeated={warm:?}, rss_kib={rss_before:?}/{rss_after_cold:?}/{rss_after_warm:?}"
    );
}

#[test]
#[cfg(target_os = "macos")]
fn stt_open_rejects_hostile_architecture_before_loading_and_clears_handle() {
    let dir = std::env::temp_dir().join(format!("ts-stt-admission-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = serde_json::json!({
        "model_type":"whisper", "d_model":384, "encoder_layers":512, "decoder_layers":512,
        "encoder_attention_heads":6, "decoder_attention_heads":6,
        "encoder_ffn_dim":1536, "decoder_ffn_dim":1536, "vocab_size":51864,
        "num_mel_bins":80, "max_source_positions":1500, "max_target_positions":448
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let path = c(dir.to_str().unwrap());
    let mut model = std::ptr::NonNull::<TsSttModel>::dangling().as_ptr();
    let result = unsafe { ts_stt_open(path.as_ptr(), &mut model) };
    assert_eq!(result, abi::TS_ERR_OPEN);
    assert!(model.is_null());
    let error = last_error();
    assert!(
        error.contains("encoder_layers") && error.contains("maximum"),
        "{error}"
    );

    std::fs::write(dir.join("config.json"), vec![b' '; (1 << 20) + 1]).unwrap();
    let result = unsafe { ts_stt_open(path.as_ptr(), &mut model) };
    assert_eq!(result, abi::TS_ERR_OPEN);
    assert!(model.is_null());
    assert!(last_error().contains("1 MiB limit"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg(target_os = "macos")]
fn stt_handles_reject_null_and_unknown_inputs() {
    let mut model: *mut TsSttModel = ptr::null_mut();
    let code = unsafe { ts_stt_open(ptr::null(), &mut model) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(model.is_null());
    assert!(last_error().contains("modelDir"));

    let missing = c("/definitely/not/a/turbospark-speech-install");
    let code = unsafe { ts_stt_open(missing.as_ptr(), &mut model) };
    assert_eq!(code, abi::TS_ERR_OPEN);
    assert!(model.is_null());
    assert!(!last_error().is_empty());

    // A null handle is a no-op success.
    let code = unsafe { ts_stt_close(ptr::null_mut()) };
    assert_eq!(code, abi::TS_OK);

    // Stream calls refuse null handles with the invalid-argument code.
    let mut stream: *mut TsSttStream = ptr::null_mut();
    let code = unsafe { ts_stt_stream_open(ptr::null_mut(), ptr::null(), &mut stream) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(stream.is_null());

    let mut output = ptr::null_mut();
    let code = unsafe { ts_stt_stream_append(ptr::null_mut(), c("{}").as_ptr(), &mut output) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(output.is_null());
    let code = unsafe { ts_stt_stream_finish(ptr::null_mut(), &mut output) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(output.is_null());
    let code = unsafe { ts_stt_stream_cancel(ptr::null_mut()) };
    assert_eq!(code, abi::TS_OK);
    let code = unsafe { ts_stt_stream_close(ptr::null_mut()) };
    assert_eq!(code, abi::TS_OK);
}

#[test]
fn server_audio_symbols_validate_arguments() {
    let mut out = ptr::null_mut();
    let code =
        unsafe { ts_server_attach_audio_model(ptr::null(), ptr::null(), ptr::null(), &mut out) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(out.is_null());

    let code = unsafe { ts_server_detach_audio_model(ptr::null(), ptr::null()) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
}

#[test]
#[cfg(not(target_os = "macos"))]
fn stt_symbols_return_platform_refusals_off_macos() {
    let mut model = ptr::null_mut();
    let mut stream = ptr::null_mut();
    let mut output = ptr::null_mut();
    unsafe {
        let codes = [
            ts_stt_open(ptr::null(), &mut model),
            ts_stt_close(ptr::null_mut()),
            ts_stt_stream_open(ptr::null_mut(), ptr::null(), &mut stream),
            ts_stt_stream_append(ptr::null_mut(), ptr::null(), &mut output),
            ts_stt_stream_finish(ptr::null_mut(), &mut output),
            ts_stt_stream_cancel(ptr::null_mut()),
            ts_stt_stream_close(ptr::null_mut()),
        ];
        assert_eq!(codes, [abi::TS_ERR_UNSUPPORTED; 7]);
    }
    assert!(model.is_null() && stream.is_null() && output.is_null());
    assert!(last_error().contains("macOS"));
}

/// The full STT ABI path against a real install. Skipped unless
/// TS_STT_TEST_MODEL names a speech directory, so the default suite never
/// downloads or requires a checkpoint.
#[test]
#[cfg(target_os = "macos")]
fn stt_full_path_transcribes_deterministically() {
    let Some(model_dir) = std::env::var_os("TS_STT_TEST_MODEL") else {
        return; // no model staged; the contract tests above cover the ABI
    };
    let wav = std::env::var_os("TS_STT_TEST_WAV");
    let dir = std::path::PathBuf::from(model_dir);
    assert!(
        dir.is_dir(),
        "TS_STT_TEST_MODEL must name an existing install"
    );

    // Build PCM from the WAV under test (16 kHz mono), or silence.
    let pcm: Vec<f32> = match wav {
        Some(w) => {
            let bytes = std::fs::read(w).expect("read wav");
            let wave = audio::read_wav_f32_bytes(&bytes).expect("decode wav");
            assert_eq!(
                wave.sample_rate, 16_000,
                "TS_STT_TEST_WAV must be 16 kHz PCM"
            );
            assert_eq!(wave.channels, 1, "TS_STT_TEST_WAV must be mono PCM");
            wave.samples
        }
        None => vec![0.0; 16_000],
    };

    let mut model: *mut TsSttModel = ptr::null_mut();
    let dir_c = c(dir.to_str().unwrap());
    let code = unsafe { ts_stt_open(dir_c.as_ptr(), &mut model) };
    assert_eq!(code, abi::TS_OK, "open: {}", last_error());

    let mut stream: *mut TsSttStream = ptr::null_mut();
    let code = unsafe { ts_stt_stream_open(model, ptr::null(), &mut stream) };
    assert_eq!(code, abi::TS_OK, "stream open: {}", last_error());

    // Append in 1-second chunks, each well under the two-second cap.
    let chunk = 16_000usize;
    for window in pcm.chunks(chunk) {
        let mut bytes = Vec::with_capacity(window.len() * 4);
        for s in window {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let encoded = base64_encode_for_test(&bytes);
        let encoded_c = c(&encoded);
        let out = Box::into_raw(Box::new(std::ptr::null_mut::<std::os::raw::c_char>()));
        let code = unsafe { ts_stt_stream_append(stream, encoded_c.as_ptr(), out) };
        assert_eq!(code, abi::TS_OK, "append: {}", last_error());
        unsafe { ts_string_free(*out) };
        unsafe { drop(Box::from_raw(out)) };
    }

    let out = Box::into_raw(Box::new(std::ptr::null_mut::<std::os::raw::c_char>()));
    let code = unsafe { ts_stt_stream_finish(stream, out) };
    assert_eq!(code, abi::TS_OK, "finish: {}", last_error());
    let json = unsafe { std::ffi::CStr::from_ptr(*out).to_str().unwrap().to_string() };
    unsafe { ts_string_free(*out) };
    unsafe { drop(Box::from_raw(out)) };
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("segment json");
    assert!(parsed["segments"].is_array());
    assert!(parsed["languageDetected"].is_string());

    // Determinism: a second stream over the same audio finishes to the
    // same segments.
    let mut stream2: *mut TsSttStream = ptr::null_mut();
    let code = unsafe { ts_stt_stream_open(model, ptr::null(), &mut stream2) };
    assert_eq!(code, abi::TS_OK);
    for window in pcm.chunks(chunk) {
        let mut bytes = Vec::with_capacity(window.len() * 4);
        for s in window {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let encoded = base64_encode_for_test(&bytes);
        let encoded_c = c(&encoded);
        let out = Box::into_raw(Box::new(std::ptr::null_mut::<std::os::raw::c_char>()));
        let code = unsafe { ts_stt_stream_append(stream2, encoded_c.as_ptr(), out) };
        assert_eq!(code, abi::TS_OK);
        unsafe { ts_string_free(*out) };
        unsafe { drop(Box::from_raw(out)) };
    }
    let out = Box::into_raw(Box::new(std::ptr::null_mut::<std::os::raw::c_char>()));
    let code = unsafe { ts_stt_stream_finish(stream2, out) };
    assert_eq!(code, abi::TS_OK);
    let json2 = unsafe { std::ffi::CStr::from_ptr(*out).to_str().unwrap().to_string() };
    unsafe { ts_string_free(*out) };
    unsafe { drop(Box::from_raw(out)) };
    assert_eq!(json, json2, "same pcm must produce the same segments");

    unsafe { ts_stt_stream_close(stream) };
    unsafe { ts_stt_stream_close(stream2) };
    let code = unsafe { ts_stt_close(model) };
    assert_eq!(code, abi::TS_OK);
}

/// Minimal standard base64 encoder for test payloads.
#[cfg(target_os = "macos")]
fn base64_encode_for_test(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// The tokenizer handle needs no engine: it opens from the tokenizer files
/// alone, and must agree with the library's own encoder token for token.
#[test]
fn a_tokenizer_opens_without_a_session_and_agrees_with_the_encoder() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tokenizer/tests/fixtures/ChatMLTokenizer");
    let dir_c = c(dir.to_str().unwrap());
    let mut tok = ptr::null_mut();
    assert_eq!(
        unsafe { ts_tokenizer_open(dir_c.as_ptr(), &mut tok) },
        abi::TS_OK,
        "{}",
        last_error()
    );
    assert!(!tok.is_null());

    let reference = fixture();
    let text = "Hello, world! This is a tokenizer test.";
    let text_c = c(text);
    let expected = reference.encode(text, false);

    let mut count = 0u32;
    assert_eq!(
        unsafe { ts_tokenizer_count_text_tokens(tok, text_c.as_ptr(), false, &mut count) },
        abi::TS_OK
    );
    assert_eq!(count as usize, expected.len());
    assert!(count > 0);

    let mut out: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { ts_tokenizer_tokenize_json(tok, text_c.as_ptr(), false, &mut out) },
        abi::TS_OK
    );
    let ids: Vec<i32> = serde_json::from_str(&unsafe { take(out) }).unwrap();
    assert_eq!(ids, expected);

    let ids_c = c(&serde_json::to_string(&ids).unwrap());
    let mut back: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { ts_tokenizer_detokenize_json(tok, ids_c.as_ptr(), false, &mut back) },
        abi::TS_OK
    );
    assert_eq!(unsafe { take(back) }, reference.decode(&ids, false));

    unsafe { ts_tokenizer_close(tok) };
    unsafe { ts_tokenizer_close(ptr::null_mut()) };
}

#[test]
fn tokenizer_open_and_use_refuse_bad_arguments_by_name() {
    let mut tok = ptr::null_mut();
    let missing = c("/definitely/not/a/model/dir");
    assert_eq!(
        unsafe { ts_tokenizer_open(missing.as_ptr(), &mut tok) },
        abi::TS_ERR_OPEN
    );
    assert!(tok.is_null(), "a failed open must leave the handle null");
    assert!(last_error().contains("not a directory"), "{}", last_error());

    let mut count = 0u32;
    let text = c("x");
    assert_eq!(
        unsafe { ts_tokenizer_count_text_tokens(ptr::null(), text.as_ptr(), false, &mut count) },
        abi::TS_ERR_INVALID_ARGUMENT
    );
}

/// The scripted producer is called once per PROMPT token as well as once per
/// generated one, so a scripted reply needs `prompt_len - 1` filler steps in
/// front of it. The prompt length is measured with the tokenizer's own tool
/// render, which is the render `ts_generate` performs.
fn scripted_reply_after_tool_prompt(
    tok: &MfTokenizer,
    user: &str,
    tool_name: &str,
    reply: &str,
) -> Vec<Vec<LogitValue>> {
    let vocab = tok.vocab_size;
    let tools = [tokenizer::FunctionDefinition {
        name: tool_name.to_string(),
        description: String::new(),
        parameters: tokenizer::JsonValue::Null,
    }];
    let prompt_len = tok
        .encode_generic_tool_chat(
            &[tokenizer::Message::new(tokenizer::Role::User, user)],
            &tools,
            tokenizer::ReasoningEffort::Off,
        )
        .unwrap()
        .len();
    let mut steps: Vec<_> = (0..prompt_len - 1).map(|_| one_hot(vocab, 0)).collect();
    steps.extend(
        tok.encode(reply, false)
            .into_iter()
            .map(|id| one_hot(vocab, id as usize)),
    );
    steps.push(one_hot(vocab, tok.eos_id as usize));
    steps
}

/// **THE WHOLE TOOL PATH, END TO END, ON A SCRIPTED MODEL.** The model "says"
/// a call to the one function that was offered, in the checkpoint's native
/// markup; the turn must report it as a parsed call, stop with `toolCalls`,
/// and stream it as an event. Temperature 0 so the scripted ids are what the
/// sampler picks.
#[test]
fn an_offered_tool_is_called_parsed_and_reported() {
    let tok = fixture();
    let vocab = tok.vocab_size;
    let markup = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
    let steps = scripted_reply_after_tool_prompt(&tok, "Weather in Oslo?", "get_weather", markup);
    let session = session_for_testing(tok, steps, vocab, 4096);

    let sink = Sink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"Weather in Oslo?"}]"#);
    let options = c(r#"{
        "maxNewTokens": 200, "temperature": 0.0, "topK": 0, "topP": 1.0,
        "tools": [{"name":"get_weather"}]
    }"#);
    let mut result: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            Some(collect),
            &sink as *const Sink as *mut c_void,
            &mut result,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(result) }).unwrap();

    let calls = result["toolCalls"].as_array().expect("toolCalls array");
    assert_eq!(calls.len(), 1, "{result}");
    assert_eq!(calls[0]["name"], "get_weather");
    assert_eq!(calls[0]["id"], "toolu_0", "ids follow the server's scheme");
    assert_eq!(calls[0]["arguments"]["city"], "Oslo", "{result}");
    assert_eq!(result["stopReason"], "toolCalls", "{result}");

    let events = sink.events.lock().unwrap();
    let tool_events: Vec<_> = events.iter().filter(|(k, _)| *k == TS_EVENT_TOOL).collect();
    assert_eq!(tool_events.len(), 1, "one streamed tool event");
    let streamed: serde_json::Value = serde_json::from_str(&tool_events[0].1).unwrap();
    assert_eq!(streamed["name"], "get_weather");
}

/// A call to a function that was NOT offered is not a tool call: the offer is
/// an allowlist, so a model that invents a function does not get it executed.
#[test]
fn a_call_to_a_function_that_was_not_offered_is_not_reported() {
    let tok = fixture();
    let vocab = tok.vocab_size;
    let markup = "<tool_call>\n<function=delete_everything>\n</function>\n</tool_call>";
    let steps = scripted_reply_after_tool_prompt(&tok, "hi", "get_weather", markup);
    let session = session_for_testing(tok, steps, vocab, 4096);

    let sink = Sink {
        events: Mutex::new(Vec::new()),
    };
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{
        "maxNewTokens": 200, "temperature": 0.0, "topK": 0, "topP": 1.0,
        "tools": [{"name":"get_weather"}]
    }"#);
    let mut result: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            Some(collect),
            &sink as *const Sink as *mut c_void,
            &mut result,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(result) }).unwrap();
    assert_eq!(result["toolCalls"].as_array().unwrap().len(), 0, "{result}");
}

#[test]
fn a_malformed_tool_offer_fails_the_turn_by_name_before_any_decoding() {
    let session = endless_session(fixture(), "h", 8);
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let options = c(r#"{"tools":[{"name":"f"},{"name":"f"}]}"#);
    let mut result: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_generate(
            &session,
            messages.as_ptr(),
            options.as_ptr(),
            None,
            ptr::null_mut(),
            &mut result,
        )
    };
    assert_ne!(code, abi::TS_OK);
    assert!(last_error().contains("more than once"), "{}", last_error());
}

const WEATHER_TOOLS: &str = r#"[{"name":"get_weather","description":"Current weather for a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]"#;

fn count_with(session: &Session, messages: &str, tools: Option<&str>) -> u32 {
    let messages = c(messages);
    let tools_c = tools.map(c);
    let mut count: u32 = 0;
    let code = unsafe {
        ts_session_count_tokens_with_tools(
            session,
            messages.as_ptr(),
            ptr::null(),
            tools_c.as_ref().map_or(ptr::null(), |t| t.as_ptr()),
            &mut count,
        )
    };
    assert_eq!(code, abi::TS_OK, "{}", last_error());
    count
}

/// Offered tools are part of the prompt, so they must be part of the count.
#[test]
fn offered_tools_are_counted_in_the_prompt_budget() {
    let session = endless_session(fixture(), "h", 10);
    let messages = r#"[{"role":"user","content":"Weather in Oslo?"}]"#;
    let plain = count_with(&session, messages, None);
    // No tools is exactly the established count.
    let mut established: u32 = 0;
    let m = c(messages);
    assert_eq!(
        unsafe { ts_session_count_tokens(&session, m.as_ptr(), ptr::null(), &mut established) },
        abi::TS_OK
    );
    assert_eq!(plain, established);
    assert_eq!(
        count_with(&session, messages, Some("[]")),
        established,
        "[] is no tools"
    );
    assert_eq!(
        count_with(&session, messages, Some("")),
        established,
        "empty is no tools"
    );

    let with = count_with(&session, messages, Some(WEATHER_TOOLS));
    assert!(
        with > plain + 20,
        "definitions must cost tokens: {with} vs {plain}"
    );
}

#[test]
fn a_bad_tool_list_is_refused_by_the_counting_calls_too() {
    let session = endless_session(fixture(), "h", 10);
    let messages = c(r#"[{"role":"user","content":"hi"}]"#);
    let mut count: u32 = 0;
    let dup = c(r#"[{"name":"f"},{"name":"f"}]"#);
    let code = unsafe {
        ts_session_count_tokens_with_tools(
            &session,
            messages.as_ptr(),
            ptr::null(),
            dup.as_ptr(),
            &mut count,
        )
    };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(last_error().contains("more than once"), "{}", last_error());
    let junk = c("{not json");
    let code = unsafe {
        ts_session_count_tokens_with_tools(
            &session,
            messages.as_ptr(),
            ptr::null(),
            junk.as_ptr(),
            &mut count,
        )
    };
    assert_eq!(code, abi::TS_ERR_JSON);
}

/// With the definitions rendered in, the same budget keeps fewer turns: the
/// whole point of measuring with them.
#[test]
fn fitting_with_tools_keeps_less_than_fitting_without() {
    let session = endless_session(fixture(), "h", 10);
    let turns: Vec<String> = (0..12)
        .flat_map(|i| {
            [
                format!(r#"{{"role":"user","content":"question number {i} about the weather"}}"#),
                format!(
                    r#"{{"role":"assistant","content":"answer number {i} about the weather"}}"#
                ),
            ]
        })
        .collect();
    let messages_json = format!("[{}]", turns.join(","));
    let messages = c(&messages_json);

    let plain_count = count_with(&session, &messages_json, None);
    // A budget the plain conversation just fits in.
    let budget = plain_count + 5;

    let fit = |tools: Option<&str>| -> serde_json::Value {
        let tools_c = tools.map(c);
        let mut out: *mut c_char = ptr::null_mut();
        let code = unsafe {
            ts_session_fit_window_with_tools_json(
                &session,
                messages.as_ptr(),
                ptr::null(),
                tools_c.as_ref().map_or(ptr::null(), |t| t.as_ptr()),
                budget,
                &mut out,
            )
        };
        assert_eq!(code, abi::TS_OK, "{}", last_error());
        serde_json::from_str(&unsafe { take(out) }).unwrap()
    };

    let without = fit(None);
    let with = fit(Some(WEATHER_TOOLS));
    assert_eq!(
        without["removedTurnCount"], 0,
        "the plain conversation fits: {without}"
    );
    assert!(
        with["removedTurnCount"].as_u64().unwrap() > 0,
        "the tool definitions take room, so older turns must go: {with}"
    );
    assert!(
        with["retained"].as_array().unwrap().len() < without["retained"].as_array().unwrap().len()
    );
}

/// The speech completion copies `sample_count` samples out of Swift's buffer,
/// so the count is bounded before the slice exists. The buffers here really
/// hold the claimed samples, so the oversized call stays well defined before
/// the fix: it copies and then fails on the unknown request id, which is
/// what the bound assertion catches.
#[test]
fn server_complete_audio_speech_refuses_a_count_over_the_output_limit() {
    // runtime::native_audio::MAX_OUTPUT_SAMPLES, the in-process speech cap.
    const MAX: usize = 44_100 * 2 * 360;
    let mut server_ptr: *mut Server = ptr::null_mut();
    let opts = CString::new(r#"{"port":0}"#).unwrap();
    let code = unsafe { ts_server_start(ptr::null(), opts.as_ptr(), &mut server_ptr) };
    assert_eq!(code, abi::TS_OK);
    let pcm = vec![0.0f32; MAX + 1];

    let code = unsafe {
        ts_server_complete_audio_speech_request(
            server_ptr,
            7,
            pcm.as_ptr(),
            MAX + 1,
            24_000,
            ptr::null(),
        )
    };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    let why = last_error();
    assert!(why.contains("limit"), "must fail on the bound, got: {why}");

    // The largest legal count passes the bound and fails on the request id,
    // so a bound off by one would report the limit here.
    let code = unsafe {
        ts_server_complete_audio_speech_request(
            server_ptr,
            7,
            pcm.as_ptr(),
            MAX,
            24_000,
            ptr::null(),
        )
    };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    let why = last_error();
    assert!(why.contains("no longer active"), "got: {why}");

    unsafe { ts_server_stop(server_ptr) };
}

/// Every other open-style entry point nulls `*out` before it can fail, so a
/// caller that reuses one out variable across attempts never reads the
/// previous attempt's handle back after a failure and frees it twice. The
/// seeded value is a dangling sentinel that nothing dereferences.
#[test]
fn a_failed_session_open_clears_a_seeded_out_handle() {
    let seeded = ptr::NonNull::<Session>::dangling().as_ptr();

    let mut session: *mut Session = seeded;
    let code = unsafe { ts_session_open(ptr::null(), ptr::null(), &mut session) };
    assert_eq!(code, abi::TS_ERR_INVALID_ARGUMENT);
    assert!(session.is_null(), "a refused argument must clear *out");

    // Past argument parsing: the open itself fails on a missing directory.
    let missing = CString::new("/nonexistent/turbospark-ffi-06-model").unwrap();
    let mut session: *mut Session = seeded;
    let code = unsafe { ts_session_open(missing.as_ptr(), ptr::null(), &mut session) };
    assert_ne!(code, abi::TS_OK);
    assert!(session.is_null(), "a failed open must clear *out");
}
