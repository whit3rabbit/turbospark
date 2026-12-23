//! Protocol and session behavior against a fake engine. No model involved.

mod common;
use common::*;
use serde_json::{json, Value};
use std::time::Duration;
use turbospark_acp::{StopReason, ToolCall};

fn end_turn() -> impl Fn(
    &turbospark_acp::TurnRequest,
    &mut dyn turbospark_acp::TurnHost,
) -> Result<StopReason, String>
       + Send
       + Sync {
    |_, h| {
        h.text_delta("hi");
        Ok(StopReason::EndTurn)
    }
}

/// The v1 spec's answer for a session that is not active: "resource not
/// found", with the id echoed.
fn assert_unknown_session(r: &Value, sid: &str) {
    assert_eq!(r["error"]["code"], -32002, "{r}");
    assert_eq!(r["error"]["data"]["sessionId"], sid, "{r}");
}

/// An engine whose turn echoes the prompt, or for "hold" streams one chunk
/// and then runs until it is cancelled.
fn holding() -> impl Fn(
    &turbospark_acp::TurnRequest,
    &mut dyn turbospark_acp::TurnHost,
) -> Result<StopReason, String>
       + Send
       + Sync {
    |req, h| {
        let last = req.history.last().unwrap().text.clone();
        h.text_delta(&last);
        while last == "hold" && !h.cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(StopReason::EndTurn)
    }
}

#[test]
fn initialize_negotiates_and_session_new_requires_it() {
    let t = Tmp::new("init");
    let mut c = start(cfg_in(&t.0), end_turn());
    // Before initialize.
    let id = c.request("session/new", json!({"cwd": t.ws()}));
    assert_eq!(c.response(id)["error"]["code"], -32002);
    let r = c.initialize(false, false);
    assert_eq!(r["result"]["protocolVersion"], 1);
    assert_eq!(r["result"]["agentCapabilities"]["loadSession"], false);
    assert_eq!(
        r["result"]["agentCapabilities"]["sessionCapabilities"],
        json!({"close": {}})
    );
    assert_eq!(r["result"]["authMethods"], json!([]));
    // Authentication is not offered.
    let id = c.request("authenticate", json!({"methodId": "x"}));
    assert_eq!(c.response(id)["error"]["code"], -32601);
    // Unknown method.
    let id = c.request("terminal/create", json!({}));
    assert_eq!(c.response(id)["error"]["code"], -32601);
    c.close().unwrap();
}

#[test]
fn session_new_validates_the_workspace_root() {
    let t = Tmp::new("root");
    let mut c = start(cfg_in(&t.0), end_turn());
    c.initialize(false, false);
    for bad in ["relative/dir", "/", "", "/definitely/not/here/xyz"] {
        let id = c.request("session/new", json!({"cwd": bad}));
        assert_eq!(c.response(id)["error"]["code"], -32602, "cwd {bad:?}");
    }
    let id = c.request("session/new", json!({}));
    assert_eq!(c.response(id)["error"]["code"], -32602);
    let sid = c.new_session(t.ws().to_str().unwrap());
    assert!(sid.starts_with("sess_"));
    c.close().unwrap();
}

#[test]
fn allow_list_confines_session_roots() {
    let t = Tmp::new("allow");
    let mut cfg = cfg_in(&t.0);
    let ok = t.0.join("ok");
    let other = t.0.join("other");
    std::fs::create_dir_all(&ok).unwrap();
    std::fs::create_dir_all(&other).unwrap();
    cfg.allowed_roots = vec![ok.clone()];
    let mut c = start(cfg, end_turn());
    c.initialize(false, false);
    let id = c.request("session/new", json!({"cwd": other}));
    assert_eq!(c.response(id)["error"]["code"], -32602);
    c.new_session(ok.to_str().unwrap());
    c.close().unwrap();
}

#[test]
fn prompt_streams_deltas_in_order_and_persists_the_record() {
    let t = Tmp::new("stream");
    let state = t.0.join("state");
    let mut c = start(cfg_in(&t.0), |_, h| {
        for part in ["al", "pha", "!"] {
            h.text_delta(part);
        }
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let id = c.prompt(&sid, "hello");
    let r = c.response(id);
    assert_eq!(r["result"]["stopReason"], "end_turn");
    let chunks: Vec<String> = c
        .updates()
        .iter()
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(chunks, ["al", "pha", "!"]);
    c.close().unwrap();
    let rec: Value =
        serde_json::from_slice(&std::fs::read(state.join(format!("{sid}.json"))).unwrap()).unwrap();
    assert_eq!(rec["history"][0]["role"], "user");
    assert_eq!(rec["history"][0]["text"], "hello");
    assert_eq!(rec["history"][1]["role"], "assistant");
    assert_eq!(rec["history"][1]["text"], "alpha!");
}

#[test]
fn history_carries_across_turns() {
    let t = Tmp::new("hist");
    let mut c = start(cfg_in(&t.0), |req, h| {
        h.text_delta(&format!("n={}", req.history.len()));
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let a = c.prompt(&sid, "one");
    c.response(a);
    let b = c.prompt(&sid, "two");
    c.response(b);
    let texts: Vec<String> = c
        .updates()
        .iter()
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(texts, ["n=1", "n=3"]);
    c.close().unwrap();
}

#[test]
fn bad_prompts_are_refused() {
    let t = Tmp::new("badp");
    let mut c = start(cfg_in(&t.0), end_turn());
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let id = c.request(
        "session/prompt",
        json!({"sessionId": sid, "prompt":[{"type":"image","data":"AA==","mimeType":"image/png"}]}),
    );
    assert_eq!(c.response(id)["error"]["code"], -32602);
    let id = c.request(
        "session/prompt",
        json!({"sessionId":"sess_nope","prompt":[]}),
    );
    assert_unknown_session(&c.response(id), "sess_nope");
    c.close().unwrap();
}

#[test]
fn engine_error_and_panic_become_rpc_errors_and_the_session_survives() {
    let t = Tmp::new("eerr");
    let mut c = start(cfg_in(&t.0), |req, _| {
        match req.history.last().unwrap().text.as_str() {
            "panic" => panic!("boom"),
            _ => Err("model failed".to_string()),
        }
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let a = c.prompt(&sid, "x");
    let r = c.response(a);
    assert_eq!(r["error"]["code"], -32603);
    assert_eq!(r["error"]["message"], "model failed");
    let b = c.prompt(&sid, "panic");
    let r = c.response(b);
    assert_eq!(r["error"]["code"], -32603);
    // Busy flag was released both times.
    let d = c.prompt(&sid, "again");
    assert_eq!(c.response(d)["error"]["code"], -32603);
    c.close().unwrap();
}

#[test]
fn second_prompt_while_running_is_busy() {
    let t = Tmp::new("busy");
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    let mut c = start(cfg_in(&t.0), move |_, h| {
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5));
        h.text_delta("done");
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let first = c.prompt(&sid, "a");
    // Let the worker start before the second prompt arrives.
    std::thread::sleep(Duration::from_millis(150));
    let second = c.prompt(&sid, "b");
    assert_eq!(c.response(second)["error"]["code"], -32000);
    release_tx.send(()).unwrap();
    assert_eq!(c.response(first)["result"]["stopReason"], "end_turn");
    c.close().unwrap();
}

#[test]
fn cancel_stops_the_turn_with_stop_reason_cancelled() {
    let t = Tmp::new("cancel");
    let mut c = start(cfg_in(&t.0), |_, h| {
        h.text_delta("start");
        let end = std::time::Instant::now() + Duration::from_secs(8);
        while !h.cancelled() && std::time::Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        // An engine that wrongly reports an error after cancel must still
        // surface as `cancelled`.
        Err("interrupted".to_string())
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let id = c.prompt(&sid, "go");
    std::thread::sleep(Duration::from_millis(150));
    c.notify("session/cancel", json!({"sessionId": sid}));
    let r = c.response(id);
    assert_eq!(r["result"]["stopReason"], "cancelled");
    // The session is usable afterwards and the cancel flag was reset.
    let id2 = c.prompt(&sid, "again");
    c.notify("session/cancel", json!({"sessionId": sid}));
    assert_eq!(c.response(id2)["result"]["stopReason"], "cancelled");
    c.close().unwrap();
}

#[test]
fn text_after_cancel_is_not_streamed() {
    let t = Tmp::new("cancel2");
    let mut c = start(cfg_in(&t.0), |_, h| {
        while !h.cancelled() {
            std::thread::sleep(Duration::from_millis(10));
        }
        h.text_delta("late");
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let id = c.prompt(&sid, "go");
    std::thread::sleep(Duration::from_millis(100));
    c.notify("session/cancel", json!({"sessionId": sid}));
    c.response(id);
    assert!(c
        .updates()
        .iter()
        .all(|u| u["sessionUpdate"] != "agent_message_chunk"));
    c.close().unwrap();
}

#[test]
fn stdin_eof_cancels_a_running_turn_and_exits() {
    let t = Tmp::new("eof");
    let mut c = start(cfg_in(&t.0), |_, h| {
        let end = std::time::Instant::now() + Duration::from_secs(30);
        while !h.cancelled() && std::time::Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    c.prompt(&sid, "go");
    std::thread::sleep(Duration::from_millis(100));
    // close() panics if the adapter does not exit within WAIT (10 s), well
    // under the engine's 30 s loop: EOF must be what stopped it.
    c.close().unwrap();
}

#[test]
fn malformed_and_oversized_frames_do_not_break_the_stream() {
    let t = Tmp::new("frames");
    let mut cfg = cfg_in(&t.0);
    cfg.max_frame_bytes = 512;
    let mut c = start(cfg, end_turn());
    c.send_raw(b"this is not json\n");
    let m = c.next(WAIT).unwrap();
    assert_eq!(m["error"]["code"], -32700);
    assert!(m["id"].is_null());
    c.send_raw(b"[1,2,3]\n");
    assert_eq!(c.next(WAIT).unwrap()["error"]["code"], -32600);
    let mut big = vec![b'a'; 100_000];
    big.push(b'\n');
    c.send_raw(&big);
    let m = c.next(WAIT).unwrap();
    assert_eq!(m["error"]["code"], -32600);
    assert!(m["error"]["message"].as_str().unwrap().contains("512"));
    // Still aligned: a normal request works.
    let r = c.initialize(false, false);
    assert_eq!(r["result"]["protocolVersion"], 1);
    c.close().unwrap();
}

#[test]
fn engine_tool_call_limit_is_enforced() {
    let t = Tmp::new("limit");
    let mut cfg = cfg_in(&t.0);
    cfg.max_tool_calls_per_turn = 2;
    let ws = t.ws();
    std::fs::write(ws.join("f"), "x").unwrap();
    let mut c = start(cfg, |_, h| {
        let mut errs = 0;
        for i in 0..4 {
            let o = h.call_tool(ToolCall {
                id: format!("t{i}"),
                name: "read_file".into(),
                args: json!({"path": "f"}),
            });
            if o.is_error {
                errs += 1;
            }
        }
        h.text_delta(&format!("errs={errs}"));
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "go");
    c.response(id);
    let texts: Vec<_> = c
        .updates()
        .iter()
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(texts, ["errs=2"]);
    c.close().unwrap();
}

#[test]
fn opening_sessions_past_the_limit_drops_the_least_recently_used_idle_one() {
    let t = Tmp::new("lru");
    let ws = t.ws();
    let ws = ws.to_str().unwrap();
    let mut cfg = cfg_in(&t.0);
    cfg.max_sessions = 3;
    let mut c = start(cfg, holding());
    c.initialize(false, false);
    let busy = c.new_session(ws);
    let used = c.new_session(ws);
    let idle = c.new_session(ws);
    // The oldest session is generating, and the second was used after the
    // third was opened, so the third is the one to drop.
    let running = c.prompt(&busy, "hold");
    let id = c.prompt(&used, "one");
    assert_eq!(c.response(id)["result"]["stopReason"], "end_turn");
    let fourth = c.new_session(ws);

    let id = c.prompt(&idle, "still there?");
    assert_unknown_session(&c.response(id), &idle);
    for sid in [&used, &fourth] {
        let id = c.prompt(sid, "two");
        assert_eq!(c.response(id)["result"]["stopReason"], "end_turn");
    }
    // The dropped session keeps its record.
    assert!(t.0.join("state").join(format!("{idle}.json")).exists());

    // Far past the limit, new sessions still open.
    for _ in 0..40 {
        c.new_session(ws);
    }
    // The running prompt was never touched.
    c.notify("session/cancel", json!({"sessionId": busy}));
    assert_eq!(c.response(running)["result"]["stopReason"], "cancelled");
    c.close().unwrap();
}

#[test]
fn a_session_with_a_running_prompt_is_never_dropped() {
    let t = Tmp::new("allbusy");
    let ws = t.ws();
    let ws = ws.to_str().unwrap();
    let mut cfg = cfg_in(&t.0);
    cfg.max_sessions = 2;
    let mut c = start(cfg, holding());
    c.initialize(false, false);
    let (a, b) = (c.new_session(ws), c.new_session(ws));
    let (ra, rb) = (c.prompt(&a, "hold"), c.prompt(&b, "hold"));
    let id = c.request("session/new", json!({"cwd": ws}));
    let r = c.response(id);
    assert_eq!(r["error"]["code"], -32602, "{r}");
    // Once one of them ends there is room again.
    c.notify("session/cancel", json!({"sessionId": a}));
    assert_eq!(c.response(ra)["result"]["stopReason"], "cancelled");
    c.new_session(ws);
    c.notify("session/cancel", json!({"sessionId": b}));
    assert_eq!(c.response(rb)["result"]["stopReason"], "cancelled");
    c.close().unwrap();
}

#[test]
fn session_close_cancels_the_prompt_and_frees_the_session() {
    let t = Tmp::new("sessclose");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), holding());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let running = c.prompt(&sid, "hold");
    let id = c.request("session/close", json!({"sessionId": sid}));
    assert_eq!(c.response(id)["result"], json!({}));
    assert_eq!(c.response(running)["result"]["stopReason"], "cancelled");
    let id = c.prompt(&sid, "again");
    assert_unknown_session(&c.response(id), &sid);
    // Closing what is not open succeeds.
    let id = c.request("session/close", json!({"sessionId": sid}));
    assert_eq!(c.response(id)["result"], json!({}));
    let id = c.request("session/close", json!({}));
    assert_eq!(c.response(id)["error"]["code"], -32602);
    c.close().unwrap();
}

/// What a turn's engine was given, as `role:text` per message.
fn seen(req: &turbospark_acp::TurnRequest) -> String {
    req.history
        .iter()
        .map(|m| format!("{:?}:{}", m.role, m.text))
        .collect::<Vec<_>>()
        .join("|")
}

fn last_chunk(c: &mut Client) -> String {
    let updates = c.updates();
    let chunk = updates
        .iter()
        .rfind(|u| u["sessionUpdate"] == "agent_message_chunk")
        .expect("no assistant text");
    chunk["content"]["text"].as_str().unwrap().to_string()
}

/// A prompt nobody answered is not part of the conversation: the next turn
/// would otherwise be asked both.
#[test]
fn a_failed_or_cancelled_prompt_does_not_stay_in_the_history() {
    let t = Tmp::new("unanswered");
    let state = t.0.join("state");
    let mut c = start(cfg_in(&t.0), |req, h| {
        match req.history.last().unwrap().text.as_str() {
            "fail" => return Err("does not fit".to_string()),
            "panic" => panic!("boom"),
            "wait" => {
                while !h.cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            "partial" => {
                h.text_delta("half");
                return Err("model failed".to_string());
            }
            _ => h.text_delta(&seen(req)),
        }
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    for prompt in ["fail", "panic", "wait"] {
        let id = c.prompt(&sid, prompt);
        if prompt == "wait" {
            c.notify("session/cancel", json!({"sessionId": sid}));
        }
        c.response(id);
    }
    let id = c.prompt(&sid, "now");
    c.response(id);
    assert_eq!(last_chunk(&mut c), "User:now");
    let rec: Value =
        serde_json::from_slice(&std::fs::read(state.join(format!("{sid}.json"))).unwrap()).unwrap();
    assert_eq!(rec["history"].as_array().unwrap().len(), 2, "{rec}");

    // Text the user already read keeps its question.
    let id = c.prompt(&sid, "partial");
    c.response(id);
    let id = c.prompt(&sid, "after");
    c.response(id);
    let text = last_chunk(&mut c);
    assert!(
        text.ends_with("|User:partial|Assistant:half|User:after"),
        "{text}"
    );
    c.close().unwrap();
}

/// No engine replays a past turn's tool output, so keeping it only costs
/// memory and disk, and pushes real messages out of the capped history.
#[test]
fn tool_output_is_not_kept_in_the_history() {
    let t = Tmp::new("toolhist");
    let ws = t.ws();
    std::fs::write(ws.join("f"), "file body").unwrap();
    let state = t.0.join("state");
    let mut c = start(cfg_in(&t.0), |req, h| {
        let o = h.call_tool(ToolCall {
            id: "t".into(),
            name: "read_file".into(),
            args: json!({"path": "f"}),
        });
        assert_eq!(o.text, "file body", "the engine still gets the output");
        h.text_delta(&seen(req));
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    for prompt in ["one", "two"] {
        let id = c.prompt(&sid, prompt);
        c.response(id);
    }
    assert_eq!(last_chunk(&mut c), "User:one|Assistant:User:one|User:two");
    let rec = std::fs::read_to_string(state.join(format!("{sid}.json"))).unwrap();
    assert!(!rec.contains("file body"), "{rec}");
    c.close().unwrap();
}
