//! Permission gate, default-deny, workspace confinement, editor fs bridge.

mod common;
use common::*;
use serde_json::{json, Value};
use std::time::Duration;
use turbospark_acp::{StopReason, ToolCall};

/// Engine that performs one tool call per prompt, named by the prompt text
/// ("write", "read", "edit", "list", or a raw path for write), and reports the
/// tool outcome as assistant text so the test can see what the model saw.
fn tool_engine() -> impl Fn(
    &turbospark_acp::TurnRequest,
    &mut dyn turbospark_acp::TurnHost,
) -> Result<StopReason, String>
       + Send
       + Sync {
    |req, h| {
        let last = req.history.last().unwrap().text.clone();
        let (name, args) = match last.as_str() {
            "write" => ("write_file", json!({"path":"out.txt","content":"data"})),
            "write2" => ("write_file", json!({"path":"out2.txt","content":"data2"})),
            "read" => ("read_file", json!({"path":"in.txt"})),
            "read lines" => ("read_file", json!({"path":"in.txt","line":3,"limit":2})),
            "edit" => (
                "edit_file",
                json!({"path":"in.txt","old_text":"hello","new_text":"bye"}),
            ),
            "list" => ("list_dir", json!({"path":"."})),
            other => ("write_file", json!({"path": other, "content":"pwned"})),
        };
        let o = h.call_tool(ToolCall {
            id: "call1".into(),
            name: name.into(),
            args,
        });
        h.text_delta(&format!(
            "{}|{}",
            if o.is_error { "ERR" } else { "OK" },
            o.text
        ));
        Ok(StopReason::EndTurn)
    }
}

fn tool_result_text(c: &mut Client) -> String {
    c.updates()
        .iter()
        .rev()
        .find(|u| u["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .expect("no assistant text")
}

fn select(c: &Client, req: &Value, option: &str) {
    c.reply(
        &req["id"],
        json!({"outcome":{"outcome":"selected","optionId":option}}),
    );
}

#[test]
fn write_asks_the_editor_and_allow_once_executes() {
    let t = Tmp::new("allow1");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let req = c.expect_request("session/request_permission");
    assert_eq!(req["params"]["sessionId"], sid);
    assert_eq!(req["params"]["toolCall"]["kind"], "edit");
    let call_id = req["params"]["toolCall"]["toolCallId"].clone();
    let kinds: Vec<&str> = req["params"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        ["allow_once", "allow_always", "reject_once", "reject_always"]
    );
    // Nothing has run while the question is open.
    assert!(!ws.join("out.txt").exists());
    select(&c, &req, "allow_once");
    c.response(id);
    assert_eq!(std::fs::read_to_string(ws.join("out.txt")).unwrap(), "data");
    assert!(tool_result_text(&mut c).starts_with("OK|"));
    let statuses: Vec<String> = c
        .updates()
        .iter()
        .filter(|u| u["toolCallId"] == call_id)
        .map(|u| u["status"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(statuses, ["pending", "completed"]);
    // allow_once is not remembered: a second write asks again.
    let id2 = c.prompt(&sid, "write2");
    let req2 = c.expect_request("session/request_permission");
    select(&c, &req2, "reject_once");
    c.response(id2);
    assert!(!ws.join("out2.txt").exists());
    c.close().unwrap();
}

#[test]
fn allow_always_is_reused_for_the_session_only() {
    let t = Tmp::new("always");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let req = c.expect_request("session/request_permission");
    select(&c, &req, "allow_always");
    c.response(id);
    let id2 = c.prompt(&sid, "write2");
    assert!(c.no_request("session/request_permission", Duration::from_millis(300)));
    c.response(id2);
    assert!(ws.join("out2.txt").exists());
    // A different session starts with no grant.
    let sid2 = c.new_session(ws.to_str().unwrap());
    let id3 = c.prompt(&sid2, "write");
    let req3 = c.expect_request("session/request_permission");
    select(&c, &req3, "reject_once");
    c.response(id3);
    c.close().unwrap();
}

#[test]
fn reject_always_blocks_later_writes_without_asking() {
    let t = Tmp::new("rejalways");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let req = c.expect_request("session/request_permission");
    select(&c, &req, "reject_always");
    c.response(id);
    let id2 = c.prompt(&sid, "write2");
    assert!(c.no_request("session/request_permission", Duration::from_millis(300)));
    c.response(id2);
    assert!(!ws.join("out.txt").exists());
    assert!(!ws.join("out2.txt").exists());
    let text = tool_result_text(&mut c);
    assert!(text.starts_with("ERR|permission denied: 'edit'"), "{text}");
    c.close().unwrap();
}

/// CUJ 3 and the default-deny mutation target: a client that never answers.
#[test]
fn headless_client_that_never_answers_is_denied_by_timeout() {
    let t = Tmp::new("headless");
    let ws = t.ws();
    let mut cfg = cfg_in(&t.0);
    cfg.permission_timeout = Duration::from_millis(300);
    let mut c = start(cfg, tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    // The request is sent; the client says nothing.
    let _req = c.expect_request("session/request_permission");
    let r = c.response(id);
    assert_eq!(r["result"]["stopReason"], "end_turn");
    assert!(!ws.join("out.txt").exists(), "write ran without approval");
    let text = tool_result_text(&mut c);
    assert!(text.starts_with("ERR|permission denied: 'edit'"), "{text}");
    assert!(text.contains("Nothing was executed"));
    c.close().unwrap();
}

#[test]
fn every_non_approval_answer_is_a_denial() {
    let answers: Vec<(&str, Value)> = vec![
        (
            "cancelled outcome",
            json!({"outcome":{"outcome":"cancelled"}}),
        ),
        (
            "unknown option id",
            json!({"outcome":{"outcome":"selected","optionId":"allow_forever"}}),
        ),
        ("missing outcome", json!({})),
        ("garbage", json!("yes")),
        (
            "approval shaped wrong",
            json!({"outcome":"selected","optionId":"allow_once"}),
        ),
    ];
    for (label, answer) in answers {
        let t = Tmp::new("deny");
        let ws = t.ws();
        let mut c = start(cfg_in(&t.0), tool_engine());
        c.initialize(false, false);
        let sid = c.new_session(ws.to_str().unwrap());
        let id = c.prompt(&sid, "write");
        let req = c.expect_request("session/request_permission");
        c.reply(&req["id"], answer);
        c.response(id);
        assert!(!ws.join("out.txt").exists(), "{label}: write ran");
        c.close().unwrap();
    }
}

#[test]
fn a_client_that_rejects_the_method_is_a_denial() {
    let t = Tmp::new("nomethod");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let req = c.expect_request("session/request_permission");
    c.reply_err(&req["id"], -32601, "Method not found");
    c.response(id);
    assert!(!ws.join("out.txt").exists());
    assert!(tool_result_text(&mut c).contains("does not support"));
    c.close().unwrap();
}

#[test]
fn cancel_during_a_pending_permission_denies_and_reports_cancelled() {
    let t = Tmp::new("cancelperm");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let _req = c.expect_request("session/request_permission");
    c.notify("session/cancel", json!({"sessionId": sid}));
    let r = c.response(id);
    assert_eq!(r["result"]["stopReason"], "cancelled");
    assert!(!ws.join("out.txt").exists());
    c.close().unwrap();
}

#[test]
fn stdin_eof_during_a_pending_permission_exits_without_writing() {
    let t = Tmp::new("eofperm");
    let ws = t.ws();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    c.prompt(&sid, "write");
    let _req = c.expect_request("session/request_permission");
    c.close().unwrap();
    assert!(!ws.join("out.txt").exists());
}

#[test]
fn reads_do_not_prompt_and_edits_do() {
    let t = Tmp::new("readedit");
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "hello world").unwrap();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "read");
    assert!(c.no_request("session/request_permission", Duration::from_millis(200)));
    c.response(id);
    assert_eq!(tool_result_text(&mut c), "OK|hello world");
    let id = c.prompt(&sid, "list");
    c.response(id);
    assert!(tool_result_text(&mut c).contains("in.txt"));
    let id = c.prompt(&sid, "edit");
    let req = c.expect_request("session/request_permission");
    assert_eq!(req["params"]["toolCall"]["kind"], "edit");
    select(&c, &req, "allow_once");
    c.response(id);
    assert_eq!(
        std::fs::read_to_string(ws.join("in.txt")).unwrap(),
        "bye world"
    );
    c.close().unwrap();
}

#[test]
fn paths_outside_the_root_are_refused_before_any_prompt() {
    let t = Tmp::new("escape");
    let ws = t.ws();
    let outside = t.0.join("outside.txt");
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    for raw in [
        "../outside.txt".to_string(),
        outside.to_string_lossy().into_owned(),
        "sub/../../outside.txt".to_string(),
    ] {
        let id = c.prompt(&sid, &raw);
        assert!(
            c.no_request("session/request_permission", Duration::from_millis(150)),
            "asked permission for escaping path {raw}"
        );
        c.response(id);
        assert!(!outside.exists(), "wrote outside the root via {raw}");
        assert!(tool_result_text(&mut c).contains("outside the workspace root"));
    }
    c.close().unwrap();
}

#[cfg(unix)]
#[test]
fn symlink_that_leaves_the_root_is_refused_for_reads_and_writes() {
    let t = Tmp::new("symlink");
    let ws = t.ws();
    let outside = t.0.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.txt"), "secret").unwrap();
    std::os::unix::fs::symlink(&outside, ws.join("link")).unwrap();
    let mut c = start(cfg_in(&t.0), |req, h| {
        let last = req.history.last().unwrap().text.clone();
        let (name, args) = if last == "r" {
            ("read_file", json!({"path":"link/secret.txt"}))
        } else {
            ("write_file", json!({"path":"link/new.txt","content":"x"}))
        };
        let o = h.call_tool(ToolCall {
            id: "c".into(),
            name: name.into(),
            args,
        });
        h.text_delta(&format!("{}|{}", o.is_error, o.text));
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "r");
    c.response(id);
    assert!(tool_result_text(&mut c).starts_with("true|refused"));
    let id = c.prompt(&sid, "w");
    assert!(c.no_request("session/request_permission", Duration::from_millis(150)));
    c.response(id);
    assert!(!outside.join("new.txt").exists());
    c.close().unwrap();
}

#[test]
fn unknown_tool_names_do_not_exist() {
    let t = Tmp::new("unknowntool");
    let mut c = start(cfg_in(&t.0), |_, h| {
        let o = h.call_tool(ToolCall {
            id: "c".into(),
            name: "run_shell".into(),
            args: json!({"path":".","command":"id"}),
        });
        h.text_delta(&format!("{}|{}", o.is_error, o.text));
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(t.ws().to_str().unwrap());
    let id = c.prompt(&sid, "x");
    c.response(id);
    assert!(tool_result_text(&mut c).starts_with("true|unknown tool"));
    c.close().unwrap();
}

#[test]
fn editor_fs_bridge_is_used_when_advertised() {
    let t = Tmp::new("fsbridge");
    let ws = t.ws();
    // On disk the file says "disk"; the editor buffer says "buffer".
    std::fs::write(ws.join("in.txt"), "disk").unwrap();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(true, true);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "read");
    let rd = c.expect_request("fs/read_text_file");
    assert_eq!(rd["params"]["sessionId"], sid);
    assert_eq!(
        rd["params"]["path"],
        ws.join("in.txt").to_string_lossy().as_ref()
    );
    c.reply(&rd["id"], json!({"content":"buffer"}));
    c.response(id);
    assert_eq!(tool_result_text(&mut c), "OK|buffer");
    // A write goes through permission, then to the editor, not the disk.
    let id = c.prompt(&sid, "write");
    let perm = c.expect_request("session/request_permission");
    select(&c, &perm, "allow_once");
    let wr = c.expect_request("fs/write_text_file");
    assert_eq!(wr["params"]["content"], "data");
    c.reply(&wr["id"], json!(null));
    c.response(id);
    assert!(
        !ws.join("out.txt").exists(),
        "wrote to disk instead of the editor"
    );
    c.close().unwrap();
}

#[test]
fn editor_fs_failure_fails_the_tool_instead_of_falling_back_to_disk() {
    let t = Tmp::new("fsfail");
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "disk").unwrap();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(true, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "read");
    let rd = c.expect_request("fs/read_text_file");
    c.reply_err(&rd["id"], -32603, "nope");
    c.response(id);
    assert!(tool_result_text(&mut c).starts_with("ERR|"));
    c.close().unwrap();
}

/// A client whose editor owns reads, with an fs timeout longer than the test
/// harness waits: a reply that is dropped without an answer fails the test.
fn editor_reads(t: &Tmp) -> (Client, String) {
    let mut cfg = cfg_in(&t.0);
    cfg.max_frame_bytes = 4096;
    cfg.fs_timeout = WAIT * 6;
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "hello on disk").unwrap();
    let mut c = start(cfg, tool_engine());
    c.initialize(true, true);
    let sid = c.new_session(ws.to_str().unwrap());
    (c, sid)
}

#[test]
fn an_oversized_editor_reply_fails_the_read_at_once_and_says_why() {
    let t = Tmp::new("bigreply");
    let (mut c, sid) = editor_reads(&t);
    let id = c.prompt(&sid, "read");
    let rd = c.expect_request("fs/read_text_file");
    c.reply(&rd["id"], json!({"content": "x".repeat(10_000)}));
    c.response(id);
    let text = tool_result_text(&mut c);
    assert!(text.starts_with("ERR|"), "{text}");
    assert!(text.contains("too large"), "{text}");
    assert!(text.contains("4096 byte"), "{text}");
    assert!(text.contains("'line' and 'limit'"), "{text}");
    // The disk copy is not a substitute for the editor's buffer.
    assert!(!text.contains("on disk"), "{text}");

    // An edit reads through the editor too.
    let id = c.prompt(&sid, "edit");
    let perm = c.expect_request("session/request_permission");
    select(&c, &perm, "allow_once");
    let rd = c.expect_request("fs/read_text_file");
    c.reply(&rd["id"], json!({"content": "x".repeat(10_000)}));
    c.response(id);
    let text = tool_result_text(&mut c);
    assert!(text.starts_with("ERR|the file is too large"), "{text}");
    c.close().unwrap();
}

#[test]
fn an_oversized_frame_fails_only_the_request_it_answers() {
    let t = Tmp::new("bigother");
    let (mut c, a) = editor_reads(&t);
    let b = c.new_session(t.ws().to_str().unwrap());
    let pa = c.prompt(&a, "read");
    let ra = c.expect_request("fs/read_text_file");
    let pb = c.prompt(&b, "read");
    let rb = c.expect_request("fs/read_text_file");
    // A prompt that is too long, under an id equal to the pending read's: it
    // is a request, not a reply.
    c.send(
        &json!({"jsonrpc":"2.0","id":ra["id"],"method":"session/prompt",
        "params":{"sessionId":a,"prompt":[{"type":"text","text":"p".repeat(10_000)}]}}),
    );
    c.reply(&rb["id"], json!({"content": "x".repeat(10_000)}));
    c.response(pb);
    assert!(tool_result_text(&mut c).starts_with("ERR|"));
    c.reply(&ra["id"], json!({"content": "small"}));
    c.response(pa);
    assert_eq!(tool_result_text(&mut c), "OK|small");
    c.close().unwrap();
}

#[test]
fn a_line_range_is_forwarded_to_the_editor_and_not_applied_twice() {
    let t = Tmp::new("range");
    let (mut c, sid) = editor_reads(&t);
    let id = c.prompt(&sid, "read lines");
    let rd = c.expect_request("fs/read_text_file");
    assert_eq!(rd["params"]["line"], 3);
    assert_eq!(rd["params"]["limit"], 2);
    c.reply(&rd["id"], json!({"content": "three\nfour\n"}));
    c.response(id);
    assert_eq!(tool_result_text(&mut c), "OK|three\nfour\n");
    // An editor that ignores the range and sends the whole file.
    let id = c.prompt(&sid, "read lines");
    let rd = c.expect_request("fs/read_text_file");
    c.reply(
        &rd["id"],
        json!({"content": "one\ntwo\nthree\nfour\nfive\n"}),
    );
    c.response(id);
    assert_eq!(tool_result_text(&mut c), "OK|three\nfour");
    // No range asked for, none sent.
    let id = c.prompt(&sid, "read");
    let rd = c.expect_request("fs/read_text_file");
    assert!(rd["params"].get("line").is_none(), "{rd}");
    assert!(rd["params"].get("limit").is_none(), "{rd}");
    c.reply(&rd["id"], json!({"content": "all"}));
    c.response(id);
    c.close().unwrap();
}

#[test]
fn tool_output_is_bounded() {
    let t = Tmp::new("bound");
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "x".repeat(10_000)).unwrap();
    let mut cfg = cfg_in(&t.0);
    cfg.limits.max_output_bytes = 100;
    let mut c = start(cfg, tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "read");
    c.response(id);
    let text = tool_result_text(&mut c);
    assert!(text.len() < 200, "unbounded read: {} bytes", text.len());
    assert!(text.contains("[truncated at 100 bytes]"));
    c.close().unwrap();
}

/// ACP: `toolCallId` is unique within the session, and an update is keyed by
/// it. An engine numbers its calls per turn, so the same id comes back.
#[test]
fn tool_call_ids_are_unique_across_the_turns_of_a_session() {
    let t = Tmp::new("callids");
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "hello").unwrap();
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    // The last one fails before it has a plan, which is announced elsewhere.
    for prompt in ["read", "read", "../outside.txt"] {
        let id = c.prompt(&sid, prompt);
        c.response(id);
    }
    let updates = c.updates();
    let ids = |kind: &str| -> Vec<Value> {
        updates
            .iter()
            .filter(|u| u["sessionUpdate"] == kind)
            .map(|u| u["toolCallId"].clone())
            .collect()
    };
    let announced = ids("tool_call");
    assert_eq!(announced.len(), 3);
    assert_ne!(announced[0], announced[1]);
    assert_ne!(announced[1], announced[2]);
    assert_eq!(
        announced,
        ids("tool_call_update"),
        "each status names its call"
    );
    c.close().unwrap();
}

/// Prompts "write" and returns the `toolCall` the editor is asked about.
fn write_prompt(existing: Option<&[u8]>) -> Value {
    let t = Tmp::new("overwrite");
    let ws = t.ws();
    if let Some(bytes) = existing {
        std::fs::write(ws.join("out.txt"), bytes).unwrap();
    }
    let mut c = start(cfg_in(&t.0), tool_engine());
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "write");
    let req = c.expect_request("session/request_permission");
    select(&c, &req, "reject_once");
    c.response(id);
    c.close().unwrap();
    req["params"]["toolCall"].clone()
}

/// A null `oldText` is how ACP spells a new file, so it may only be sent for
/// one: the prompt is where the user learns that content will be replaced.
#[test]
fn a_write_prompt_says_whether_it_replaces_a_file() {
    let new = write_prompt(None);
    assert_eq!(new["title"], "Write out.txt");
    assert_eq!(new["content"][0]["oldText"], Value::Null);
    assert_eq!(new["content"][0]["newText"], "data");

    let over = write_prompt(Some(b"old"));
    assert_eq!(over["title"], "Overwrite out.txt");
    assert_eq!(over["rawInput"]["overwrites"], true);
    assert_eq!(over["content"][0]["oldText"], "old");
    assert_eq!(over["content"][0]["newText"], "data");

    // Not showable as text, or too big to: no diff rather than a wrong one.
    for hidden in [vec![0xff, 0xfe], vec![b'x'; 64 * 1024 + 1]] {
        let over = write_prompt(Some(&hidden));
        assert_eq!(over["title"], "Overwrite out.txt");
        assert!(over.get("content").is_none(), "{over}");
    }
}

/// Prompts an edit that inserts `new` and returns its `toolCall`.
fn edit_prompt(new: String) -> Value {
    let t = Tmp::new("longedit");
    let ws = t.ws();
    std::fs::write(ws.join("in.txt"), "hello").unwrap();
    let mut c = start(cfg_in(&t.0), move |_, h| {
        h.call_tool(ToolCall {
            id: "c".into(),
            name: "edit_file".into(),
            args: json!({"path":"in.txt","old_text":"hello","new_text":new}),
        });
        Ok(StopReason::EndTurn)
    });
    c.initialize(false, false);
    let sid = c.new_session(ws.to_str().unwrap());
    let id = c.prompt(&sid, "go");
    let req = c.expect_request("session/request_permission");
    select(&c, &req, "reject_once");
    c.response(id);
    c.close().unwrap();
    req["params"]["toolCall"].clone()
}

#[test]
fn an_edit_prompt_shows_the_whole_change_or_says_it_was_cut() {
    let short = edit_prompt("bye".into());
    assert_eq!(short["title"], "Edit in.txt");
    assert_eq!(short["content"][0]["type"], "diff");
    assert_eq!(short["content"][0]["oldText"], "hello");
    assert_eq!(short["content"][0]["newText"], "bye");
    assert!(short["rawInput"].get("truncated").is_none(), "{short}");

    let long = edit_prompt("x".repeat(5000) + "SENTINEL");
    let shown = long["content"][0]["newText"].as_str().expect("a diff");
    assert!(shown.ends_with("SENTINEL"));
    assert_eq!(long["rawInput"]["new_text_bytes"], 5008);

    let huge = edit_prompt("x".repeat(100_000) + "SENTINEL");
    assert!(huge.get("content").is_none(), "over a reasonable frame");
    assert_eq!(huge["rawInput"]["truncated"], true);
    assert_eq!(huge["rawInput"]["new_text_bytes"], 100_008);
    // A client need not render rawInput, so the title says it too.
    let title = huge["title"].as_str().unwrap();
    assert!(title.contains("100008 bytes"), "{title}");
}
