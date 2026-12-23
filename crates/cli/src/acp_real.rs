//! The real chat backend for `turbospark acp`: a `generate::Session` driven
//! through the SAME open, chat-template, window-fit and context-clamp path as
//! `turbospark run` / `--chat` (`generate/session.rs`, `chat.rs`), with the
//! output going to the ACP host instead of stdout.
//!
//! * stdout is the ACP protocol channel. Nothing here may print to it:
//!   `generate::stream_turn` is NOT reused because it writes the reply to
//!   stdout. Session-open diagnostics go to stderr, as they do for `run`.
//! * The prompt always goes through the checkpoint's chat template
//!   (`render_prompt`); there is no raw `--prompt` path.
//! * Producers return logits and the runtime's sampler owns normalization; this
//!   file only passes `session.shaping` through, so there is no second softmax.
//! * Speculative decoding is forced off. The cancellable speculative loops
//!   exist but are a separate, separately gated path; the first ACP backend
//!   uses the plain and chunked cancellable loops the server also uses.
//! * No Metal command is encoded here. Every per-token encode happens inside
//!   the runner's own `gpu::autorelease_pool` scopes
//!   (`real_forward_traits.rs`), so this loop adds no pool of its own.
//! * Tools: the four ACP file tools are rendered into the prompt through the
//!   checkpoint's own chat template (`encode_generic_tool_chat`, the path
//!   `turbospark-server` uses) and the splicer's allowlist is exactly those
//!   names, so a parsed call comes back as a `ToolReq`. Executing it, the
//!   permission gate and the round caps live in `acp_engine.rs`; nothing here
//!   runs a tool. A checkpoint whose template cannot render tools (decided once,
//!   at open, on a small fixed conversation) gets the text-only prompt for the
//!   rest of the process, with a note on stderr; it never gets a tool call it
//!   could not have been offered.

use std::collections::HashSet;
use std::path::PathBuf;

use invocation::InvocationRequest;
use runtime::{
    run_raw_completion_cancellable, run_raw_completion_chunked_cancellable, GenerationConfig,
    StopReason as RtStop, TurnEvent, TurnSplitter,
};
use tokenizer::{
    FunctionDefinition, HistoricalToolCall, JsonValue, Message as TokMessage, Role as TokRole,
};

use crate::acp_engine::{tool_schemas, ChatBackend, ChatMsg, Finish, ToolReq};
use crate::acp_lock::{self, ModelLock};
use crate::generate::{clamp_max_new, map_reasoning_effort, open_session, render_prompt, Session};

pub struct RealBackend {
    session: Session,
    request: InvocationRequest,
    prompter: Prompter,
    // Declared last: dropped after the session, so the model is unmapped
    // before another process can take the lock.
    _lock: ModelLock,
}

/// A chat-mode request with everything at its default except the model and
/// speculation (off). Built through the same parser `turbospark run` uses, so
/// the defaults cannot drift from it.
fn request_for(model: &str) -> Result<InvocationRequest, String> {
    let tokens: Vec<String> = ["--model", model, "--chat", "--speculative", "off"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    match invocation::parse(&tokens) {
        invocation::ParseOutcome::Success(r) => Ok(r),
        _ => Err(format!(
            "could not build a generation request for model {model:?}"
        )),
    }
}

impl RealBackend {
    pub fn open(model: &str) -> Result<Self, String> {
        let request = request_for(model)?;
        if let Some(message) = catalog::not_connected_message(model, catalog::ModelModality::Text) {
            return Err(message);
        }
        let model_dir: PathBuf = catalog::resolve_model_arg(model);
        let root = catalog::default_root().ok_or_else(|| {
            "neither TURBOSPARK_HOME nor HOME is set; cannot place the model lock".to_string()
        })?;
        let run_dir = root.join("run");
        // Refuse before the multi-gigabyte open, not after.
        acp_lock::refuse_if_daemon_holds(
            &run_dir,
            &model_dir,
            catalog::resolve_model_arg,
            acp_lock::pid_alive,
        )?;
        let lock = acp_lock::acquire(&run_dir, &model_dir)?;
        let mut session = open_session(&request)?;
        // Re-rendering the transcript each turn usually shares a prefix with
        // the last one; a divergent turn re-prefills and is byte-identical to
        // a cold run (`runtime::kv_prefix`), same as `--chat`.
        session.runner.set_prefix_reuse(true);
        let prompter = Prompter::probe(&session.tokenizer, map_reasoning_effort(request.reasoning));
        Ok(RealBackend {
            session,
            request,
            prompter,
            _lock: lock,
        })
    }
}

fn to_tokenizer(history: &[ChatMsg]) -> Vec<TokMessage> {
    history
        .iter()
        .map(|m| match m {
            ChatMsg::User(t) => TokMessage::new(TokRole::User, t.clone()),
            ChatMsg::Assistant { text, calls } => {
                let mut msg = TokMessage::new(TokRole::Assistant, text.clone());
                if text.is_empty() && !calls.is_empty() {
                    msg.content = None;
                }
                msg.tool_calls = calls
                    .iter()
                    .map(|c| HistoricalToolCall {
                        id: c.id.clone(),
                        name: c.name.clone(),
                        arguments: JsonValue::parse(&c.args.to_string()).unwrap_or(JsonValue::Null),
                    })
                    .collect();
                msg
            }
            ChatMsg::Tool {
                call_id,
                name,
                text,
            } => {
                let mut msg = TokMessage::new(TokRole::Tool, text.clone());
                msg.tool_call_id = Some(call_id.clone());
                msg.name = Some(name.clone());
                msg
            }
        })
        .collect()
}

fn tool_definitions() -> Vec<FunctionDefinition> {
    tool_schemas()
        .into_iter()
        .map(|(name, description, parameters)| FunctionDefinition {
            name: name.to_string(),
            description: description.to_string(),
            parameters: JsonValue::parse(&parameters.to_string()).unwrap_or(JsonValue::Null),
        })
        .collect()
}

/// Renders `messages` for the model: through the tool-aware template path
/// when `defs` is `Some`, else the plain chat template (`turbospark run`'s).
fn render(
    tokenizer: &tokenizer::MfTokenizer,
    messages: &[TokMessage],
    defs: Option<&[FunctionDefinition]>,
    reasoning: tokenizer::ReasoningEffort,
) -> Result<Vec<i32>, String> {
    match defs {
        Some(defs) => tokenizer
            .encode_generic_tool_chat(messages, defs, reasoning)
            .map_err(|e| format!("chat template with tools: {e}")),
        None => render_prompt(tokenizer, messages, reasoning),
    }
}

/// Builds the prompt of a turn, and holds the one fact about the checkpoint
/// that needs: whether its chat template can render tools.
struct Prompter {
    tools_render: bool,
    reasoning: tokenizer::ReasoningEffort,
}

impl Prompter {
    /// Asks the template with a small fixed conversation: a prompt, a call and
    /// its result. Never with a user's conversation, whose render also fails
    /// for being too long, which says nothing about tool support and must not
    /// take the tools away from every session in the process.
    fn probe(tokenizer: &tokenizer::MfTokenizer, reasoning: tokenizer::ReasoningEffort) -> Self {
        let round = to_tokenizer(&[
            ChatMsg::User("hi".to_string()),
            ChatMsg::Assistant {
                text: "ok".to_string(),
                calls: vec![ToolReq {
                    id: "call_1".to_string(),
                    name: "list_dir".to_string(),
                    args: serde_json::json!({"path": "."}),
                }],
            },
            ChatMsg::Tool {
                call_id: "call_1".to_string(),
                name: "list_dir".to_string(),
                text: "a.txt".to_string(),
            },
        ]);
        let probed = render(tokenizer, &round, Some(&tool_definitions()), reasoning);
        if let Err(e) = &probed {
            eprintln!(
                "turbospark-acp-agent: this checkpoint's chat template cannot render tools \
                 ({e}); continuing text-only"
            );
        }
        Prompter {
            tools_render: probed.is_ok(),
            reasoning,
        }
    }

    /// The prompt ids for `turn`, trimmed oldest first to fit `max_context`,
    /// and whether the tools were offered in it.
    fn build(
        &self,
        tokenizer: &tokenizer::MfTokenizer,
        turn: &[TokMessage],
        tools: bool,
        max_context: u32,
    ) -> Result<(Vec<i32>, bool), String> {
        let use_tools = tools && self.tools_render;
        let defs = tool_definitions();
        let defs = use_tools.then_some(defs.as_slice());
        // A slice that does not render, for one because it is over the
        // renderer's size bound, counts as too long: trimming goes on.
        let measure =
            |messages: &[TokMessage]| match render(tokenizer, messages, defs, self.reasoning) {
                Ok(ids) => ids.len() as u64,
                Err(_) => u64::MAX,
            };
        let fitted = window_fit::fit_conversation_window(turn, false, max_context as u64, measure);
        if !fitted.has_room_for_generation() {
            if fitted.measured_length() == u64::MAX {
                return Err("the conversation failed to render through the chat template".into());
            }
            return Err(format!(
                "the message needs {} tokens and does not fit the context of {max_context}",
                fitted.measured_length(),
            ));
        }
        // Trimming drops the oldest turns first, which can leave a tool result
        // whose call was dropped at the front; a template rejects that orphan.
        let retained = fitted.retained_turns();
        let orphans = retained
            .iter()
            .take_while(|m| m.role == TokRole::Tool)
            .count();
        let retained = &retained[orphans..];
        if retained.is_empty() {
            return Err("the conversation does not fit the context window".to_string());
        }
        let ids = render(tokenizer, retained, defs, self.reasoning)?;
        Ok((ids, use_tools))
    }
}

impl ChatBackend for RealBackend {
    fn generate(
        &mut self,
        history: &[ChatMsg],
        tools: bool,
        cancel: &dyn Fn() -> bool,
        delta: &mut dyn FnMut(&str),
        call: &mut dyn FnMut(ToolReq),
    ) -> Result<Finish, String> {
        let turn = to_tokenizer(history);
        if turn.is_empty() {
            return Err("the conversation has no user or assistant message".to_string());
        }
        let reasoning = self.prompter.reasoning;
        let session = &mut self.session;
        let (prompt_ids, use_tools) =
            self.prompter
                .build(&session.tokenizer, &turn, tools, session.max_context)?;
        let max_new = clamp_max_new(session, &self.request, prompt_ids.len())?;

        let config = GenerationConfig {
            shaping: session.shaping,
            max_new_tokens: max_new,
            stop_strings: self.request.stop.clone(),
            extra_stop_tokens: Vec::new(),
            rate: session.rate,
        };
        let vocab_size = session.runner.vocab_size();
        let allow: HashSet<String> = if use_tools {
            tool_schemas()
                .iter()
                .map(|(n, _, _)| n.to_string())
                .collect()
        } else {
            HashSet::new()
        };
        let mut next_id = 0usize;
        let mut split = TurnSplitter::new(
            &session.tokenizer,
            &allow,
            reasoning,
            move || {
                next_id += 1;
                format!("model_{next_id}")
            },
            &prompt_ids,
        )
        // Qwen XML parameters are typed by the offered schemas, not by how
        // their text reads (a string parameter holding `true` stays a string).
        .with_tool_schemas(if use_tools {
            tool_schemas()
                .into_iter()
                .filter_map(|(name, _, schema)| {
                    let schema = tokenizer::JsonValue::parse(&schema.to_string()).ok()?;
                    Some((name.to_string(), schema))
                })
                .collect()
        } else {
            Default::default()
        });
        let mut emit = |event: TurnEvent| match event {
            TurnEvent::Content(text) | TurnEvent::ReleasedToolSpan(text) => delta(&text),
            TurnEvent::ToolCall(c) => call(ToolReq {
                id: c.id,
                name: c.name,
                args: c.arguments.to_serde_json(),
            }),
            // Reasoning and prefill progress never reach the editor.
            TurnEvent::Reasoning(_) | TurnEvent::Prefill { .. } => {}
        };
        let on_progress = |event| split.feed(event, &mut emit);
        let chunk = crate::generate::flag_chunk_tokens(&session.runner, &self.request);
        let result = match chunk {
            Some(chunk) => run_raw_completion_chunked_cancellable(
                &mut session.runner,
                &session.tokenizer,
                &prompt_ids,
                &config,
                session.max_context,
                vocab_size,
                chunk,
                cancel,
                on_progress,
            ),
            None => run_raw_completion_cancellable(
                &mut session.runner,
                &session.tokenizer,
                &prompt_ids,
                &config,
                session.max_context,
                vocab_size,
                cancel,
                on_progress,
            ),
        }
        .map_err(|e| format!("generation failed: {e}"))?;
        // Flushes a withheld tail (a stop-terminated span, DeepSeek's tail),
        // and for Harmony emits the call the stop token ended.
        let _ = split.finish(&mut emit);
        Ok(match result.reason {
            RtStop::Cancelled => Finish::Cancelled,
            RtStop::MaxTokens => Finish::MaxTokens,
            _ => Finish::EndTurn,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizer::{MfTokenizer, ReasoningEffort};

    fn fixture(name: &str) -> MfTokenizer {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tokenizer/tests/fixtures")
            .join(name);
        MfTokenizer::load_from_dir(&dir).unwrap()
    }

    #[test]
    fn a_history_too_long_to_render_is_trimmed_and_keeps_its_tools() {
        let tokenizer = fixture("ChatMLTokenizer");
        let prompter = Prompter::probe(&tokenizer, ReasoningEffort::Off);
        // Over the renderer's 1 MiB bound, so the whole history cannot render.
        let long = to_tokenizer(&[
            ChatMsg::User("x ".repeat(600 * 1024)),
            ChatMsg::Assistant {
                text: "done".to_string(),
                calls: Vec::new(),
            },
            ChatMsg::User("what now".to_string()),
        ]);
        let whole = render(
            &tokenizer,
            &long,
            Some(&tool_definitions()),
            ReasoningEffort::Off,
        );
        assert!(whole.is_err(), "the premise: this history does not render");

        let (ids, offered) = prompter.build(&tokenizer, &long, true, 4096).unwrap();
        assert!(offered, "the long history turned the tools off");
        let text = tokenizer.decode(&ids, false);
        assert!(text.contains("edit_file"), "{text}");
        assert!(text.contains("what now"), "{text}");

        // And so does the next session's short prompt.
        let short = to_tokenizer(&[ChatMsg::User("hello".to_string())]);
        let (_, offered) = prompter.build(&tokenizer, &short, true, 4096).unwrap();
        assert!(offered, "the tools stayed off for a later session");
    }

    #[test]
    fn a_template_that_cannot_render_tools_is_text_only() {
        // This fixture has no chat template to render tools with.
        let tokenizer = fixture("GemmaTokenizer");
        let prompter = Prompter::probe(&tokenizer, ReasoningEffort::Off);
        let turn = to_tokenizer(&[ChatMsg::User("hello".to_string())]);
        let (ids, offered) = prompter.build(&tokenizer, &turn, true, 4096).unwrap();
        assert!(!offered);
        assert!(!ids.is_empty());
    }

    /// The probe replays a whole tool round, so it must not be stricter than
    /// the templates it is meant to accept.
    #[test]
    fn the_probe_accepts_the_tool_templates_in_the_repository() {
        for name in [
            "ChatMLTokenizer",
            "Mistral5Tokenizer",
            "MuseGlimmer15Tokenizer",
            "ReasoningEffortTokenizer",
        ] {
            assert!(
                Prompter::probe(&fixture(name), ReasoningEffort::Off).tools_render,
                "{name}"
            );
        }
    }
}
