# SkyCUA Computer Use

## Overview
One GUI action per screenshot from a Qwen3.8-27B trunk with a `policy/` folder. The fast route reads the action from the hidden states of a bidirectional prefix, with a LoRA beside the trunk and CPU heads after it. The reasoning route is the plain trunk writing a tool call. Nothing here carries an action out. Facts, results and traps: [SKYCUA.md](../../../../docs/SKYCUA.md).

## Interface
- `CuaPolicy` [agent.rs:CuaPolicy]: `open` on a runner, then `act` per step. The only entry the CLI and server use
- `info` [agent.rs:info]: what `GET /v1/cua/info` answers
- `SkyCua` [engine.rs:SkyCua]: `attach`, the prefix pass, the decision and the writer
- `ActRequest`, `ActResult`, `Frame`, `Mode`, `Status` [types.rs]: upstream's v1 JSON forms
- `Domain`, `ActionPlan` [actions.rs]: surfaces and normalized actions
- `Policy` [policy.rs], `Heads` [heads.rs], `PolicyLora` [lora.rs]: the policy's weights and arithmetic
- `Compiler`, `check_template` [prompt.rs]: prompts, history fitting, screenshot resizing
- `parse_response`, `Refusal` [tools.rs]: the tool-call protocol. `text.rs` holds its string rules

## Invariants
- The runner is reset around every fast step, so the reasoning route never sees a prefix's cache [engine.rs]
- A full-attention layer writes every slice's keys and values before any slice attends [engine.rs:encode_full]
- A quantized KV cache is refused: the pointer reads FP16 keys back from it [engine.rs:attach]
- Policy version, tensor names and shapes are checked exactly [policy.rs]
- An install whose chat template is not the pinned one is refused [prompt.rs:check_template]
- Malformed or cut-off output becomes a failure status, never a guessed action [agent.rs, tools.rs]
- The sudo password is "unavailable" unless the caller sets one, and is never logged [prompt.rs]

## Side Effects
- Reads the install's `policy/`, chat template and image settings at open. No files written, no environment read

## Verification
- `cargo test -p turbospark-runtime --lib skycua`
- Real install: `crates/bench/tests/skycua_gate.rs`
