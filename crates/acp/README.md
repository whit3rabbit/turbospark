# turbospark-acp

Agent Client Protocol adapter: JSON-RPC over stdio, so an editor (Zed and
others) can start and drive a local TurboSpark session. No socket, no network,
no login.

## Surface

- `serve(&dyn Engine, &AcpConfig, BufRead, Write)`: the protocol loop. Runs
  until input reaches EOF, and EOF cancels running turns.
- `Engine` and `TurnHost`: the seam to whatever generates tokens. The adapter
  owns protocol, workspace root, file tools and the permission gate; the engine
  owns the model. `UnwiredEngine` fails every turn with an explanatory error.
- Methods handled: `initialize`, `session/new`, `session/prompt`,
  `session/cancel`, `session/close`. Outbound: `session/request_permission`,
  `fs/read_text_file`, `fs/write_text_file`.
- Tools: `read_file`, `list_dir` (read, no prompt), `write_file`, `edit_file`
  (need editor approval). Nothing else exists.
- Binary `turbospark-acp` ships `UnwiredEngine`: flags `--allow-root DIR`
  (repeatable), `--state-dir DIR`, `--no-persist`, `--version`. The real local
  engine lives in `crates/cli` (`turbospark acp`, peer binary
  `turbospark-acp-agent`), which depends on this crate.

## Layout

`src/`: `server.rs` (loop, threads, permissions), `framing.rs` (bounded line
reader), `protocol.rs` (wire types), `paths.rs` (root validation,
containment), `tools.rs` (file tools, risk ladder), `sessions.rs` (registry,
0600 records), `engine.rs` (trait seam). Only `serde` and `serde_json`.

## Test

```sh
cargo test -p turbospark-acp
```

`examples/scripted_agent.rs` backs the scripted-client tests.

## Docs

[docs/ACP.md](../../docs/ACP.md) and
[OC-12](../../docs/designs/opencode2-parity/OC-12-acp-adapter.md).
