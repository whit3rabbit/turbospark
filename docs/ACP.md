# ACP adapter

`turbospark-acp` lets an editor that speaks the Agent Client Protocol drive a
local TurboSpark session over stdio. Design and decisions:
[OC-12](designs/opencode2-parity/OC-12-acp-adapter.md).

## Status

The protocol core, session registry, file tools and permission gate are
implemented and tested against a fake engine. `turbospark acp --model M` wires
a real local engine (streaming, cancellable, with the four file tools) behind that core. It is
tested with a fake backend and a real child process, and the `#[ignore]`d smoke
test (`crates/cli/tests/acp_agent.rs`) has been run once against the real
installed `dsv4pro-q35-9b-heretic-mlx4` model on an Apple M4 Max (release
build): the model loaded inside the first prompt, a reply streamed as
`agent_message_chunk` and ended `end_turn`, a `session/cancel` mid-answer
returned `cancelled` (about 150 ms after the cancel in a second run), and
closing stdin exited 0. **No timing is claimed**: the host's 1-minute load was
10.7 to 11.3 during those runs (other sessions' test jobs), above the quiet
threshold. No editor (Zed or otherwise) has been run against it. The
`turbospark-acp` binary on its own is still the protocol-only build and answers
every prompt with a "no local model" error.

Release: `turbospark-acp` is a published crate (listed before `turbospark-cli`
in `publish-crates.yml`, because the CLI depends on it). The release archive,
app bundle, DMG and both casks ship `turbospark-acp-agent` because
`turbospark acp` dispatches to it and the dispatch must resolve wherever
`turbospark` is installed. The bin lists are `release.yml` (`bins=(...)` and the
cask `binary` stanzas), `scripts/make-app-bundle.sh` and `scripts/make-dmg.sh`;
`scripts/verify-app-bundle.sh` derives its expectation from the dispatch table.
Shipping it is not an editor-interop claim: no editor has been run against it.

## Transport and safety

* stdio only. The adapter opens no socket, takes no pairing token, performs
  no login and makes no network request. The editor launches it as a child
  process.
* stdout carries protocol messages only; diagnostics go to stderr and never
  contain prompts, file contents or message bodies.
* One JSON message per line, at most 1 MiB. A longer line is discarded with a
  JSON-RPC error and the stream stays aligned. If that line was the reply to
  one of the adapter's own requests, the request fails at once.
* Closing stdin (the editor exiting) cancels running turns and exits.

## Pointing an editor at it

```sh
turbospark acp --model qwen3.6:35b      # a tag, alias or install path
```

`turbospark acp` runs the peer binary `turbospark-acp-agent` (built from
`crates/cli`, shipped beside `turbospark`). Register that command as an
external agent in the editor (for Zed, an `agent_servers` entry whose `command`
is `turbospark` with args `["acp", "--model", "..."]`). These instructions are
untested against a real editor.

Flags: `--model M` (required), `--allow-root DIR` (repeatable; session
workspaces must lie inside), `--state-dir DIR`, `--no-persist`.

## The local engine

* The model loads on the first prompt, not at startup, so `initialize` and
  `session/new` answer immediately. A model that cannot load (missing, busy,
  too big) is that prompt's error and is retried on the next prompt.
* One worker thread owns the model; turns from any session queue on it. The
  session is opened through the same path as `turbospark run`
  (`generate::open_session`): catalog alias or path resolution, context and
  memory planning, then the checkpoint's own chat template for every turn.
  Nothing is ever sent as a raw prompt.
* Sampling is the CLI defaults (`turbospark run` without sampling flags). The
  runtime's sampler owns normalization. Speculative decoding is forced off.
* Answer text streams as `agent_message_chunk` per decoded piece. Reasoning
  text is dropped, not shown. A conversation that overflows the context window
  loses its oldest turns first, then the oldest tool rounds of the current turn.
  The current prompt and the newest round always stay; when they alone are too
  long the prompt fails with an error that says so.
* Cancel and editor disconnect set a flag the runtime's decode loop polls
  between tokens and between prefill chunks, so a cancel lands within one token
  or one prefill chunk. A prompt that is cancelled while it is queued behind
  another session's turn, or while the model loads, answers `cancelled` right
  away and is never run. stdin EOF drops the engine, which joins the worker and
  unmaps the model.
* **Tools are wired.** The four file tools (`read_file`, `list_dir`,
  `write_file`, `edit_file`) are rendered into the prompt through the
  checkpoint's own chat template (`encode_generic_tool_chat`, the path
  `turbospark-server` uses) and the runtime's `TurnSplitter` parses calls out
  of the stream. A turn is a bounded loop: generate, run each call through the
  adapter's gate (workspace containment, size bounds, default-deny writes),
  append the assistant turn with its calls and the tool results, generate
  again. Caps: 8 rounds and 64 calls per turn; hitting either ends the turn as
  `max_turn_requests`. Call ids are assigned by the engine (`call_N`), not the
  model, and the adapter adds a suffix that makes the `toolCallId` the editor
  sees unique in the session; a result is clipped to 16 KiB characters for the model (the editor
  gets the full output). Trimming for the context window drops a call and its
  results together. A checkpoint whose template cannot render
  tools falls back to text-only, with a note on stderr. That is decided once,
  when the model opens, on a small fixed conversation: a history that is too
  long to render is trimmed and keeps its tools. Tool rounds live only
  inside one turn: the stored session history holds prompts and answers only (at
  most 400 messages and 1 MiB), so a later turn does not replay earlier calls. A
  prompt that failed or was cancelled before any answer is not kept. Verified with a fake backend (rounds, caps, cancel,
  clipping), through the real `serve` loop (silent, rejecting and allowing
  clients), and once with the installed 9B (see the OC-12 record); how often
  any other model emits a parseable call is not measured.
* No `--max-context`, `--max-new` or sampling flags yet.

### When another process holds the model

The policy is to refuse, never to wait or share:

* Another `turbospark acp` on the same model directory holds an advisory
  `flock` on `<root>/run/acp-<hash>.lock` (`<root>` is `$TURBOSPARK_HOME`, else
  `~/.turbospark`). The second one's first prompt fails naming the model and
  the lock. A crash releases it.
* A running `turbospark serve` daemon whose `--model` resolves to the same
  directory (read from `run/server.meta`, pid checked live and not reused by
  another program) also refuses.
* **Not covered:** the macOS app takes no lock and leaves no record the CLI
  can read, so the app and an ACP process can both load the same model. That
  needs the app to take the same lock.

## What it speaks (ACP protocol version 1)

`initialize`, `session/new`, `session/prompt`, `session/cancel`,
`session/close` (advertised as `sessionCapabilities.close`),
`session/update` (text chunks and tool-call events), and, towards the editor,
`session/request_permission`, `fs/read_text_file`, `fs/write_text_file`.
Not offered: `authenticate`, `session/load`, terminals, MCP servers, images,
audio, embedded context.

## Tools and permissions

The v1 tool set is `read_file`, `list_dir`, `write_file` and `edit_file`.
There is no shell.

* Reads and listings run without a prompt, inside the workspace root.
* Writes and edits ask the editor (`session/request_permission`) with four
  options: allow once, allow always (this session), reject, reject always
  (this session). Always choices apply to the whole session.
* **Default deny.** Silence for 60 seconds, a cancelled outcome, an
  unrecognized option, an error reply (a client without the method), a
  cancelled turn or a closed connection all refuse the call. The model is told
  `permission denied: 'edit' ... Nothing was executed.` There is no flag that
  approves automatically.
* The question shows the change as a diff when each side is at most 64 KiB. A
  `write_file` that replaces a file is titled "Overwrite", with the text that is
  on disk (an unsaved editor buffer can differ); no diff is sent when that text
  cannot be shown. A longer edit carries a clipped preview, both sizes and
  `truncated`, and its title says so.
* The workspace root comes from `session/new`. It must be an existing absolute
  directory, not `/`, the home directory or a folder that contains it (such as
  `/Users`), and inside `--allow-root` when given. Every tool path resolves
  against it after symlinks; a path that leaves it is refused before any prompt
  is shown.
* When the editor advertises `fs.readTextFile` / `fs.writeTextFile`, file
  reads and writes go through the editor so unsaved buffers are respected
  (a failure fails the tool; it does not fall back to disk). Otherwise they use
  the disk. A disk write goes to a new file that then replaces the old one, so
  one that fails part way leaves the file as it was. It is written in place when
  it has other hard links or another owner, or its directory takes no new files.
* `read_file` returns at most 256 KiB, counted from `line`, so a longer file can
  be read in parts. On disk a range may start at most 256 MiB into the file.
* `read_file`'s `line` and `limit` are passed on to the editor. An editor reply
  over the 1 MiB message limit, counted after JSON escaping, fails the tool at
  once with an error that names the limit. The model can still read such a file
  in parts, but `edit_file` needs all of it, so through the editor it stops
  somewhat below its own 1 MiB file limit.

## Sessions are separate from the app's chats

Sessions live in the adapter's own records
(`$TURBOSPARK_STATE_DIR/acp-sessions`, else `$TURBOSPARK_HOME/acp-sessions`,
else `~/.turbospark/acp-sessions`), one JSON file per session, mode 0600 in a
0700 directory. The macOS app does not read them: an editor transcript does not
appear in the app. v1 writes records but cannot resume them.

At most 32 sessions are open at once. Opening another drops the least recently
used session that has no prompt running or queued; `session/new` is refused only
when all 32 have one. A session dropped this way, or closed with
`session/close`, keeps its record on disk (none with `--no-persist`), but its
conversation cannot be continued: a later prompt in it is answered with error
`-32002` and its id in `data.sessionId`, the ACP answer for a session that is
not active, and the editor has to start a new one.

## Scripted-client interop

An independent scripted client (`crates/acp/tests/scripted/client.rs`) speaks
line-delimited JSON-RPC to the agent over pipes. It was written from the ACP
text and JSON-RPC 2.0, shares no code or types with `turbospark_acp`, and
checks the envelope itself (`jsonrpc: "2.0"`, exactly one of `result`/`error`).
It covers initialize, `session/new` (and refused cwds), streamed
`session/prompt` updates, `session/cancel` mid-stream, the permission request
shape, default-deny when the client is silent, rejects, cancels or errors, an
explicit allow, garbage input, and stdin EOF (also mid-turn).

* CI-safe: `cargo test -p turbospark-acp --test scripted_client` drives the
  real `serve` loop as a child process with a scripted fake engine
  (`crates/acp/examples/scripted_agent.rs`, an example so it is never
  installed). Examples are built by `cargo test -p turbospark-acp` (or
  `--workspace`); `--test scripted_client` alone needs the example built first.
* Real model: `TURBOSPARK_ACP_SMOKE_MODEL=<model> cargo test --release -p
  turbospark-cli --test acp_scripted_real -- --ignored --nocapture` runs the
  same client against `turbospark-acp-agent` (Metal and an installed chat model
  required).

**Scripted client only.** This is not Zed or any other editor, and it proves
nothing about how one behaves.

## Limits

Not a sandbox: a check-then-use race on symlinks is not closed, and the
permission gate is the only control over writes. One engine per adapter
process; two editor windows are two processes, which means two model loads unless they
name the same model (then the second is refused, see above).
