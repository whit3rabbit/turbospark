# crates/acp

Orientation for work in this crate. Read `docs/ACP.md` and the OC-12 design
record first. Root rules in `/AGENTS.md` still apply.

- stdout is the protocol channel and nothing else. Diagnostics go to stderr
  and must never include prompts, file contents or message bodies.
- The workspace root comes from the client at `session/new`, so it is
  untrusted. `paths::validate_root` rejects `/`, the home directory and
  anything outside `--allow-root`. Every tool path must resolve inside the
  canonical root after symlinks. A check-then-use symlink race is a known,
  documented limit.
- Nothing executes without the gate in `server.rs`: reads run unprompted,
  writes need editor approval, and silence past `permission_timeout` is a
  refusal. Tool failures return as `ToolOutput { is_error }`, never as a
  panic or a dropped call.
- Prompts run on scoped worker threads so the reader can deliver
  `session/cancel` and client replies. All writes share one mutex. Engines
  must poll `TurnHost::cancelled`.
- Frames are bounded (`max_frame_bytes`, 1 MiB). Keep `framing::read_frame`
  from buffering an unbounded line.
- Session records are written, never read back (`session/load` is not
  advertised). Dir 0700, files 0600. Add a quarantine path before adding a
  loader.
- Dependencies stay `serde` and `serde_json`. A new crate is an ask-first
  item. This crate is published and must precede `turbospark-cli` in
  `publish-crates.yml`.
- Tool names and argument names are shared with `crates/cli/src/acp_engine.rs`;
  change both together.
