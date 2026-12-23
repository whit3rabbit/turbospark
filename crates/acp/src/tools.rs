//! The v1 tool surface: read_file, list_dir, write_file, edit_file.
//!
//! Shell, search, and anything networked are out of scope for v1 (the draft
//! resolves the tool-surface question to file tools only; shell through an
//! editor channel needs its own threat review).
//!
//! Risk ladder (narrower than the Swift app's, stated in the draft): reads
//! are `Read` and run without a prompt, inside the workspace root only;
//! writes are `Write` and require the editor's approval. Anything not named
//! here does not exist.

use crate::paths::{self, PathError};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Risk {
    Read,
    Write,
}

impl Risk {
    /// The ACP `ToolKind` shown in the editor.
    pub fn acp_kind(self) -> &'static str {
        match self {
            Risk::Read => "read",
            Risk::Write => "edit",
        }
    }
    /// The permission name a grant and a denial message use.
    pub fn permission(self) -> &'static str {
        match self {
            Risk::Read => "read",
            Risk::Write => "edit",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Most bytes `read_file` returns (the rest is reported as truncated).
    pub max_output_bytes: usize,
    /// Largest file `edit_file` will rewrite, and largest `write_file` body.
    pub max_file_bytes: usize,
    pub max_list_entries: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_output_bytes: 256 * 1024,
            max_file_bytes: 1024 * 1024,
            max_list_entries: 1000,
        }
    }
}

#[derive(Debug)]
pub enum Action {
    ReadFile {
        line: Option<usize>,
        limit: Option<usize>,
    },
    ListDir,
    WriteFile {
        content: String,
    },
    EditFile {
        old: String,
        new: String,
    },
}

#[derive(Debug)]
pub struct Plan {
    pub risk: Risk,
    pub path: PathBuf,
    pub action: Action,
    pub title: String,
}

fn str_arg<'a>(args: &'a Value, k: &str) -> Result<&'a str, String> {
    args.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or non-string argument '{k}'"))
}

fn uint_arg(args: &Value, k: &str) -> Result<Option<usize>, String> {
    match args.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| format!("argument '{k}' must be a non-negative integer")),
    }
}

/// Validates arguments and resolves the path inside `root`. Runs BEFORE any
/// permission prompt, so an escaping path is refused without asking the user
/// to approve something that could never run.
pub fn plan(root: &Path, name: &str, args: &Value, limits: &Limits) -> Result<Plan, String> {
    let raw = str_arg(args, "path")?;
    let path = paths::resolve(root, raw).map_err(|e| match e {
        PathError::Escapes => "refused: path is outside the workspace root".to_string(),
        PathError::Invalid(m) => format!("refused: {m}"),
    })?;
    let rel = path
        .strip_prefix(root)
        .unwrap_or(&path)
        .display()
        .to_string();
    let rel = if rel.is_empty() { ".".to_string() } else { rel };
    let (risk, action, title) = match name {
        "read_file" => (
            Risk::Read,
            Action::ReadFile {
                line: uint_arg(args, "line")?,
                limit: uint_arg(args, "limit")?,
            },
            format!("Read {rel}"),
        ),
        "list_dir" => (Risk::Read, Action::ListDir, format!("List {rel}")),
        "write_file" => {
            let content = str_arg(args, "content")?;
            if content.len() > limits.max_file_bytes {
                return Err(format!(
                    "refused: content is {} bytes, over the {} byte limit",
                    content.len(),
                    limits.max_file_bytes
                ));
            }
            (
                Risk::Write,
                Action::WriteFile {
                    content: content.to_string(),
                },
                format!("Write {rel}"),
            )
        }
        "edit_file" => {
            let old = str_arg(args, "old_text")?;
            let new = str_arg(args, "new_text")?;
            if old.is_empty() {
                return Err("old_text must not be empty".to_string());
            }
            if new.len() > limits.max_file_bytes {
                return Err("refused: new_text is over the size limit".to_string());
            }
            (
                Risk::Write,
                Action::EditFile {
                    old: old.to_string(),
                    new: new.to_string(),
                },
                format!("Edit {rel}"),
            )
        }
        other => {
            return Err(format!(
                "unknown tool '{}'",
                other.chars().take(40).collect::<String>()
            ))
        }
    };
    Ok(Plan {
        risk,
        path,
        action,
        title,
    })
}

/// File access, so the editor's buffers (client `fs/*`) and the disk can sit
/// behind one execution path.
pub trait FileBackend {
    /// Returns the text and whether it was cut at `max_bytes`.
    fn read_text(&self, path: &Path, max_bytes: usize) -> Result<(String, bool), String>;
    /// Like `read_text`, for `limit` lines from the 1-based `line`:
    /// `max_bytes` bounds what is returned. The default selects them from the
    /// first `max_bytes` of the file only; a backend that can seek by line
    /// should override it.
    fn read_lines(
        &self,
        path: &Path,
        line: Option<usize>,
        limit: Option<usize>,
        max_bytes: usize,
    ) -> Result<(String, bool), String> {
        let (text, truncated) = self.read_text(path, max_bytes)?;
        Ok((select_lines(text, line, limit), truncated))
    }
    fn write_text(&self, path: &Path, content: &str) -> Result<(), String>;
}

pub(crate) fn select_lines(text: String, line: Option<usize>, limit: Option<usize>) -> String {
    if line.is_none() && limit.is_none() {
        return text;
    }
    text.lines()
        .skip(line.unwrap_or(1).max(1) - 1)
        .take(limit.unwrap_or(usize::MAX))
        .collect::<Vec<_>>()
        .join("\n")
}

pub struct DiskBackend;

/// How far into a file a line range may start. Skipping lines means reading
/// them, and a cancel is not seen meanwhile.
const MAX_SKIPPED_BYTES: u64 = 256 * 1024 * 1024;

fn open_regular(path: &Path) -> Result<std::fs::File, String> {
    let meta = std::fs::metadata(path).map_err(|e| io_msg("cannot read", &e))?;
    if !meta.is_file() {
        return Err("not a regular file".to_string());
    }
    std::fs::File::open(path).map_err(|e| io_msg("cannot open", &e))
}

/// `limit` lines of `r` from the 1-based `line`, and whether they were cut at
/// `max_bytes`. Skipped lines are not buffered.
fn read_line_range(
    mut r: impl BufRead,
    line: usize,
    limit: usize,
    max_bytes: usize,
    max_skipped: u64,
) -> Result<(String, bool), String> {
    let failed = |e| io_msg("cannot read", &e);
    let mut before = r.by_ref().take(max_skipped);
    for _ in 1..line {
        if before.skip_until(b'\n').map_err(failed)? == 0 {
            break;
        }
    }
    if before.limit() == 0 {
        return Err(format!(
            "line {line} is more than {max_skipped} bytes into the file, too far to read"
        ));
    }
    // Room for the last line's ending, which is not part of the result.
    let cap = max_bytes as u64 + 2;
    let mut selected = r.by_ref().take(cap);
    let mut raw = Vec::new();
    let mut left = limit;
    while left > 0 && selected.read_until(b'\n', &mut raw).map_err(failed)? > 0 {
        left -= 1;
    }
    let full = raw.len() as u64 == cap;
    let complete =
        !full || (left == 0 && raw.ends_with(b"\n")) || r.fill_buf().map_err(failed)?.is_empty();
    if raw.ends_with(b"\n") {
        raw.pop();
        if raw.ends_with(b"\r") {
            raw.pop();
        }
    }
    let truncated = !complete || raw.len() > max_bytes;
    raw.truncate(max_bytes);
    let (text, truncated) = utf8_prefix(raw, truncated)?;
    Ok((select_lines(text, Some(1), None), truncated))
}

/// Writes `content` to `path` so that a write that stops part way (a full
/// disk, a quota, a kill) leaves the file as it was: into a new file beside
/// it, which then takes its place.
///
/// Written in place instead, as an ordinary save would be, when a new file
/// could not stand in for the old one: it has other hard links or another
/// owner, or its directory takes no new files.
fn replace_file(path: &Path, content: &[u8]) -> Result<(), String> {
    let failed = |e: std::io::Error| io_msg("cannot write", &e);
    let in_place = || {
        std::fs::write(path, content).map_err(|e| {
            let note = if path.exists() {
                "; the file may be incomplete now"
            } else {
                ""
            };
            format!("{}{note}", failed(e))
        })
    };
    let old = match std::fs::metadata(path) {
        Ok(m) if m.is_file() => Some(m),
        Ok(_) => return Err("cannot write: not a regular file".to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(failed(e)),
    };
    if let Some(old) = &old {
        // Replacing needs only the directory's permission, so the file's own
        // refusal has to be asked for.
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(failed)?;
        if has_other_links(old) {
            return in_place();
        }
    }
    let Some(dir) = path.parent() else {
        return in_place();
    };
    let tmp = dir.join(format!(".{}.tmp", crate::sessions::new_session_id()));
    let created = match &old {
        // A copy rather than an empty file: it brings the mode and, on macOS,
        // the extended attributes.
        Some(_) => std::fs::copy(path, &tmp).map(|_| ()),
        None => std::fs::File::create_new(&tmp).map(|_| ()),
    };
    if let Err(e) = created {
        let _ = std::fs::remove_file(&tmp);
        use std::io::ErrorKind::{FileTooLarge, QuotaExceeded, StorageFull};
        // Out of space: writing in place is what would lose the file.
        if matches!(e.kind(), StorageFull | QuotaExceeded | FileTooLarge) {
            return Err(failed(e));
        }
        return in_place();
    }
    let moved = std::fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&tmp)
        .and_then(|mut f| {
            if let Some(old) = &old {
                if !same_owner(old, &f.metadata()?) {
                    return Ok(false);
                }
            }
            f.write_all(content)?;
            f.sync_all()?;
            std::fs::rename(&tmp, path)?;
            Ok(true)
        });
    if !matches!(moved, Ok(true)) {
        let _ = std::fs::remove_file(&tmp);
    }
    match moved {
        Ok(true) => Ok(()),
        Ok(false) => in_place(),
        Err(e) => Err(failed(e)),
    }
}

#[cfg(unix)]
fn has_other_links(m: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    m.nlink() > 1
}

#[cfg(not(unix))]
fn has_other_links(_m: &std::fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn same_owner(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    (a.uid(), a.gid()) == (b.uid(), b.gid())
}

#[cfg(not(unix))]
fn same_owner(_a: &std::fs::Metadata, _b: &std::fs::Metadata) -> bool {
    true
}

impl FileBackend for DiskBackend {
    fn read_text(&self, path: &Path, max_bytes: usize) -> Result<(String, bool), String> {
        let f = open_regular(path)?;
        let mut buf = Vec::new();
        f.take(max_bytes as u64 + 1)
            .read_to_end(&mut buf)
            .map_err(|e| io_msg("cannot read", &e))?;
        let truncated = buf.len() > max_bytes;
        buf.truncate(max_bytes);
        utf8_prefix(buf, truncated)
    }

    fn read_lines(
        &self,
        path: &Path,
        line: Option<usize>,
        limit: Option<usize>,
        max_bytes: usize,
    ) -> Result<(String, bool), String> {
        if line.is_none() && limit.is_none() {
            return self.read_text(path, max_bytes);
        }
        read_line_range(
            BufReader::new(open_regular(path)?),
            line.unwrap_or(1),
            limit.unwrap_or(usize::MAX),
            max_bytes,
            MAX_SKIPPED_BYTES,
        )
    }

    fn write_text(&self, path: &Path, content: &str) -> Result<(), String> {
        // The parent must already exist: the tool never creates directories.
        replace_file(path, content.as_bytes())
    }
}

fn io_msg(what: &str, e: &std::io::Error) -> String {
    // Kind only: the OS message can embed the absolute path.
    format!("{what}: {}", e.kind())
}

pub fn utf8_prefix(buf: Vec<u8>, truncated: bool) -> Result<(String, bool), String> {
    match String::from_utf8(buf) {
        Ok(s) => Ok((s, truncated)),
        Err(e) => {
            let valid = e.utf8_error().valid_up_to();
            // A cut inside a multi-byte char is fine; a bad byte elsewhere is not.
            if truncated && e.utf8_error().error_len().is_none() {
                let mut b = e.into_bytes();
                b.truncate(valid);
                Ok((String::from_utf8(b).unwrap_or_default(), true))
            } else {
                Err("file is not valid UTF-8 text".to_string())
            }
        }
    }
}

pub fn execute(plan: &Plan, backend: &dyn FileBackend, limits: &Limits) -> Result<String, String> {
    match &plan.action {
        Action::ReadFile { line, limit } => {
            let (selected, truncated) =
                backend.read_lines(&plan.path, *line, *limit, limits.max_output_bytes)?;
            Ok(if truncated {
                format!(
                    "{selected}\n[truncated at {} bytes]",
                    limits.max_output_bytes
                )
            } else {
                selected
            })
        }
        Action::ListDir => {
            let rd = std::fs::read_dir(&plan.path).map_err(|e| io_msg("cannot list", &e))?;
            let mut names: Vec<String> = Vec::new();
            let mut more = false;
            for entry in rd {
                let Ok(entry) = entry else { continue };
                if names.len() >= limits.max_list_entries {
                    more = true;
                    break;
                }
                let mut n = entry.file_name().to_string_lossy().into_owned();
                match entry.file_type() {
                    Ok(t) if t.is_dir() => n.push('/'),
                    Ok(t) if t.is_symlink() => n.push('@'),
                    _ => {}
                }
                names.push(n);
            }
            names.sort();
            let mut out = names.join("\n");
            if more {
                out.push_str("\n[more entries not shown]");
            }
            Ok(out)
        }
        Action::WriteFile { content } => {
            backend.write_text(&plan.path, content)?;
            Ok(format!("wrote {} bytes", content.len()))
        }
        Action::EditFile { old, new } => {
            let (text, truncated) = backend.read_text(&plan.path, limits.max_file_bytes)?;
            if truncated {
                return Err(format!(
                    "file is over the {} byte edit limit",
                    limits.max_file_bytes
                ));
            }
            let n = text.matches(old.as_str()).count();
            if n == 0 {
                return Err("old_text was not found in the file".to_string());
            }
            if n > 1 {
                return Err(format!(
                    "old_text matches {n} places; include more context so it matches once"
                ));
            }
            let updated = text.replacen(old.as_str(), new, 1);
            if updated.len() > limits.max_file_bytes {
                return Err("edited file would exceed the size limit".to_string());
            }
            backend.write_text(&plan.path, &updated)?;
            Ok("edit applied".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("tsacp-tools-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::canonicalize(p).unwrap()
    }

    #[test]
    fn classification() {
        let root = tmp("cls");
        let l = Limits::default();
        let r = plan(&root, "read_file", &json!({"path":"a"}), &l).unwrap();
        assert_eq!(r.risk, Risk::Read);
        let w = plan(&root, "write_file", &json!({"path":"a","content":"x"}), &l).unwrap();
        assert_eq!(w.risk, Risk::Write);
        let e = plan(
            &root,
            "edit_file",
            &json!({"path":"a","old_text":"x","new_text":"y"}),
            &l,
        )
        .unwrap();
        assert_eq!(e.risk, Risk::Write);
        assert!(plan(&root, "run_shell", &json!({"path":"a"}), &l).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn escape_is_refused_at_plan_time() {
        let root = tmp("esc");
        let l = Limits::default();
        let e = plan(
            &root,
            "write_file",
            &json!({"path":"../x","content":""}),
            &l,
        )
        .unwrap_err();
        assert!(e.contains("outside the workspace root"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_write_edit_roundtrip_on_disk() {
        let root = tmp("rw");
        let l = Limits::default();
        let w = plan(
            &root,
            "write_file",
            &json!({"path":"f.txt","content":"a\nb\nc\n"}),
            &l,
        )
        .unwrap();
        execute(&w, &DiskBackend, &l).unwrap();
        let r = plan(
            &root,
            "read_file",
            &json!({"path":"f.txt","line":2,"limit":1}),
            &l,
        )
        .unwrap();
        assert_eq!(execute(&r, &DiskBackend, &l).unwrap(), "b");
        let e = plan(
            &root,
            "edit_file",
            &json!({"path":"f.txt","old_text":"b","new_text":"B"}),
            &l,
        )
        .unwrap();
        execute(&e, &DiskBackend, &l).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("f.txt")).unwrap(),
            "a\nB\nc\n"
        );
        let dup = plan(
            &root,
            "edit_file",
            &json!({"path":"f.txt","old_text":"\n","new_text":"x"}),
            &l,
        )
        .unwrap();
        assert!(execute(&dup, &DiskBackend, &l)
            .unwrap_err()
            .contains("matches 3"));
        let miss = plan(
            &root,
            "edit_file",
            &json!({"path":"f.txt","old_text":"zzz","new_text":"x"}),
            &l,
        )
        .unwrap();
        assert!(execute(&miss, &DiskBackend, &l).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_is_truncated_at_the_output_bound() {
        let root = tmp("trunc");
        std::fs::write(root.join("big"), "\u{e9}".repeat(100)).unwrap();
        let l = Limits {
            max_output_bytes: 11,
            ..Limits::default()
        };
        let r = plan(&root, "read_file", &json!({"path":"big"}), &l).unwrap();
        let out = execute(&r, &DiskBackend, &l).unwrap();
        assert!(out.ends_with("[truncated at 11 bytes]"));
        // 11 bytes cut a 2-byte char in half: only 5 whole chars remain.
        assert!(out.starts_with(&"\u{e9}".repeat(5)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn write_over_size_limit_is_refused_and_non_utf8_read_fails() {
        let root = tmp("lim");
        let l = Limits {
            max_file_bytes: 4,
            ..Limits::default()
        };
        assert!(plan(
            &root,
            "write_file",
            &json!({"path":"a","content":"12345"}),
            &l
        )
        .is_err());
        std::fs::write(root.join("bin"), [0xff, 0xfe, 0x00]).unwrap();
        let r = plan(
            &root,
            "read_file",
            &json!({"path":"bin"}),
            &Limits::default(),
        )
        .unwrap();
        assert!(execute(&r, &DiskBackend, &Limits::default()).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_dir_marks_directories_and_sorts() {
        let root = tmp("ls");
        std::fs::create_dir(root.join("d")).unwrap();
        std::fs::write(root.join("b"), "").unwrap();
        std::fs::write(root.join("a"), "").unwrap();
        let l = Limits::default();
        let p = plan(&root, "list_dir", &json!({"path":"."}), &l).unwrap();
        assert_eq!(execute(&p, &DiskBackend, &l).unwrap(), "a\nb\nd/");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn read_file(root: &Path, args: Value, max_output_bytes: usize) -> Result<String, String> {
        let l = Limits {
            max_output_bytes,
            ..Limits::default()
        };
        execute(
            &plan(root, "read_file", &args, &l).unwrap(),
            &DiskBackend,
            &l,
        )
    }

    #[test]
    fn a_line_range_past_the_output_bound_is_readable() {
        let root = tmp("range");
        let text: String = (1..=100).map(|i| format!("line {i}\n")).collect();
        std::fs::write(root.join("f"), &text).unwrap();
        let read = |args: Value| read_file(&root, args, 20).unwrap();
        assert_eq!(
            read(json!({"path":"f","line":90,"limit":1})),
            "line 90",
            "the bound is on what is returned, not on where it starts"
        );
        // Exactly the bound, then one line over it.
        assert_eq!(
            read(json!({"path":"f","line":1,"limit":2})),
            "line 1\nline 2"
        );
        assert_eq!(
            read(json!({"path":"f","line":1,"limit":3})),
            "line 1\nline 2\nline 3"
        );
        assert_eq!(
            read(json!({"path":"f","line":1,"limit":4})),
            "line 1\nline 2\nline 3\n[truncated at 20 bytes]"
        );
        assert!(read(json!({"path":"f","line":98}))
            .ends_with("98\nline 99\nline\n[truncated at 20 bytes]"));
        assert_eq!(read(json!({"path":"f","line":100})), "line 100");
        assert_eq!(read(json!({"path":"f","line":500,"limit":5})), "");
        assert_eq!(read(json!({"path":"f","line":3,"limit":0})), "");
        assert_eq!(read(json!({"path":"f","line":0,"limit":1})), "line 1");

        std::fs::write(root.join("crlf"), "a\r\nb\r\nc").unwrap();
        assert_eq!(read(json!({"path":"crlf","line":1,"limit":2})), "a\nb");
        assert_eq!(read(json!({"path":"crlf","line":2})), "b\nc");
        // A long first line does not have to be buffered or returned.
        std::fs::write(root.join("long"), "x".repeat(100_000) + "\nend").unwrap();
        assert_eq!(read(json!({"path":"long","line":2})), "end");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_line_range_too_far_into_a_file_is_refused() {
        let read = |line, max| read_line_range(&b"aaaa\nbbbb\ncccc"[..], line, 1, 100, max);
        assert_eq!(read(3, 11).unwrap().0, "cccc");
        let e = read(3, 8).unwrap_err();
        assert!(e.contains("line 3") && e.contains("8 bytes"), "{e}");
        // The bound is on what is skipped, not on what is read.
        assert_eq!(read(1, 2).unwrap().0, "aaaa");
    }

    /// Set for the child of the test below, naming the file to write.
    #[cfg(unix)]
    const WRITE_CHILD: &str = "TSACP_TEST_WRITE_TARGET";

    /// The body of a write that runs out of space, in a process whose file
    /// size limit is set. A no-op in an ordinary test run.
    #[cfg(unix)]
    #[test]
    fn short_write_child() {
        let Some(target) = std::env::var_os(WRITE_CHILD) else {
            return;
        };
        let r = DiskBackend.write_text(Path::new(&target), &"n".repeat(1024 * 1024));
        assert!(r.is_err(), "the size limit is not in force");
    }

    #[cfg(unix)]
    #[test]
    fn a_write_that_fails_part_way_leaves_the_file_alone() {
        let root = tmp("short");
        let target = root.join("src.rs");
        std::fs::write(&target, "original").unwrap();
        // The ignored signal and the limit are inherited across exec, so the
        // write returns EFBIG after a few kilobytes, as a full disk would.
        let out = std::process::Command::new("/bin/sh")
            .args(["-c", "trap '' XFSZ; ulimit -f 8; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "tools::tests::short_write_child"])
            .env(WRITE_CHILD, &target)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && log.contains("1 passed"), "{log}");
        // Checked by size first: the failure is a long file.
        assert_eq!(std::fs::metadata(&target).unwrap().len(), 8);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original");
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1, "leftovers");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Replacing the file must not change what the old in-place write kept.
    #[cfg(unix)]
    #[test]
    fn a_write_keeps_the_mode_links_and_refusals_of_the_file() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let root = tmp("keep");
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let set =
            |p: &Path, m| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        let run = root.join("run.sh");
        std::fs::write(&run, "old").unwrap();
        set(&run, 0o751);
        DiskBackend.write_text(&run, "new").unwrap();
        assert_eq!(std::fs::read_to_string(&run).unwrap(), "new");
        assert_eq!(mode(&run), 0o751);

        #[cfg(target_os = "macos")]
        {
            let xattr = |args: &[&str]| {
                let out = std::process::Command::new("/usr/bin/xattr")
                    .args(args)
                    .arg(&run)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            xattr(&["-w", "tsacp.test", "tag"]);
            DiskBackend.write_text(&run, "newer").unwrap();
            assert_eq!(xattr(&["-p", "tsacp.test"]).trim(), "tag");
        }

        // A new file gets what the umask gives any other new file.
        std::fs::write(root.join("plain"), "").unwrap();
        DiskBackend.write_text(&root.join("fresh"), "x").unwrap();
        assert_eq!(mode(&root.join("fresh")), mode(&root.join("plain")));

        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::write(&a, "old").unwrap();
        std::fs::hard_link(&a, &b).unwrap();
        DiskBackend.write_text(&a, "both").unwrap();
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "both");
        assert_eq!(std::fs::metadata(&a).unwrap().nlink(), 2);

        let ro = root.join("ro");
        std::fs::write(&ro, "keep").unwrap();
        set(&ro, 0o444);
        assert!(DiskBackend.write_text(&ro, "x").is_err());
        assert_eq!(std::fs::read_to_string(&ro).unwrap(), "keep");

        // A directory that takes no new files still lets its files change.
        let sub = root.join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("f"), "old").unwrap();
        set(&sub, 0o555);
        let written = DiskBackend.write_text(&sub.join("f"), "new");
        set(&sub, 0o755);
        written.unwrap();
        assert_eq!(std::fs::read_to_string(sub.join("f")).unwrap(), "new");

        let e = DiskBackend
            .write_text(&root.join("no/dir"), "x")
            .unwrap_err();
        assert!(!e.contains("incomplete"), "there is no file: {e}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
