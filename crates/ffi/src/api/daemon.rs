//! Managed background daemon inspection and control C ABI entry points.

use std::fs;
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use crate::abi::{self, guard_result};
use crate::strings;

fn root_dir() -> PathBuf {
    catalog::default_root().unwrap_or_else(|| PathBuf::from(".turbospark"))
}

fn run_dir() -> PathBuf {
    root_dir().join("run")
}

fn logs_dir() -> PathBuf {
    root_dir().join("logs")
}

fn pid_file() -> PathBuf {
    run_dir().join("server.pid")
}

fn meta_file() -> PathBuf {
    run_dir().join("server.meta")
}

fn log_file() -> PathBuf {
    logs_dir().join("server.log")
}

fn is_pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // A process owned by another user answers EPERM rather than 0, which
        // means "alive but not mine to signal", not "dead". Treating EPERM as
        // dead deletes the pid/meta files out from under a live daemon. EPERM
        // is 1 on every POSIX target this crate builds for (Linux and the BSD
        // family, macOS included), so this is read from the OS error rather
        // than pulled in from `libc` for one constant.
        const EPERM: i32 = 1;
        unsafe {
            kill(pid, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(EPERM)
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

/// The file name the daemon is spawned from (`find_server_binary`), on every
/// install path: the app bundle, its Homebrew symlink, and a cargo build.
const SERVER_BINARY_NAME: &str = "turbospark-server";

/// Whether a live pid is the server, judged by its executable's file name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PidIdentity {
    Server,
    Other,
    /// The executable could not be read (another user's process, a zombie,
    /// or a platform without a lookup). Not proof either way.
    Unknown,
}

/// A pid file outlives a crashed daemon or a reboot, and the OS then hands
/// the pid to an unrelated process. Liveness alone would report, and stop
/// would signal, that process, so callers also check what it is running.
fn pid_identity(pid: i32) -> PidIdentity {
    let Some(exe) = pid_executable(pid) else {
        // An update that deleted the running binary fails the path lookup but
        // not the kernel's own copy of the name. Another name proves nothing:
        // it is cut to a fixed length and this process may not be ours.
        return if pid_name(pid).as_deref() == Some(SERVER_BINARY_NAME) {
            PidIdentity::Server
        } else {
            PidIdentity::Unknown
        };
    };
    if exe.file_name().and_then(|n| n.to_str()) == Some(SERVER_BINARY_NAME) {
        PidIdentity::Server
    } else {
        PidIdentity::Other
    }
}

#[cfg(target_os = "macos")]
fn pid_executable(pid: i32) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        // libproc, part of libSystem.
        fn proc_pidpath(pid: i32, buffer: *mut std::os::raw::c_void, size: u32) -> i32;
    }
    // PROC_PIDPATHINFO_MAXSIZE (4 * MAXPATHLEN).
    let mut buf = vec![0u8; 4096];
    let len = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if len <= 0 {
        return None;
    }
    buf.truncate((len as usize).min(buf.len()));
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(&buf)))
}

/// The name the kernel recorded when the process launched.
#[cfg(target_os = "macos")]
fn pid_name(pid: i32) -> Option<String> {
    extern "C" {
        // libproc, part of libSystem.
        fn proc_name(pid: i32, buffer: *mut std::os::raw::c_void, size: u32) -> i32;
    }
    // 2 * MAXCOMLEN, the most the kernel keeps, and a terminator.
    let mut buf = [0u8; 33];
    let len = unsafe { proc_name(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    let name = buf.get(..usize::try_from(len).ok()?)?;
    Some(String::from_utf8_lossy(name).into_owned())
}

/// Elsewhere [`pid_executable`] already answers for a deleted binary.
#[cfg(not(target_os = "macos"))]
fn pid_name(_pid: i32) -> Option<String> {
    None
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pid_executable(pid: i32) -> Option<PathBuf> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    // Linux marks a binary that was deleted or replaced while it runs.
    let path = exe.as_os_str().as_bytes();
    let path = path.strip_suffix(b" (deleted)").unwrap_or(path);
    Some(PathBuf::from(std::ffi::OsString::from_vec(path.to_vec())))
}

#[cfg(not(unix))]
fn pid_executable(_pid: i32) -> Option<PathBuf> {
    None
}

fn get_running_pid() -> Option<i32> {
    let path = pid_file();
    let text = fs::read_to_string(&path).ok()?;
    let pid = text.trim().parse::<i32>().ok()?;
    // `Unknown` keeps the file: an unreadable executable is how another
    // user's live daemon answers too (see `is_pid_alive`'s EPERM note).
    if is_pid_alive(pid) && pid_identity(pid) != PidIdentity::Other {
        Some(pid)
    } else {
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(meta_file());
        None
    }
}

fn daemon_lock_path() -> PathBuf {
    run_dir().join("daemon.lock")
}

/// Acquires an exclusive OS-level lock over the daemon's run directory,
/// blocking until any other start/stop holding it releases. Held for the
/// whole check-then-spawn-then-write sequence, which closes the race where
/// two near-simultaneous starts both observe "not running" and both spawn
/// a server -- the second call blocks here, and once it gets the lock,
/// `get_running_pid()` sees the first call's now-running PID and does
/// nothing. Released automatically when the returned file is dropped
/// (`flock` is tied to the open file description, not the path).
#[cfg(unix)]
fn acquire_daemon_lock() -> Result<fs::File, String> {
    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    const LOCK_EX: i32 = 2;

    let path = daemon_lock_path();
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&path)
        .map_err(|e| format!("opening daemon lock {}: {e}", path.display()))?;
    let rc = unsafe {
        use std::os::unix::io::AsRawFd;
        flock(file.as_raw_fd(), LOCK_EX)
    };
    if rc != 0 {
        return Err(format!(
            "acquiring daemon lock {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok(file)
}

#[cfg(not(unix))]
fn acquire_daemon_lock() -> Result<(), String> {
    Ok(())
}

/// The `--model` argument the daemon was started with, from the `args` array
/// of its `server.meta`, exactly as passed (an alias or a path, not resolved).
/// `None` when it was started without one (the scripted-tokenizer mode). The
/// same field `turbospark` itself reads, so a host and the CLI agree on which
/// model the daemon is serving.
fn model_from_meta(meta: &serde_json::Value) -> Option<String> {
    let args = meta.get("args")?.as_array()?;
    let mut iter = args.iter().filter_map(|a| a.as_str());
    while let Some(arg) = iter.next() {
        if arg == "--model" {
            return iter.next().map(str::to_string);
        }
    }
    None
}

/// The engine version the daemon's spawner stamped into `server.meta`
/// (OC-13). `None` for a daemon started by a build that predates the stamp,
/// which a host must treat as "unknown", not as compatible.
///
/// **THE STAMP IS THE SPAWNER'S VERSION, NOT AN HTTP READBACK.** `/health` is
/// exempt from authentication and deliberately omits build metadata, so the
/// version rides the local meta file the same way the model does. The app
/// bundle ships this library and `turbospark-server` together, so the
/// spawner's version is the server binary's version.
fn engine_version_from_meta(meta: &serde_json::Value) -> Option<String> {
    meta.get("engineVersion")?
        .as_str()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// Inspects whether a background turbospark server daemon is running.
/// Writes a JSON object to `*out` (free with `ts_string_free`):
///   `{"running": true, "pid": 1234, "port": 8080, "endpoint": "http://127.0.0.1:8080/v1", "logPath": "...", "model": "gemma4" | null, "engineVersion": "0.8.0" | null}`
/// or `{"running": false}`.
#[no_mangle]
pub unsafe extern "C" fn ts_daemon_status_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "output pointer must not be null".to_string(),
            ));
        }

        let json = if let Some(pid) = get_running_pid() {
            let port = if let Ok(text) = fs::read_to_string(meta_file()) {
                serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v.get("port").and_then(|p| p.as_u64()))
                    .map(|p| p as u16)
                    .unwrap_or(8080)
            } else {
                8080
            };
            let endpoint = format!("http://127.0.0.1:{port}/v1");
            let log_path = log_file().to_string_lossy().into_owned();
            let meta = fs::read_to_string(meta_file())
                .ok()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
            let model = meta.as_ref().and_then(model_from_meta);
            let engine_version = meta.as_ref().and_then(engine_version_from_meta);
            serde_json::json!({
                "running": true,
                "pid": pid,
                "port": port,
                "endpoint": endpoint,
                "logPath": log_path,
                "model": model,
                "engineVersion": engine_version,
            })
        } else {
            serde_json::json!({
                "running": false,
            })
        };

        let text = serde_json::to_string(&json).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&text, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

fn find_server_binary() -> PathBuf {
    if let Ok(mut exe) = std::env::current_exe() {
        exe.pop();
        let candidate = exe.join("turbospark-server");
        if candidate.is_file() {
            return candidate;
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("turbospark-server");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let candidate = PathBuf::from(home).join(".cargo/bin/turbospark-server");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("turbospark-server")
}

fn extract_port(args: &[String]) -> u16 {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--port" {
            if let Some(val) = args.get(i + 1) {
                if let Ok(p) = val.parse::<u16>() {
                    return p;
                }
            }
        }
        i += 1;
    }
    8080
}

/// Splits `--api-key <value>` out of `args`, returning the redacted args
/// and the last value the flag carried.
///
/// **THE KEY MUST NOT RIDE THE CHILD'S COMMAND LINE.** A `turbospark-server`
/// started with `--api-key KEY` puts that key in `ps` for the daemon's
/// whole life and, one block below, in the meta file this function writes
/// next to the pid -- the two surfaces `crates/server`'s own env fallback
/// exists to keep a key off. So the pair is lifted out here and reattached
/// as the child's `TURBOSPARK_API_KEY`, which the server's arg parser
/// resolves when the flag is absent (`crates/server/src/main.rs`). The
/// port extractor runs on the REDACTED args, so a key whose value is
/// literally `--port` cannot redirect it.
fn extract_api_key(args: &[String]) -> (Vec<String>, Option<String>) {
    let mut redacted = Vec::with_capacity(args.len());
    let mut api_key = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--api-key" {
            match args.get(i + 1) {
                Some(value) => {
                    api_key = Some(value.clone());
                    i += 2;
                    continue;
                }
                // A valueless flag cannot be honoured and cannot stay: left
                // in place it would make the child eat the next flag as the
                // key. Dropped, with no key set.
                None => {
                    i += 1;
                    continue;
                }
            }
        }
        redacted.push(args[i].clone());
        i += 1;
    }
    (redacted, api_key)
}

/// What `server.meta` records about a server, the same fields `turbospark
/// start` writes: without the last two a bare `turbospark restart` cannot tell
/// whether it would drop an API key, and refuses. The key itself is never
/// written down.
fn daemon_meta(
    pid: i32,
    port: u16,
    args: &[String],
    had_api_key: bool,
    cwd: Option<PathBuf>,
) -> serde_json::Value {
    serde_json::json!({
        "pid": pid,
        "port": port,
        "args": args,
        "engineVersion": env!("CARGO_PKG_VERSION"),
        "hadApiKey": had_api_key,
        "cwd": cwd,
    })
}

/// Sets what the spawned server needs beyond its inherited environment.
///
/// `store_root` goes over as `TURBOSPARK_HOME` because the app's moved store
/// is a process-local override (`ts_store_root_set`) the child cannot see;
/// without it the server would resolve aliases against `~/.turbospark` while
/// the app installs elsewhere. With no override this is the root the child
/// would derive from the same inherited environment, so setting it is inert.
fn apply_child_env(
    cmd: &mut std::process::Command,
    api_key: Option<String>,
    store_root: Option<PathBuf>,
) {
    if let Some(key) = api_key {
        cmd.env("TURBOSPARK_API_KEY", key);
    }
    if let Some(root) = store_root {
        cmd.env("TURBOSPARK_HOME", root);
    }
}

/// Whether the server just spawned is still running after its startup grace.
///
/// `child.wait()` runs on its own thread for the child's whole life. An
/// exited child stays a zombie until its parent waits for it, and a zombie
/// answers `kill(pid, 0)` as alive, so without the wait a server that
/// failed or crashed reads as running until this host quits.
/// This waits on the one pid only: any other child belongs to the host.
///
/// If the thread cannot be started the server counts as running, and the pid
/// checks are all that is left.
fn survives_startup(mut child: std::process::Child) -> bool {
    let (exited_tx, exited) = std::sync::mpsc::channel();
    let _ = thread::Builder::new()
        .name("daemon-reaper".to_string())
        .spawn(move || {
            // An error means the child is gone too (reaped by someone else).
            let _ = child.wait();
            let _ = exited_tx.send(());
        });
    exited.recv_timeout(Duration::from_millis(400)).is_err()
}

fn start_daemon_internal(args: &[String]) -> Result<(), String> {
    let run = run_dir();
    fs::create_dir_all(&run)
        .map_err(|e| format!("creating run directory {}: {e}", run.display()))?;
    // Held across the whole check-then-spawn-then-write sequence below; see
    // `acquire_daemon_lock`'s own doc for the race this closes.
    let _lock = acquire_daemon_lock()?;

    if get_running_pid().is_some() {
        return Ok(());
    }

    let logs = logs_dir();
    fs::create_dir_all(&logs)
        .map_err(|e| format!("creating logs directory {}: {e}", logs.display()))?;

    let log_path = log_file();
    let log_handle = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("opening log file {}: {e}", log_path.display()))?;

    let server_bin = find_server_binary();
    let (args, api_key) = extract_api_key(args);
    let port = extract_port(&args);

    // The child inherits a key set in this process's own environment.
    let had_api_key = api_key
        .clone()
        .or_else(|| std::env::var("TURBOSPARK_API_KEY").ok())
        .is_some_and(|key| !key.is_empty());

    let mut cmd = std::process::Command::new(&server_bin);
    cmd.args(&args);
    apply_child_env(&mut cmd, api_key, catalog::default_root());
    cmd.stdout(log_handle.try_clone().map_err(|e| e.to_string())?);
    cmd.stderr(log_handle);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch {}: {e}", server_bin.display()))?;

    let pid = child.id() as i32;
    fs::write(pid_file(), format!("{pid}\n")).map_err(|e| format!("writing pid file: {e}"))?;

    let meta = daemon_meta(pid, port, &args, had_api_key, std::env::current_dir().ok());
    let _ = fs::write(meta_file(), meta.to_string());

    if !survives_startup(child) {
        let _ = fs::remove_file(pid_file());
        let _ = fs::remove_file(meta_file());
        let snippet = fs::read_to_string(&log_path)
            .unwrap_or_default()
            .lines()
            .rev()
            .take(10)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!(
            "server process exited immediately with error.\nLast log output:\n{snippet}"
        ));
    }
    Ok(())
}

fn stop_daemon_internal() -> Result<(), String> {
    let run = run_dir();
    fs::create_dir_all(&run)
        .map_err(|e| format!("creating run directory {}: {e}", run.display()))?;
    // Same lock `start_daemon_internal` holds, so a stop cannot land between
    // a concurrent start's own check and its pid-file write.
    let _lock = acquire_daemon_lock()?;

    let Some(pid) = get_running_pid() else {
        return Ok(());
    };

    // Signal only a pid positively identified as the server. `Unknown` is
    // refused with the files kept, rather than killing an unverified pid.
    if pid_identity(pid) != PidIdentity::Server {
        return Err(format!(
            "pid {pid} in {} could not be verified as {SERVER_BINARY_NAME}; not signalling it",
            pid_file().display()
        ));
    }

    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            kill(pid, 15); // SIGTERM
        }
        for _ in 0..30 {
            thread::sleep(Duration::from_millis(100));
            if !is_pid_alive(pid) {
                break;
            }
        }
        // Re-checked: the pid could have exited and been reused in the wait.
        if is_pid_alive(pid) && pid_identity(pid) == PidIdentity::Server {
            unsafe {
                kill(pid, 9); // SIGKILL
            }
        }
    }

    let _ = fs::remove_file(pid_file());
    let _ = fs::remove_file(meta_file());
    Ok(())
}

/// Stops the background turbospark server daemon if running.
#[no_mangle]
pub unsafe extern "C" fn ts_daemon_stop() -> c_int {
    guard_result(|| stop_daemon_internal().map_err(|e| (abi::TS_ERR_OPEN, e)))
}

/// The arguments of a start: a JSON array of strings, or NULL or empty.
unsafe fn daemon_args(args_json: *const c_char) -> Result<Vec<String>, (c_int, String)> {
    let text = strings::optional(args_json, "argsJson")
        .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?
        .unwrap_or_default();
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str(text).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))
}

/// Starts the turbospark background server daemon with optional arguments.
/// `args_json` is a JSON array of string arguments: `["--port", "8080"]`, or NULL/empty.
#[no_mangle]
pub unsafe extern "C" fn ts_daemon_start(args_json: *const c_char) -> c_int {
    guard_result(|| {
        let args = daemon_args(args_json)?;
        start_daemon_internal(&args).map_err(|e| (abi::TS_ERR_OPEN, e))
    })
}

/// Restarts the background turbospark server daemon with optional arguments.
/// Fails with the old server left as it was when that one cannot be stopped.
#[no_mangle]
pub unsafe extern "C" fn ts_daemon_restart(args_json: *const c_char) -> c_int {
    guard_result(|| {
        // Read before the stop, so bad arguments leave the old server running.
        let args = daemon_args(args_json)?;
        // A server that could not be stopped still holds the port, and the
        // start would find it running and answer success with nothing changed.
        stop_daemon_internal().map_err(|e| (abi::TS_ERR_OPEN, e))?;
        thread::sleep(Duration::from_millis(200));
        start_daemon_internal(&args).map_err(|e| (abi::TS_ERR_OPEN, e))
    })
}

#[cfg(test)]
mod api_key_redaction_tests {
    use super::extract_api_key;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_string()).collect()
    }

    /// The pair leaves the argv the child is handed and the value is
    /// returned for the env attachment; everything around it is untouched.
    #[test]
    fn the_pair_is_lifted_out_whole() {
        let (redacted, key) = extract_api_key(&args(&[
            "--port",
            "8080",
            "--api-key",
            "sk-secret",
            "--system",
            "be brief",
        ]));
        assert_eq!(key.as_deref(), Some("sk-secret"));
        assert_eq!(redacted, args(&["--port", "8080", "--system", "be brief"]));
    }

    #[test]
    fn no_flag_leaves_args_alone_and_no_key() {
        let original = args(&["--port", "9000"]);
        let (redacted, key) = extract_api_key(&original);
        assert_eq!(redacted, original);
        assert_eq!(key, None);
    }

    /// Last occurrence wins, matching a flag parser, and BOTH pairs are
    /// redacted -- a first value left behind in argv would still be a key
    /// in `ps`, just a stale one.
    #[test]
    fn every_occurrence_is_redacted_and_the_last_value_wins() {
        let (redacted, key) = extract_api_key(&args(&[
            "--api-key",
            "sk-first",
            "--guardrails",
            "on",
            "--api-key",
            "sk-second",
        ]));
        assert_eq!(key.as_deref(), Some("sk-second"));
        assert_eq!(redacted, args(&["--guardrails", "on"]));
    }

    /// A valueless flag cannot be honoured and must not stay: left in place
    /// the child's parser would eat the next flag as the key.
    #[test]
    fn a_dangling_flag_is_dropped_without_setting_a_key() {
        let (redacted, key) = extract_api_key(&args(&["--port", "8080", "--api-key"]));
        assert_eq!(key, None);
        assert_eq!(redacted, args(&["--port", "8080"]));
    }

    /// `extract_port` runs on the REDACTED args, so a key whose value is
    /// the word `--port` cannot set the daemon's port.
    #[test]
    fn a_key_value_cannot_smuggle_a_port_flag() {
        let (redacted, key) = extract_api_key(&args(&["--api-key", "--port", "--port", "9001"]));
        assert_eq!(key.as_deref(), Some("--port"));
        assert_eq!(redacted, args(&["--port", "9001"]));
    }
}

#[cfg(test)]
mod child_env_tests {
    use super::apply_child_env;
    use std::ffi::OsStr;
    use std::path::PathBuf;

    fn env_of(cmd: &std::process::Command, name: &str) -> Option<Option<String>> {
        cmd.get_envs()
            .find(|(key, _)| *key == OsStr::new(name))
            .map(|(_, value)| value.map(|v| v.to_string_lossy().into_owned()))
    }

    /// A store moved by the app lives only in this process's override. The
    /// child must be told, or it serves a different store than the app shows.
    #[test]
    fn the_store_root_reaches_the_child_as_turbospark_home() {
        let mut cmd = std::process::Command::new("turbospark-server");
        apply_child_env(&mut cmd, None, Some(PathBuf::from("/Volumes/Models/ts")));
        assert_eq!(
            env_of(&cmd, "TURBOSPARK_HOME"),
            Some(Some("/Volumes/Models/ts".to_string()))
        );
        assert_eq!(env_of(&cmd, "TURBOSPARK_API_KEY"), None);
    }

    #[test]
    fn the_api_key_rides_env_and_no_root_sets_nothing() {
        let mut cmd = std::process::Command::new("turbospark-server");
        apply_child_env(&mut cmd, Some("sk-secret".to_string()), None);
        assert_eq!(
            env_of(&cmd, "TURBOSPARK_API_KEY"),
            Some(Some("sk-secret".to_string()))
        );
        assert_eq!(env_of(&cmd, "TURBOSPARK_HOME"), None);
    }
}

#[cfg(test)]
mod model_meta_tests {
    use super::{engine_version_from_meta, model_from_meta};
    use serde_json::json;

    #[test]
    fn engine_version_reads_the_stamp_and_treats_absence_as_unknown() {
        assert_eq!(
            engine_version_from_meta(&json!({"engineVersion": " 0.8.0 "})).as_deref(),
            Some("0.8.0")
        );
        // A meta file from a pre-stamp build, an empty stamp and a wrong-typed
        // stamp must all read as unknown rather than a version.
        assert_eq!(engine_version_from_meta(&json!({"args": []})), None);
        assert_eq!(
            engine_version_from_meta(&json!({"engineVersion": ""})),
            None
        );
        assert_eq!(engine_version_from_meta(&json!({"engineVersion": 8})), None);
    }

    #[test]
    fn reads_the_value_after_the_first_model_flag() {
        let meta =
            json!({"port": 8080, "args": ["--port", "8080", "--model", "gemma4", "--model", "x"]});
        assert_eq!(model_from_meta(&meta).as_deref(), Some("gemma4"));
    }

    #[test]
    fn a_daemon_without_a_model_reports_none() {
        assert_eq!(model_from_meta(&json!({"args": ["--port", "1"]})), None);
        assert_eq!(model_from_meta(&json!({"port": 1})), None);
        // A trailing flag with no value is not a model.
        assert_eq!(model_from_meta(&json!({"args": ["--model"]})), None);
    }
}
