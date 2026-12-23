//! Background server daemon management: start, stop, restart, and status.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;

use crate::pid_identity::{pid_identity, PidIdentity, SERVER_BINARY_NAME};

const API_KEY_ENV: &str = "TURBOSPARK_API_KEY";

/// Locate the `turbospark-server` binary: adjacent to the current executable first,
/// then falling back to PATH.
pub fn find_server_binary() -> PathBuf {
    if let Ok(mut exe) = std::env::current_exe() {
        exe.pop();
        let candidate = exe.join("turbospark-server");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("turbospark-server")
}

fn root_dir() -> PathBuf {
    catalog::default_root().unwrap_or_else(|| PathBuf::from(".turbospark"))
}

/// `start` and `stop` act on the pid file (spawn or signal), so they refuse
/// the CWD-relative fallback: with no TURBOSPARK_HOME or HOME, a
/// `.turbospark/run/server.pid` planted in the working directory would
/// otherwise choose which process gets signalled.
fn require_root() -> Result<(), String> {
    catalog::default_root().map(|_| ()).ok_or_else(|| {
        "neither TURBOSPARK_HOME nor HOME is set; set one to manage the server".to_string()
    })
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

fn daemon_lock_path() -> PathBuf {
    run_dir().join("daemon.lock")
}

/// Acquires an exclusive OS-level lock over the daemon's run directory,
/// blocking until any other `start`/`stop` holding it releases. Held for
/// the whole check-then-spawn-then-write sequence, which closes the race
/// where two near-simultaneous `start` calls both observe "not running"
/// and both spawn a server: the second call blocks here, and once it gets
/// the lock, `get_running_pid()` sees the first call's now-running PID and
/// does nothing. Released automatically when the returned file is
/// dropped -- `flock` is tied to the open file description, not the path,
/// so closing the handle is enough.
///
/// # Safety
/// `libc::flock` is safe to call with a valid, open file descriptor.
#[cfg(unix)]
fn acquire_daemon_lock() -> Result<fs::File, String> {
    let path = daemon_lock_path();
    let file = private_open_options()
        .open(&path)
        .map_err(|e| format!("opening daemon lock {}: {e}", path.display()))?;
    let rc = unsafe {
        use std::os::unix::io::AsRawFd;
        libc::flock(file.as_raw_fd(), libc::LOCK_EX)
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

fn meta_file() -> PathBuf {
    run_dir().join("server.meta")
}

pub fn log_file() -> PathBuf {
    logs_dir().join("server.log")
}

/// Check if a process with the given PID is alive.
#[cfg(unix)]
pub fn is_pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    unsafe { libc::kill(pid, 0) == 0 }
}

#[cfg(not(unix))]
pub fn is_pid_alive(_pid: i32) -> bool {
    false
}

/// Read the pid file at `path` and report the pid only if that process is
/// alive and is not known to be something else than the server. Never touches
/// the filesystem beyond the read, so read-only commands (`status`, `ps`) can
/// use it without changing state.
fn live_pid_at(path: &Path, identity: impl Fn(i32) -> PidIdentity) -> Option<i32> {
    let text = fs::read_to_string(path).ok()?;
    let pid = text.trim().parse::<i32>().ok()?;
    (is_pid_alive(pid) && identity(pid) != PidIdentity::Other).then_some(pid)
}

/// The running daemon's pid, or `None`, WITHOUT cleaning up a stale pid file.
/// Use this from read-only commands.
pub fn live_pid() -> Option<i32> {
    live_pid_at(&pid_file(), pid_identity)
}

/// Read the PID file, verifying whether the recorded process is alive. A dead
/// or reused pid deletes the pid and meta files, so only mutating paths (`start`,
/// `stop`, the launcher) call this; read-only paths use [`live_pid`].
pub fn get_running_pid() -> Option<i32> {
    let pid = live_pid();
    if pid.is_none() && pid_file().exists() {
        let _ = fs::remove_file(pid_file());
        let _ = fs::remove_file(meta_file());
    }
    pid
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

/// The value following `name` in an argument list, e.g. the install after
/// `--model`. First occurrence wins.
fn flag_value(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            if let Some(value) = args.get(i + 1) {
                return Some(value.clone());
            }
        }
        i += 1;
    }
    None
}

/// A running daemon's own record of itself, read from `run/server.meta`
/// with the pid verified live.
pub struct RunningServer {
    pub port: u16,
    /// The `--model` argument the daemon was started with, as passed (an
    /// alias or a path, not resolved). `None` for the scripted-tokenizer mode.
    pub model: Option<String>,
}

/// The running daemon, or `None` when no pid file survives liveness. Read-only:
/// a stale pid file is left for `start`/`stop` to clean up, so `status` and
/// `ps` do not change state.
pub fn running_server() -> Option<RunningServer> {
    live_pid()?;
    let text = fs::read_to_string(meta_file()).ok()?;
    let value = serde_json::from_str::<serde_json::Value>(&text).ok()?;
    let port = value["port"].as_u64()? as u16;
    let args = value["args"]
        .as_array()?
        .iter()
        .filter_map(|a| a.as_str().map(str::to_string))
        .collect::<Vec<String>>();
    let model = flag_value(&args, "--model");
    Some(RunningServer { port, model })
}

/// The last lines of the server log, for an error message that names what
/// went wrong rather than a file to go read.
pub fn log_tail() -> String {
    fs::read_to_string(log_file())
        .unwrap_or_default()
        .lines()
        .rev()
        .take(10)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

fn server_args_and_api_key(args: &[String]) -> (Vec<String>, Option<String>) {
    let mut server_args = Vec::with_capacity(args.len());
    let mut api_key = None;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--api-key" && args.get(index + 1).is_some_and(|value| !value.is_empty())
        {
            api_key = Some(args[index + 1].clone());
            index += 2;
        } else {
            server_args.push(args[index].clone());
            index += 1;
        }
    }
    (server_args, api_key)
}

#[cfg(unix)]
fn private_open_options() -> OpenOptions {
    use std::os::unix::fs::OpenOptionsExt;

    let mut options = OpenOptions::new();
    options.create(true).truncate(true).write(true).mode(0o600);
    options
}

#[cfg(not(unix))]
fn private_open_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.create(true).truncate(true).write(true);
    options
}

/// Open the server log for append, owner-only (the log can carry prompts and
/// request detail). The mode applies at creation and a file left by an older
/// build with default permissions is tightened.
fn open_private_log(path: &Path) -> Result<fs::File, std::io::Error> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

fn write_private_file(path: PathBuf, contents: &[u8]) -> Result<(), std::io::Error> {
    use std::io::Write;

    let mut file = private_open_options().open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(contents)
}

fn create_private_run_dir(path: &Path) -> Result<(), std::io::Error> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Whether the server just spawned is still running after its startup grace.
///
/// `child.wait()` runs on its own thread for the child's whole life. An
/// exited child stays a zombie until its parent waits for it, and a zombie
/// answers `kill(pid, 0)` as alive, so without the wait a server that
/// failed at startup is reported as started, and an agent launch then waits
/// out its whole health timeout for it.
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

/// Whether the environment, which the server inherits, carries a key.
fn api_key_in_environment() -> bool {
    std::env::var_os(API_KEY_ENV).is_some_and(|key| !key.is_empty())
}

/// Start the server as a background daemon. Returns the pid of the server,
/// or of the one that is already running.
pub fn start(args: &[String]) -> Result<i32, String> {
    start_in(args, None)
}

/// [`start`], with `dir` as the server's working directory.
fn start_in(args: &[String], dir: Option<PathBuf>) -> Result<i32, String> {
    require_root()?;
    let run = run_dir();
    create_private_run_dir(&run)
        .map_err(|e| format!("creating run directory {}: {e}", run.display()))?;
    // Held across the whole check-then-spawn-then-write sequence below; see
    // `acquire_daemon_lock`'s own doc for the race this closes.
    let _lock = acquire_daemon_lock()?;

    if let Some(pid) = get_running_pid() {
        crate::ui::note(&format!("the server is already running (pid {pid})"));
        return Ok(pid);
    }

    let logs = logs_dir();
    fs::create_dir_all(&logs)
        .map_err(|e| format!("creating logs directory {}: {e}", logs.display()))?;

    let log_path = log_file();
    let log_handle = open_private_log(&log_path)
        .map_err(|e| format!("opening log file {}: {e}", log_path.display()))?;

    let server_bin = find_server_binary();
    let port = extract_port(args);
    let (server_args, api_key) = server_args_and_api_key(args);

    let mut cmd = Command::new(&server_bin);
    cmd.args(&server_args);
    if let Some(dir) = &dir {
        cmd.current_dir(dir);
    }
    let had_api_key = api_key.is_some() || api_key_in_environment();
    if let Some(api_key) = api_key {
        cmd.env(API_KEY_ENV, api_key);
    }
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
    write_private_file(pid_file(), format!("{pid}\n").as_bytes())
        .map_err(|e| format!("writing pid file: {e}"))?;

    let meta = serde_json::json!({
        "pid": pid,
        "port": port,
        "args": server_args,
        // For `restart`. The key itself is never written down.
        "hadApiKey": had_api_key,
        "cwd": dir.or_else(|| std::env::current_dir().ok()),
    });
    let _ = write_private_file(meta_file(), meta.to_string().as_bytes());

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

    // On stderr: `turbospark start` prints the status card on stdout next,
    // and an agent launch wants its own stdout clean.
    crate::ui::ok(&format!(
        "server started in the background on port {port} (pid {pid})"
    ));
    Ok(pid)
}

/// Stop the background daemon if running.
pub fn stop() -> Result<(), String> {
    require_root()?;
    let run = run_dir();
    create_private_run_dir(&run)
        .map_err(|e| format!("creating run directory {}: {e}", run.display()))?;
    // Same lock `start` holds, so a stop cannot land between a concurrent
    // start's own check and its pid-file write.
    let _lock = acquire_daemon_lock()?;

    let pid = match get_running_pid() {
        Some(p) => p,
        None => {
            crate::ui::note("the server is not running");
            return Ok(());
        }
    };

    // Only a process known to be the server is signalled. The files stay, so
    // the user can still find it.
    if pid_identity(pid) != PidIdentity::Server {
        return Err(format!(
            "process {pid}, recorded in {}, could not be verified as {SERVER_BINARY_NAME}; \
             not stopping it",
            pid_file().display()
        ));
    }

    #[cfg(unix)]
    {
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        for _ in 0..30 {
            thread::sleep(Duration::from_millis(100));
            if !is_pid_alive(pid) {
                break;
            }
        }
        // Asked again: the server can have ended and its pid been reused.
        if is_pid_alive(pid) && pid_identity(pid) == PidIdentity::Server {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }

    let _ = fs::remove_file(pid_file());
    let _ = fs::remove_file(meta_file());
    crate::ui::ok(&format!("server stopped (pid {pid})"));
    Ok(())
}

/// What a restart starts: the arguments, and the directory they are relative
/// to when they are the old server's.
#[derive(Debug, PartialEq)]
struct RestartPlan {
    args: Vec<String>,
    dir: Option<PathBuf>,
    /// The old server had a key and the new one will not.
    drops_api_key: bool,
}

/// Plans a restart from the caller's arguments and the old server's record.
/// Options given replace the old ones; `--api-key` alone only adds the key,
/// which the record does not hold. An error means nothing should be stopped.
fn restart_plan(
    given: &[String],
    meta: Option<&serde_json::Value>,
    key_in_environment: bool,
) -> Result<RestartPlan, String> {
    let (options, key) = server_args_and_api_key(given);
    let has_key = key.is_some() || key_in_environment;
    let had_key = meta.and_then(|m| m["hadApiKey"].as_bool());
    if !options.is_empty() {
        return Ok(RestartPlan {
            args: given.to_vec(),
            dir: None,
            drops_api_key: had_key == Some(true) && !has_key,
        });
    }
    let mut args: Vec<String> = meta
        .and_then(|m| m["args"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|a| a.as_str().map(str::to_string))
        .collect();
    if args.is_empty() {
        return Err(
            "there is nothing to restart: no options were given and no earlier server is \
             recorded. Give them, for example `turbospark restart --model NAME`"
                .to_string(),
        );
    }
    let fix = format!(
        "Give it again (`turbospark restart --api-key KEY`, or in {API_KEY_ENV}), or restart \
         with all the options for a server without one"
    );
    match had_key {
        _ if has_key => {}
        Some(false) => {}
        Some(true) => {
            return Err(format!(
                "the server uses an API key, which is not recorded. {fix}"
            ))
        }
        None => {
            return Err(format!(
                "the server's record does not say whether it uses an API key. {fix}"
            ))
        }
    }
    args.extend_from_slice(given);
    Ok(RestartPlan {
        args,
        dir: meta
            .and_then(|m| m["cwd"].as_str())
            .map(PathBuf::from)
            .filter(|dir| dir.is_dir()),
        drops_api_key: false,
    })
}

/// Restart the background daemon, with its old arguments when none are given.
pub fn restart(args: &[String]) -> Result<(), String> {
    require_root()?;
    // Read and judged first: `stop` deletes the record.
    let meta = fs::read_to_string(meta_file())
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let plan = restart_plan(args, meta.as_ref(), api_key_in_environment())?;
    if plan.drops_api_key {
        crate::ui::note("the previous server used an API key; this one will not");
    }
    stop()?;
    thread::sleep(Duration::from_millis(200));
    start_in(&plan.args, plan.dir).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_keys_leave_server_arguments_and_last_value_moves_to_environment() {
        let args = [
            "--model",
            "gemma4",
            "--api-key",
            "first-secret",
            "--port",
            "9000",
            "--api-key",
            "final-secret",
        ]
        .map(String::from);

        let (server_args, api_key) = server_args_and_api_key(&args);

        assert_eq!(
            server_args,
            ["--model", "gemma4", "--port", "9000"].map(String::from)
        );
        assert_eq!(api_key.as_deref(), Some("final-secret"));
    }

    #[test]
    fn invalid_api_key_arguments_remain_for_server_validation() {
        for args in [
            vec![
                "--model".to_string(),
                "gemma4".to_string(),
                "--api-key".to_string(),
            ],
            vec![
                "--model".to_string(),
                "gemma4".to_string(),
                "--api-key".to_string(),
                String::new(),
            ],
        ] {
            let (server_args, api_key) = server_args_and_api_key(&args);
            assert_eq!(server_args, args);
            assert_eq!(api_key, None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_state_files_ignore_a_permissive_umask() {
        use std::os::unix::fs::PermissionsExt;

        let path = std::env::temp_dir().join(format!(
            "turbospark-private-state-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = fs::remove_file(&path);
        write_private_file(path.clone(), b"secret").unwrap();

        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn server_log_is_owner_only_even_when_it_already_exists() {
        use std::os::unix::fs::PermissionsExt;

        let path = std::env::temp_dir().join(format!(
            "turbospark-private-log-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = fs::remove_file(&path);
        fs::write(&path, b"old\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        drop(open_private_log(&path).unwrap());
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&path), 0o600);
        fs::remove_file(&path).unwrap();

        // Fresh creation gets 0600 whatever the umask says.
        drop(open_private_log(&path).unwrap());
        assert_eq!(mode(&path), 0o600);
        fs::remove_file(path).unwrap();
    }

    /// A child of this process that exits is a zombie, which `kill(pid, 0)`
    /// calls alive, so only waiting for it tells a failed start from a running
    /// one, at startup and later.
    #[cfg(unix)]
    #[test]
    fn a_child_that_exits_is_not_reported_as_running() {
        let failed = Command::new("false").spawn().unwrap();
        assert!(!survives_startup(failed), "a failed start read as running");

        let server = Command::new("sleep").arg("30").spawn().unwrap();
        let pid = server.id() as i32;
        assert!(survives_startup(server));
        assert!(is_pid_alive(pid));
        // Not reaped yet, so this pid is still the child spawned above.
        unsafe { libc::kill(pid, libc::SIGKILL) };
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while is_pid_alive(pid) {
            assert!(
                std::time::Instant::now() < deadline,
                "a crashed server still reads as running"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    #[cfg(unix)]
    #[test]
    fn live_pid_lookup_leaves_a_stale_pid_file_alone() {
        let path = std::env::temp_dir().join(format!(
            "turbospark-stale-pid-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let dead = child.id() as i32;
        child.wait().unwrap();
        fs::write(&path, format!("{dead}\n")).unwrap();

        let as_server = |_| PidIdentity::Server;
        assert_eq!(live_pid_at(&path, as_server), None);
        assert!(path.exists(), "a read-only lookup must not delete state");

        let own = std::process::id() as i32;
        fs::write(&path, format!("{own}\n")).unwrap();
        assert_eq!(live_pid_at(&path, as_server), Some(own));
        // Not proof that it is gone, so it still counts.
        assert_eq!(live_pid_at(&path, |_| PidIdentity::Unknown), Some(own));
        // This test process is alive, and is not the server.
        assert_eq!(live_pid_at(&path, pid_identity), None);
        assert!(path.exists(), "a read-only lookup must not delete state");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_restart_reuses_the_record_only_when_no_options_are_given() {
        let words = |text: &str| -> Vec<String> { text.split(' ').map(String::from).collect() };
        let meta = |key: serde_json::Value| {
            serde_json::json!({
                "args": ["--model", "m", "--port", "9000"], "hadApiKey": key, "cwd": "/",
            })
        };
        let (keyless, keyed, unsaid) = (
            meta(false.into()),
            meta(true.into()),
            meta(serde_json::Value::Null),
        );
        let old = "--model m --port 9000";

        let plan = restart_plan(&[], Some(&keyless), false).unwrap();
        assert_eq!(plan.args, words(old));
        assert_eq!(plan.dir, Some(PathBuf::from("/")));
        assert!(!plan.drops_api_key);

        // Options win, relative to where they were typed.
        let given = words("--model other");
        for (record, drops) in [(None, false), (Some(&keyless), false), (Some(&keyed), true)] {
            let plan = restart_plan(&given, record, false).unwrap();
            assert_eq!((plan.args, plan.dir), (given.clone(), None));
            assert_eq!(plan.drops_api_key, drops);
        }

        for record in [&keyed, &unsaid] {
            assert!(restart_plan(&[], Some(record), false).is_err());
            assert_eq!(
                restart_plan(&[], Some(record), true).unwrap().args,
                words(old)
            );
            let key = words("--api-key k");
            let plan = restart_plan(&key, Some(record), false).unwrap();
            assert_eq!(plan.args, words("--model m --port 9000 --api-key k"));
        }

        let empty = serde_json::json!({"args": [], "hadApiKey": false});
        for record in [None, Some(&empty)] {
            assert!(restart_plan(&[], record, false).is_err());
            assert!(restart_plan(&words("--api-key k"), record, false).is_err());
        }
    }
}
