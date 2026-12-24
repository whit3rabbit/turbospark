//! `ts_daemon_stop` and `ts_daemon_status_json` read a pid from
//! `<root>/run/server.pid`. A daemon that crashed, or a reboot, leaves that
//! file behind, and the OS later hands the pid to an unrelated process. A
//! liveness probe alone then reports that process as the daemon, and stop
//! sends it SIGTERM and SIGKILL. These tests point the pid file at real
//! child processes and check that only one whose executable is the server
//! binary is signalled. The last three start a stand-in server
//! through `ts_daemon_start`, and check that its exit is noticed and what is
//! recorded about it.
//!
//! The store root is process-wide (`ts_store_root_set`), so every test holds
//! one lock for its whole run.
#![cfg(unix)]

use std::ffi::{CStr, CString};
use std::fs;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::ptr;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use turbospark_ffi::{
    abi, ts_daemon_restart, ts_daemon_start, ts_daemon_status_json, ts_daemon_stop, ts_last_error,
    ts_store_root_set, ts_string_free,
};

static SERIAL: Mutex<()> = Mutex::new(());

struct Fixture {
    base: PathBuf,
    _serial: MutexGuard<'static, ()>,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let base = std::env::temp_dir().join(format!(
            "turbospark-ffi-daemon-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("home/run")).unwrap();
        let home = CString::new(base.join("home").to_str().unwrap()).unwrap();
        assert_eq!(unsafe { ts_store_root_set(home.as_ptr()) }, abi::TS_OK);
        Self {
            base,
            _serial: serial,
        }
    }

    fn pid_file(&self) -> PathBuf {
        self.base.join("home/run/server.pid")
    }

    fn write_pid(&self, child: &Child) {
        fs::write(self.pid_file(), format!("{}\n", child.id())).unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe { ts_store_root_set(ptr::null()) };
        let _ = fs::remove_dir_all(&self.base);
    }
}

/// Kills the child on drop so a failing assertion never leaks a sleeper.
struct Reaped(Child);

impl Drop for Reaped {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn_sleep(program: &std::path::Path) -> Reaped {
    Reaped(Command::new(program).arg("30").spawn().unwrap())
}

/// Waits up to `limit` for the child to exit, returning whether it did.
fn exited_within(child: &mut Child, limit: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if child.try_wait().unwrap().is_some() {
            return true;
        }
        thread::sleep(Duration::from_millis(50));
    }
    false
}

/// Makes `program` a copy of `/bin/sleep` that runs. macOS kills a copy of a
/// system binary at launch while it keeps Apple's signature, so it is signed
/// again, ad hoc. Run once here, which proves that and keeps the OS's check of
/// a new executable out of the start's short grace.
fn server_binary(program: &std::path::Path) {
    fs::copy("/bin/sleep", program).unwrap();
    if cfg!(target_os = "macos") {
        let signed = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(program)
            .output()
            .unwrap();
        assert!(signed.status.success(), "{signed:?}");
    }
    assert!(Command::new(program).arg("0").status().unwrap().success());
}

/// Puts a stand-in server first on `PATH`, where `ts_daemon_start` looks once
/// it finds none beside this test binary, and restores `PATH` when dropped. It
/// is `/bin/sleep` under the server's name: a number runs it, any other
/// argument makes it exit at once with an error.
struct FakeServer(Option<std::ffi::OsString>);

impl FakeServer {
    fn install(fixture: &Fixture) -> Self {
        let beside = std::env::current_exe().unwrap();
        assert!(
            !beside.with_file_name("turbospark-server").exists(),
            "this test would start the real server"
        );
        let bin = fixture.base.join("bin");
        fs::create_dir_all(&bin).unwrap();
        server_binary(&bin.join("turbospark-server"));
        let saved = std::env::var_os("PATH");
        std::env::set_var("PATH", &bin);
        Self(saved)
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        match self.0.take() {
            Some(path) => std::env::set_var("PATH", path),
            None => std::env::remove_var("PATH"),
        }
    }
}

fn start(args: &str) -> Result<(), String> {
    let args = CString::new(args).unwrap();
    if unsafe { ts_daemon_start(args.as_ptr()) } == abi::TS_OK {
        return Ok(());
    }
    Err(last_error())
}

fn last_error() -> String {
    let mut error = vec![0u8; 4096];
    let len = unsafe { ts_last_error(error.as_mut_ptr().cast(), error.len()) };
    error.truncate(len.min(4095));
    String::from_utf8_lossy(&error).into_owned()
}

fn status_running() -> bool {
    let mut out: *mut std::os::raw::c_char = ptr::null_mut();
    assert_eq!(unsafe { ts_daemon_status_json(&mut out) }, abi::TS_OK);
    let text = unsafe { CStr::from_ptr(out) }.to_str().unwrap().to_string();
    unsafe { ts_string_free(out) };
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json["running"].as_bool().unwrap()
}

/// A stale pid file naming an unrelated live process: stop must not signal
/// it, and status must not report it as the daemon.
#[test]
fn a_recycled_pid_is_not_signalled_by_stop() {
    let fixture = Fixture::new("recycled");
    let mut other = spawn_sleep(std::path::Path::new("/bin/sleep"));
    fixture.write_pid(&other.0);

    assert_eq!(unsafe { ts_daemon_stop() }, abi::TS_OK);
    assert!(
        !exited_within(&mut other.0, Duration::from_millis(500)),
        "ts_daemon_stop signalled a process that is not the server"
    );
    assert!(!fixture.pid_file().exists(), "stale pid file left behind");

    // Stop cleared the stale file; write it again for status.
    fixture.write_pid(&other.0);
    assert!(
        !status_running(),
        "an unrelated process reported as the daemon"
    );
    assert!(!fixture.pid_file().exists(), "stale pid file left behind");
}

/// The positive half: a process whose executable is named like the server
/// binary is still stopped, so the identity check does not disable stop.
#[test]
fn a_process_running_the_server_binary_is_stopped() {
    let fixture = Fixture::new("server");
    let fake = fixture.base.join("turbospark-server");
    server_binary(&fake);
    let mut server = spawn_sleep(&fake);
    fixture.write_pid(&server.0);

    assert!(status_running());
    assert!(
        server.0.try_wait().unwrap().is_none(),
        "it exited by itself"
    );
    assert_eq!(unsafe { ts_daemon_stop() }, abi::TS_OK);
    assert!(
        exited_within(&mut server.0, Duration::from_secs(5)),
        "the server process was not stopped"
    );
    assert!(!fixture.pid_file().exists());
}

/// An app update replaces or removes the binary under a running server. The
/// path lookup then fails, but it is still the server and must still stop.
#[test]
fn a_server_whose_binary_was_deleted_is_still_stopped() {
    let fixture = Fixture::new("deleted");
    let fake = fixture.base.join("turbospark-server");
    server_binary(&fake);
    let mut server = spawn_sleep(&fake);
    fixture.write_pid(&server.0);
    fs::remove_file(&fake).unwrap();

    assert!(status_running());
    assert_eq!(unsafe { ts_daemon_stop() }, abi::TS_OK, "{}", last_error());
    assert!(
        exited_within(&mut server.0, Duration::from_secs(5)),
        "the server process was not stopped"
    );
    assert!(!fixture.pid_file().exists());
}

/// The same lookup failure for another program: still unverified, so it is
/// not signalled, and a restart reports that instead of answering success
/// with nothing restarted.
#[test]
fn a_restart_that_cannot_stop_the_old_process_fails() {
    let fixture = Fixture::new("restart-refused");
    let other = fixture.base.join("some-other-tool");
    server_binary(&other);
    let mut other_process = spawn_sleep(&other);
    fixture.write_pid(&other_process.0);
    fs::remove_file(&other).unwrap();

    let code = unsafe { ts_daemon_restart(ptr::null()) };
    assert_eq!(code, abi::TS_ERR_OPEN, "the restart answered success");
    assert!(
        last_error().contains("could not be verified"),
        "{}",
        last_error()
    );
    assert!(
        !exited_within(&mut other_process.0, Duration::from_millis(500)),
        "a process that is not the server was signalled"
    );
    assert!(fixture.pid_file().exists());
}

/// A server that exits at startup (a taken port, a bad flag) is a child of
/// this process, so it is a zombie rather than gone. The start must fail, and
/// must not leave a status that says running.
#[test]
fn a_server_that_exits_at_startup_fails_the_start() {
    let fixture = Fixture::new("early-exit");
    let _server = FakeServer::install(&fixture);

    let error = start(r#"["--no-such-flag"]"#).expect_err("the server exited at once");

    assert!(error.contains("exited immediately"), "{error}");
    assert!(!status_running());
    assert!(!fixture.pid_file().exists(), "pid file of a dead server");
}

/// A server this process started and that crashes later reads as stopped, and
/// the next start replaces it instead of answering "already running".
#[test]
fn a_server_that_crashes_later_reads_as_stopped_and_can_be_started_again() {
    let fixture = Fixture::new("crash");
    let _server = FakeServer::install(&fixture);
    let pid = || -> String { fs::read_to_string(fixture.pid_file()).unwrap() };

    start(r#"["30"]"#).unwrap();
    assert!(status_running());
    let first = pid();
    // The pid file was just written by the start above, for a child of ours.
    let killed = Command::new("/bin/kill")
        .args(["-9", first.trim()])
        .status()
        .unwrap();
    assert!(killed.success());
    let deadline = Instant::now() + Duration::from_secs(5);
    while status_running() {
        assert!(
            Instant::now() < deadline,
            "a crashed server still reads as running"
        );
        thread::sleep(Duration::from_millis(20));
    }

    start(r#"["30"]"#).unwrap();
    assert!(status_running());
    assert_ne!(pid(), first, "the start did not launch a new server");
    // Leaves nothing running, and proves stop still works on a child of ours.
    assert_eq!(unsafe { ts_daemon_stop() }, abi::TS_OK);
    assert!(!status_running());
}

/// `turbospark restart` with no options reuses this record. Without
/// `hadApiKey` it cannot tell whether it would drop a key and refuses, and
/// without `cwd` a relative path in the arguments changes meaning. The key
/// itself is never written down.
#[test]
fn a_started_server_records_what_a_bare_restart_needs() {
    let fixture = Fixture::new("record");
    let _server = FakeServer::install(&fixture);
    let saved = std::env::var_os("TURBOSPARK_API_KEY");

    for (environment, args, had_key) in [
        (None, r#"["30"]"#, false),
        (None, r#"["30", "--api-key", "sk-secret"]"#, true),
        (Some("sk-secret"), r#"["30"]"#, true),
        // An empty key is no key to the server, and hides the inherited one.
        (Some("sk-secret"), r#"["30", "--api-key", ""]"#, false),
    ] {
        match environment {
            Some(key) => std::env::set_var("TURBOSPARK_API_KEY", key),
            None => std::env::remove_var("TURBOSPARK_API_KEY"),
        }
        start(args).unwrap();
        let text = fs::read_to_string(fixture.base.join("home/run/server.meta")).unwrap();
        assert_eq!(unsafe { ts_daemon_stop() }, abi::TS_OK);

        let meta: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(meta["hadApiKey"], had_key, "{environment:?} {args}");
        assert_eq!(
            meta["cwd"].as_str().map(PathBuf::from),
            std::env::current_dir().ok()
        );
        assert_eq!(meta["args"], serde_json::json!(["30"]));
        assert!(!text.contains("sk-secret"), "{text}");
    }

    match saved {
        Some(key) => std::env::set_var("TURBOSPARK_API_KEY", key),
        None => std::env::remove_var("TURBOSPARK_API_KEY"),
    }
}
