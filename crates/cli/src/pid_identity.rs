//! Whether a pid from the daemon's files is still the server.
//!
//! A pid file outlives a crash or a reboot, and the OS then hands the pid to
//! some other process. That it is alive says nothing about what it is, so
//! whoever reports or signals it also asks what it is running. The C ABI has
//! the same check (`crates/ffi/src/api/daemon.rs`).

#[cfg(unix)]
use std::path::PathBuf;

/// The file name the server is started from on every install path: the app
/// bundle, its Homebrew symlink and a cargo build.
pub const SERVER_BINARY_NAME: &str = "turbospark-server";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidIdentity {
    Server,
    Other,
    /// Not readable (a process that ended but was not waited for, or a
    /// platform without a lookup). Not proof either way.
    Unknown,
}

#[cfg(unix)]
pub fn pid_identity(pid: i32) -> PidIdentity {
    let name = match pid_executable(pid) {
        Some(exe) => exe.file_name().map(|n| n.to_string_lossy().into_owned()),
        None => pid_name(pid),
    };
    match name.as_deref() {
        None | Some("") => PidIdentity::Unknown,
        // Linux marks an executable that was deleted, or replaced by an
        // update, while it runs.
        Some(n) if n.strip_suffix(" (deleted)").unwrap_or(n) == SERVER_BINARY_NAME => {
            PidIdentity::Server
        }
        Some(_) => PidIdentity::Other,
    }
}

#[cfg(not(unix))]
pub fn pid_identity(_pid: i32) -> PidIdentity {
    PidIdentity::Unknown
}

#[cfg(target_os = "macos")]
fn pid_executable(pid: i32) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the pointer and size describe `buf`.
    let len = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if len <= 0 {
        return None;
    }
    buf.truncate(len as usize);
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(&buf)))
}

/// The name the kernel keeps for the process. macOS has no path for a process
/// whose executable was deleted, as an update does to a running server.
#[cfg(target_os = "macos")]
fn pid_name(pid: i32) -> Option<String> {
    let mut buf = [0u8; 256];
    // SAFETY: the pointer and size describe `buf`.
    let len = unsafe { libc::proc_name(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    let name = buf.get(..usize::try_from(len).ok()?)?;
    Some(String::from_utf8_lossy(name).into_owned())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pid_executable(pid: i32) -> Option<PathBuf> {
    std::fs::read_link(format!("/proc/{pid}/exe")).ok()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pid_name(_pid: i32) -> Option<String> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn this_process_is_not_the_server() {
        assert_eq!(pid_identity(std::process::id() as i32), PidIdentity::Other);
    }

    /// Ended but not waited for: it still has a pid and no executable.
    #[test]
    fn a_zombie_is_unknown() {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id() as i32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while pid_identity(pid) != PidIdentity::Unknown {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        child.wait().unwrap();
    }
}
