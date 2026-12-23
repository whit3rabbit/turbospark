//! The directory a streamed install is built in, and the cleanup of the ones
//! an interrupted install left behind.
//!
//! One install attempt owns one hidden sibling of its destination:
//!
//! ```text
//! .<name>.staging.<pid>.<n>/
//!   lock       held with an exclusive file lock for the whole attempt
//!   install/   the new install, renamed to the destination when complete
//!   previous/  the install being replaced, set aside during that rename
//! ```
//!
//! Ctrl-C and an app quit end the process without running any cleanup, so
//! the next install of the same name removes what is left. That deletes
//! gigabytes on the evidence of a directory name, hence the lock: the kernel
//! drops it when its holder dies and never before, for another process and
//! for another thread of this one alike. The pid in the name only keeps
//! names apart. It is never read as evidence, because pids are reused and
//! mean nothing on a drive last used by another Mac.
//!
//! The nesting is what tells a superseded copy from the only good one.
//! `install` leaves the directory only by becoming the destination, so
//! `previous` without `install` was replaced, and `previous` beside `install`
//! was not.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::WriterError;

const LOCK: &str = "lock";
const INSTALL: &str = "install";
const PREVIOUS: &str = "previous";

/// Written into `lock` once the lock is held. Versions before this one left
/// directories of the same name with no such file, and nothing in those says
/// whether their writer is alive, so they are never swept.
const MARKER: &[u8] = b"turbospark staged install v1\n";

static NEXT: AtomicU64 = AtomicU64::new(0);

/// One install attempt. Dropping it removes the directory, on an error, on a
/// panic, and after [`Self::publish`] alike.
pub(super) struct StagedInstall {
    root: PathBuf,
    /// Held for its lock, which must outlive every change below `root`.
    /// `None` on a filesystem without file locks: the install still runs,
    /// and if it is interrupted its directory is left for the user.
    _lock: Option<File>,
}

impl StagedInstall {
    pub(super) fn begin(dir: &Path) -> Result<Self, WriterError> {
        let parent = parent_of(dir);
        let name = install_name(dir);
        let root = loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(
                ".{}.staging.{}.{n}",
                name.unwrap_or("install"),
                std::process::id()
            ));
            match fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(io_error(&candidate, error)),
            }
        };
        let staged = Self {
            // A name that is not UTF-8 stages under the stand-in `install`,
            // which is also a name a real model could have. Unmarked, so that
            // model's next install does not take this directory for its own.
            _lock: name.and_then(|_| mark(&root)),
            root,
        };
        let install = staged.path();
        fs::create_dir(&install).map_err(|error| io_error(&install, error))?;
        Ok(staged)
    }

    /// Where the new install is written.
    pub(super) fn path(&self) -> PathBuf {
        self.root.join(INSTALL)
    }

    /// Renames the finished install to `dir`, replacing what is there.
    pub(super) fn publish(self, dir: &Path) -> Result<(), WriterError> {
        let previous = self.root.join(PREVIOUS);
        let replacing = dir.exists();
        if replacing {
            fs::rename(dir, &previous).map_err(|error| io_error(dir, error))?;
        }
        if let Err(error) = fs::rename(self.path(), dir) {
            if replacing {
                // If this fails too, `previous` stays beside `install`, which
                // `Drop` keeps and the next install of this name restores.
                let _ = fs::rename(&previous, dir);
            }
            return Err(io_error(dir, error));
        }
        Ok(())
    }
}

impl Drop for StagedInstall {
    fn drop(&mut self) {
        if let Some(contents) = Contents::read(&self.root) {
            if !(contents.install && contents.previous) {
                let _ = remove(&self.root);
            }
        }
    }
}

/// Removes what interrupted installs of exactly this destination left beside
/// it, and puts back an install that was set aside and never replaced.
///
/// Called only when an install of `dir` starts. Best effort: anything not
/// proven to be an abandoned attempt of this writer stays, and no failure
/// here stops the install that is starting.
pub(super) fn recover_abandoned(dir: &Path, mut progress: impl FnMut(&str)) {
    let Some(name) = install_name(dir) else {
        return;
    };
    let Ok(entries) = fs::read_dir(parent_of(dir)) else {
        return;
    };
    let candidates: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|found| is_staging_name(found, name))
        })
        .map(|entry| entry.path())
        .collect();
    for root in candidates {
        // Held until this iteration ends, so a second sweep of the same
        // directory cannot run beside this one.
        let Some(_lock) = lock_abandoned(&root) else {
            continue;
        };
        let Some(contents) = Contents::read(&root) else {
            continue;
        };
        if contents.previous {
            let destination = fs::symlink_metadata(dir).map_err(|error| error.kind());
            match (contents.install, destination) {
                // Replaced: `install` is gone because it became `dir`.
                (false, Ok(_)) => {}
                // Stopped between the two renames of `publish`.
                (true, Err(ErrorKind::NotFound)) => {
                    if fs::rename(root.join(PREVIOUS), dir).is_err() {
                        continue;
                    }
                    progress("restored the install an interrupted replacement had set aside");
                }
                // Either the destination was made again after such a stop, so
                // `previous` may be the only good copy, or `previous` was
                // superseded, maybe partly deleted, and its successor is gone.
                _ => continue,
            }
        }
        progress(&match remove(&root) {
            Ok(()) => format!("removed {}, left by an interrupted install", root.display()),
            Err(error) => format!(
                "could not remove {}, left by an interrupted install: {error}",
                root.display()
            ),
        });
    }
}

fn parent_of(dir: &Path) -> &Path {
    match dir.parent() {
        // `read_dir("")` fails, although joining onto it works.
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn install_name(dir: &Path) -> Option<&str> {
    dir.file_name().and_then(|name| name.to_str())
}

/// Whether `found` is exactly `.<name>.staging.<pid>.<n>`. A prefix test
/// would let the model `a` claim the directories of a model `a.staging.1`.
fn is_staging_name(found: &str, name: &str) -> bool {
    let number = |part: &str| part.parse::<u64>().is_ok_and(|n| n.to_string() == part);
    found
        .strip_prefix('.')
        .and_then(|rest| rest.strip_prefix(name))
        .and_then(|rest| rest.strip_prefix(".staging."))
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(pid, n)| number(pid) && number(n))
}

/// Creates, locks and only then marks `lock`. A sweep that gets in between
/// finds no marker and leaves the directory alone.
fn mark(root: &Path) -> Option<File> {
    let path = root.join(LOCK);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .ok()?;
    if !lock_excludes_others(&file, &path) {
        let _ = fs::remove_file(&path);
        return None;
    }
    // From here the lock is kept whatever fails: letting go of it under a
    // marker that did reach the disk would offer a live install for removal.
    // A marker that is cut short matches nothing.
    let _ = file.write_all(MARKER).and_then(|()| file.sync_all());
    Some(file)
}

/// Locks `file` and checks that a second handle is refused. A filesystem that
/// accepts a lock and ignores it would make a live install look abandoned.
fn lock_excludes_others(file: &File, path: &Path) -> bool {
    // Blocking: only a sweep reading the still empty marker can hold it, and
    // that sweep lets go at once.
    let locked = loop {
        match file.lock() {
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            result => break result.is_ok(),
        }
    };
    locked
        && OpenOptions::new()
            .write(true)
            .open(path)
            .is_ok_and(|second| matches!(second.try_lock(), Err(TryLockError::WouldBlock)))
}

/// The lock of `root`, if `root` is a real directory this writer marked and
/// no process holds it. Every doubt (a link, a missing or foreign marker, a
/// held lock, a permission or lock error) answers `None`.
#[cfg(unix)]
fn lock_abandoned(root: &Path) -> Option<File> {
    use std::io::Read as _;
    use std::os::unix::fs::MetadataExt as _;

    let path = root.join(LOCK);
    if !fs::symlink_metadata(root).ok()?.is_dir() || !fs::symlink_metadata(&path).ok()?.is_file() {
        return None;
    }
    let mut file = OpenOptions::new().read(true).write(true).open(&path).ok()?;
    file.try_lock().ok()?;
    // Between the open and the lock another sweep can have removed this
    // directory, and a live install can have taken its name. The lock is
    // then on a deleted file and says nothing about the path.
    let held = file.metadata().ok()?;
    let found = fs::symlink_metadata(&path).ok()?;
    if (held.dev(), held.ino()) != (found.dev(), found.ino()) {
        return None;
    }
    let mut marker = Vec::new();
    (&mut file)
        .take(MARKER.len() as u64 + 1)
        .read_to_end(&mut marker)
        .ok()?;
    (marker == MARKER).then_some(file)
}

/// Without a file identity to compare, the check above cannot be made.
#[cfg(not(unix))]
fn lock_abandoned(_root: &Path) -> Option<File> {
    None
}

struct Contents {
    install: bool,
    previous: bool,
}

impl Contents {
    /// `None` if `root` cannot be read or holds anything this writer did not
    /// put there.
    fn read(root: &Path) -> Option<Self> {
        let mut contents = Self {
            install: false,
            previous: false,
        };
        for entry in fs::read_dir(root).ok()? {
            match entry.ok()?.file_name().to_str()? {
                LOCK => {}
                INSTALL => contents.install = true,
                PREVIOUS => contents.previous = true,
                name if is_system_file(name) => {}
                _ => return None,
            }
        }
        Some(contents)
    }
}

/// What macOS adds by itself: `._<name>` holds the extended attributes of
/// `<name>` on a drive that cannot store them, such as exFAT.
fn is_system_file(name: &str) -> bool {
    name == ".DS_Store"
        || name
            .strip_prefix("._")
            .is_some_and(|of| [LOCK, INSTALL, PREVIOUS].contains(&of))
}

/// Deletes a staging directory, `lock` last. A removal that is cut short
/// then still leaves a marked directory for the next sweep.
fn remove(root: &Path) -> std::io::Result<()> {
    remove_entry(&root.join(INSTALL))?;
    remove_entry(&root.join(PREVIOUS))?;
    for entry in fs::read_dir(root)?.flatten() {
        if entry.file_name().to_str().is_some_and(is_system_file) {
            // The system can delete these itself along with their owner.
            let _ = fs::remove_file(entry.path());
        }
    }
    remove_entry(&root.join(LOCK))?;
    // Not recursive: a file that is not ours keeps the directory.
    fs::remove_dir(root)
}

/// Removes one entry without following it: a replaced install can be a link
/// to a directory somewhere else.
fn remove_entry(path: &Path) -> std::io::Result<()> {
    let result = match fs::symlink_metadata(path) {
        Ok(found) if found.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(error) => Err(error),
    };
    match result {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

fn io_error(path: &Path, error: std::io::Error) -> WriterError {
    WriterError::Io {
        path: path.display().to_string(),
        detail: error.to_string(),
    }
}

#[cfg(all(test, unix))]
#[path = "staging_tests.rs"]
mod tests;
