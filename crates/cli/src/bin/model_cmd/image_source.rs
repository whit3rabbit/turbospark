//! Materialize the small Diffusers source tree needed by the image packer.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use catalog::{Client, RepoRef};

/// Download a pinned image repository into the source tree `destination`,
/// which [`claim`] made or found. Ranges an earlier attempt completed are
/// verified and reused.
///
/// File selection, ranged resumable downloads, and per-family normalization
/// live in `catalog::materialize_image_source`, the same function the app's
/// install path uses. This used to be a second copy of the selection rules,
/// which silently lagged the catalog: it had no `processor/` layout rule, so
/// every Qwen-Image row failed to pack from the CLI, and it dropped the
/// license files a Qwen install must keep.
pub(super) fn materialize(
    client: &Client,
    repo: &RepoRef,
    destination: &Path,
) -> Result<u64, String> {
    catalog::materialize_image_source(client, repo, destination, None, |_| {}, Arc::new(|_, _| {}))
}

/// Takes the staging folder `source` for one pull, until the returned handle
/// drops. With `resume` a folder an earlier attempt left is kept, for its
/// range cache. Without it, for a library's staging folder, whatever sits at
/// that name is removed without being followed: a drive is untrusted, and a
/// link planted there would send the download elsewhere.
pub(super) fn claim(source: &Path, resume: bool) -> Result<File, String> {
    let fail = |action: &str, error: std::io::Error| {
        format!("{action} image source folder {}: {error}", source.display())
    };
    match std::fs::symlink_metadata(source) {
        Ok(found) if found.is_dir() => {
            let held = lock(source)?;
            if resume {
                return Ok(held);
            }
            std::fs::remove_dir_all(source).map_err(|e| fail("clearing", e))?;
        }
        Ok(_) if resume => {
            return Err(format!(
                "{} is in the way of the image source folder; remove it first",
                source.display()
            ))
        }
        Ok(_) => std::fs::remove_file(source).map_err(|e| fail("clearing", e))?,
        Err(_) => {}
    }
    // Fails when something is still at the name, so nothing is written
    // through it.
    std::fs::create_dir(source).map_err(|e| fail("creating", e))?;
    lock(source)
}

/// Locks the folder itself, so no lock file is left behind.
fn lock(source: &Path) -> Result<File, String> {
    let open = || format!("opening image source folder {}", source.display());
    let file = File::open(source).map_err(|e| format!("{}: {e}", open()))?;
    match file.try_lock() {
        Err(TryLockError::WouldBlock) => Err(format!(
            "another pull-image is downloading into {}; wait for it to finish",
            source.display()
        )),
        // A drive's file system may have no locks. That must not stop a pull.
        Ok(()) | Err(TryLockError::Error(_)) => Ok(file),
    }
}

/// The folders `parent` holds of stopped downloads of `alias`, one per
/// revision: `.<alias>.<commit>.image-source-cli`, the name `pull_image`
/// gives them. Only that exact shape, and only plain folders.
pub(super) fn kept_downloads(parent: &Path, alias: &str) -> Vec<PathBuf> {
    let prefix = format!(".{alias}.");
    std::fs::read_dir(parent)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_dir())
                && entry
                    .file_name()
                    .to_str()
                    .and_then(|name| name.strip_prefix(&prefix))
                    .and_then(|rest| rest.strip_suffix(".image-source-cli"))
                    .is_some_and(|commit| {
                        commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit())
                    })
        })
        .map(|entry| entry.path())
        .collect()
}

/// Removes one of [`kept_downloads`]. Refused while a pull is using it.
pub(super) fn remove_kept(source: &Path) -> Result<(), String> {
    let _held = lock(source)?;
    std::fs::remove_dir_all(source).map_err(|e| format!("removing {}: {e}", source.display()))
}

/// Removes the source folders older builds left in `parent` for `alias` when
/// interrupted, `.<alias>.image-source-<pid>`. Nothing reused them, and each
/// can hold the whole download. One whose process still runs is left alone.
pub(super) fn sweep_abandoned(parent: &Path, alias: &str) {
    let prefix = format!(".{alias}.image-source-");
    for entry in std::fs::read_dir(parent).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|name| name.strip_prefix(&prefix))
            .and_then(|pid| pid.parse::<i32>().ok())
        else {
            continue;
        };
        // `file_type` reports a link as a link, so none is followed.
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) && !is_running(pid) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(unix)]
fn is_running(pid: i32) -> bool {
    // SAFETY: signal 0 only asks whether the process exists. A pid that is
    // not positive would address a process group, so it is never sent.
    pid <= 0
        || unsafe { libc::kill(pid, 0) } == 0
        || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

#[cfg(not(unix))]
fn is_running(_pid: i32) -> bool {
    true
}
