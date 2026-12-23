//! Checks on the paths a command writes, made before it opens a model: a wrong
//! directory found afterwards costs the whole run.

#![allow(dead_code)] // Each binary that includes this uses a different part.

use std::path::{Path, PathBuf};

/// The directory `path` is written into. `Path::parent` answers "" for a bare
/// file name, and no filesystem call takes "" as a directory.
pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// `path` with a parent that names a directory, for an API that reads
/// `path.parent()` itself.
pub fn with_parent(path: &Path) -> PathBuf {
    match path.parent() {
        Some(dir) if dir.as_os_str().is_empty() => Path::new(".").join(path),
        _ => path.to_path_buf(),
    }
}

/// Refuses an output that cannot be created where it was asked for. A full
/// disk or a missing permission can still stop the write itself.
pub fn check(path: &Path) -> Result<(), String> {
    // What an unset shell variable passes.
    if path.as_os_str().is_empty() {
        return Err("output path is empty".to_string());
    }
    let dir = parent(path);
    if !dir.is_dir() {
        return Err(format!(
            "output parent is not a directory: {}",
            dir.display()
        ));
    }
    if path.is_dir() || path.as_os_str().as_encoded_bytes().ends_with(b"/") {
        return Err(format!(
            "output is a directory, not a file: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Whether two paths are one file, however they are spelled: through `.` and
/// `..`, a link, or another case on a case-insensitive volume. Two names that
/// do not exist yet are compared as written, since only a file tells its volume.
pub fn same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.metadata(), b.metadata()) {
        (Ok(a_meta), Ok(b_meta)) => same_node(a, &a_meta, b, &b_meta),
        // Neither exists yet: one name in one directory.
        (Err(_), Err(_)) => match (parent(a).canonicalize(), parent(b).canonicalize()) {
            (Ok(a_dir), Ok(b_dir)) => a_dir == b_dir && a.file_name() == b.file_name(),
            _ => false,
        },
        _ => false,
    }
}

#[cfg(unix)]
fn same_node(_: &Path, a: &std::fs::Metadata, _: &Path, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    (a.dev(), a.ino()) == (b.dev(), b.ino())
}

#[cfg(not(unix))]
fn same_node(a: &Path, _: &std::fs::Metadata, b: &Path, _: &std::fs::Metadata) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_name_belongs_to_the_working_directory() {
        for (path, dir, full) in [
            ("image.png", ".", "./image.png"),
            ("./image.png", ".", "./image.png"),
            ("dir/image.png", "dir", "dir/image.png"),
            ("/tmp/image.png", "/tmp", "/tmp/image.png"),
        ] {
            assert_eq!(parent(Path::new(path)), Path::new(dir), "{path}");
            let with = with_parent(Path::new(path));
            assert_eq!(with.as_os_str(), full, "{path}");
            assert_eq!(with.parent(), Some(Path::new(dir)), "{path}");
        }
    }
}
