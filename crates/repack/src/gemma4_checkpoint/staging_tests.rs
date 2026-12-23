use std::os::unix::fs::symlink;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::*;

struct Tmp(PathBuf);

impl Tmp {
    fn new(label: &str) -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-staging-{label}-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// The names left in the directory, sorted.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes `<parent>/<name>/weights` holding `contents`.
fn tree(path: &Path, contents: &str) {
    fs::create_dir_all(path).unwrap();
    fs::write(path.join("weights"), contents).unwrap();
}

/// A staging directory as a killed process leaves it: marked, not locked.
fn abandoned(root: &Path, children: &[&str]) {
    fs::create_dir_all(root).unwrap();
    fs::write(root.join(LOCK), MARKER).unwrap();
    for child in children {
        tree(&root.join(child), child);
    }
}

fn recover(dir: &Path) -> Vec<String> {
    let mut lines = Vec::new();
    recover_abandoned(dir, |line| lines.push(line.to_string()));
    lines
}

fn weights(dir: &Path) -> String {
    fs::read_to_string(dir.join("weights")).unwrap()
}

/// The child half of the test below. Under a plain test run the variable is
/// unset and this does nothing.
#[test]
fn child_that_stages_and_waits_to_be_killed() {
    let Some(dir) = std::env::var_os("TURBOSPARK_TEST_STAGING_CHILD") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let staged = StagedInstall::begin(&dir).unwrap();
    tree(&staged.path(), "half an install");
    fs::write(dir.with_extension("ready"), "").unwrap();
    // Bounded, so a parent that dies first leaves no process behind.
    std::thread::sleep(Duration::from_secs(60));
}

/// The defect: a killed install left its staging directory for good. Also the
/// safety half against a real second process: its directory stays while it
/// runs, and only its death makes the directory removable.
#[test]
fn a_directory_is_kept_while_its_process_lives_and_removed_once_it_is_killed() {
    let tmp = Tmp::new("process");
    let dir = tmp.0.join("model");
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "gemma4_checkpoint::staging::tests::child_that_stages_and_waits_to_be_killed",
        ])
        .env("TURBOSPARK_TEST_STAGING_CHILD", &dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let ready = dir.with_extension("ready");
    let deadline = Instant::now() + Duration::from_secs(30);
    while !ready.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let started = ready.exists();
    let while_alive = (recover(&dir), tmp.names());
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(started, "the child never staged");
    assert_eq!(while_alive.0, Vec::<String>::new());
    let staging = format!(".model.staging.{}.0", child.id());
    assert!(while_alive.1.contains(&staging), "{:?}", while_alive.1);

    assert_eq!(recover(&dir).len(), 1);
    assert_eq!(tmp.names(), ["model.ready"]);
}

#[test]
fn a_live_install_in_another_thread_of_this_process_is_kept() {
    let tmp = Tmp::new("thread");
    let dir = tmp.0.join("model");
    let staged = StagedInstall::begin(&dir).unwrap();
    tree(&staged.path(), "live");
    std::thread::scope(|scope| {
        scope.spawn(|| assert!(recover(&dir).is_empty()));
    });
    assert_eq!(weights(&staged.path()), "live");
    staged.publish(&dir).unwrap();
    assert_eq!(weights(&dir), "live");
    assert_eq!(
        tmp.names(),
        ["model"],
        "publishing leaves nothing beside it"
    );
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "nor inside it");
}

/// Pid 1 is always alive and 999999 is past the macOS limit, so a rule that
/// read the pid would keep the first of these.
#[test]
fn the_pid_in_the_name_is_not_evidence_either_way() {
    let tmp = Tmp::new("pid");
    for pid in ["1", "999999"] {
        abandoned(&tmp.0.join(format!(".model.staging.{pid}.0")), &["install"]);
    }
    assert_eq!(recover(&tmp.0.join("model")).len(), 2);
    assert!(tmp.names().is_empty(), "{:?}", tmp.names());
}

#[test]
fn only_the_exact_name_of_this_destination_is_considered() {
    let tmp = Tmp::new("names");
    let others = [
        ".model-b.staging.1.0",
        ".model.staging.1",
        ".model.staging.1.0.old",
        ".model.staging.1.staging.2.0",
        ".model.staging.01.0",
        ".model.staging.+1.0",
        ".model.staging.1.x",
        ".model.backup.1.0",
        ".Model.staging.7.0",
        "model.staging.1.0",
        ".other.staging.1.0",
    ];
    for other in others {
        abandoned(&tmp.0.join(other), &["install"]);
    }
    assert!(recover(&tmp.0.join("model")).is_empty());
    assert_eq!(tmp.names().len(), others.len());
    for other in others {
        assert_eq!(weights(&tmp.0.join(other).join("install")), "install");
    }
}

#[test]
fn links_are_neither_followed_nor_removed() {
    let tmp = Tmp::new("links");
    let elsewhere = Tmp::new("links-target");
    let real = elsewhere.0.join("real");
    abandoned(&real, &["install"]);
    symlink(&real, tmp.0.join(".model.staging.1.0")).unwrap();

    // A real directory whose lock is a link to a valid one elsewhere.
    let linked_lock = tmp.0.join(".model.staging.2.0");
    tree(&linked_lock.join("install"), "kept");
    symlink(real.join(LOCK), linked_lock.join(LOCK)).unwrap();

    assert!(recover(&tmp.0.join("model")).is_empty());
    assert_eq!(tmp.names().len(), 2);
    assert_eq!(weights(&real.join("install")), "install");
    assert_eq!(weights(&linked_lock.join("install")), "kept");
}

/// A link inside an abandoned directory goes, its target does not.
#[test]
fn removal_does_not_reach_through_a_link() {
    let tmp = Tmp::new("inner-link");
    let elsewhere = Tmp::new("inner-link-target");
    tree(&elsewhere.0.join("shared"), "shared");
    let dir = tmp.0.join("model");
    tree(&dir, "new");
    let root = tmp.0.join(".model.staging.1.0");
    abandoned(&root, &[]);
    symlink(elsewhere.0.join("shared"), root.join(PREVIOUS)).unwrap();
    assert_eq!(recover(&dir).len(), 1);
    assert_eq!(tmp.names(), ["model"]);
    assert_eq!(weights(&elsewhere.0.join("shared")), "shared");
}

#[test]
fn a_directory_without_this_writers_marker_is_kept() {
    let tmp = Tmp::new("marker");
    // What versions before the marker left: the install itself, no lock.
    tree(&tmp.0.join(".model.staging.1.0"), "older version");
    let contents: [&[u8]; 4] = [
        b"",
        &MARKER[..MARKER.len() - 1],
        b"turbospark staged install v2\n",
        b"turbospark staged install v1\nmore",
    ];
    for (n, marker) in contents.iter().enumerate() {
        let root = tmp.0.join(format!(".model.staging.2.{n}"));
        abandoned(&root, &["install"]);
        fs::write(root.join(LOCK), marker).unwrap();
    }
    fs::write(tmp.0.join(".model.staging.3.0"), MARKER).unwrap();
    // A directory holding a file this writer never puts there.
    let foreign = tmp.0.join(".model.staging.4.0");
    abandoned(&foreign, &["install"]);
    fs::write(foreign.join("notes.txt"), "mine").unwrap();

    let before = tmp.names();
    assert!(recover(&tmp.0.join("model")).is_empty());
    assert_eq!(tmp.names(), before);
    assert_eq!(weights(&foreign.join("install")), "install");
}

#[test]
fn an_unreadable_lock_counts_as_alive() {
    use std::os::unix::fs::PermissionsExt as _;
    let tmp = Tmp::new("permission");
    let root = tmp.0.join(".model.staging.1.0");
    abandoned(&root, &["install"]);
    let lock = root.join(LOCK);
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o000)).unwrap();
    if File::open(&lock).is_ok() {
        return; // Root ignores modes, so there is nothing to test.
    }
    assert!(recover(&tmp.0.join("model")).is_empty());
    assert_eq!(weights(&root.join("install")), "install");
}

/// Stopped between the two renames of `publish`: the destination is gone and
/// `previous` is the only complete install.
#[test]
fn an_install_set_aside_and_never_replaced_is_put_back() {
    let tmp = Tmp::new("restore");
    let dir = tmp.0.join("model");
    abandoned(&tmp.0.join(".model.staging.1.0"), &["install", "previous"]);
    assert_eq!(recover(&dir).len(), 2);
    assert_eq!(weights(&dir), "previous");
    assert_eq!(tmp.names(), ["model"]);
}

/// The same stop, after something made the destination again (a catalog pull
/// fetches the tokenizer into it first). `previous` may be the only good copy.
#[test]
fn a_set_aside_install_is_kept_when_the_destination_exists_again() {
    let tmp = Tmp::new("ambiguous");
    let dir = tmp.0.join("model");
    let root = tmp.0.join(".model.staging.1.0");
    abandoned(&root, &["install", "previous"]);
    tree(&dir, "unrelated");
    assert!(recover(&dir).is_empty());
    assert_eq!(weights(&dir), "unrelated");
    assert_eq!(weights(&root.join(PREVIOUS)), "previous");
}

/// Stopped while deleting the replaced copy. `install` is gone because it
/// became the destination, which proves `previous` superseded. Without a
/// destination that copy is left, neither deleted nor put back half deleted.
#[test]
fn a_superseded_install_is_removed_only_beside_its_successor() {
    let tmp = Tmp::new("superseded-alone");
    let dir = tmp.0.join("model");
    let root = tmp.0.join(".model.staging.1.0");
    abandoned(&root, &["previous"]);
    assert!(recover(&dir).is_empty());
    assert_eq!(weights(&root.join(PREVIOUS)), "previous");
    assert!(!dir.exists());

    let tmp = Tmp::new("superseded");
    let dir = tmp.0.join("model");
    abandoned(&tmp.0.join(".model.staging.1.0"), &["previous"]);
    tree(&dir, "successor");
    assert_eq!(recover(&dir).len(), 1);
    assert_eq!(tmp.names(), ["model"]);
    assert_eq!(weights(&dir), "successor");
}

#[test]
fn a_replacement_that_cannot_be_published_keeps_the_old_install() {
    let tmp = Tmp::new("rollback");
    let dir = tmp.0.join("model");
    tree(&dir, "old");
    let staged = StagedInstall::begin(&dir).unwrap();
    // Nothing to rename into place, so the second rename fails.
    fs::remove_dir(staged.path()).unwrap();
    assert!(staged.publish(&dir).is_err());
    assert_eq!(weights(&dir), "old");
    assert_eq!(tmp.names(), ["model"]);
}

/// On exFAT the system keeps extended attributes in `._` files.
#[test]
fn files_the_system_adds_do_not_block_the_removal() {
    let tmp = Tmp::new("appledouble");
    let root = tmp.0.join(".model.staging.1.0");
    abandoned(&root, &["install"]);
    for name in ["._lock", "._install", ".DS_Store"] {
        fs::write(root.join(name), "").unwrap();
    }
    assert_eq!(recover(&tmp.0.join("model")).len(), 1);
    assert!(tmp.names().is_empty(), "{:?}", tmp.names());
}
