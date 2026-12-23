//! A GGUF row's standalone multi-token-prediction head
//! ([`crate::entry::MtpSource::file`]), grafted onto the trunk install after
//! the walk rather than merged into it.
//!
//! The safetensors rows merge their head's shards into the walk
//! (`stream::stream_mlx`). A qwen4exp head ships as its own GGUF (unsloth's
//! `MTP/mtp-Qwen4-35B-A3B-*.gguf`), and `repack::graft_qwen4exp_mtp_head_from`
//! writes a NEW install from a finished trunk plus that file. The install
//! directory already exists here (the sidecars are fetched into it first), so
//! the graft writes a sibling staging directory whose files are then renamed
//! into place. The trunk it reads is either the walk's own output in `dir`, or
//! an existing install named by `--reuse-trunk-from`, which is never written.

use std::path::{Path, PathBuf};

use repack::RangeSource;

/// The staging directory beside `dir`. A sibling and not a child: the graft
/// refuses an output inside its source, and the source may be `dir` itself.
fn staging_for(dir: &Path) -> PathBuf {
    PathBuf::from(format!("{}.mtp-graft", dir.display()))
}

/// Where the repack crate builds the graft before it renames it to `staging`.
fn partial_for(staging: &Path) -> PathBuf {
    PathBuf::from(format!("{}.partial", staging.display()))
}

/// Where the trunk's network ranges wait while a head is grafted onto the
/// trunk in `dir`: a sibling, so the graft does not clone them. While it
/// exists, `dir` holds a trunk still missing its head, not an install, which
/// is how [`restore_interrupted_graft`] recognizes a pull killed part way.
fn parked_ranges_for(dir: &Path) -> PathBuf {
    PathBuf::from(format!("{}.trunk-ranges", dir.display()))
}

/// Grafts the head in `head` onto the install at `trunk_dir` and leaves the
/// result in `dir`. `label` names the head in errors and progress.
pub(crate) fn graft_head_into(
    trunk_dir: &Path,
    dir: &Path,
    head: &dyn RangeSource,
    label: &str,
    progress: &mut impl FnMut(&str),
) -> Result<(), String> {
    let staging = staging_for(dir);
    let partial = partial_for(&staging);
    // Leftovers of an earlier interrupted pull of this same install. Both
    // names derive from `dir`, so nothing else owns them.
    for stale in [&staging, &partial] {
        if stale.exists() {
            std::fs::remove_dir_all(stale)
                .map_err(|e| format!("removing stale {}: {e}", stale.display()))?;
        }
    }
    progress(&format!(
        "grafting the multi-token-prediction head from {label}"
    ));
    repack::graft_qwen4exp_mtp_head_from(trunk_dir, head, label, &staging, |stage| {
        progress(&format!("[graft] {stage}"))
    })?;
    let moved = merge_into(&staging, dir, Path::new(""))
        .map_err(|e| format!("moving the grafted install into {}: {e}", dir.display()))?;
    // Only empty directories remain.
    std::fs::remove_dir_all(&staging)
        .map_err(|e| format!("removing {}: {e}", staging.display()))?;
    progress(&format!("grafted install in place ({moved} files)"));
    Ok(())
}

/// [`graft_head_into`] for the trunk a walk just finished in `dir`, whose
/// network ranges are in `cache`. The head still has to cross the network, so
/// the trunk's ranges are kept until it has: a failure puts them back and
/// removes the trunk's manifest, and the next pull rebuilds the trunk without
/// downloading it again. After a success they are back in `cache` too, for
/// the install to clear once it has verified the result.
pub(crate) fn graft_onto_walked_trunk(
    dir: &Path,
    cache: Option<&Path>,
    head: &dyn RangeSource,
    label: &str,
    progress: &mut impl FnMut(&str),
) -> Result<(), String> {
    let parked = parked_ranges_for(dir);
    let mut kept = cache.filter(|cache| cache.exists());
    if let Some(cache) = kept {
        if let Err(e) = std::fs::rename(cache, &parked) {
            remove_manifest(dir)?;
            return Err(format!("setting aside {}: {e}", cache.display()));
        }
    }
    let mut grafted = graft_head_into(dir, dir, head, label, progress);
    // A drive that cannot clone files holds a full second copy of the trunk
    // during the graft, and the ranges can be what no longer fits. A retry
    // would only meet the same full drive, so they are given up instead.
    if kept.is_some() && grafted.as_ref().is_err_and(|e| e.contains(DISK_FULL)) {
        progress("the drive is full; dropping the kept network ranges and grafting again");
        std::fs::remove_dir_all(&parked)
            .map_err(|e| format!("clearing {}: {e}", parked.display()))?;
        kept = None;
        grafted = graft_head_into(dir, dir, head, label, progress);
    }
    if grafted.is_err() {
        remove_manifest(dir)?;
    }
    if let Some(cache) = kept {
        std::fs::rename(&parked, cache)
            .map_err(|e| format!("restoring {}: {e}", cache.display()))?;
    }
    grafted
}

/// How an `ENOSPC` error reads once it is text (`std::io::Error`'s suffix).
const DISK_FULL: &str = "(os error 28)";

/// Undoes a graft a killed pull into `dir` left part way: the trunk's network
/// ranges go back into `dir`, and its manifest is removed, since a trunk
/// without its head is not the install that was asked for. Returns whether
/// there was one. Call it before deciding that `dir` already holds an install.
pub fn restore_interrupted_graft(dir: &Path) -> Result<bool, String> {
    let parked = parked_ranges_for(dir);
    let kind = |path: &Path| std::fs::symlink_metadata(path).map(|found| found.file_type());
    // A linked `dir` is left alone too: on a drive anyone could have written,
    // the manifest removed here would be one somewhere else.
    if !kind(&parked).is_ok_and(|kind| kind.is_dir()) || kind(dir).is_ok_and(|kind| !kind.is_dir())
    {
        return Ok(false);
    }
    remove_manifest(dir)?;
    let cache = dir.join(crate::stream::DOWNLOAD_CACHE_DIR);
    // On a drive anyone could have written, a link in the ranges would have
    // the walk write through it. Dropping them only costs the download.
    if dir.is_dir() && !cache.exists() && holds_no_links(&parked) {
        std::fs::rename(&parked, &cache)
            .map_err(|e| format!("restoring {}: {e}", cache.display()))?;
    } else {
        std::fs::remove_dir_all(&parked)
            .map_err(|e| format!("clearing {}: {e}", parked.display()))?;
    }
    Ok(true)
}

/// The folders a pull killed during a graft into `dir` can leave beside it:
/// the parked ranges and the graft's own staging. Each can be as large as the
/// trunk. Only exact names, and only plain folders: a link is not ours.
pub fn interrupted_graft_leftovers(dir: &Path) -> Vec<PathBuf> {
    let staging = staging_for(dir);
    let partial = partial_for(&staging);
    [parked_ranges_for(dir), staging, partial]
        .into_iter()
        .filter(|path| std::fs::symlink_metadata(path).is_ok_and(|found| found.is_dir()))
        .collect()
}

fn remove_manifest(dir: &Path) -> Result<(), String> {
    let manifest = dir.join("manifest.json");
    match std::fs::remove_file(&manifest) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("removing {}: {e}", manifest.display()))
        }
        _ => Ok(()),
    }
}

/// Whether the tree at `dir` is only plain files and folders.
fn holds_no_links(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.into_iter().all(|entry| {
        entry.is_ok_and(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => holds_no_links(&entry.path()),
            Ok(kind) => kind.is_file(),
            Err(_) => false,
        })
    })
}

/// Renames every file under `from/relative` to the same path under `to`,
/// replacing what is there. Same filesystem (a sibling), so each rename is
/// atomic and copies nothing.
fn merge_into(from: &Path, to: &Path, relative: &Path) -> std::io::Result<usize> {
    let mut moved = 0;
    std::fs::create_dir_all(to.join(relative))?;
    for entry in std::fs::read_dir(from.join(relative))? {
        let entry = entry?;
        let rel = relative.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            moved += merge_into(from, to, &rel)?;
        } else {
            std::fs::rename(from.join(&rel), to.join(&rel))?;
            moved += 1;
        }
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use repack::{
        build_resident_weights_bin_mixed, build_synthetic_qwen4exp_gguf,
        orchestrate_gguf_checkpoint, parse_gguf_header, MemoryRangeSource, StreamingGturboWriter,
    };

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "catalog-gguf-head-graft-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A headless synthetic trunk, written the way the repack graft test
    /// writes one (the fixture has no PLE rows for the streamed walk).
    fn trunk(dir: &Path) {
        let bytes = build_synthetic_qwen4exp_gguf(true, false, 0);
        let header = parse_gguf_header(&bytes, bytes.len() as u64).unwrap();
        let out = orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(&bytes)).unwrap();
        let mut writer =
            StreamingGturboWriter::new(dir, out.expert_stride, out.arch.num_experts as usize)
                .unwrap();
        for layer in &out.layers {
            writer.write_layer(layer).unwrap();
        }
        writer
            .finish_streaming(&out.arch, "synthetic/qwen4exp", |w| {
                w.write_all(&build_resident_weights_bin_mixed(&out.resident))
            })
            .unwrap();
    }

    fn has_head(dir: &Path) -> bool {
        model_io::load_resident_index(&dir.join("model_weights.bin"))
            .unwrap()
            .entries
            .contains_key("mtp.fc.weight")
    }

    /// The walk's own trunk in `dir` (a pull without `--reuse-trunk-from`):
    /// the head lands in the same directory, the sidecar fetched before the
    /// walk survives, and no staging directory is left behind.
    #[test]
    fn a_head_grafts_onto_the_trunk_in_the_install_directory() {
        let root = scratch("in-place");
        let dir = root.join("model.gturbo");
        trunk(&dir);
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        assert!(!has_head(&dir));
        let head = build_synthetic_qwen4exp_gguf(false, true, 0);
        let mut lines = Vec::new();
        graft_head_into(
            &dir,
            &dir,
            &MemoryRangeSource::new(&head),
            "synthetic head",
            &mut |l: &str| lines.push(l.to_string()),
        )
        .expect("graft");
        assert!(has_head(&dir));
        assert!(dir.join("packed_experts/layer_01.bin").is_file());
        assert_eq!(std::fs::read(dir.join("tokenizer.json")).unwrap(), b"{}");
        assert!(!staging_for(&dir).exists());
        assert!(lines.iter().any(|l| l.contains("synthetic head")));
        let arch = repack::peek_manifest_arch(&dir).unwrap();
        model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES).expect("manifest");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `--reuse-trunk-from`: the head lands in the new directory, beside the
    /// sidecars already fetched there, and the reused install is untouched.
    #[test]
    fn a_reused_trunk_is_read_and_never_written() {
        let root = scratch("reuse");
        let (existing, dir) = (root.join("existing"), root.join("new.gturbo"));
        trunk(&existing);
        let before = std::fs::read(existing.join("model_weights.bin")).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), b"tmpl").unwrap();
        let head = build_synthetic_qwen4exp_gguf(false, true, 0);
        graft_head_into(
            &existing,
            &dir,
            &MemoryRangeSource::new(&head),
            "synthetic head",
            &mut |_: &str| {},
        )
        .expect("graft");
        assert!(has_head(&dir));
        assert!(!has_head(&existing));
        assert_eq!(
            std::fs::read(existing.join("model_weights.bin")).unwrap(),
            before
        );
        assert_eq!(
            std::fs::read(dir.join("chat_template.jinja")).unwrap(),
            b"tmpl"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A head source that answers `reads` range reads and then fails, as a
    /// dropped connection or a full disk does.
    struct Failing {
        head: Vec<u8>,
        reads: std::cell::Cell<usize>,
        error: &'static str,
    }

    impl Failing {
        fn after(reads: usize, error: &'static str) -> Self {
            Self {
                head: build_synthetic_qwen4exp_gguf(false, true, 0),
                reads: std::cell::Cell::new(reads),
                error,
            }
        }
    }

    impl RangeSource for Failing {
        fn read_range(
            &self,
            start: u64,
            end_exclusive: u64,
        ) -> Result<Vec<u8>, repack::DownloadError> {
            let left = self.reads.get();
            if left == 0 {
                // One failure, then the source answers again.
                self.reads.set(usize::MAX);
                return Err(repack::DownloadError::Request(self.error.to_string()));
            }
            self.reads.set(left - 1);
            MemoryRangeSource::new(&self.head).read_range(start, end_exclusive)
        }
    }

    /// A finished trunk in `model.gturbo` with the ranges its walk kept.
    fn walked_trunk(root: &Path) -> (PathBuf, PathBuf) {
        let dir = root.join("model.gturbo");
        trunk(&dir);
        let cache = dir.join(".download-cache");
        std::fs::create_dir_all(cache.join("source")).unwrap();
        std::fs::write(cache.join("source/0-4.range"), b"trunk ranges").unwrap();
        (dir, cache)
    }

    /// The names beside `model.gturbo`, which must end up alone.
    fn beside(root: &Path) -> Vec<String> {
        std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != "model.gturbo")
            .collect()
    }

    /// A head stream that fails must not cost the finished trunk: its ranges
    /// stay for the retry, and with no manifest the folder no longer reads as
    /// an install, so the CLI accepts the retry.
    #[test]
    fn a_failed_graft_keeps_the_trunk_ranges_and_drops_the_manifest() {
        let root = scratch("failed-head");
        let (dir, cache) = walked_trunk(&root);
        let err = graft_onto_walked_trunk(
            &dir,
            Some(&cache),
            &Failing::after(1, "connection reset"),
            "synthetic head",
            &mut |_: &str| {},
        )
        .unwrap_err();
        assert!(err.contains("connection reset"), "{err}");
        assert_eq!(
            std::fs::read(cache.join("source/0-4.range")).unwrap(),
            b"trunk ranges"
        );
        assert!(!dir.join("manifest.json").exists());
        assert!(beside(&root).is_empty(), "{:?}", beside(&root));

        // The retry walks the trunk again (from those ranges) and grafts. The
        // ranges are not cloned into the graft, and are back where the
        // install's own cleanup looks for them.
        trunk(&dir);
        graft_onto_walked_trunk(
            &dir,
            Some(&cache),
            &MemoryRangeSource::new(&build_synthetic_qwen4exp_gguf(false, true, 0)),
            "synthetic head",
            &mut |_: &str| {},
        )
        .expect("retry");
        assert!(has_head(&dir));
        assert!(cache.join("source/0-4.range").is_file());
        assert!(beside(&root).is_empty(), "{:?}", beside(&root));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Ranges that cannot be set aside (a stray file has the name) stay where
    /// they are, and the trunk still stops reading as a finished install.
    #[test]
    fn ranges_that_cannot_be_set_aside_stay_and_the_manifest_goes() {
        let root = scratch("not-parked");
        let (dir, cache) = walked_trunk(&root);
        std::fs::write(parked_ranges_for(&dir), b"stray").unwrap();
        let head = build_synthetic_qwen4exp_gguf(false, true, 0);
        let err = graft_onto_walked_trunk(
            &dir,
            Some(&cache),
            &MemoryRangeSource::new(&head),
            "synthetic head",
            &mut |_: &str| {},
        )
        .unwrap_err();
        assert!(err.contains("setting aside"), "{err}");
        assert!(cache.join("source/0-4.range").is_file());
        assert!(!dir.join("manifest.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// While the head is grafted the ranges are out of the tree the graft
    /// clones, and a pull killed there is found by the next one.
    #[test]
    fn a_graft_killed_part_way_is_restored_by_the_next_pull() {
        let root = scratch("killed");
        let (dir, cache) = walked_trunk(&root);
        // What a kill during the graft leaves, seen from inside it.
        let killed = root.join("killed");
        let seen = std::cell::Cell::new(false);
        graft_onto_walked_trunk(
            &dir,
            Some(&cache),
            &MemoryRangeSource::new(&build_synthetic_qwen4exp_gguf(false, true, 0)),
            "synthetic head",
            &mut |_: &str| {
                if !seen.replace(true) {
                    assert!(!cache.exists(), "the graft would clone the ranges");
                    std::fs::create_dir(&killed).unwrap();
                    for name in beside(&root).iter().filter(|name| *name != "killed") {
                        copy_tree(&root.join(name), &killed.join(name));
                    }
                    copy_tree(&dir, &killed.join("model.gturbo"));
                }
            },
        )
        .expect("graft");
        assert!(seen.get());

        let dir = killed.join("model.gturbo");
        assert!(dir.join("manifest.json").is_file());
        assert_eq!(restore_interrupted_graft(&dir), Ok(true));
        assert!(!dir.join("manifest.json").exists());
        assert_eq!(
            std::fs::read(dir.join(".download-cache/source/0-4.range")).unwrap(),
            b"trunk ranges"
        );
        assert!(beside(&killed).is_empty(), "{:?}", beside(&killed));
        // A second call, or one on a finished install, changes nothing.
        trunk(&dir);
        assert_eq!(restore_interrupted_graft(&dir), Ok(false));
        assert!(dir.join("manifest.json").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }

    fn copy_tree(from: &Path, to: &Path) {
        std::fs::create_dir(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    /// A drive that cannot clone files copies the trunk for the graft, and
    /// the kept ranges can be what fills it. They are given up then, rather
    /// than failing the same way on every retry.
    #[test]
    fn a_full_disk_gives_up_the_ranges_and_grafts_again() {
        let root = scratch("full-disk");
        let (dir, cache) = walked_trunk(&root);
        graft_onto_walked_trunk(
            &dir,
            Some(&cache),
            &Failing::after(1, "No space left on device (os error 28)"),
            "synthetic head",
            &mut |_: &str| {},
        )
        .expect("the second attempt has the room");
        assert!(has_head(&dir));
        assert!(!cache.exists());
        assert!(beside(&root).is_empty(), "{:?}", beside(&root));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A drive anyone could have written may hold a link in the kept ranges,
    /// which a walk would then write through.
    #[test]
    fn restored_ranges_holding_a_link_are_dropped() {
        let root = scratch("linked-ranges");
        let (dir, cache) = walked_trunk(&root);
        let outside = root.join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, cache.join("planted")).unwrap();
        std::fs::rename(&cache, parked_ranges_for(&dir)).unwrap();
        assert_eq!(restore_interrupted_graft(&dir), Ok(true));
        assert!(!cache.exists());
        assert!(!dir.join("manifest.json").exists());
        assert_eq!(beside(&root), ["outside"]);

        // Nor is a manifest removed through an install folder that is a link.
        std::fs::write(outside.join("manifest.json"), b"{}").unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(&outside, &dir).unwrap();
        std::fs::create_dir(parked_ranges_for(&dir)).unwrap();
        assert_eq!(restore_interrupted_graft(&dir), Ok(false));
        assert!(outside.join("manifest.json").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A file with no head block is refused by name, and nothing is left
    /// beside the install.
    #[test]
    fn a_headless_file_is_refused_and_leaves_no_staging() {
        let root = scratch("headless");
        let dir = root.join("model.gturbo");
        trunk(&dir);
        let not_a_head = build_synthetic_qwen4exp_gguf(true, false, 0);
        let err = graft_head_into(
            &dir,
            &dir,
            &MemoryRangeSource::new(&not_a_head),
            "wrong file",
            &mut |_: &str| {},
        )
        .unwrap_err();
        assert!(err.contains("wrong file"), "{err}");
        assert!(!has_head(&dir));
        assert!(!staging_for(&dir).exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
