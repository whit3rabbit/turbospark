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
    let partial = PathBuf::from(format!("{}.partial", staging.display()));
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
