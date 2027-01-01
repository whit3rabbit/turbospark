//! Grafts a `qwen4exp` multi-token-prediction head, read from a standalone
//! head GGUF (unsloth's `MTP/mtp-Qwen4-35B-A3B-*.gguf`), onto an EXISTING
//! headless GGUF install, writing a NEW install directory. The trunk is not
//! refetched and the source install is never written to.
//!
//! What the new install holds:
//!
//! - every unchanged file of the source (the trunk's `layer_NN.bin` blobs,
//!   the n-gram table, tokenizer sidecars) cloned with `std::fs::copy`,
//!   which on macOS tries `fclonefileat` first, so on APFS the clone shares
//!   blocks with the source (copy-on-write) and costs no space up front;
//! - `model_weights.bin` rebuilt from the source's resident entries, read
//!   back byte for byte (`read_resident_entries`), plus the head's resident
//!   tensors transcoded by the same walk code as a trunk layer;
//! - `packed_experts/layer_<numLayers>.bin` with the head's experts at their
//!   own stride, recorded in `layout.json`'s `mtpLayers` (the trunk's
//!   `layers`, `numLayers` and `expertStride` are copied unchanged);
//! - `manifest.json`: the source's, with the three changed or new files'
//!   sizes and hashes. `numLayers` stays the trunk's.
//!
//! Names follow the head contract: the head's layer tensors are
//! `language_model.model.layers.<numLayers>.*` exactly as the walk names a
//! trunk layer (same defuse, same transcode, same norms), and only the
//! `nextn.*` adapters are `mtp.*`. The norms are stored as the GGUF ships
//! them (llama.cpp folds the `+1`), the same as the trunk's: the qwen4
//! runtime picks ONE norm convention per install (`norms_centered`, false
//! for a GGUF install), so unshifting the head alone would make it wrong.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use model_io::{ArchConfig, ModelFamily};

use super::{defuse, plan, transcode};
use crate::gguf_header::GgufHeader;
use crate::ranged_download::{DownloadError, RangeSource};
use crate::resident_writer::ResidentEntrySpec;

/// A local file as a [`RangeSource`]. Positional reads, no shared cursor.
pub struct FileRangeSource {
    file: std::fs::File,
    len: u64,
}

impl FileRangeSource {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}

impl RangeSource for FileRangeSource {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        use std::os::unix::fs::FileExt as _;
        let end = end_exclusive.min(self.len);
        if start > end {
            return Err(DownloadError::ShortRead {
                expected: end_exclusive.saturating_sub(start),
                actual: 0,
            });
        }
        let mut buf = vec![0u8; (end - start) as usize];
        self.file
            .read_exact_at(&mut buf, start)
            .map_err(|_| DownloadError::ShortRead {
                expected: end - start,
                actual: 0,
            })?;
        Ok(buf)
    }
}

/// One head tensor as written: canonical name, resident dtype tag, shape.
#[derive(Debug, Clone)]
pub struct GraftedTensor {
    pub name: String,
    pub dtype: u8,
    pub shape: (u32, u32, u32, u32),
}

/// What [`graft_qwen4exp_mtp_head`] wrote.
#[derive(Debug, Clone)]
pub struct MtpGraftReport {
    pub out_dir: PathBuf,
    /// Head resident tensors, in write order.
    pub resident: Vec<GraftedTensor>,
    /// `packed_experts/<file>` of the head's experts.
    pub expert_file: String,
    /// The head layer's own expert stride.
    pub expert_stride: u64,
    /// The head layer's sub-tensors: `(role, dtype, shape)`.
    pub expert_roles: Vec<(String, String, Vec<u64>)>,
    /// Tensors in the GGUF that were not ingested, with the reason.
    pub skipped: Vec<String>,
    /// Source files cloned unchanged (relative paths).
    pub cloned: usize,
}

fn meta_u64(header: &GgufHeader, key: &str) -> Result<u64, String> {
    header
        .metadata_u64(&format!("qwen4exp.{key}"))
        .ok_or_else(|| format!("head GGUF lacks qwen4exp.{key}"))
}

/// The `mtpLayers` stride a graft of the head GGUF `raw_header` onto a
/// trunk of `arch` writes, read off the header alone (no tensor bytes). The
/// same metadata check, defuse, classification and stride arithmetic
/// [`graft_qwen4exp_mtp_head_from`] runs, so a fit that sizes the head before
/// it is installed reads the number the graft will record.
pub fn qwen4exp_mtp_head_stride(raw_header: &GgufHeader, arch: &ArchConfig) -> Result<u64, String> {
    if arch.family != ModelFamily::Qwen4Exp {
        return Err(format!(
            "a {} trunk takes no qwen4exp head",
            arch.family.as_str()
        ));
    }
    check_head_metadata(raw_header, arch)?;
    let header = defuse::split_merged_weights(raw_header).map_err(|e| e.to_string())?;
    let n = arch.num_layers as usize;
    let plan = plan::classify(&header, ModelFamily::Qwen4Exp, n).map_err(|e| e.to_string())?;
    plan::mtp_layer_stride(&header, arch, &plan)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("the head GGUF carries no qwen4exp head block {n} experts"))
}

/// Refuses a head GGUF whose metadata does not describe the install's trunk.
/// Every value the head's tensors are sized by, and every value its layer
/// shares with the trunk, must match the manifest.
fn check_head_metadata(header: &GgufHeader, arch: &ArchConfig) -> Result<(), String> {
    if header.architecture() != Some("qwen4exp") {
        return Err(format!(
            "head GGUF architecture is {:?}, expected qwen4exp",
            header.architecture()
        ));
    }
    let n = arch.num_layers as u64;
    let pairs: [(&str, i64); 15] = [
        ("nextn_predict_layers", 1),
        ("block_count", arch.num_layers + 1),
        ("embedding_length", arch.hidden_size),
        ("attention.head_count", arch.num_heads),
        ("attention.head_count_kv", arch.num_full_kv_heads),
        ("attention.key_length", arch.full_head_dim),
        ("expert_count", arch.num_experts),
        ("expert_used_count", arch.top_k_experts),
        ("expert_feed_forward_length", arch.moe_intermediate_size),
        ("expert_shared_feed_forward_length", arch.intermediate_size),
        ("hyper_connection.count", arch.hyper_connections.mult),
        ("hyper_connection.low_rank", arch.hyper_connections.lowrank),
        (
            "attention.indexer.head_count",
            arch.compressed_attention.index_n_heads,
        ),
        (
            "attention.indexer.key_length",
            arch.compressed_attention.index_head_dim,
        ),
        (
            "attention.indexer.top_k",
            arch.compressed_attention.index_budget,
        ),
    ];
    for (key, want) in pairs {
        let got = meta_u64(header, key)?;
        if i64::try_from(got).ok() != Some(want) {
            return Err(format!(
                "head GGUF qwen4exp.{key} = {got}, but the install declares {want}: this head \
                 belongs to a different model"
            ));
        }
    }
    // The defuse split widths come from these; they must be the trunk's.
    let la = &arch.linear_attention;
    for (key, want) in [
        ("ssm.state_size", la.key_head_dim),
        ("ssm.group_count", la.num_k_heads),
        ("ssm.time_step_rank", la.num_v_heads),
    ] {
        let got = meta_u64(header, key)?;
        if i64::try_from(got).ok() != Some(want) {
            return Err(format!(
                "head GGUF qwen4exp.{key} = {got}, but the install declares {want}"
            ));
        }
    }
    // Per-layer arrays: the trunk entries must equal the install's mask and
    // the head entry must be a full-attention QSA block at the trunk's ratio.
    let recurrent = header
        .metadata
        .get("qwen4exp.attention.recurrent_layers")
        .and_then(|v| v.as_array())
        .ok_or("head GGUF lacks qwen4exp.attention.recurrent_layers")?;
    let ratios = header
        .metadata
        .get("qwen4exp.attention.compress_ratios")
        .and_then(|v| v.as_array())
        .ok_or("head GGUF lacks qwen4exp.attention.compress_ratios")?;
    if recurrent.len() as u64 != n + 1 || ratios.len() as u64 != n + 1 {
        return Err(format!(
            "head GGUF per-layer arrays have {} and {} entries, expected {}",
            recurrent.len(),
            ratios.len(),
            n + 1
        ));
    }
    for (layer, value) in recurrent.iter().enumerate() {
        let is_recurrent = value.as_bool().ok_or("recurrent_layers is not boolean")?;
        let want = layer < arch.num_layers as usize && arch.layer_is_linear(layer);
        if is_recurrent != want {
            return Err(format!(
                "head GGUF recurrent_layers[{layer}] = {is_recurrent}, the install says {want}"
            ));
        }
    }
    let head_ratio = ratios[n as usize].as_u64().ok_or("compress_ratios entry")?;
    if i64::try_from(head_ratio).ok() != Some(arch.compressed_attention.csa_compress_rate) {
        return Err(format!(
            "head GGUF head compress ratio {head_ratio}, the install's QSA ratio is {}",
            arch.compressed_attention.csa_compress_rate
        ));
    }
    Ok(())
}

fn entry_name(e: &ResidentEntrySpec) -> &str {
    match e {
        ResidentEntrySpec::Raw(r) => &r.name,
        ResidentEntrySpec::Int4(t)
        | ResidentEntrySpec::Int8(t)
        | ResidentEntrySpec::Int1(t)
        | ResidentEntrySpec::Int2(t)
        | ResidentEntrySpec::Int5(t)
        | ResidentEntrySpec::Int6(t)
        | ResidentEntrySpec::Lamq(t) => &t.name,
    }
}

fn entry_dtype_shape(e: &ResidentEntrySpec) -> (u8, (u32, u32, u32, u32)) {
    use crate::resident_writer as rw;
    match e {
        ResidentEntrySpec::Raw(r) => (r.dtype, r.shape),
        ResidentEntrySpec::Int4(t) => (rw::DTYPE_INT4_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Int8(t) => (rw::DTYPE_INT8_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Int1(t) => (rw::DTYPE_INT1_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Int2(t) => (rw::DTYPE_INT2_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Int5(t) => (rw::DTYPE_INT5_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Int6(t) => (rw::DTYPE_INT6_AFFINE, (t.rows, t.cols, 0, 0)),
        ResidentEntrySpec::Lamq(t) => (rw::DTYPE_LAMQ, (t.rows, t.cols, 0, 0)),
    }
}

/// Every head tensor's shape against the trunk tensor it mirrors: a head
/// layer tensor against the same suffix on the trunk's last full-attention
/// layer, the mixer against the trunk's final mixer. `mtp.fc` and the two
/// pre-fc norms have no trunk twin and are checked against the arch.
fn check_head_shapes(
    head: &[ResidentEntrySpec],
    trunk: &[ResidentEntrySpec],
    arch: &ArchConfig,
) -> Result<(), String> {
    let n = arch.num_layers as usize;
    let last_full = (0..n)
        .rev()
        .find(|&l| !arch.layer_is_linear(l))
        .ok_or("install has no full-attention layer")?;
    let trunk_shape = |name: &str| {
        trunk
            .iter()
            .find(|e| entry_name(e) == name)
            .map(|e| entry_dtype_shape(e).1)
    };
    let hidden = arch.hidden_size as u32;
    let wide = (arch.hidden_size * arch.hyper_connections.mult) as u32;
    let head_prefix = format!("language_model.model.layers.{n}.");
    for e in head {
        let name = entry_name(e);
        let shape = entry_dtype_shape(e).1;
        let want = if let Some(suffix) = name.strip_prefix(&head_prefix) {
            let twin = format!("language_model.model.layers.{last_full}.{suffix}");
            Some(trunk_shape(&twin).ok_or_else(|| {
                format!("head tensor {name} has no trunk twin {twin} to check its shape against")
            })?)
        } else if let Some(suffix) = name.strip_prefix("mtp.hyper_connection_mixer.") {
            let twin = format!("language_model.model.hyper_connection_mixer.{suffix}");
            Some(trunk_shape(&twin).ok_or_else(|| format!("install lacks {twin}"))?)
        } else {
            match name {
                "mtp.fc.weight" => Some((hidden, 2 * hidden, 0, 0)),
                "mtp.pre_fc_norm_embedding.weight" => Some((hidden, 0, 0, 0)),
                "mtp.pre_fc_norm_hidden.weight" => Some((wide, 0, 0, 0)),
                other => return Err(format!("unexpected head tensor {other}")),
            }
        };
        if let Some(want) = want {
            if shape != want {
                return Err(format!(
                    "head tensor {name} has shape {shape:?}, expected {want:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Clones every regular file under `src` into `dst`, recursively, except the
/// relative paths in `skip`. Refuses symlinks rather than following them.
fn clone_tree(src: &Path, dst: &Path, rel: &Path, skip: &[&str]) -> Result<usize, String> {
    let mut count = 0;
    let dir = src.join(rel);
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .map_err(|e| format!("reading {}: {e}", dir.display()))?
        .collect::<Result<_, _>>()
        .map_err(|e| format!("reading {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let relative = rel.join(entry.file_name());
        let kind = entry
            .file_type()
            .map_err(|e| format!("stat {}: {e}", relative.display()))?;
        if kind.is_symlink() {
            return Err(format!(
                "{} is a symlink; refusing to clone an install that links outside itself",
                src.join(&relative).display()
            ));
        }
        if kind.is_dir() {
            std::fs::create_dir_all(dst.join(&relative))
                .map_err(|e| format!("creating {}: {e}", dst.join(&relative).display()))?;
            count += clone_tree(src, dst, &relative, skip)?;
            continue;
        }
        let rel_str = relative.to_string_lossy();
        if skip.iter().any(|s| *s == rel_str) {
            continue;
        }
        std::fs::copy(src.join(&relative), dst.join(&relative))
            .map_err(|e| format!("cloning {rel_str}: {e}"))?;
        count += 1;
    }
    Ok(count)
}

fn read_json_capped(path: &Path, cap: u64) -> Result<serde_json::Value, String> {
    use std::io::Read as _;
    let file = std::fs::File::open(path).map_err(|e| format!("opening {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    if bytes.len() as u64 > cap {
        return Err(format!("{} exceeds {cap} bytes", path.display()));
    }
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes `out_dir`: `source_dir`'s install plus the head in `head_gguf`.
/// See the module doc. `out_dir` must not exist; it is assembled under
/// `<out_dir>.partial` and renamed into place only after the new manifest,
/// layout and resident index load back through model-io.
pub fn graft_qwen4exp_mtp_head(
    source_dir: &Path,
    head_gguf: &Path,
    out_dir: &Path,
    progress: impl FnMut(&str),
) -> Result<MtpGraftReport, String> {
    let source = FileRangeSource::open(head_gguf)
        .map_err(|e| format!("opening {}: {e}", head_gguf.display()))?;
    graft_qwen4exp_mtp_head_from(
        source_dir,
        &source,
        &head_gguf.display().to_string(),
        out_dir,
        progress,
    )
}

/// [`graft_qwen4exp_mtp_head`] with the head read from any [`RangeSource`]:
/// the catalog streams it over HTTP ranges rather than staging a 2 GB file.
/// `head_label` names the source in errors.
pub fn graft_qwen4exp_mtp_head_from(
    source_dir: &Path,
    source: &dyn RangeSource,
    head_label: &str,
    out_dir: &Path,
    mut progress: impl FnMut(&str),
) -> Result<MtpGraftReport, String> {
    if out_dir.exists() {
        return Err(format!("{} already exists", out_dir.display()));
    }
    let source_canon = source_dir
        .canonicalize()
        .map_err(|e| format!("{}: {e}", source_dir.display()))?;
    let partial = PathBuf::from(format!("{}.partial", out_dir.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists (an earlier graft did not finish); remove it first",
            partial.display()
        ));
    }

    let arch = crate::manifest_peek::peek_manifest_arch(source_dir)?;
    if arch.family != ModelFamily::Qwen4Exp {
        return Err(format!(
            "{} is a {} install; this graft is qwen4exp only",
            source_dir.display(),
            arch.family.as_str()
        ));
    }
    let n = arch.num_layers as usize;
    let manifest_path = source_dir.join("manifest.json");
    let mut manifest = read_json_capped(&manifest_path, model_io::DEFAULT_MAX_BYTES)?;
    let layout_path = source_dir.join("packed_experts").join("layout.json");
    let mut layout = read_json_capped(
        &layout_path,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )?;
    if layout.get("mtpLayers").is_some() {
        return Err(format!(
            "{} already carries an MTP head layer",
            source_dir.display()
        ));
    }
    if layout["numLayers"].as_u64() != Some(n as u64)
        || manifest["numLayers"].as_u64() != Some(n as u64)
    {
        return Err("install's layout/manifest numLayers disagree with its arch".to_string());
    }
    let experts_per_layer = layout["expertsPerLayer"]
        .as_u64()
        .ok_or("layout.json lacks expertsPerLayer")? as usize;
    // Full validation of the source before anything is read off the GGUF.
    model_io::load_manifest(source_dir, &arch, model_io::DEFAULT_MAX_BYTES)
        .map_err(|e| format!("source manifest: {e}"))?;

    let raw_header = crate::ranged_download::fetch_gguf_header(source)
        .map_err(|e| format!("reading {head_label} header: {e}"))?;
    check_head_metadata(&raw_header, &arch)?;
    let header = defuse::split_merged_weights(&raw_header).map_err(|e| e.to_string())?;
    let header = &*header;
    let plan = plan::classify(header, ModelFamily::Qwen4Exp, n).map_err(|e| e.to_string())?;
    let head_prefix = format!("blk.{n}.");
    let head_names: Vec<&str> = plan
        .resident
        .iter()
        .copied()
        .filter(|name| name.starts_with(&head_prefix))
        .collect();
    let mut skipped: Vec<String> = plan
        .resident
        .iter()
        .filter(|name| !name.starts_with(&head_prefix))
        .map(|name| format!("{name} (trunk tensor in the head file; the install's own is kept)"))
        .collect();
    skipped.extend(plan.ignored.iter().cloned());
    if plan.mtp_routed.is_empty() || head_names.is_empty() {
        return Err(format!(
            "{head_label} carries no complete qwen4exp head block {n}: {}",
            plan.ignored.join("; ")
        ));
    }
    if !plan.routed.is_empty() {
        return Err("head GGUF carries trunk routed experts; expected a head-only file".into());
    }
    progress(&format!(
        "head block {n}: {} resident tensors, {} routed",
        head_names.len(),
        plan.mtp_routed.len()
    ));

    let mut entries = crate::resident_reader::read_resident_entries(source_dir)?;
    let head_layer_prefix = format!("language_model.model.layers.{n}.");
    if let Some(e) = entries.iter().find(|e| {
        let name = entry_name(e);
        name.starts_with("mtp.") || name.starts_with(&head_layer_prefix)
    }) {
        return Err(format!(
            "{} already carries head tensor {}",
            source_dir.display(),
            entry_name(e)
        ));
    }
    progress(&format!(
        "reused {} resident tensors from {}",
        entries.len(),
        source_dir.display()
    ));

    let (head_entries, lossy) = transcode::resident_entries(header, source, &arch, &head_names)
        .map_err(|e| e.to_string())?;
    for (name, count) in &lossy {
        progress(&format!(
            "WARNING {name}: {count} values lost precision converting to BF16"
        ));
    }
    check_head_shapes(&head_entries, &entries, &arch)?;
    let resident: Vec<GraftedTensor> = head_entries
        .iter()
        .map(|e| {
            let (dtype, shape) = entry_dtype_shape(e);
            GraftedTensor {
                name: entry_name(e).to_string(),
                dtype,
                shape,
            }
        })
        .collect();

    let (blobs, stride) = plan::plan_mtp_layer(header, source, &arch, &plan, n)
        .map_err(|e| e.to_string())?
        .ok_or("head plan has no routed experts")?;
    let expert_roles = blobs
        .experts
        .first()
        .map(|e| {
            e.sub_tensors
                .iter()
                .map(|s| (s.role.clone(), s.dtype.clone(), s.shape.clone()))
                .collect()
        })
        .unwrap_or_default();
    let expert_file = format!("layer_{n:02}.bin");
    let (layer_bytes, layer_entry) = crate::gturbo_writer::layers::build_layer_file(
        &blobs,
        stride,
        experts_per_layer,
        &expert_file,
    )
    .map_err(|e| e.to_string())?;
    drop(blobs);

    // Assemble under `.partial`; nothing below touches `source_dir`.
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    if partial
        .canonicalize()
        .map_err(|e| e.to_string())?
        .starts_with(&source_canon)
    {
        let _ = std::fs::remove_dir(&partial);
        return Err("the output directory may not live inside the source install".into());
    }
    let result = (|| -> Result<usize, String> {
        let cloned = clone_tree(
            source_dir,
            &partial,
            Path::new(""),
            &[
                "manifest.json",
                "model_weights.bin",
                "packed_experts/layout.json",
            ],
        )?;
        progress(&format!("cloned {cloned} unchanged files"));
        if partial.join("packed_experts").join(&expert_file).exists() {
            return Err(format!(
                "source install already has packed_experts/{expert_file}"
            ));
        }
        let layer_path = partial.join("packed_experts").join(&expert_file);
        std::fs::write(&layer_path, &layer_bytes)
            .map_err(|e| format!("{}: {e}", layer_path.display()))?;

        layout["mtpLayers"] = serde_json::Value::Array(vec![layer_entry]);
        let new_layout = partial.join("packed_experts").join("layout.json");
        std::fs::write(&new_layout, serde_json::to_vec_pretty(&layout).unwrap())
            .map_err(|e| format!("{}: {e}", new_layout.display()))?;

        entries.extend(head_entries);
        let weights_path = partial.join("model_weights.bin");
        (|| -> std::io::Result<()> {
            let file = std::fs::File::create(&weights_path)?;
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            crate::resident_writer::write_resident_weights_bin_mixed(&entries, &mut w)?;
            w.flush()
        })()
        .map_err(|e| format!("{}: {e}", weights_path.display()))?;
        progress("model_weights.bin written");

        for relative in [
            "model_weights.bin".to_string(),
            "packed_experts/layout.json".to_string(),
            format!("packed_experts/{expert_file}"),
        ] {
            manifest["files"][&relative] =
                crate::gturbo_writer::manifest::manifest_file_entry(&partial, &relative)
                    .map_err(|e| e.to_string())?;
        }
        std::fs::write(
            partial.join("manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .map_err(|e| format!("manifest.json: {e}"))?;

        // Read the result back the way the runtime will before publishing it.
        model_io::load_manifest(&partial, &arch, model_io::DEFAULT_MAX_BYTES)
            .map_err(|e| format!("new manifest: {e}"))?;
        model_io::load_packed_experts_layout(
            &partial,
            model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
        )
        .map_err(|e| format!("new layout: {e}"))?;
        let mtp = model_io::load_packed_experts_mtp_layers(
            &partial,
            model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
        )
        .map_err(|e| format!("new mtpLayers: {e}"))?;
        if mtp.len() != 1 || mtp[0].layer != n {
            return Err(format!("new mtpLayers reads back as {} layers", mtp.len()));
        }
        let index = model_io::load_resident_index(&partial.join("model_weights.bin"))
            .map_err(|e| format!("new resident index: {e}"))?;
        if !index.entries.contains_key("mtp.fc.weight") {
            return Err("new resident index lacks mtp.fc.weight".into());
        }
        Ok(cloned)
    })();
    let cloned = match result {
        Ok(c) => c,
        Err(e) => {
            // Only the partial directory this call created is removed.
            let _ = std::fs::remove_dir_all(&partial);
            return Err(e);
        }
    };
    std::fs::rename(&partial, out_dir)
        .map_err(|e| format!("renaming into {}: {e}", out_dir.display()))?;
    progress(&format!("install written to {}", out_dir.display()));
    Ok(MtpGraftReport {
        out_dir: out_dir.to_path_buf(),
        resident,
        expert_file,
        expert_stride: stride,
        expert_roles,
        skipped,
        cloned,
    })
}
