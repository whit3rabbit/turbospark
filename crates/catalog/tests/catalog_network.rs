//! The catalog's rot guard: does every row still describe a real artifact?
//!
//! ```sh
//! cargo test -p turbospark-catalog --test catalog_network --release -- --ignored --nocapture
//! ```
//!
//! **This is `arch_registry_network.rs`'s discipline applied to the catalog,
//! and for the same reason.** A table of strings about published files decays
//! silently: nothing fails when a repository is renamed, a sidecar list
//! changes, or a `main`-pinned GGUF is re-uploaded a quantization better. The
//! result is a table that reads as authoritative and sends a user into a
//! twenty-minute stream that 404s at the end.
//!
//! Costs file lists and HEAD requests, plus GGUF headers for shard discovery.
//! Downloads no weight payloads.
//! That budget is deliberate: a guard that costs a download is a guard nobody
//! runs.
//!
//! Three things it checks, in increasing order of what they would cost to
//! find the hard way:
//!
//! 1. **Every sidecar named in the row EXISTS in the repository it names.**
//!    This is the `qwen38` failure (AGENTS.md Gotcha 47) turned into a
//!    seconds-long test rather than a re-stream.
//! 2. **The weights file exists and is the size the row records.** For a
//!    `main`-pinned row, the size is the ONLY fingerprint there is, so this
//!    is what notices a re-upload at all.
//! 3. **A GGUF row's architecture string is what the row's family implies.**
//!    Reads the header, which is a few MB off a 20 GB file.

use turbospark_catalog::{Catalog, Client, ImageCatalog, RepoRef, SourceKind};

/// How far a recorded `download_bytes` may sit from the published size before
/// it is a finding rather than drift.
///
/// **Two percent, because every row's figure was read off THIS test's own
/// HEAD requests rather than estimated from a listing page.** An earlier draft
/// carried round numbers and a 10% tolerance, which is a fingerprint that
/// cannot detect anything: `mixtral`'s "26 GB" sat 9.4% from its real
/// 28,448,468,384 and would have absorbed an entire re-quantization. If a row
/// here is ever added by hand, run this test and paste the published figure
/// back rather than widening the tolerance.
const SIZE_TOLERANCE: f64 = 0.02;

#[test]
#[ignore = "network: file lists, HEAD requests, and GGUF headers per catalog row"]
fn every_row_still_names_files_that_exist_at_the_size_it_records() {
    let catalog = Catalog::embedded().expect("catalog");
    let client = Client::new();
    let mut findings = Vec::new();

    for entry in catalog.entries() {
        let weights = entry.weights_ref();
        eprintln!("\n=== {} ({weights})", entry.alias);

        let files = match client.file_list(&weights) {
            Ok(f) => f,
            Err(e) => {
                findings.push(format!("{}: cannot list {weights}: {e}", entry.alias));
                continue;
            }
        };

        // The weights themselves.
        let present = match (&entry.source.kind, &entry.source.file) {
            (SourceKind::Gguf, Some(file)) => files.iter().any(|f| f == file),
            _ => {
                let shards: Vec<&String> = files
                    .iter()
                    .filter(|f| f.ends_with(".safetensors"))
                    .collect();
                if shards.is_empty() {
                    findings.push(format!("{}: no .safetensors in {weights}", entry.alias));
                    continue;
                }
                true
            }
        };
        if !present {
            findings.push(format!(
                "{}: {:?} is gone from {weights}",
                entry.alias,
                entry.source.file.as_deref().unwrap_or("?")
            ));
            continue;
        }

        // The size, which for a `main`-pinned row is the only fingerprint.
        // An Inkling 2 row installs through the whole-file route, which
        // downloads its own file list (the original checkpoint without the
        // DSpark drafter, a LookAtMyQuant release with its JSON and npz), so
        // it is measured the way it installs.
        let published: u64 = if turbospark_catalog::is_inkling2_row(entry) {
            match turbospark_catalog::detect_inkling2_repo(
                &client,
                &weights,
                entry.source.file.as_deref(),
                None,
            ) {
                Ok(Some(source)) => source.download_bytes(),
                Ok(None) => {
                    findings.push(format!(
                        "{}: {weights} no longer resolves to an Inkling 2 source",
                        entry.alias
                    ));
                    continue;
                }
                Err(error) => {
                    findings.push(format!(
                        "{}: Inkling 2 detection failed: {error}",
                        entry.alias
                    ));
                    continue;
                }
            }
        } else {
            match entry.source.kind {
                // Probe shares split discovery with installation. A HEAD on just
                // the first filename would undercount a split catalog artifact.
                SourceKind::Gguf => match turbospark_catalog::probe(
                    &client,
                    &weights,
                    entry.source.file.as_deref(),
                    None,
                ) {
                    Ok(report) => report.download_bytes.unwrap_or(0),
                    Err(error) => {
                        findings.push(format!(
                            "{}: GGUF shard validation failed: {error}",
                            entry.alias
                        ));
                        continue;
                    }
                },
                SourceKind::Mlx => files
                    .iter()
                    .filter(|f| f.ends_with(".safetensors"))
                    .filter_map(|f| client.content_length(&weights.file_url(f)).ok().flatten())
                    .sum(),
                SourceKind::Lamq => {
                    findings.push(format!(
                        "{}: a lamq row outside the Inkling 2 family has no install route",
                        entry.alias
                    ));
                    continue;
                }
            }
        };
        // A policy overlay sits outside the weights' folder and is pinned by
        // content, so each file's size must match exactly.
        let mut published = published;
        for file in entry.policy.iter().flat_map(|policy| &policy.files) {
            let url = weights.with_subfolder(None).file_url(&file.path);
            let size = client.content_length(&url).ok().flatten();
            published += size.unwrap_or(0);
            if size != Some(file.size) {
                findings.push(format!(
                    "{}: {} is {size:?} bytes, pinned at {}",
                    entry.alias, file.path, file.size
                ));
            }
        }

        // **A VISION-TOWER ROW'S `download_bytes` IS NOT COMPARABLE TO THE
        // WHOLE-REPO SHARD SUM ABOVE.** A tower row's weights repository is
        // the FULL trunk-plus-tower checkpoint (`mlx-community/Qwen3.8-27B-4bit`
        // for `qwen38-vision-tower`), because that is where the tower's
        // tensors live; `published` for an Mlx row is the sum of every
        // `.safetensors` shard in that repo, tens of gigabytes, where the
        // row's own `download_bytes` deliberately records only the tower's
        // OWN tensor bytes (`fetch_prefixed_shards` reads per-tensor ranges,
        // never a whole shard). Comparing the two would read every real
        // pull as catastrophically wrong when nothing has drifted -- the
        // quantities are different by construction, not by rot. This skip
        // still lets the loop above catch the finding that DOES apply to a
        // tower row: the repo going missing, or losing its `.safetensors`
        // files entirely.
        if entry.kind == turbospark_catalog::EntryKind::VisionTower {
            eprintln!(
                "  size      skipped for a vision-tower row: recorded {} is the tower's \
                 own tensor bytes, not the whole repo's shard sum",
                entry.download_bytes
            );
        } else if published > 0 {
            let drift = (published as f64 - entry.download_bytes as f64).abs()
                / entry.download_bytes.max(1) as f64;
            eprintln!(
                "  size      recorded {}, published {} ({:+.1}%)",
                entry.download_bytes,
                published,
                100.0 * (published as f64 - entry.download_bytes as f64)
                    / entry.download_bytes.max(1) as f64
            );
            if drift > SIZE_TOLERANCE {
                findings.push(format!(
                    "{}: download_bytes {} against a published {published} ({:.1}% out). \
                     On a row pinned at `main` this is what a re-upload looks like.",
                    entry.alias,
                    entry.download_bytes,
                    100.0 * drift
                ));
            }
        }

        // The sidecars, in the repository the row names for them.
        let sidecars = entry.sidecars_ref();
        match client.file_list(&sidecars) {
            Ok(have) => {
                let missing: Vec<&String> = entry
                    .sidecars
                    .files
                    .iter()
                    .filter(|want| !have.iter().any(|h| h == *want))
                    // Some repositories nest this one in another file, which
                    // the installer handles. Ask it instead of the listing.
                    .filter(|want| {
                        *want != "preprocessor_config.json"
                            || turbospark_catalog::fetch_preprocessor_config(
                                &client,
                                &sidecars,
                                entry.kind == turbospark_catalog::EntryKind::VisionTower,
                            )
                            .is_err()
                    })
                    .collect();
                eprintln!(
                    "  sidecars  {} in {sidecars}{}",
                    entry.sidecars.files.len(),
                    if missing.is_empty() {
                        String::new()
                    } else {
                        format!(", MISSING {missing:?}")
                    }
                );
                if !missing.is_empty() {
                    findings.push(format!(
                        "{}: {sidecars} does not have {missing:?}. A pull would stream \
                         the weights and then fail on this.",
                        entry.alias
                    ));
                }
            }
            Err(e) => findings.push(format!("{}: cannot list {sidecars}: {e}", entry.alias)),
        }

        // A grafted head GGUF, at the revision the row pins for it.
        if let Some((mtp, file)) = entry
            .mtp
            .as_ref()
            .and_then(|m| m.file.as_ref().map(|f| (m, f)))
        {
            let head = RepoRef::new(&mtp.repo, &mtp.revision);
            match client.file_list(&head) {
                Ok(have) if have.iter().any(|h| h == file) => {
                    eprintln!("  mtp head  {file} in {head}");
                }
                Ok(_) => findings.push(format!(
                    "{}: {file:?} is gone from {head}; a pull would stream the trunk and \
                     then fail on the head",
                    entry.alias
                )),
                Err(e) => findings.push(format!("{}: cannot list {head}: {e}", entry.alias)),
            }
        }
    }

    assert!(
        findings.is_empty(),
        "the catalog has drifted from what is published:\n  {}",
        findings.join("\n  ")
    );
}

#[test]
#[ignore = "network: verifies the pinned Diffusers image source file set"]
fn every_image_row_still_names_its_pinned_source_files() {
    let catalog = ImageCatalog::embedded().expect("image catalog");
    let client = Client::new();
    let mut failures = Vec::new();
    for entry in catalog.entries() {
        let repo = RepoRef::new(&entry.model_id, &entry.revision);
        match client.file_list(&repo) {
            Ok(files) => {
                for required in &entry.required_files {
                    if !files.iter().any(|file| file == required) {
                        failures.push(format!("{}: missing {required}", entry.alias));
                    }
                }
            }
            Err(error) => failures.push(format!("{}: {error}", entry.alias)),
        }
    }
    assert!(
        failures.is_empty(),
        "image catalog drifted:\n{}",
        failures.join("\n")
    );
}

/// A GGUF row's architecture string, read off the real header.
///
/// Separate from the test above because it costs a few MB per row rather than
/// a HEAD, and because it is the check that would catch a repository swapping
/// which MODEL sits behind a filename -- the failure the size check cannot
/// see when two models happen to quantize to similar sizes.
#[test]
#[ignore = "network: reads the real GGUF header of every gguf row"]
fn every_gguf_row_still_declares_the_architecture_its_family_implies() {
    let catalog = Catalog::embedded().expect("catalog");
    let client = Client::new();
    let mut findings = Vec::new();

    for entry in catalog.entries() {
        let (SourceKind::Gguf, Some(file)) = (entry.source.kind, &entry.source.file) else {
            continue;
        };
        let weights = RepoRef::new(&entry.source.repo, &entry.source.revision);
        let report = match turbospark_catalog::probe(&client, &weights, Some(file), None) {
            Ok(r) => r,
            Err(e) => {
                findings.push(format!("{}: {e}", entry.alias));
                continue;
            }
        };
        let declared = report.architecture.as_deref().unwrap_or("<none>");
        let family = report.family.map(|f| f.as_str()).unwrap_or("<none>");
        eprintln!(
            "{:<12} declares {declared:<10} -> family {family} (row says {})",
            entry.alias, entry.family
        );
        if family != entry.family {
            findings.push(format!(
                "{}: the file's {declared:?} resolves to family {family}, but the row \
                 says {}",
                entry.alias, entry.family
            ));
        }
    }

    assert!(
        findings.is_empty(),
        "gguf rows disagree with their files:\n  {}",
        findings.join("\n  ")
    );
}
