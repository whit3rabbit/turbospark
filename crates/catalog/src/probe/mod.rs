//! The detection mechanism: decide what this engine would make of an
//! arbitrary Hugging Face repository, reading KB rather than GB.
//!
//! **This is the part that scales past the curated table.** The catalog says
//! what has been run; the probe says what COULD be run, off the same headers
//! the repack walk reads first anyway. Everything it does was already this
//! repo's practice, done by hand once per bring-up (`docs/NEW_MODEL.md`
//! Phase 0, ROADMAP's "no download" probes); this is that practice as a
//! command.
//!
//! Four gates, and the order is cheapest-first so a refusal costs the least
//! possible:
//!
//! 1. **File list** (one JSON GET). Decides GGUF or safetensors and finds
//!    which tokenizer sidecars EXIST, rather than guessing a list.
//! 2. **Architecture**. `repack::gguf_arch_support` for GGUF,
//!    `repack::config_json_family` for safetensors. A recognized-but-unported
//!    architecture gets the registry's own `needs` clause, which is a
//!    different and much more useful message than "unknown".
//! 3. **Quantization**. Per-block-type for GGUF against
//!    `model_io::EXECUTABLE_GGUF_TYPES`; the effective `(bits, group_size)`
//!    pair for MLX affine against `repack::is_supported_affine_shape`.
//! 4. **Expert granularity**. Reported for every MoE candidate and gating
//!    nothing, because it is a fit question rather than a correctness one --
//!    Mixtral is CORRECT here and wants 54.5 GiB of slot cache. This is the
//!    multiplication that was available off the header before Mixtral's 26 GB
//!    download and was not done (AGENTS.md Gotcha 36).
//!
//! **Two traps this file exists to avoid re-hitting.** F32/F16/BF16 are
//! transcoded at repack time and never reach a dispatch, so checking them
//! against `EXECUTABLE_GGUF_TYPES` marks every real candidate blocked -- that
//! is exactly what `scopes_the_dense_llama_candidates`' first run did
//! (`crates/repack/CLAUDE.md` Gotcha 5). And a ggml type this port cannot
//! SIZE is reported as unsized rather than as zero bytes, because an unknown
//! bucket rendered as zero sorts to the bottom of a share column, which is
//! the exact inverse of its real rank, and once made an imatrix file look 76%
//! Q8_0.

mod gguf;
mod safetensors;
mod types;

use crate::hf::{Client, RepoRef};

pub use gguf::evaluate_gguf;
pub use safetensors::evaluate_config;
pub use types::*;

use gguf::probe_gguf;
use safetensors::probe_safetensors;

/// The file to look for, and whether to ignore the repository's GGUFs.
///
/// Naming a published `.safetensors` file asks for the safetensors checkpoint
/// as a whole: that walk reads every shard, so the name selects no one file.
fn select_format<'a>(
    files: &[String],
    want_file: Option<&'a str>,
    kind: Option<crate::SourceKind>,
) -> (Option<&'a str>, bool) {
    match want_file {
        Some(name) if name.ends_with(".safetensors") && files.iter().any(|f| f == name) => {
            (None, true)
        }
        Some(name) => (Some(name), false),
        None => (None, kind == Some(crate::SourceKind::Mlx)),
    }
}

/// Probe `repo`, optionally forcing which `.gguf` file to look at when the
/// repository offers several quantizations.
pub fn probe(
    client: &Client,
    repo: &RepoRef,
    want_file: Option<&str>,
    sidecar_repo: Option<&RepoRef>,
) -> Result<ProbeReport, String> {
    probe_as(client, repo, want_file, sidecar_repo, None)
}

/// [`probe`] for a caller that already knows the source's format, such as a
/// catalog row. A repository can publish safetensors and GGUFs side by side,
/// and without `kind` the GGUFs win.
pub fn probe_as(
    client: &Client,
    repo: &RepoRef,
    want_file: Option<&str>,
    sidecar_repo: Option<&RepoRef>,
    kind: Option<crate::SourceKind>,
) -> Result<ProbeReport, String> {
    let files = client.file_list(repo)?;
    let (want_file, safetensors_only) = select_format(&files, want_file, kind);
    // A projector or draft head beside the model is not a candidate, but one
    // named outright is still read, and refused by its own header.
    let ggufs: Vec<&String> = files
        .iter()
        .filter(|f| f.ends_with(".gguf") && !crate::quant::is_companion_gguf(f))
        .filter(|_| !safetensors_only)
        .collect();
    let has_safetensors = files.iter().any(|f| f.ends_with(".safetensors"));

    // A LookAtMyQuant Inkling release (a `manifest.json` and no GGUF) has no
    // streamed walk; it is answered by the whole-file route's own report.
    if want_file.is_none() && ggufs.is_empty() && files.iter().any(|f| f == "manifest.json") {
        if let Some(source) = crate::inkling2_repo::detect_inkling2_repo(client, repo, None, None)?
        {
            return Ok(crate::inkling2_repo::probe_report(&source));
        }
    }

    // A repository can hold both; the explicit file wins, then GGUF, because
    // a repo publishing GGUF is publishing it as the artifact.
    let mut report = if let Some(name) = want_file {
        if !files.iter().any(|f| f == name) {
            return Err(format!(
                "{repo} has no file named {name:?}. It offers: {}",
                summarize(&ggufs)
            ));
        }
        probe_gguf(client, repo, name)?
    } else if !ggufs.is_empty() {
        if ggufs.len() > 1 {
            return Err(format!(
                "{repo} offers {} GGUF files; name one with --file. It offers: {}",
                ggufs.len(),
                summarize(&ggufs)
            ));
        }
        probe_gguf(client, repo, ggufs[0])?
    } else if is_peft_adapter(&files) {
        probe_adapter(client, repo)?
    } else if has_safetensors {
        let mut report = probe_safetensors(client, repo, &files)?;
        if let Some(dir) = bundled_adapter(&files) {
            report.warnings.push(unapplied_adapter_warning(repo, dir));
        }
        report
    } else {
        return Err(format!(
            "{repo} has neither a .gguf nor a .safetensors file that holds a model, so \
             there is nothing here this port could install."
        ));
    };

    // An Inkling 2 GGUF installs through the whole-file route, which reads
    // the file end to end; its own report replaces the architecture refusal.
    if report.kind == crate::SourceKind::Gguf
        && crate::inkling2_repo::is_inkling2_gguf_arch(report.architecture.as_deref())
    {
        let file = report.file.clone();
        if let Some(source) =
            crate::inkling2_repo::detect_inkling2_repo(client, repo, file.as_deref(), sidecar_repo)?
        {
            return Ok(crate::inkling2_repo::probe_report(&source));
        }
    }

    // The original Inkling 2 checkpoint and its MLX conversions have no
    // streamed walk either (their intakes read every expert of a layer);
    // the whole-file route's report replaces the registry refusal.
    if report.kind != crate::SourceKind::Gguf
        && report.architecture.as_deref() == Some("inkling2_loop")
    {
        if let Some(source) =
            crate::inkling2_repo::detect_inkling2_repo(client, repo, None, sidecar_repo)?
        {
            return Ok(crate::inkling2_repo::probe_report(&source));
        }
    }

    // Sidecars come from a different repository for every GGUF row, because
    // a GGUF carries llama.cpp's tokenizer representation rather than an HF
    // `tokenizer.json`. Probing the weights repo for them would report every
    // GGUF as tokenizer-less.
    let sidecar_files = match sidecar_repo {
        Some(other) => client.file_list(other)?,
        None => files,
    };
    check_sidecars(
        &mut report,
        &sidecar_files,
        client,
        sidecar_repo.unwrap_or(repo),
    );
    Ok(report)
}

/// What a pull of `repo` leaves out when it does not merge the LoRA in `dir`.
/// [`crate::install::gate`] drops this exact text for a plan that does.
pub(crate) fn unapplied_adapter_warning(repo: &RepoRef, dir: &str) -> String {
    format!(
        "{repo} keeps a LoRA adapter in {dir}/, and this install does not apply it, so the \
         result can differ from the model the card describes. If the catalog lists this model \
         (`turbospark-model list`), pull it by its alias, which merges the adapter."
    )
}

/// The folder of a repository that ships a LoRA beside its own weights.
/// `--repo` installs the weights alone, and the result talks like a finished
/// model, so the probe has to say what is missing.
fn bundled_adapter(files: &[String]) -> Option<&str> {
    files.iter().find_map(|f| {
        let dir = f.strip_suffix("/adapter_config.json")?;
        // The base's own adapter names MLX or PEFT weights at this level; a
        // router or other add-on sits deeper.
        let has = |n: &str| files.iter().any(|x| *x == format!("{dir}/{n}"));
        (!dir.contains('/') && (has("adapters.safetensors") || has("adapter_model.safetensors")))
            .then_some(dir)
    })
}

/// A PEFT adapter repository: the adapter files and no `config.json` of its
/// own (a merged checkpoint carries one).
pub(crate) fn is_peft_adapter(files: &[String]) -> bool {
    let has = |n: &str| files.iter().any(|f| f == n);
    has("adapter_config.json") && has("adapter_model.safetensors") && !has("config.json")
}

/// Probe a LoRA adapter by probing the BASE it names and adding the merge.
///
/// The base must be a family quantize-on-install admits (the merge happens
/// in BF16, then the result is quantized as it streams), and the adapter must
/// use only features `repack::lora_merge` reproduces exactly. Whether every
/// targeted module exists in the base is checked by the install itself,
/// against the shard headers it fetches anyway.
fn probe_adapter(client: &Client, repo: &RepoRef) -> Result<ProbeReport, String> {
    let text = String::from_utf8(client.get(&repo.file_url("adapter_config.json"))?)
        .map_err(|e| format!("adapter_config.json of {repo} is not UTF-8: {e}"))?;
    let cfg =
        repack::lora_merge::parse_adapter_config(&text).map_err(|e| format!("{repo}: {e}"))?;
    let base = cfg.base_model.clone().ok_or_else(|| {
        format!("{repo}: adapter_config.json names no base_model_name_or_path to merge into")
    })?;
    let base = RepoRef::parse(&base).map_err(|e| format!("{repo}: base model {base:?}: {e}"))?;
    let base_files = client.file_list(&base)?;
    let mut report = probe_safetensors(client, &base, &base_files)?;
    let adapter_bytes = client
        .content_length(&repo.file_url("adapter_model.safetensors"))
        .ok()
        .flatten()
        .unwrap_or(0);
    if let Some(family) = report.family {
        if !repack::quantize_on_install::family_admits_quantize_on_install(family) {
            report.refuse(format!(
                "{repo} is a LoRA adapter on {base}, a {} model; merging adapters is only \
                 wired for families that quantize on install",
                family.as_str()
            ));
        }
    }
    report.download_bytes = report.download_bytes.map(|b| b + adapter_bytes);
    report.warnings.push(format!(
        "{repo} is a LoRA adapter (r={}, alpha={}): the install downloads the BASE {base} in \
         full precision, merges the adapter, and quantizes to 4-bit while streaming. The \
         adapter's own files are {adapter_bytes} bytes of the download total.",
        cfg.rank, cfg.alpha
    ));
    report.adapter = Some(repo.clone());
    Ok(report)
}

fn summarize(names: &[&String]) -> String {
    if names.is_empty() {
        return "nothing".to_string();
    }
    names
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Fill in which sidecars the repository has, and where a chat template
/// would come from.
///
/// **A template hides in two places and the split does not follow family**
/// (AGENTS.md Gotcha 41): HF moved it out of `tokenizer_config.json`'s
/// `chat_template` key into a standalone `chat_template.jinja` partway
/// through, and llama.cpp's converter still writes the old one. Reporting
/// only the file made every GGUF-derived install look template-less, and a
/// template-less instruction-tuned model is fed its dialect's fallback
/// framing, which produces fluent output that is not an answer.
fn check_sidecars(report: &mut ProbeReport, files: &[String], client: &Client, repo: &RepoRef) {
    for name in KNOWN_SIDECARS {
        if files.iter().any(|f| f == name) {
            report.sidecars_present.push(name.to_string());
        } else {
            report.sidecars_missing.push(name.to_string());
        }
    }

    if !report
        .sidecars_present
        .iter()
        .any(|f| f == "tokenizer.json")
    {
        report.refuse(format!(
            "{repo} has no tokenizer.json. This port loads an HF tokenizer, so a \
             checkpoint without one needs --sidecar-repo pointing at the checkpoint \
             this artifact was converted from."
        ));
        return;
    }

    if report
        .sidecars_present
        .iter()
        .any(|f| f == "chat_template.jinja")
    {
        report.chat_template = Some("chat_template.jinja".to_string());
        return;
    }
    // HF's other standalone spelling: `{"chat_template": "..."}`. The
    // Qwen2.5-VL conversions ship the vision-aware template here while their
    // `tokenizer_config.json` still carries the text-only Qwen2.5 one, so
    // reporting the config key would name the template that cannot render an
    // image.
    if report
        .sidecars_present
        .iter()
        .any(|f| f == "chat_template.json")
    {
        report.chat_template = Some("chat_template.json".to_string());
        return;
    }

    // The FETCH happens here, where a `Client` is in scope; the DECISION is
    // a pure function below, so the auth-failure branch (catalog Gotcha 12)
    // is testable with a mock `Result` and no HTTP round trip -- the same
    // split `evaluate_gguf`/`evaluate_config` already make for the gates
    // above them (this file's own module doc).
    let fetch = report
        .sidecars_present
        .iter()
        .any(|f| f == "tokenizer_config.json")
        .then(|| client.get_optional(&repo.file_url("tokenizer_config.json")));
    resolve_chat_template(report, fetch);
}

/// Decide the `chat_template` verdict from what fetching
/// `tokenizer_config.json` returned, or `None` when the sidecar list never
/// had that file at all.
///
/// **AN AUTH FAILURE IS NOT A CONFIRMED ABSENCE.** `Client::get_optional`
/// returns `Err` for anything other than 200/404, which on a gated
/// repository with no `HF_TOKEN` is a 401 -- silent evidence of nothing. It
/// gets its OWN warning rather than falling into the generic "no chat
/// template found" line, which would read as a fact about the checkpoint
/// rather than about this request. Measured directly: probing
/// `meta-llama/Meta-Llama-3-8B-Instruct` (gated) unauthenticated reports
/// `NONE FOUND`; with `HF_TOKEN` set, `tokenizer_config.json:chat_template`.
fn resolve_chat_template(report: &mut ProbeReport, fetch: Option<Result<Option<Vec<u8>>, String>>) {
    match fetch {
        Some(Ok(Some(bytes))) => {
            let has_key = serde_json::from_slice::<serde_json::Value>(&bytes)
                .ok()
                .and_then(|v| v.get("chat_template").cloned())
                .is_some();
            if has_key {
                report.chat_template = Some("tokenizer_config.json:chat_template".to_string());
                return;
            }
        }
        Some(Ok(None)) | None => {}
        Some(Err(e)) => {
            report.warnings.push(format!(
                "could not check tokenizer_config.json for a chat_template key: {e}. \
                 This may be a gated repository refusing an unauthenticated request \
                 (export HF_TOKEN) rather than a checkpoint that genuinely has none."
            ));
            return;
        }
    }
    report.warnings.push(
        "no chat template found in either place, so an instruction-tuned checkpoint will \
         fall back to its dialect's framing. That produces fluent output that is not an \
         answer (AGENTS.md Gotcha 41)."
            .to_string(),
    );
}

#[cfg(test)]
mod chat_template_resolution_tests {
    use super::*;

    /// No `evaluate_gguf`/`evaluate_config` call in this crate builds a
    /// `ProbeReport` for a case this narrow (only `warnings` and
    /// `chat_template` are read below), so this constructs one field by
    /// field, matching `evaluate_gguf`'s own construction in `gguf.rs`.
    fn blank_report() -> ProbeReport {
        ProbeReport {
            repo: RepoRef::new("owner/name", "main"),
            kind: crate::SourceKind::Gguf,
            file: None,
            download_bytes: None,
            architecture: None,
            family: None,
            arch: None,
            types: Vec::new(),
            affine: None,
            mxfp4: false,
            expert_stride: None,
            trained_context: None,
            sidecars_present: Vec::new(),
            sidecars_missing: Vec::new(),
            chat_template: None,
            verdict: Verdict::Runnable,
            adapter: None,
            speculation: None,
            warnings: Vec::new(),
        }
    }

    /// The bug this whole function exists to fix: a 401 must NOT read as
    /// the generic "no chat template found" warning, which states something
    /// false about the checkpoint. It gets its own warning naming `HF_TOKEN`.
    #[test]
    fn an_http_error_gets_its_own_warning_naming_hf_token() {
        let mut report = blank_report();
        resolve_chat_template(
            &mut report,
            Some(Err("GET https://x: HTTP 401".to_string())),
        );
        assert_eq!(report.chat_template, None);
        assert_eq!(report.warnings.len(), 1, "{:?}", report.warnings);
        assert!(
            report.warnings[0].contains("HF_TOKEN"),
            "the auth-failure warning must point at the fix: {:?}",
            report.warnings[0]
        );
        assert!(
            !report.warnings[0].contains("no chat template found in either place"),
            "the generic absence warning must not also fire: {:?}",
            report.warnings[0]
        );
    }

    /// A genuine 404 (or no `tokenizer_config.json` in the sidecar list at
    /// all) is the one case that gets the generic warning -- this is what
    /// the auth-failure case above must NOT be confused with.
    #[test]
    fn a_confirmed_absence_gets_the_generic_warning() {
        for fetch in [Some(Ok(None)), None] {
            let mut report = blank_report();
            resolve_chat_template(&mut report, fetch);
            assert_eq!(report.chat_template, None);
            assert_eq!(report.warnings.len(), 1, "{:?}", report.warnings);
            assert!(
                report.warnings[0].contains("no chat template found in either place"),
                "{:?}",
                report.warnings[0]
            );
        }
    }

    #[test]
    fn a_chat_template_key_present_resolves_and_warns_nothing() {
        let mut report = blank_report();
        let body = br#"{"chat_template": "{{ messages }}"}"#.to_vec();
        resolve_chat_template(&mut report, Some(Ok(Some(body))));
        assert_eq!(
            report.chat_template.as_deref(),
            Some("tokenizer_config.json:chat_template")
        );
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    }

    /// A `tokenizer_config.json` that parses but carries no `chat_template`
    /// key is a CONFIRMED absence (not an error), so it takes the generic
    /// warning same as a 404 -- the fetch succeeded and the key is not there.
    #[test]
    fn a_tokenizer_config_with_no_chat_template_key_is_a_confirmed_absence() {
        let mut report = blank_report();
        let body = br#"{"bos_token": "<s>"}"#.to_vec();
        resolve_chat_template(&mut report, Some(Ok(Some(body))));
        assert_eq!(report.chat_template, None);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("no chat template found in either place"));
    }
}

#[cfg(test)]
mod select_format_tests {
    use super::select_format;
    use crate::SourceKind;

    /// `SimeronAI/Marlin-4B` publishes both formats in one repository.
    #[test]
    fn a_repo_with_both_formats_follows_the_callers_choice() {
        let files: Vec<String> = ["a-Q4_K_M.gguf", "a-IQ3_M.gguf", "model.safetensors"]
            .map(String::from)
            .to_vec();
        assert_eq!(select_format(&files, None, None), (None, false));
        assert_eq!(
            select_format(&files, None, Some(SourceKind::Gguf)),
            (None, false)
        );
        assert_eq!(
            select_format(&files, None, Some(SourceKind::Mlx)),
            (None, true)
        );
        assert_eq!(
            select_format(&files, Some("model.safetensors"), None),
            (None, true)
        );
        assert_eq!(
            select_format(&files, Some("a-IQ3_M.gguf"), None),
            (Some("a-IQ3_M.gguf"), false)
        );
        // A misspelled name still reaches the "has no file named" refusal.
        assert_eq!(
            select_format(&files, Some("typo.safetensors"), None),
            (Some("typo.safetensors"), false)
        );
    }
}

#[cfg(test)]
mod bundled_adapter_tests {
    use super::bundled_adapter;

    /// The file lists of `pewdsiepie/Ajax-9B-MLX-4bit` and its siblings.
    #[test]
    fn a_folder_holding_both_adapter_files_is_found_and_a_nested_one_is_not() {
        let find = |names: &[&str]| {
            let files: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            bundled_adapter(&files).map(str::to_string)
        };
        let config = "ajax-adapter/adapter_config.json";
        for weights in ["adapters.safetensors", "adapter_model.safetensors"] {
            assert_eq!(
                find(&[
                    "model.safetensors",
                    config,
                    &format!("ajax-adapter/{weights}")
                ]),
                Some("ajax-adapter".to_string())
            );
        }
        assert_eq!(find(&["model.safetensors", config]), None);
        assert_eq!(
            find(&[
                "router/add-on/adapter_config.json",
                "router/add-on/adapters.safetensors"
            ]),
            None
        );
    }
}
