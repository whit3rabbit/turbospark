//! Catalog, model inspection, recommendations, and installation C ABI entry points.

use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::libraries::{
    coded, install_fault, parse_options, refuse_while_busy, refuse_while_moving, require_listed,
    store_fault,
};
use crate::abi::{self, guard_result};
use crate::models::{self, TS_INSTALL_BYTES, TS_INSTALL_STAGE};
use crate::strings;
use crate::{TsInstallCallback, TsRecommendCallback};

/// Returns the active process-local model store root.
#[no_mangle]
pub unsafe extern "C" fn ts_store_root_get(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let root = catalog::default_root().ok_or_else(|| {
            (
                abi::TS_ERR_INVALID_ARGUMENT,
                "neither TURBOSPARK_HOME nor HOME is set".to_string(),
            )
        })?;
        let root = root.to_string_lossy();
        strings::emit(&root, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Sets or clears the active process-local model store root.
/// Null and empty values restore environment-based resolution.
#[no_mangle]
pub unsafe extern "C" fn ts_store_root_set(root: *const c_char) -> c_int {
    guard_result(|| {
        let root =
            strings::optional(root, "root").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        catalog::set_default_root(root.map(Path::new).map(Path::to_path_buf))
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// The catalog, as a JSON array, each row carrying an `installed` flag.
#[no_mangle]
pub unsafe extern "C" fn ts_catalog_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let json = models::catalog_json().map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// What is installed in `~/.turbospark`, as a JSON array.
#[no_mangle]
pub unsafe extern "C" fn ts_installed_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let json = models::installed_json().map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// What valid image-generation installs are present in `~/.turbospark`.
#[no_mangle]
pub unsafe extern "C" fn ts_image_installed_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let json = models::image_installed_json().map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Valid image-generation installs under a folder outside the managed store.
/// Scans the folder and its immediate subdirectories, or resolves one install
/// bundle passed directly. Never deletes or modifies anything.
#[no_mangle]
pub unsafe extern "C" fn ts_image_installed_in_json(
    root: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let root =
            strings::required(root, "root").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = models::image_installed_in_json(std::path::Path::new(root))
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Deletes one valid image-generation install of This Mac by path or
/// unambiguous alias. A library's image is deleted by its install id
/// ([`ts_image_delete_install`]). Refused as `busy` while an install or a
/// move runs.
#[no_mangle]
pub unsafe extern "C" fn ts_image_delete(identifier: *const c_char) -> c_int {
    guard_result(|| {
        let identifier = strings::required(identifier, "identifier")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        refuse_while_busy("delete a model")?;
        models::delete_image(identifier).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// The curated image-generation catalog, including the pinned source rows.
#[no_mangle]
pub unsafe extern "C" fn ts_image_catalog_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let json = models::image_catalog_json().map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Downloads and packs one curated image-generation catalog row into This
/// Mac. [`ts_image_install_with_options`] picks the library.
#[no_mangle]
pub unsafe extern "C" fn ts_image_install(
    alias: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| run_image_install(alias, std::ptr::null(), cb, userdata, result_json))
}

/// [`ts_image_install`] into the library `options_json` names
/// (`{"library": "<id>"}`; see [`destination`]).
#[no_mangle]
pub unsafe extern "C" fn ts_image_install_with_options(
    alias: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| run_image_install(alias, options_json, cb, userdata, result_json))
}

unsafe fn run_image_install(
    alias: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> Result<(), (c_int, String)> {
    if result_json.is_null() {
        return Err((
            abi::TS_ERR_INVALID_ARGUMENT,
            "resultJson must not be null".to_string(),
        ));
    }
    let alias = strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    refuse_while_moving()?;
    let library = destination(options_json)?;
    struct Sink(TsInstallCallback, *mut c_void);
    unsafe impl Send for Sink {}
    unsafe impl Sync for Sink {}
    let sink = Arc::new(Sink(cb, userdata));
    let bytes_sink = Arc::clone(&sink);
    let on_bytes: Arc<dyn Fn(u64, u64) + Send + Sync> = Arc::new(move |done, total| {
        if let Some(f) = bytes_sink.0 {
            unsafe {
                f(
                    bytes_sink.1,
                    TS_INSTALL_BYTES,
                    std::ptr::null(),
                    0,
                    done,
                    total,
                )
            };
        }
    });
    let json = models::image_install(
        alias,
        library.as_deref(),
        |line| {
            if let Some(f) = sink.0 {
                unsafe {
                    f(
                        sink.1,
                        TS_INSTALL_STAGE,
                        line.as_ptr() as *const c_char,
                        line.len(),
                        0,
                        0,
                    )
                };
            }
        },
        on_bytes,
    )
    .map_err(install_fault)?;
    strings::emit(&json, result_json).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
}

/// The install options of the entry points that take a destination.
///
/// Unknown keys are refused, as `ts_audio_install_with_options` refuses them,
/// so a misspelt `library` cannot quietly install into This Mac.
#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct DestinationOptions {
    /// The id of the library to install into, as `ts_libraries_json` lists
    /// it. "internal", an absent key and `null` are This Mac.
    #[serde(default)]
    library: Option<String>,
}

/// The library `options_json` names, `None` for This Mac. NULL and an empty
/// string are no options, like every optional string in this crate. A library
/// the list does not have is refused as `unknown_library` here, before any
/// install work, so the app gets the code and not a bare message.
unsafe fn destination(options_json: *const c_char) -> Result<Option<String>, (c_int, String)> {
    let options: DestinationOptions = match strings::optional(options_json, "options")
        .map_err(|message| (abi::TS_ERR_INVALID_ARGUMENT, message))?
    {
        Some(json) => parse_options(json)?,
        None => DestinationOptions::default(),
    };
    require_listed(options.library.as_deref())?;
    Ok(options.library)
}

/// Deletes an installed model of This Mac by alias and drops its directory.
/// An alias held by an install in a library is refused as `use_install_id`:
/// an alias says nothing of where the install is, and a library's install is
/// deleted by [`ts_model_delete_install`], which places it where its library
/// is now. Refused as `busy` while an install or a move runs.
#[no_mangle]
pub unsafe extern "C" fn ts_model_delete(alias: *const c_char) -> c_int {
    guard_result(|| {
        let alias =
            strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        refuse_while_busy("delete a model")?;
        models::delete(alias).map_err(|error| match error {
            models::DeleteError::Store(error) => store_fault(&error),
            models::DeleteError::InLibrary { alias, library } => coded(
                "use_install_id",
                &format!(
                    "{alias:?} is installed in the library {library:?}; delete it by its \
                     install id"
                ),
            ),
        })
    })
}

/// Ranks curated models by hardware fit on this machine.
#[no_mangle]
pub unsafe extern "C" fn ts_recommend_json(
    context_window: u32,
    options_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    recommend_json_impl(
        context_window,
        options_json,
        None,
        std::ptr::null_mut(),
        out,
    )
}

/// Ranks curated models while reporting completed header probes.
#[no_mangle]
pub unsafe extern "C" fn ts_recommend_progress_json(
    context_window: u32,
    options_json: *const c_char,
    cb: TsRecommendCallback,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> c_int {
    recommend_json_impl(context_window, options_json, cb, userdata, out)
}

unsafe fn recommend_json_impl(
    context_window: u32,
    options_json: *const c_char,
    cb: TsRecommendCallback,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let ctx = if context_window == 0 {
            None
        } else {
            Some(context_window)
        };
        // NULL, empty and `{}` all mean "everything default", which is
        // `relaxed` -- the tier every frozen row in `models.json` was measured
        // under, so a caller that passes nothing gets rankings that match
        // those rows. Read through the same helper `ts_session_open` uses, so
        // the two options bags cannot disagree about what absent means.
        let options =
            abi::parse_json_or_default::<crate::wire::RecommendOptions>(options_json, "options")?;
        let guard = crate::wire::load_guard(&options.load_guard)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let slots = crate::wire::expert_cache_slots(&options.expert_cache_slots)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let draft = models::DraftRequest::parse(
            &options.speculation,
            options.speculative_drafter.as_deref(),
        )
        .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = models::recommend_json_with_progress(
            ctx,
            slots,
            guard,
            options.probe,
            &draft,
            |done, total| {
                if let Some(f) = cb {
                    unsafe { f(userdata, done, total) };
                }
            },
        )
        .map_err(|e| (abi::TS_ERR_GENERATE, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Probes a Hugging Face repository by header alone: kilobytes, seconds, no
/// download. `repo` is `owner/name` or `owner/name@revision`.
#[no_mangle]
pub unsafe extern "C" fn ts_probe_json(
    repo: *const c_char,
    file: *const c_char,
    sidecar_repo: *const c_char,
    options_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let repo =
            strings::required(repo, "repo").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let file =
            strings::optional(file, "file").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let sidecars = strings::optional(sidecar_repo, "sidecarRepo")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        // NULL, empty and `{}` mean the same defaults `ts_recommend_json`
        // takes, so a host that fits a curated row and a probed repository
        // side by side compares two numbers rather than two configurations.
        let options =
            abi::parse_json_or_default::<crate::wire::ProbeOptions>(options_json, "options")?;
        let guard = crate::wire::load_guard(&options.load_guard)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let slots = crate::wire::expert_cache_slots(&options.expert_cache_slots)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let context = options.context_window.filter(|c| *c > 0);
        let json = models::probe_json(repo, file, sidecars, context, slots, guard)
            .map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Searches Hugging Face for text models. One list request: no repository is
/// probed, so every row carries advisory metadata only (format tags, the
/// architecture string the Hub read) and never claims a model runs. Pair it
/// with `ts_hub_check_json` on the row the user selects.
///
/// `query` is required and at least two characters. `options_json` may be
/// NULL, "" or "{}".
#[no_mangle]
pub unsafe extern "C" fn ts_hub_search_json(
    query: *const c_char,
    options_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let query =
            strings::required(query, "query").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let options =
            abi::parse_json_or_default::<crate::wire::HubSearchOptions>(options_json, "options")?;
        let json = models::hub_search_json(query, &options)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// The compatibility verdict for ONE Hugging Face repository, as a state a
/// host can render: `runnable`, `refused` (with the probe's own reason),
/// `needsAuth` or `unavailable`. The last two are not verdicts on the
/// checkpoint. Unlike `ts_probe_json` this never fails for a repository with
/// several GGUF files or none; it reports them.
///
/// Reads the file list, one GGUF header or `config.json`, and for
/// safetensors a HEAD per shard: seconds for a repository the user picked,
/// not for every row of a search. `repo` is `owner/name` or
/// `owner/name@revision`.
#[no_mangle]
pub unsafe extern "C" fn ts_hub_check_json(
    repo: *const c_char,
    options_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let repo =
            strings::required(repo, "repo").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let options =
            abi::parse_json_or_default::<crate::wire::HubCheckOptions>(options_json, "options")?;
        let guard = crate::wire::load_guard(&options.load_guard)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let slots = crate::wire::expert_cache_slots(&options.expert_cache_slots)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let context = options.context_window.filter(|c| *c > 0);
        let json = models::hub_check_json(
            repo,
            options.sidecar_hint.as_deref(),
            options.file.as_deref(),
            context,
            slots,
            guard,
        )
        .map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// What a longer context window would cost an INSTALLED model.
///
/// A different question from `ts_recommend_json`'s and NOT derivable from it:
/// KV is not linear in the window, so multiplying one figure is 3.5x high on
/// a sliding-window family.
#[no_mangle]
pub unsafe extern "C" fn ts_context_ladder_json(
    model_path: *const c_char,
    options_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let path = strings::required(model_path, "modelPath")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let options =
            abi::parse_json_or_default::<crate::wire::ProbeOptions>(options_json, "options")?;
        let guard = crate::wire::load_guard(&options.load_guard)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let slots = crate::wire::expert_cache_slots(&options.expert_cache_slots)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let draft = models::DraftRequest::parse(
            &options.speculation,
            options.speculative_drafter.as_deref(),
        )
        .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = models::context_ladder_json(path, slots, guard, &draft)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Every `.gguf` a Hugging Face repository publishes, as JSON, best quality
/// first. One API call, no header reads, no download.
///
/// Carries no fit: see `models::repo_variants_json`. Pair it with
/// `ts_probe_json` on the file the user picks.
#[no_mangle]
pub unsafe extern "C" fn ts_repo_variants_json(
    repo: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let repo =
            strings::required(repo, "repo").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = models::repo_variants_json(repo).map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// What a `.gguf` control vector declares: hidden size, covered blocks, and
/// the mode and architecture the file itself names. No model, no session, no
/// network -- a vector is ~1.3 MB and this is milliseconds.
///
/// A GUI needs this BEFORE it offers a vector against an install, so it can
/// say "this file is 4096 wide and your model is 5120" rather than letting
/// `ts_session_open` fail minutes into a load. It reads the same parser
/// `ts_session_open` reads, so the two cannot disagree about what a file
/// means.
#[no_mangle]
pub unsafe extern "C" fn ts_control_vector_info_json(
    path: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let path =
            strings::required(path, "path").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = models::control_vector_info_json(path)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Whether `--kv-bits` would be accepted for an install with these arch facts,
/// answered by the same rule `ts_session_open` applies. `layer_mask` is the
/// manifest's `fullAttentionLayerMask` (one byte per layer: 1 full attention,
/// 0 sliding window), `num_layers` its `numLayers`. Returns 1 or 0, never an
/// error: an unreadable fact is a "no", the safe direction.
#[no_mangle]
pub unsafe extern "C" fn ts_kv_quant_supported(
    full_head_dim: i64,
    layer_mask: *const u8,
    layer_mask_len: usize,
    num_layers: usize,
) -> c_int {
    abi::guard_value(0, || {
        if layer_mask.is_null() || layer_mask_len == 0 || num_layers == 0 {
            return 0;
        }
        // Open refuses a manifest whose mask is not one entry per layer, so
        // a mismatch is a "no" here too. The `isize` bound is what
        // `from_raw_parts` requires; past it the slice itself is undefined.
        if layer_mask_len != num_layers || layer_mask_len > isize::MAX as usize {
            return 0;
        }
        let mask = std::slice::from_raw_parts(layer_mask, layer_mask_len);
        models::kv_quant_supported(full_head_dim, mask, num_layers) as c_int
    })
}

/// What a model family can do, as JSON, from its persisted
/// `ModelFamily::as_str` spelling:
/// `{"family","known","steeringSupported","anePrefillSupported"}`.
/// `anePrefillSupported` is the family and this build only; whether `Auto`
/// turns it on also needs `ts_chip_supports_ane_prefill`.
/// A family this build does not recognise is `known: false` with every
/// capability false rather than an error.
#[no_mangle]
pub unsafe extern "C" fn ts_family_capabilities_json(
    family: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let family =
            strings::required(family, "family").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&models::family_capabilities_json(family), out)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// What `ts_session_open` would do with an `expertResidency` request
/// (`auto`, `streamed` or `mapped`) on the install at `path`, without opening
/// it: `{"applicable","requested","resolved","refusal"}`. `applicable` is
/// false on an install with no routed experts (send `auto`). `resolved` is
/// `"streamed"` or `"mapped"` when the open would take the request, and null
/// with `refusal` naming why when it would refuse it (a family with no mapped
/// arm, or an expert table past Metal's working set). Always `applicable:
/// false` off macOS, where nothing decodes.
#[no_mangle]
pub unsafe extern "C" fn ts_expert_residency_for_install_json(
    path: *const c_char,
    requested: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let path =
            strings::required(path, "path").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let requested = strings::required(requested, "requested")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        #[cfg(target_os = "macos")]
        let json = models::expert_residency_for_install_json(path, requested)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        #[cfg(not(target_os = "macos"))]
        let json = {
            let _ = path;
            serde_json::json!({
                "applicable": false,
                "requested": requested,
                "resolved": null,
                "refusal": null,
            })
            .to_string()
        };
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Whether a session opened on the install at `path` with default options
/// would speculate, without opening it or loading weights. See
/// `turbospark.h` for the JSON shape. Always unavailable off macOS.
#[no_mangle]
pub unsafe extern "C" fn ts_install_speculation_json(
    path: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let path =
            strings::required(path, "path").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        #[cfg(target_os = "macos")]
        let json = models::install_speculation_json(path)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        #[cfg(not(target_os = "macos"))]
        let json = {
            let _ = path;
            models::speculation_preflight_json(Some(
                "speculative decoding runs only on macOS".to_string(),
            ))
        };
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Returns 1 if the host chip is an Apple Silicon M4 or newer capable of ANE prefill,
/// 0 otherwise.
#[no_mangle]
pub unsafe extern "C" fn ts_chip_supports_ane_prefill() -> c_int {
    abi::guard_value(0, || {
        #[cfg(target_os = "macos")]
        {
            runtime::hardware_supports_ane_prefill() as c_int
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    })
}

/// The `(downloadBytes, installBytes)` an install of `alias` will cost, as
/// JSON, so a GUI can warn about space and show a determinate bar before the
/// walk starts.
#[no_mangle]
pub unsafe extern "C" fn ts_install_bytes_json(
    alias: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let alias =
            strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let (download, install) =
            models::install_bytes(alias).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json = format!(r#"{{"downloadBytes":{download},"installBytes":{install}}}"#);
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Installs the catalog row `alias`. Blocks for the whole walk (minutes to
/// tens of minutes). A later call reuses verified network ranges when the
/// repository revision is immutable; conversion may restart.
///
/// `cb` receives `TS_INSTALL_STAGE` lines on the calling thread and
/// `TS_INSTALL_BYTES` updates **from worker threads, concurrently**. A
/// caller whose callback touches shared state must synchronise it.
///
/// Installs into This Mac. [`ts_install_with_options`] picks the library.
#[no_mangle]
pub unsafe extern "C" fn ts_install(
    alias: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| run_install(alias, std::ptr::null(), cb, userdata, result_json))
}

/// [`ts_install`] into the library `options_json` names
/// (`{"library": "<id>"}`; see [`destination`]).
#[no_mangle]
pub unsafe extern "C" fn ts_install_with_options(
    alias: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| run_install(alias, options_json, cb, userdata, result_json))
}

unsafe fn run_install(
    alias: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> Result<(), (c_int, String)> {
    // Checked before any work: discovering an invalid result pointer only
    // after a multi-minute download and conversion would waste the walk,
    // even when a later retry can reuse its verified network ranges.
    if result_json.is_null() {
        return Err((
            abi::TS_ERR_INVALID_ARGUMENT,
            "resultJson must not be null".to_string(),
        ));
    }
    let alias = strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    refuse_while_moving()?;
    let library = destination(options_json)?;

    // The raw pointer has to cross into worker threads for the byte
    // callback. `Send + Sync` is asserted here rather than assumed, and
    // the header states the matching obligation on the caller: the
    // callback must tolerate concurrent invocation.
    struct Sink(TsInstallCallback, *mut c_void);
    unsafe impl Send for Sink {}
    unsafe impl Sync for Sink {}
    let sink = Arc::new(Sink(cb, userdata));

    let bytes_sink = Arc::clone(&sink);
    let downloaded = AtomicU64::new(0);
    let total = models::install_bytes(alias)
        .map(|(download, _)| download)
        .unwrap_or(0);
    let on_bytes: Arc<dyn Fn(u64) + Send + Sync> = Arc::new(move |bytes: u64| {
        // The range source reports chunk deltas; the ABI promises cumulative bytes.
        let done = downloaded.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if let Some(f) = bytes_sink.0 {
            unsafe {
                f(
                    bytes_sink.1,
                    TS_INSTALL_BYTES,
                    std::ptr::null(),
                    0,
                    done,
                    total,
                )
            };
        }
    });

    let json = models::install(
        alias,
        library.as_deref(),
        |line| {
            if let Some(f) = sink.0 {
                unsafe {
                    f(
                        sink.1,
                        TS_INSTALL_STAGE,
                        line.as_ptr() as *const c_char,
                        line.len(),
                        0,
                        0,
                    )
                };
            }
        },
        on_bytes,
    )
    .map_err(install_fault)?;
    strings::emit(&json, result_json).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
}

/// Probes and installs an arbitrary Hugging Face repository into This Mac.
/// [`ts_install_repo_with_options`] picks the library.
#[no_mangle]
pub unsafe extern "C" fn ts_install_repo(
    repo: *const c_char,
    alias: *const c_char,
    file: *const c_char,
    sidecar_repo: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        run_install_repo(
            repo,
            alias,
            file,
            sidecar_repo,
            std::ptr::null(),
            cb,
            userdata,
            result_json,
        )
    })
}

/// [`ts_install_repo`] into the library `options_json` names
/// (`{"library": "<id>"}`; see [`destination`]).
#[no_mangle]
pub unsafe extern "C" fn ts_install_repo_with_options(
    repo: *const c_char,
    alias: *const c_char,
    file: *const c_char,
    sidecar_repo: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        run_install_repo(
            repo,
            alias,
            file,
            sidecar_repo,
            options_json,
            cb,
            userdata,
            result_json,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_install_repo(
    repo: *const c_char,
    alias: *const c_char,
    file: *const c_char,
    sidecar_repo: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> Result<(), (c_int, String)> {
    // Checked before any work, for `ts_install`'s reason: an invalid
    // result pointer discovered only after download and conversion wastes
    // the walk even when verified network ranges can be reused.
    if result_json.is_null() {
        return Err((
            abi::TS_ERR_INVALID_ARGUMENT,
            "resultJson must not be null".to_string(),
        ));
    }
    let repo = strings::required(repo, "repo").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    let alias = strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    let file = strings::optional(file, "file").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    let sidecars = strings::optional(sidecar_repo, "sidecarRepo")
        .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
    refuse_while_moving()?;
    let library = destination(options_json)?;

    struct Sink(TsInstallCallback, *mut c_void);
    unsafe impl Send for Sink {}
    unsafe impl Sync for Sink {}
    let sink = Arc::new(Sink(cb, userdata));

    let bytes_sink = Arc::clone(&sink);
    let downloaded = AtomicU64::new(0);
    let on_bytes: Arc<dyn Fn(u64) + Send + Sync> = Arc::new(move |bytes: u64| {
        // The range source reports chunk deltas; the ABI promises cumulative bytes.
        let done = downloaded.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if let Some(f) = bytes_sink.0 {
            unsafe { f(bytes_sink.1, TS_INSTALL_BYTES, std::ptr::null(), 0, done, 0) };
        }
    });

    let json = models::install_repo(
        repo,
        alias,
        file,
        sidecars,
        library.as_deref(),
        |line| {
            if let Some(f) = sink.0 {
                unsafe {
                    f(
                        sink.1,
                        TS_INSTALL_STAGE,
                        line.as_ptr() as *const c_char,
                        line.len(),
                        0,
                        0,
                    )
                };
            }
        },
        on_bytes,
    )
    .map_err(install_fault)?;
    strings::emit(&json, result_json).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
}

/// Installs Inkling 2 Mini from a local LookAtMyQuant release directory or an
/// Inkling 2 GGUF at `path` as `alias`. `tokenizer_from` (nullable) names a
/// directory holding the tokenizer files, required for a GGUF. `options_json`
/// picks the library as for [`ts_install_repo_with_options`]. Progress
/// arrives as `TS_INSTALL_STAGE` lines; the result is the recorded row.
#[no_mangle]
pub unsafe extern "C" fn ts_install_local_with_options(
    path: *const c_char,
    alias: *const c_char,
    tokenizer_from: *const c_char,
    options_json: *const c_char,
    cb: TsInstallCallback,
    userdata: *mut c_void,
    result_json: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        if result_json.is_null() {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "resultJson must not be null".to_string(),
            ));
        }
        let path =
            strings::required(path, "path").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let alias =
            strings::required(alias, "alias").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let tokenizer_from = strings::optional(tokenizer_from, "tokenizerFrom")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        refuse_while_moving()?;
        let library = destination(options_json)?;
        let json = models::install_local(path, alias, tokenizer_from, library.as_deref(), |line| {
            if let Some(f) = cb {
                unsafe {
                    f(
                        userdata,
                        TS_INSTALL_STAGE,
                        line.as_ptr() as *const c_char,
                        line.len(),
                        0,
                        0,
                    )
                };
            }
        })
        .map_err(install_fault)?;
        strings::emit(&json, result_json).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Whether `path` is a local Inkling 2 source `ts_install_local_with_options`
/// takes, as JSON: `{"kind": "lamq" | "gguf" | null, "family":
/// "inkling2_loop" | null, "needsTokenizer": bool}`. Reads only a manifest or
/// a GGUF header. An unreadable path is an error; any other file is kind null.
#[no_mangle]
pub unsafe extern "C" fn ts_local_install_kind_json(
    path: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let path =
            strings::required(path, "path").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json =
            models::local_install_kind_json(path).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Signals every in-flight install walk (`ts_install`, `ts_install_repo`)
/// to stop. Returns 1 when at least one walk was running and has been
/// signalled, 0 when nothing was running.
///
/// The walk notices at its next step boundary or ranged chunk read --
/// seconds, not tensor boundaries -- and returns `install cancelled`
/// through its own callback/error path. Cancellation does NOT resume or
/// keep progress: the walk dies the same death a network failure gives it,
/// and the partial install directory is exactly as usable (it is not).
/// An install in flight when this fires still runs its own completion
/// path, so a caller that needs to know the walk has exited can compare
/// `ts_installs_finished` before and after.
#[no_mangle]
pub unsafe extern "C" fn ts_install_cancel() -> c_int {
    abi::guard_value(0, || i32::from(models::cancel_active_installs() > 0))
}

/// Parks active installs at their next checkpoint, preserving in-process work.
#[no_mangle]
pub unsafe extern "C" fn ts_install_pause() -> c_int {
    abi::guard_value(0, || i32::from(models::pause_active_installs() > 0))
}

/// Releases paused installs. Cancellation cannot be reversed by this call.
#[no_mangle]
pub unsafe extern "C" fn ts_install_resume() -> c_int {
    abi::guard_value(0, || i32::from(models::resume_active_installs() > 0))
}

/// How many install walks have finished (any outcome) since process start.
/// Read it twice around a `ts_install_cancel` to confirm the cancelled
/// walk actually exited rather than being wedged inside a blocking read.
#[no_mangle]
pub unsafe extern "C" fn ts_installs_finished() -> u32 {
    abi::guard_value(0, || models::installs_finished() as u32)
}

/// Reads the currently resolved Hugging Face token. If a token is found,
/// writes a newly-allocated string to `*out` (free with `ts_string_free`).
/// If no token is set, sets `*out` to NULL and returns `TS_OK`.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_token_get(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "output pointer must not be null".to_string(),
            ));
        }
        if let Some(token) = catalog::resolve_hf_token(None) {
            strings::emit(&token, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
        } else {
            *out = std::ptr::null_mut();
            Ok(())
        }
    })
}

/// Reads the currently resolved Hugging Face token and its source origin.
/// If a token is found, writes JSON to `*out` (free with `ts_string_free`):
///   {"token": "...", "source": "..."}
/// If no token is set, sets `*out` to NULL and returns `TS_OK`.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_token_info_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err((
                abi::TS_ERR_INVALID_ARGUMENT,
                "output pointer must not be null".to_string(),
            ));
        }
        if let Some((token, source)) = catalog::resolve_hf_token_with_source(None) {
            let json = serde_json::json!({
                "token": token,
                "source": source.label(),
            });
            let text =
                serde_json::to_string(&json).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
            strings::emit(&text, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
        } else {
            *out = std::ptr::null_mut();
            Ok(())
        }
    })
}

/// Saves a Hugging Face token to the local store (~/.turbospark/hf_token).
#[no_mangle]
pub unsafe extern "C" fn ts_hf_token_set(token: *const c_char) -> c_int {
    guard_result(|| {
        let token =
            strings::required(token, "token").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let store =
            catalog::Store::default_store().map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        store
            .set_hf_token(token)
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Clears the Hugging Face token from the local store.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_token_clear() -> c_int {
    guard_result(|| {
        let store =
            catalog::Store::default_store().map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        store
            .clear_hf_token()
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Validates a Hugging Face token against the whoami-v2 API.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_token_validate_json(
    token: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let token =
            strings::required(token, "token").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let status = catalog::validate_hf_token(token);
        let json = serde_json::to_string(&status).map_err(|e| (abi::TS_ERR_JSON, e.to_string()))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Reads the current Hugging Face mirror base URL into `*out`.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_endpoint_get(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let endpoint = catalog::hf_endpoint();
        strings::emit(&endpoint, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Sets or clears the Hugging Face mirror base URL ($HF_ENDPOINT).
/// Passing NULL or an empty string removes the override, resetting to default.
#[no_mangle]
pub unsafe extern "C" fn ts_hf_endpoint_set(endpoint: *const c_char) -> c_int {
    guard_result(|| {
        let ep = strings::optional(endpoint, "endpoint")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        match ep {
            Some(url) if !url.trim().is_empty() => {
                catalog::set_hf_endpoint_override(Some(url.trim().to_string()));
            }
            _ => {
                catalog::set_hf_endpoint_override(None);
            }
        }
        Ok(())
    })
}

/// Resolves a model alias or relative directory path into its canonical on-disk install path.
/// If the model exists on disk, writes the path string to `*out` (free with `ts_string_free`).
/// If the model cannot be resolved or does not exist, returns `TS_ERR_OPEN`.
#[no_mangle]
pub unsafe extern "C" fn ts_model_resolve_path(
    model_or_alias: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let arg = strings::required(model_or_alias, "modelOrAlias")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let path = catalog::resolve_model_arg(arg);
        if path.exists() {
            let s = path.to_string_lossy().into_owned();
            strings::emit(&s, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
        } else {
            Err((
                abi::TS_ERR_OPEN,
                format!("model '{arg}' could not be resolved or directory does not exist"),
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A manifest whose mask length is not `numLayers` is refused at open
    /// (`model_io` arch validation), so the predicate must answer no too.
    /// The slice is formed from a real buffer here, so every case is defined.
    #[test]
    fn kv_quant_supported_refuses_a_mask_length_that_is_not_num_layers() {
        let mask = [1u8; 8];
        unsafe {
            assert_eq!(ts_kv_quant_supported(128, mask.as_ptr(), 4, 4), 1);
            assert_eq!(ts_kv_quant_supported(128, mask.as_ptr(), 8, 1), 0);
            assert_eq!(ts_kv_quant_supported(128, mask.as_ptr(), 3, 4), 0);
        }
    }

    /// A length past `isize::MAX` cannot back a slice; it must be refused
    /// before `from_raw_parts`, even when `num_layers` agrees with it.
    #[test]
    fn kv_quant_supported_refuses_a_length_past_isize_max() {
        let mask = [1u8; 1];
        unsafe {
            for len in [isize::MAX as usize + 1, usize::MAX] {
                assert_eq!(ts_kv_quant_supported(128, mask.as_ptr(), len, len), 0);
            }
        }
    }
}
