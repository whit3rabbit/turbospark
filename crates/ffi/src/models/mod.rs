//! The model-management surface: browse, probe, install.
//!
//! Portable. Nothing here decodes, so a GUI can list the catalog and install
//! a model on a platform where it could not then run one -- which is the
//! honest behaviour, since the artifact is the same either way.
//!
//! The catalog and store rows are `crates/catalog`'s own `Serialize` types
//! passed straight through, so a GUI's rows and `turbospark-model list`'s
//! rows are the same data and cannot drift. `ProbeReport` is NOT
//! `Serialize` (it carries an `ArchConfig` and a `ModelFamily`), so its
//! projection below is written by hand -- deliberately narrow, since a GUI
//! needs the verdict and the arithmetic behind it rather than the whole
//! config.

mod capabilities;
mod catalog;
mod control_vector;
mod fit;
mod hub;
mod image_install;
mod install;
pub(crate) use install::{ActiveInstall, ActiveMove};
mod probe;

#[cfg(not(target_os = "macos"))]
pub(crate) use capabilities::speculation_preflight_json;
#[cfg(target_os = "macos")]
pub(crate) use capabilities::{expert_residency_for_install_json, install_speculation_json};
pub(crate) use capabilities::{family_capabilities_json, kv_quant_supported};
pub(crate) use catalog::{
    catalog_json, delete, delete_image, image_installed_in_json, image_installed_json,
    install_bytes, installed_json, DeleteError,
};
pub use control_vector::control_vector_info_json;
pub(crate) use fit::{context_ladder_json, recommend_json_with_progress, DraftRequest};
pub(crate) use hub::{hub_check_json, hub_search_json};
pub(crate) use image_install::{catalog_json as image_catalog_json, install as image_install};
pub(crate) use install::{
    cancel_active_installs, cancel_active_move, install, install_local, install_repo,
    installed_value, installs_finished, library_name_of, local_install_kind_json,
    pause_active_installs, refuse_while_installing_for, refuse_while_moving,
    resume_active_installs,
};
pub use install::{TS_INSTALL_BYTES, TS_INSTALL_STAGE};
pub(crate) use probe::{probe_json, repo_variants_json};
