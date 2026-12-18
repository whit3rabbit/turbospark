//! A `mistral_large5` install is written (repack Phase 1) before its decode
//! flow exists. Until `families/mistral5/` lands, opening one must refuse BY
//! NAME: not open on a neighbour's flow (which would decode fluent nonsense),
//! and not fail earlier on an expert layout the open does not understand,
//! which would hide that the install itself is sound.

#![cfg(target_os = "macos")]

use std::sync::atomic::{AtomicU64, Ordering};

use turbospark_repack::build_synthetic_mistral5_install;
use turbospark_runtime::RealForwardRunner;

#[test]
fn a_mistral5_install_is_refused_by_family_name() {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "turbospark-ml5-open-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let arch = build_synthetic_mistral5_install(&dir, 64, "ml5-toy").expect("write install");
    let err = match RealForwardRunner::open(&dir, arch) {
        Ok(_) => panic!("a mistral_large5 install opened with no decode flow"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("the mistral_large5 family has no decode flow yet"),
        "refused for another reason: {err}"
    );
    std::fs::remove_dir_all(&dir).ok();
}
