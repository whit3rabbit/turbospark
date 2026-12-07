//! `ts_vectorize` on a real Unlimited-SVG install with its 2048 px tower
//! (`docs/UNLIMITED_SVG_PHASE0.md`), through the C entry points the app calls.
//!
//! ```sh
//! TURBOSPARK_UNLIMITED_SVG_INSTALL_DIR=~/.turbospark/models/text/unlimited-svg.gturbo \
//! TURBOSPARK_UNLIMITED_SVG_SIDECAR=~/.turbospark/models/text/unlimited-svg-vision-tower.gturbo-vision \
//! TURBOSPARK_UNLIMITED_SVG_IMAGE=shapes.png \
//!   cargo test -p turbospark-ffi --test unlimited_svg_real --release -- --ignored --nocapture
//! ```
//!
//! The check is structural: a complete `<svg>` element with drawing content,
//! no unsafe reasons, and a stop at EOS rather than the budget. Whether the
//! drawing matches the image is judged by rendering it (the doc's table). Set
//! `TURBOSPARK_UNLIMITED_SVG_OUT` to keep the SVG.
#![cfg(target_os = "macos")]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

use turbospark_ffi::{
    abi, ts_last_error, ts_session_close, ts_session_open, ts_string_free, ts_vectorize, Session,
};

unsafe fn take(out: *mut c_char) -> String {
    let s = CStr::from_ptr(out).to_str().unwrap().to_string();
    ts_string_free(out);
    s
}

fn last_error() -> String {
    let mut buf = vec![0 as c_char; 4096];
    unsafe { ts_last_error(buf.as_mut_ptr(), buf.len()) };
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

unsafe extern "C" fn ignore(_: *mut c_void, _: c_int, _: *const c_char, _: usize, _: u32, _: u32) {}

#[test]
#[ignore = "needs a real Unlimited-SVG install, its 2048 tower and an image \
            (TURBOSPARK_UNLIMITED_SVG_INSTALL_DIR, _SIDECAR, _IMAGE)"]
fn ts_vectorize_writes_a_complete_svg() {
    let var = |k: &str| std::env::var(k).ok();
    let (Some(dir), Some(sidecar), Some(image)) = (
        var("TURBOSPARK_UNLIMITED_SVG_INSTALL_DIR"),
        var("TURBOSPARK_UNLIMITED_SVG_SIDECAR"),
        var("TURBOSPARK_UNLIMITED_SVG_IMAGE"),
    ) else {
        eprintln!("the Unlimited-SVG variables are not all set; skipping");
        return;
    };
    let dir_c = CString::new(dir).unwrap();
    let open = serde_json::json!({ "visionSidecar": sidecar, "maxContext": 32768 });
    let open = CString::new(open.to_string()).unwrap();
    let mut session: *mut Session = ptr::null_mut();
    let code = unsafe { ts_session_open(dir_c.as_ptr(), open.as_ptr(), &mut session) };
    assert_eq!(code, abi::TS_OK, "open: {}", last_error());

    let part =
        CString::new(serde_json::json!({"type": "image", "path": image}).to_string()).unwrap();
    let options = CString::new(r#"{"maxNewTokens":12000}"#).unwrap();
    let mut result: *mut c_char = ptr::null_mut();
    let code = unsafe {
        ts_vectorize(
            session,
            part.as_ptr(),
            options.as_ptr(),
            Some(ignore),
            ptr::null_mut(),
            &mut result,
        )
    };
    assert_eq!(code, abi::TS_OK, "vectorize: {}", last_error());
    let result: serde_json::Value = serde_json::from_str(&unsafe { take(result) }).unwrap();
    unsafe { ts_session_close(session) };

    let content = result["content"].as_str().unwrap_or_default();
    eprintln!(
        "prompt {} tokens, {} new, stop {}, prefill {:.2}s, decode {:.2}s",
        result["promptTokens"],
        result["newTokens"],
        result["stopReason"],
        result["prefillSeconds"].as_f64().unwrap_or(0.0),
        result["decodeSeconds"].as_f64().unwrap_or(0.0),
    );
    eprintln!("head: {}", content.chars().take(400).collect::<String>());
    // BOS, the 1057-row run and " SVG:" (two ids): the reference's prompt.
    assert_eq!(result["promptTokens"], 1060, "{result}");
    let svg = result["svg"].as_str().unwrap_or_else(|| {
        panic!(
            "no complete <svg> element; output head: {}",
            &content[..content.len().min(400)]
        )
    });
    if let Some(out) = var("TURBOSPARK_UNLIMITED_SVG_OUT") {
        std::fs::write(&out, svg).unwrap();
        std::fs::write(format!("{out}.txt"), content).unwrap();
    }
    assert_eq!(result["unsafeReasons"], serde_json::json!([]), "{svg}");
    assert!(
        ["<path", "<rect", "<circle", "<ellipse", "<polygon", "<line"]
            .iter()
            .any(|t| svg.contains(t)),
        "an <svg> with no drawing elements: {svg}"
    );
    assert_eq!(result["stopReason"], "endOfTurn", "{result}");
}
