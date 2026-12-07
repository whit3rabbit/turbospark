//! Generative UI cards (OpenUI Lang). Model-free and session-free: both calls
//! are pure functions over the compiled-in component library.

use std::os::raw::{c_char, c_int};

use crate::abi::{self, guard_result};
use crate::{genui, strings};

/// The system prompt section that teaches a model the card components.
#[no_mangle]
pub unsafe extern "C" fn ts_genui_system_prompt(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        let prompt = genui::system_prompt().map_err(|e| (abi::TS_ERR_JSON, e))?;
        strings::emit(&prompt, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

/// Parses, validates and evaluates an OpenUI Lang program into the card JSON.
#[no_mangle]
pub unsafe extern "C" fn ts_genui_render(
    text: *const c_char,
    is_final: bool,
    state_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        let text =
            strings::required(text, "text").map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let state = strings::optional(state_json, "state_json")
            .map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        let json =
            genui::render(text, is_final, state).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))?;
        strings::emit(&json, out).map_err(|e| (abi::TS_ERR_INVALID_ARGUMENT, e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::ptr;

    unsafe fn take(p: *mut c_char) -> String {
        let s = CStr::from_ptr(p).to_str().unwrap().to_owned();
        crate::api::ts_string_free(p);
        s
    }

    #[test]
    fn render_through_the_c_entry_point() {
        let src = CString::new("root = Card(\"T\", [Text(\"hi\")])").unwrap();
        let mut out = ptr::null_mut();
        let rc = unsafe { ts_genui_render(src.as_ptr(), true, ptr::null(), &mut out) };
        assert_eq!(rc, abi::TS_OK);
        let json = unsafe { take(out) };
        assert!(json.contains("\"type\":\"Card\""), "{json}");
    }

    #[test]
    fn null_text_and_bad_state_are_errors_not_panics() {
        let mut out = ptr::null_mut();
        let rc = unsafe { ts_genui_render(ptr::null(), true, ptr::null(), &mut out) };
        assert_eq!(rc, abi::TS_ERR_INVALID_ARGUMENT);
        let src = CString::new("root = Card(\"T\", [])").unwrap();
        let bad = CString::new("[]").unwrap();
        let rc = unsafe { ts_genui_render(src.as_ptr(), true, bad.as_ptr(), &mut out) };
        assert_eq!(rc, abi::TS_ERR_INVALID_ARGUMENT);
    }

    #[test]
    fn system_prompt_through_the_c_entry_point() {
        let mut out = ptr::null_mut();
        let rc = unsafe { ts_genui_system_prompt(&mut out) };
        assert_eq!(rc, abi::TS_OK);
        assert!(unsafe { take(out) }.contains("Slider("));
    }
}
