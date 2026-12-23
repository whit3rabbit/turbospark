//! Image to SVG with Unlimited-SVG over the C ABI (`ts_vectorize`).
//!
//! The model is a raw-prompt converter: upstream builds its prompt with the
//! `plain` conversation format and strips it, so the ids are BOS, the image
//! run, and `" SVG:"` (`<image> SVG:`, nothing after). The checkpoint's chat
//! template appends a space and the DeepSeek-V2 renderer puts a newline after
//! the image, either of which moves the model off its prompt; on a synthetic
//! shapes image the templated prompt produced path data with no `<svg>`
//! element. So, like `ts_humanize`, the prompt is built here and not in the
//! host (`docs/UNLIMITED_SVG_PHASE0.md`).
//!
//! **THE OUTPUT IS UNTRUSTED MARKUP.** The result carries the first complete
//! `<svg ...>...</svg>` span and [`unsafe_svg_reasons`] for it. A host must
//! not render or save as SVG a span that has reasons: they name constructs
//! (script, foreign HTML, event handlers, external or `javascript:`
//! references) that an SVG renderer could act on.

use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};
use tokenizer::ReasoningEffort;

use super::{cancelled_while_queued, run_turn, ToolOffer};
#[cfg(target_os = "macos")]
use crate::session::Engine;
use crate::session::Session;
use crate::wire::{GenerateOptions, GenerateResult, WirePart};

/// The prompt upstream's `unlimited_svg_mlx.py` and model card use, verbatim.
pub(crate) const VECTORIZE_PROMPT: &str = "<image> SVG:";
/// The model card's output ceiling; a dense photo can need most of it.
pub(crate) const VECTORIZE_MAX_NEW: u32 = 30_000;
/// The base view Unlimited-SVG was trained at.
const VECTORIZE_VIEW: usize = turbospark_vision_io::OCR_SVG_BASE_SIZE;

/// Arguments to `ts_vectorize`. `{}` and a null pointer both mean "the
/// defaults": greedy, the full 30,000-token budget, no seed.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "camelCase")]
pub struct VectorizeOptions {
    /// Clamped to [`VECTORIZE_MAX_NEW`] and to the room the prompt leaves.
    pub max_new_tokens: Option<u32>,
    /// 0 (the default) is greedy. The model card suggests 0 to 0.3 for
    /// diagrams and icons, 0.5 to 0.8 for photos.
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
}

/// `ts_vectorize`'s `result_json`: the ordinary turn result (`content` is the
/// raw output) with the extracted SVG beside it.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorizeResult {
    #[serde(flatten)]
    pub generate: GenerateResult,
    /// The first complete `<svg ...>...</svg>` span, or `None` when the
    /// output never closed one (budget hit, or a degenerate run).
    pub svg: Option<String>,
    /// Why `svg` must not be rendered. Empty when nothing was found.
    pub unsafe_reasons: Vec<String>,
}

/// The first complete `<svg` element through its matching close, by the
/// last `</svg>` after the first `<svg` (nested `<svg>` elements are legal).
pub(crate) fn extract_svg(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let start = find_svg_open(&lower)?;
    let close = lower[start..].rfind("</svg>")? + start + "</svg>".len();
    Some(text[start..close].to_string())
}

/// `<svg` followed by whitespace, `>` or `/`, so `<svgfoo` does not count.
fn find_svg_open(lower: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(at) = lower[from..].find("<svg") {
        let at = from + at;
        match lower.as_bytes().get(at + 4) {
            Some(b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/') => return Some(at),
            _ => from = at + 4,
        }
    }
    None
}

/// Constructs a renderer could act on, by name. Deliberately conservative:
/// a false positive costs the user a preview (the raw text is still shown),
/// a false negative could run markup. Matches case-insensitively over the
/// whole span, attribute values included.
pub(crate) fn unsafe_svg_reasons(svg: &str) -> Vec<String> {
    let lower = svg.to_ascii_lowercase();
    // CSS escapes can spell `url(`, `data:` or `@import` without its letters.
    let unescaped = css_unescaped(&lower);
    // Entity-encoded payloads (`&#106;avascript:`) hide from the substring
    // checks below, so any character reference outside the XML five counts.
    let mut reasons = Vec::new();
    let mut flag = |hit: bool, why: &str| {
        if hit {
            reasons.push(why.to_string());
        }
    };
    flag(
        has_element(&lower, &["script"]),
        "contains a <script> element",
    );
    flag(
        has_element(&lower, &["foreignobject"]),
        "contains a <foreignObject> element (embedded HTML)",
    );
    flag(
        // Every other HTML element needs its namespace declared.
        has_element(&lower, &["iframe", "embed", "object", "html", "body"])
            || lower.contains("1999/xhtml"),
        "contains embedded HTML elements",
    );
    flag(
        has_event_handler(&lower),
        "contains an event-handler attribute (on...=)",
    );
    flag(
        lower.contains("javascript:"),
        "contains a javascript: reference",
    );
    flag(
        !only_image_data_urls(&lower) || !only_image_data_urls(&unescaped),
        "contains a non-image data: reference",
    );
    flag(
        has_external_reference(&lower) || has_external_reference(&unescaped),
        "references an external resource",
    );
    flag(
        has_split_style_sheet(&lower),
        "contains a style sheet split by other markup",
    );
    flag(
        animates_reference_or_handler(&lower),
        "animates a reference or an event handler",
    );
    flag(
        lower.contains("<!doctype") || lower.contains("<!entity"),
        "declares a DTD or entities",
    );
    flag(
        lower.contains("&#"),
        "contains numeric character references",
    );
    reasons
}

/// An element whose name, or its part after a namespace prefix, starts with
/// one of `names`.
fn has_element(lower: &str, names: &[&str]) -> bool {
    lower.match_indices('<').any(|(at, _)| {
        let rest = &lower[at + 1..];
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || matches!(c, '/' | '>'))
            .unwrap_or(rest.len());
        rest[..end]
            .split(':')
            .any(|part| names.iter().any(|name| part.starts_with(name)))
    })
}

/// A `<style>` whose text is not one unbroken run, plain or in one CDATA
/// section. A browser joins the text around a comment, a CDATA mark or a child
/// element, which can spell `url(` or `@import` past the checks above.
fn has_split_style_sheet(lower: &str) -> bool {
    lower.match_indices('<').any(|(at, _)| {
        let rest = &lower[at + 1..];
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || matches!(c, '/' | '>'))
            .unwrap_or(rest.len());
        if rest[..end].rsplit(':').next() != Some("style") {
            return false;
        }
        // A quoted attribute value may hold a '>'.
        let mut quote = None;
        let close = rest.find(|c: char| {
            match quote {
                Some(q) if c == q => quote = None,
                None if matches!(c, '"' | '\'') => quote = Some(c),
                _ => {}
            }
            quote.is_none() && c == '>'
        });
        let Some(close) = close else {
            return true;
        };
        if rest[..close].ends_with('/') {
            return false;
        }
        let text = rest[close + 1..].trim_start();
        let after = match text.strip_prefix("<![cdata[") {
            Some(data) => data.split_once("]]>").map(|(_, after)| after.trim_start()),
            None => text.find('<').map(|end| &text[end..]),
        };
        !after.is_some_and(|after| after.starts_with("</"))
    })
}

/// What follows the opening quote of each attribute whose name ends in `name`,
/// with any space XML allows around the `=`.
fn attribute_values<'a>(lower: &'a str, name: &'a str) -> impl Iterator<Item = &'a str> {
    lower.match_indices(name).filter_map(move |(at, _)| {
        let value = lower[at + name.len()..].trim_start().strip_prefix('=')?;
        Some(
            value
                .trim_start()
                .trim_start_matches(['"', '\''])
                .trim_start(),
        )
    })
}

/// A `<set>` or `<animate>` that writes an `href` or an `on...` handler, whose
/// value the attribute checks cannot see.
fn animates_reference_or_handler(lower: &str) -> bool {
    attribute_values(lower, "attributename").any(|value| {
        let end = value
            .find(|c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\''))
            .unwrap_or(value.len());
        let local = value[..end].rsplit(':').next().unwrap_or_default();
        local == "href" || local.starts_with("on")
    })
}

/// `lower` with its CSS escapes resolved: a backslash and up to six hex digits
/// with one optional space after them, or a backslash and the character itself.
fn css_unescaped(lower: &str) -> String {
    let mut out = String::with_capacity(lower.len());
    let mut rest = lower;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        let digits = rest
            .bytes()
            .take(6)
            .take_while(u8::is_ascii_hexdigit)
            .count();
        if digits == 0 {
            // The next character stands for itself, a second backslash too.
            let next = rest.chars().next();
            out.extend(next);
            rest = &rest[next.map_or(0, char::len_utf8)..];
            continue;
        }
        let code = u32::from_str_radix(&rest[..digits], 16).unwrap_or(0);
        out.push(
            char::from_u32(code)
                .unwrap_or(char::REPLACEMENT_CHARACTER)
                .to_ascii_lowercase(),
        );
        rest = &rest[digits..];
        rest = rest
            .strip_prefix("\r\n")
            .or_else(|| rest.strip_prefix([' ', '\t', '\n', '\r', '\x0c']))
            .unwrap_or(rest);
    }
    out.push_str(rest);
    out
}

/// An attribute named `on<letters>` with a value: ` onload=`, `\tonclick =`.
fn has_event_handler(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut i = 0;
    while let Some(at) = lower[i..].find("on") {
        let at = i + at;
        i = at + 2;
        let boundary = at > 0
            && matches!(
                bytes[at - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'/' | b'"' | b'\''
            );
        if !boundary {
            continue;
        }
        let mut j = at + 2;
        while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
            j += 1;
        }
        if j == at + 2 {
            continue;
        }
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if bytes.get(j) == Some(&b'=') {
            return true;
        }
    }
    false
}

/// Every `data:` occurrence is `data:image/png`, `data:image/jpeg`,
/// `data:image/gif` or `data:image/webp` (never `image/svg+xml`, which can
/// nest the constructs above).
fn only_image_data_urls(lower: &str) -> bool {
    lower.match_indices("data:").all(|(at, _)| {
        let rest = &lower[at + 5..];
        [
            "image/png",
            "image/jpeg",
            "image/jpg",
            "image/gif",
            "image/webp",
        ]
        .iter()
        .any(|t| rest.starts_with(t))
    })
}

/// An `href`, `xlink:href`, `src` or `url(` whose target is not a fragment
/// (`#id`) or an image data URL, or any `@import`, `image-set(` (whose targets
/// can be bare strings) or `xml:base` (which moves what a fragment names).
fn has_external_reference(lower: &str) -> bool {
    if lower.contains("@import") || lower.contains("image-set(") {
        return true;
    }
    if attribute_values(lower, "xml:base").next().is_some() {
        return true;
    }
    let urls = lower.match_indices("url(").map(|(at, t)| {
        lower[at + t.len()..]
            .trim_start()
            .trim_start_matches(['"', '\''])
            .trim_start()
    });
    attribute_values(lower, "href")
        .chain(attribute_values(lower, "src"))
        .chain(urls)
        .any(|target| !(target.starts_with('#') || target.starts_with("data:image/")))
}

/// Vectorizes one image, calling `emit(kind, text, a, b)` per event exactly
/// as [`super::generate`] does.
pub(crate) fn vectorize(
    session: &Session,
    image: &WirePart,
    options: &VectorizeOptions,
    emit: impl FnMut(i32, &str, u32, u32),
) -> Result<VectorizeResult, String> {
    if !matches!(image, WirePart::Image { .. }) {
        return Err("the image part is not an image".to_string());
    }
    let prompt_ids = session.tokenizer.encode(VECTORIZE_PROMPT, true);
    // The check locks the engine, which another turn on this session holds
    // for its whole run. Such a turn holds the gate too, so wait on the gate,
    // where a Stop ends the wait. `run_turn` takes it again for the decode.
    let cancel = session.cancel_flag();
    let Some(gate) =
        crate::heavy::HeavyWorkGuard::acquire_cancellable(|| cancel.load(Ordering::Acquire))
    else {
        return Ok(VectorizeResult {
            generate: cancelled_while_queued(prompt_ids.len(), emit),
            svg: None,
            unsafe_reasons: Vec::new(),
        });
    };
    check_tower(session)?;
    drop(gate);
    let context = session.max_context as usize;
    let run = turbospark_vision_io::ocr_image_tokens(VECTORIZE_VIEW);
    // The one `<image>` id becomes the whole run at the splice.
    let prompt_len = prompt_ids.len() - 1 + run;
    if prompt_len >= context {
        return Err(format!(
            "the session's context is {context} tokens and the image alone needs {prompt_len}; \
             open it with a larger maxContext"
        ));
    }
    let budget = options
        .max_new_tokens
        .unwrap_or(VECTORIZE_MAX_NEW)
        .min(VECTORIZE_MAX_NEW)
        .min((context - prompt_len) as u32);
    let temperature = options.temperature.unwrap_or(0.0);
    let shaping = selection::ShapingConfig::new(temperature, 0, None, 1.0, options.seed)
        .map_err(|e| e.to_string())?;
    let turn_options = GenerateOptions {
        max_new_tokens: budget,
        stop: Vec::new(),
        stop_tokens: Vec::new(),
        ..GenerateOptions::default()
    };
    let generate = run_turn(
        session,
        &prompt_ids,
        &[image],
        &ToolOffer::none(),
        ReasoningEffort::Off,
        shaping,
        &turn_options,
        emit,
    )?;
    let svg = extract_svg(&generate.content);
    let unsafe_reasons = svg.as_deref().map(unsafe_svg_reasons).unwrap_or_default();
    Ok(VectorizeResult {
        generate,
        svg,
        unsafe_reasons,
    })
}

/// The session must be a DeepSeek-OCR tower at the 2048 view: at 1024 the
/// model runs, fluently and wrongly, on a quarter of its training resolution.
#[cfg(target_os = "macos")]
fn check_tower(session: &Session) -> Result<(), String> {
    let engine = session
        .engine
        .lock()
        .map_err(|_| "the session is poisoned by an earlier panic".to_string())?;
    let Engine::Real(runner) = &*engine else {
        return Err(super::SCRIPTED_HAS_NO_TOWER.to_string());
    };
    if runner.deepseek_ocr_image_ids().is_none() {
        return Err(
            "this session has no Unlimited-SVG vision tower; open unlimited-svg with the \
             unlimited-svg-vision-tower sidecar"
                .to_string(),
        );
    }
    let params = crate::vision::deepseek_ocr_params(runner)?;
    if params.base_size != VECTORIZE_VIEW {
        return Err(format!(
            "the attached tower runs a {} px view; Unlimited-SVG needs {VECTORIZE_VIEW} \
             (reinstall unlimited-svg-vision-tower, whose catalog row sets it)",
            params.base_size
        ));
    }
    Ok(())
}

/// Off macOS there is no real engine, so no tower.
#[cfg(not(target_os = "macos"))]
fn check_tower(_session: &Session) -> Result<(), String> {
    Err(super::SCRIPTED_HAS_NO_TOWER.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_complete_svg_span_is_extracted() {
        let out = "noise <svgx> <svg viewBox=\"0 0 1 1\"><svg></svg><path d=\"M0 0\"/></svg> tail";
        assert_eq!(
            extract_svg(out).as_deref(),
            Some("<svg viewBox=\"0 0 1 1\"><svg></svg><path d=\"M0 0\"/></svg>")
        );
        assert_eq!(extract_svg("<svg width=\"1\"><path"), None);
        assert_eq!(extract_svg("1024V 1024H"), None);
        assert_eq!(extract_svg("<SVG>x</SVG>").as_deref(), Some("<SVG>x</SVG>"));
    }

    #[test]
    fn a_plain_drawing_has_no_reasons() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><defs><linearGradient id="g"/></defs><rect fill="url(#g)" width="10" height="10"/><use href="#g"/><circle cx="5" cy="5" r="2" fill="#ff0000"/></svg>"##;
        assert!(
            unsafe_svg_reasons(svg).is_empty(),
            "{:?}",
            unsafe_svg_reasons(svg)
        );
    }

    #[test]
    fn active_or_external_content_is_named() {
        let cases = [
            "<svg><script>alert(1)</script></svg>",
            "<svg><foreignObject><div/></foreignObject></svg>",
            "<svg onload=\"x()\"></svg>",
            "<svg><rect\tONCLICK = 'x'/></svg>",
            "<svg><a href=\"javascript:x\"/></svg>",
            "<svg><image href=\"https://example.com/a.png\"/></svg>",
            "<svg><image xlink:href='//example.com/a.png'/></svg>",
            "<svg><rect fill=\"url(https://x/y#z)\"/></svg>",
            "<svg><style>@import 'x.css';</style></svg>",
            "<svg><image href=\"data:image/svg+xml;base64,AAAA\"/></svg>",
            "<svg><a href=\"&#106;avascript:x\"/></svg>",
            "<!DOCTYPE svg [<!ENTITY x \"y\">]><svg></svg>",
            "<svg><iframe/></svg>",
            // XML allows space around '='.
            "<svg><image href = \"https://example.com/a.png\"/></svg>",
            "<svg><image xlink:href ='//example.com/a.png'/></svg>",
            "<svg><image href\n=\"file:///etc/hosts\"/></svg>",
            "<svg xml:base = \"https://example.com/\"><use href=\"#a\"/></svg>",
            // An animation can write the reference or the handler.
            "<svg><image href=\"#a\"><set attributeName=\"href\" to=\"https://example.com/\"/></image></svg>",
            "<svg><animate attributeName = ' xlink:href' values='#a;//example.com/'/></svg>",
            "<svg><s:set attributeName=\"onclick\" to=\"x()\"/></svg>",
            // CSS escapes, in a style, a sheet, and a presentation attribute.
            "<svg><rect style=\"fill:u\\72l(https://example.com/#p)\"/></svg>",
            "<svg><rect fill=\"\\000055 R\\l(https://example.com/#p)\"/></svg>",
            "<svg><style>@\\69mport 'x.css';</style></svg>",
            "<svg><rect style=\"mask:image-set('https://example.com/a.png' 1x)\"/></svg>",
            // Both escaped, so neither name is in the raw text.
            "<svg><rect fill=\"u\\72l(d\\61ta:image/svg+xml,x)\"/></svg>",
            // A browser joins the text around markup in a style sheet.
            "<svg><style>.a{fill:u<!---->rl(https://example.com/#p)}</style></svg>",
            "<svg><style>@<![CDATA[import 'x.css';]]></style></svg>",
            "<svg><style><![CDATA[@im]]>port 'x.css';</style></svg>",
            "<svg><s:style title='/>'>@im<b/>port 'x.css';</s:style></svg>",
            // A namespace prefix does not change what an element is.
            "<svg><s:script>alert(1)</s:script></svg>",
            "<svg><s:foreignObject/></svg>",
            "<svg xmlns:h=\"http://www.w3.org/1999/xhtml\"><h:meta http-equiv=\"refresh\" content=\"0;x\"/></svg>",
        ];
        let missed: Vec<&str> = cases
            .into_iter()
            .filter(|case| unsafe_svg_reasons(case).is_empty())
            .collect();
        assert!(missed.is_empty(), "missed: {missed:#?}");
        // An embedded raster is fine; an attribute that merely contains
        // "on" (fill="none", font) is not a handler.
        let ok = "<svg><image href=\"data:image/png;base64,AAAA\"/><path fill=\"none\" font-family=\"x\"/></svg>";
        assert!(
            unsafe_svg_reasons(ok).is_empty(),
            "{:?}",
            unsafe_svg_reasons(ok)
        );
    }

    /// What the stricter checks must not catch: a drawing that uses the same
    /// syntax for something harmless.
    #[test]
    fn harmless_uses_of_the_same_syntax_have_no_reasons() {
        for ok in [
            "<svg><use href = \"#g\"/><use xlink:href\n=\n'#g'/></svg>",
            "<svg><image href = \"data:image/png;base64,AAAA\"/></svg>",
            "<svg><rect><animate attributeName=\"opacity\" values=\"0;1\"/></rect></svg>",
            "<svg><text>C:\\urls\\72 and \\alpha</text></svg>",
            "<svg><style>.a::after{content:'\\201c'}</style></svg>",
            "<svg><style/><style type=\"text/css\">\n<![CDATA[ .a>.b{fill:red} ]]>\n</style><style>.a{fill:red}</style></svg>",
            "<svg:svg xmlns:svg=\"http://www.w3.org/2000/svg\"><svg:rect fill=\"url( #g )\"/></svg:svg>",
        ] {
            let reasons = unsafe_svg_reasons(ok);
            assert!(reasons.is_empty(), "{ok}: {reasons:?}");
        }
    }

    /// Another turn on this session, a server request for example, holds the
    /// gate and the engine lock together. A Stop has to end the wait for both.
    #[test]
    fn a_cancel_while_another_turn_holds_the_session_returns() {
        let _serial = crate::heavy::serial_test_lock();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tokenizer/tests/fixtures/ChatMLTokenizer");
        let tokenizer = tokenizer::MfTokenizer::load_from_dir(&dir).unwrap();
        let vocab = tokenizer.vocab_size;
        let session = crate::testing::session_for_testing(tokenizer, Vec::new(), vocab, 8192);
        let session = std::sync::Arc::new(session);

        let gate = crate::heavy::HeavyWorkGuard::acquire();
        let engine = session.engine.lock().unwrap();
        session
            .cancel_flag()
            .store(true, std::sync::atomic::Ordering::Release);
        let (done, returned) = std::sync::mpsc::channel();
        let queued = std::thread::spawn({
            let session = std::sync::Arc::clone(&session);
            move || {
                let image = WirePart::Image {
                    path: Some("/nonexistent.png".to_string()),
                    base64: None,
                };
                let mut kinds = Vec::new();
                let result = vectorize(
                    &session,
                    &image,
                    &VectorizeOptions::default(),
                    |kind, _, _, _| kinds.push(kind),
                );
                let _ = done.send((result.map(|r| r.generate.stop_reason), kinds));
            }
        });
        let answer = returned.recv_timeout(std::time::Duration::from_secs(5));
        drop(engine);
        drop(gate);
        queued.join().unwrap();
        let (result, kinds) = answer.expect("the cancel waited for the other turn");
        assert_eq!(result.as_deref(), Ok("cancelled"));
        assert_eq!(kinds, [super::super::TS_EVENT_FINISH]);
    }

    #[test]
    fn unknown_option_keys_are_rejected_not_ignored() {
        let err = serde_json::from_str::<VectorizeOptions>(r#"{"topK":5}"#).unwrap_err();
        assert!(err.to_string().contains("topK"), "{err}");
        let ok: VectorizeOptions =
            serde_json::from_str(r#"{"maxNewTokens":100,"temperature":0.3,"seed":1}"#).unwrap();
        assert_eq!(
            (ok.max_new_tokens, ok.temperature, ok.seed),
            (Some(100), Some(0.3), Some(1))
        );
    }
}
