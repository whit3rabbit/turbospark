//! Image content parts on both endpoints (ROADMAP M-V8).
//!
//! # One decoder serves both wire formats, and that is the vendored crate's
//! doing rather than this module's
//!
//! `/v1/messages` translates into the OpenAI request the chat route already
//! understands, and `anyllm_translate`'s `message_map/request.rs` maps an
//! Anthropic `ContentBlock::Image` onto `ChatContentPart::ImageUrl` -- a
//! base64 source becomes `data:<media_type>;base64,<data>` and a URL source
//! passes through. So both endpoints arrive here as one shape. Reading the
//! vendored source before implementing a wire shape is this crate's Gotcha 4,
//! and it saved the second implementation.
//!
//! # A REMOTE URL IS REFUSED RATHER THAN FETCHED
//!
//! Fetching one would make this server an HTTP client driven by request
//! content: an SSRF surface, a timeout budget, and a redirect policy, none of
//! which belongs in a local inference server. The refusal names the shape a
//! caller can send instead.
//!
//! # Everything here is PURE, and that is what lets it run before the model
//!
//! Decode and preprocess need no runner, so a malformed image costs a 400
//! rather than a lock on the one runner this process has. Only `encode_image`
//! needs the GPU, and that happens inside the backend's own lock beside the
//! generation it belongs to (`ChatModel::run_completion`) -- see that method
//! for why the two cannot be separate calls.

use anyllm_translate::openai::{ChatContentPart, ChatMessage};
use turbospark_vision_io::{
    ClipPatches, ClipPreprocessParams, DeepseekVl2Params, DeepseekVl2Tiles, Gemma4ImageIds,
    Gemma4Patches, GridThw, ImageSpan, MropePositions, PreprocessParams, PreprocessedImage,
    Uocr2ImageIds, Uocr2Page, VisionSpecialIds,
};

/// Above this many image parts in one request, `handler::plan` refuses
/// before decoding any of them. A body-size limit alone
/// (`MAX_REQUEST_BODY_BYTES`) bounds total bytes but not COUNT: nothing
/// stops a request from splitting its budget across an unreasonable number
/// of tiny images, each paying its own decode, preprocess, and (once a
/// vision-capable backend is attached) tower-encode cost.
pub(crate) const MAX_IMAGES_PER_REQUEST: usize = 8;

/// Aggregate source pixels accepted in one request. This is deliberately the
/// checkpoint's single-image maximum, not that maximum multiplied by count.
const MAX_SOURCE_PIXELS_PER_REQUEST: u64 = 16 * 1024 * 1024;

/// Aggregate retained f32 patch rows accepted in one request.
const MAX_PATCH_BYTES_PER_REQUEST: u64 = 128 * 1024 * 1024;

/// How many image parts one message carries, for the whole-request cap in
/// `handler::plan` -- counted separately from [`image_bytes`] so the cap can
/// be checked before any payload is decoded.
pub(crate) fn image_count(message: &ChatMessage) -> usize {
    let Some(anyllm_translate::openai::ChatContent::Parts(parts)) = &message.content else {
        return 0;
    };
    parts
        .iter()
        .filter(|p| matches!(p, ChatContentPart::ImageUrl { .. }))
        .count()
}

/// What a backend needs to know to accept images.
///
/// Read off the INSTALL by the backend rather than assembled here: the pixel
/// budget and the special ids are per-checkpoint, and a constant in this
/// crate would be AGENTS.md Gotcha 38's shape.
///
/// One variant per tower, because the two share no preprocessing and no
/// splice: the qwen tower resizes to a pixel budget and its trunk places
/// image tokens with mRoPE; the Gemma 4 tower fits a soft-token budget and
/// its prompt brackets each image with `boi`/`eoi` at plain positions.
#[derive(Debug, Clone)]
pub enum VisionInfo {
    Qwen {
        params: PreprocessParams,
        specials: VisionSpecialIds,
        /// `Some(image_end)` for a tower whose template renders a BARE
        /// placeholder (Muse-Glimmer's): the request path wraps each one in
        /// `specials.vision_start` and this id before the splice.
        wrap_end: Option<i32>,
    },
    Gemma4 {
        max_soft_tokens: usize,
        ids: Gemma4ImageIds,
    },
    /// Unlimited-OCR-2: a fixed page layout, so nothing to budget.
    UnlimitedOcr2 { ids: Uocr2ImageIds },
    /// The CLIP tower (LLaVA): a fixed crop, a bare marker run. `fill` is the
    /// id the expanded run carries (the marker where the trunk's table has a
    /// row for it, else an in-vocabulary stand-in).
    Clip {
        params: ClipPreprocessParams,
        marker: i32,
        fill: i32,
        /// `([IMG_BREAK], [IMG_END])` for a Pixtral tower, `None` for CLIP.
        break_end: Option<(i32, i32)>,
    },
    /// MiniCPM-V 4.7: a best-fit resize to about 448 squared, raster patches,
    /// and a prompt whose rendered `<|image_pad|>` expands to a marker run with
    /// canvas positions. Thumbnail only.
    MiniCpm {
        params: turbospark_vision_io::MiniCpmParams,
        ids: turbospark_vision_io::MiniCpmIds,
    },
    /// The SigLIP tower (DeepSeek-VL2): padded tiles, a bare marker run whose
    /// length depends on each image's best-fitting tile grid.
    SigLip {
        params: DeepseekVl2Params,
        marker: i32,
        fill: i32,
    },
    /// The InternViT tower (InternVL): dynamic tiles, one
    /// `<img> ... </img>` span per image.
    InternVl {
        layout: turbospark_vision_io::InternVlLayout,
    },
    /// The DeepSeek-OCR tower (SAM + CLIP-L): one padded base view per image
    /// (1024 px, or 2048 for Unlimited-SVG) and a bare marker run of
    /// `params.image_tokens()` positions.
    DeepseekOcr {
        params: turbospark_vision_io::DeepseekOcrParams,
        marker: i32,
        fill: i32,
    },
    /// The Inkling 2 tower: no resize below the cap, 40 px tiles, one token
    /// each, the rendered placeholder expanded to one id per tile
    /// (`docs/INKLING2_VISION_PHASE0.md`).
    Inkling2 { max_tokens: usize },
}

/// One request's images, preprocessed, plus what the trunk needs to place
/// them in the expanded prompt.
#[derive(Debug, Clone)]
pub enum RequestImages {
    /// The position table for the spliced prompt.
    Qwen {
        images: Vec<PreprocessedImage>,
        positions: MropePositions,
    },
    /// Each image's placeholder span in the expanded prompt.
    Gemma4 {
        images: Vec<Gemma4Patches>,
        spans: Vec<ImageSpan>,
    },
    /// The pages, in prompt order. Their rows go at every image token.
    UnlimitedOcr2 { pages: Vec<Uocr2Page> },
    /// Each image's placeholder run in the expanded prompt.
    Clip {
        images: Vec<ClipPatches>,
        spans: Vec<ImageSpan>,
    },
    /// MiniCPM-V: the preprocessed thumbnails and the canvas position table
    /// for the spliced prompt.
    MiniCpm {
        images: Vec<PreprocessedImage>,
        positions: MropePositions,
    },
    /// Each image's tiles and placeholder run in the expanded prompt.
    SigLip {
        images: Vec<DeepseekVl2Tiles>,
        spans: Vec<ImageSpan>,
    },
    /// InternVL: each image's tiles and placeholder run.
    InternVl {
        images: Vec<turbospark_vision_io::InternVlTiles>,
        spans: Vec<ImageSpan>,
    },
    /// DeepSeek-OCR: each image's padded base view and placeholder run.
    DeepseekOcr {
        images: Vec<turbospark_vision_io::DeepseekOcrView>,
        spans: Vec<ImageSpan>,
    },
    /// Inkling 2: each image's patch rows and placeholder run.
    Inkling2 {
        images: Vec<turbospark_vision_io::Inkling2Patches>,
        spans: Vec<ImageSpan>,
    },
}

/// The image parts of one message, in order, as raw encoded bytes.
///
/// Order-preserving: the nth image pairs with the nth marker run the template
/// renders, so a container that reordered would pair each picture with the
/// wrong span.
pub(crate) fn image_bytes(message: &ChatMessage) -> Result<Vec<Vec<u8>>, String> {
    let Some(anyllm_translate::openai::ChatContent::Parts(parts)) = &message.content else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in parts {
        if let ChatContentPart::ImageUrl { image_url } = part {
            out.push(decode_data_url(&image_url.url)?);
        }
    }
    Ok(out)
}

/// Check every image part's URL SHAPE without decoding its payload.
///
/// **Validated whether or not this server can serve images**, and that is a
/// consistency decision: a remote URL is a malformed request for this server
/// however it is configured, so refusing it on a vision install and accepting
/// it on a text-only one would leave a client unable to tell which problem it
/// had. The capability drop is reported separately and is a different thing.
///
/// The payload is NOT decoded here, so a text-only backend pays nothing for
/// images it will discard -- which on a multi-megabyte data URL is the whole
/// cost.
pub(crate) fn validate_urls(message: &ChatMessage) -> Result<(), String> {
    let Some(anyllm_translate::openai::ChatContent::Parts(parts)) = &message.content else {
        return Ok(());
    };
    for part in parts {
        if let ChatContentPart::ImageUrl { image_url } = part {
            split_data_url(&image_url.url)?;
        }
    }
    Ok(())
}

/// Whether a message carries any image part at all.
///
/// Separate from [`image_bytes`] so a text-only install can REPORT the drop
/// without paying a base64 decode for images it will not use.
pub(crate) fn has_images(message: &ChatMessage) -> bool {
    matches!(
        &message.content,
        Some(anyllm_translate::openai::ChatContent::Parts(parts))
            if parts
                .iter()
                .any(|p| matches!(p, ChatContentPart::ImageUrl { .. }))
    )
}

/// `data:<media-type>;base64,<payload>` to bytes.
///
/// The media type is parsed but NOT enforced: `turbospark_vision_io` sniffs
/// the real format from the bytes, and a caller whose `media_type` says PNG
/// over a JPEG payload should get the picture rather than a lecture. What is
/// enforced is `;base64`, because a percent-encoded data URL is a different
/// decoding and silently reading it as base64 yields garbage pixels.
/// `pub` because `crates/ffi` decodes the same payloads for its own image
/// parts and a second copy of a base64 decoder is a second thing to get
/// wrong. Both front ends therefore accept exactly the same spelling.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    base64_decode(split_data_url(url)?)
}

/// The payload of a `data:...;base64,` URL, or the reason it is not one.
///
/// Split out from the decode so the SHAPE can be checked without paying for
/// the bytes -- see [`validate_urls`].
fn split_data_url(url: &str) -> Result<&str, String> {
    // Case-INSENSITIVE scheme and `;base64` token match: URI schemes are
    // case-insensitive by RFC 3986, and a client that sends `DATA:` or
    // `;BASE64` (both seen from real HTTP libraries that upper-case headers
    // or URI components) used to be refused as "not a data: URL" for a
    // spelling this server could serve perfectly well. `url.get(..5)`
    // rather than `&url[..5]`: it returns `None` instead of panicking when
    // byte 5 is not a char boundary or the URL is shorter than 5 bytes, so
    // an arbitrary short or multibyte-prefixed string cannot panic here.
    let is_data_scheme = url
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"));
    if !is_data_scheme {
        return Err(format!(
            "image_url must be a data: URL; this server does not fetch remote images (got {})",
            elide(url)
        ));
    }
    let rest = &url[5..];
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(
            "malformed data: URL, expected a comma between the media type and the payload"
                .to_string(),
        );
    };
    if !meta
        .split(';')
        .any(|token| token.eq_ignore_ascii_case("base64"))
    {
        return Err(format!(
            "data: URL is not base64-encoded (media type {meta:?}); send ;base64 data"
        ));
    }
    Ok(payload)
}

/// A URL shortened for an error message.
///
/// A data URL can be megabytes, and echoing one into a 400 body makes the
/// error unreadable and the log unusable.
///
/// Truncates by CHARACTER count, not by byte offset: a request-controlled
/// URL whose byte 60 falls inside a multibyte UTF-8 sequence (a remote-URL
/// refusal is reachable with an arbitrary client-supplied string) would
/// panic on a raw `&url[..60]` slice and drop the connection with no
/// response.
fn elide(url: &str) -> String {
    const MAX: usize = 60;
    let mut chars = url.chars();
    let head: String = chars.by_ref().take(MAX).collect();
    if chars.next().is_none() {
        return head;
    }
    format!("{head}... [{} bytes]", url.len())
}

/// Standard OR URL-safe (RFC 4648 sec. 5, `-`/`_` in place of `+`/`/`)
/// base64, tolerating missing padding and embedded whitespace.
///
/// Both alphabets rather than one: a data URL is JSON-embedded text, not a
/// URL path or query component, so nothing here needs the URL-safe
/// alphabet's actual property (no percent-encoding for `+`/`/`) -- but some
/// client libraries emit it anyway for images, and refusing a byte-for-byte
/// valid encoding because it used the other of two standard alphabets serves
/// no one. The two alphabets never collide (`-`/`_` and `+`/`/` are disjoint
/// symbols for the same six-bit values), so accepting both costs nothing on
/// the ambiguity a caller might otherwise worry about.
///
/// Hand-rolled rather than a dependency: it is twenty-some lines, this is the
/// only caller in the workspace, and the alternative is a new external crate
/// in a server that already declines `anyllm_translate`'s heavier features
/// (Gotcha 4). Whitespace is skipped because a JSON body may carry a wrapped
/// payload, and padding is optional because both endpoints' clients differ on
/// whether they send it.
/// `pub` for the reason [`decode_data_url`] is: `crates/ffi` accepts a bare
/// payload as well as a full data URL, and this is the primitive under both.
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    const INVALID: u8 = 0xFF;
    let value = |c: u8| -> u8 {
        match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => INVALID,
        }
    };
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for (i, c) in input.bytes().enumerate() {
        if c.is_ascii_whitespace() || c == b'=' {
            continue;
        }
        let v = value(c);
        if v == INVALID {
            return Err(format!(
                "invalid base64 character {:?} at offset {i}",
                c as char
            ));
        }
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    if out.is_empty() {
        return Err("data: URL carries an empty payload".to_string());
    }
    Ok(out)
}

/// Decode and preprocess every image, in request order.
pub(crate) fn preprocess_all(
    encoded: &[Vec<u8>],
    params: &PreprocessParams,
) -> Result<Vec<PreprocessedImage>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::preprocess(&decoded, params)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// Inspect every image header and budget the expanded preprocessing output
/// before any pixel buffer is allocated.
pub(crate) fn preflight_all(
    encoded: &[Vec<u8>],
    params: &PreprocessParams,
) -> Result<Vec<GridThw>, String> {
    let mut source_pixels = 0u64;
    let mut patch_bytes = 0u64;
    let mut grids = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        let (resized_h, resized_w) =
            turbospark_vision_io::resized_dims(height as usize, width as usize, params)
                .map_err(|e| format!("image {i}: {e}"))?;
        let grid = GridThw::new(
            1,
            resized_h / params.patch_size,
            resized_w / params.patch_size,
        );
        let bytes = (grid.patches() as u64)
            .checked_mul(params.patch_dim() as u64)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or_else(|| "image preprocessing size overflows".to_string())?;
        patch_bytes = patch_bytes
            .checked_add(bytes)
            .ok_or_else(|| "image preprocessing size overflows".to_string())?;
        if patch_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {patch_bytes} bytes of preprocessed patches; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
        grids.push(grid);
    }
    Ok(grids)
}

/// [`preflight_all`] for the Gemma 4 tower: each image's soft-token count
/// from its header alone, under the same per-request pixel and patch-byte
/// limits, before any pixel buffer exists.
pub(crate) fn gemma4_preflight_all(
    encoded: &[Vec<u8>],
    max_soft_tokens: usize,
) -> Result<Vec<usize>, String> {
    let mut source_pixels = 0u64;
    let mut patch_bytes = 0u64;
    let mut soft = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        let n = turbospark_vision_io::gemma4_soft_tokens_for(
            height as usize,
            width as usize,
            max_soft_tokens,
        )
        .map_err(|e| format!("image {i}: {e}"))?;
        let patches =
            (n * turbospark_vision_io::GEMMA4_POOL * turbospark_vision_io::GEMMA4_POOL) as u64;
        patch_bytes = patch_bytes
            .checked_add(
                patches
                    * turbospark_vision_io::GEMMA4_PATCH_DIM as u64
                    * std::mem::size_of::<f32>() as u64,
            )
            .ok_or_else(|| "image preprocessing size overflows".to_string())?;
        if patch_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {patch_bytes} bytes of preprocessed patches; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
        soft.push(n);
    }
    Ok(soft)
}

/// [`preflight_all`] for the CLIP tower. Every image becomes the same fixed
/// crop, so the token count is a property of the config; what remains to
/// check, from the headers alone and before any pixel buffer exists, is the
/// per-request source-pixel and patch-byte budget.
pub(crate) fn clip_preflight_all(
    encoded: &[Vec<u8>],
    params: &ClipPreprocessParams,
) -> Result<(), String> {
    let mut source_pixels = 0u64;
    // Pixtral's patch count depends on the image; its worst case is a square
    // at the cap, which is what `tokens()` reports for that layout.
    let per_image_bytes =
        (params.tokens() * params.patch_dim() * std::mem::size_of::<f32>()) as u64;
    let mut patch_bytes = 0u64;
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        patch_bytes = patch_bytes
            .checked_add(per_image_bytes)
            .ok_or_else(|| "image preprocessing size overflows".to_string())?;
        if patch_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {patch_bytes} bytes of preprocessed patches; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
    }
    Ok(())
}

/// Each image's patch grid `(rows, cols)` from its header alone, in request
/// order: the same answer `clip_preprocess` will give, available before any
/// pixel buffer exists so the prompt can be sized and checked first.
pub(crate) fn clip_grids(
    encoded: &[Vec<u8>],
    params: &ClipPreprocessParams,
) -> Result<Vec<(usize, usize)>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let (width, height) = turbospark_vision_io::image_dimensions(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            Ok(params.grid_for(width as usize, height as usize))
        })
        .collect()
}

/// Decode and preprocess every image for the CLIP tower, in request order.
pub(crate) fn clip_preprocess_all(
    encoded: &[Vec<u8>],
    params: &ClipPreprocessParams,
) -> Result<Vec<ClipPatches>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::clip_preprocess(&decoded, params)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// The SigLIP (DeepSeek-VL2) preflight: from the headers alone, work out each
/// image's tile grid, check the per-request source-pixel and patch-byte
/// budgets, and return each image's placeholder-run length.
///
/// Tiling is on for at most two images (the reference's `len(images) <= 2`),
/// so the counts depend on the whole request.
pub(crate) fn siglip_preflight_all(
    encoded: &[Vec<u8>],
    params: &DeepseekVl2Params,
) -> Result<Vec<usize>, String> {
    let crop = encoded.len() <= 2;
    let per_tile_bytes = (params.patches_per_side().pow(2)
        * turbospark_vision_io::DSVL2_PATCH_DIM
        * std::mem::size_of::<f32>()) as u64;
    let mut source_pixels = 0u64;
    let mut patch_bytes = 0u64;
    let mut counts = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        let (bw, bh) = if crop {
            turbospark_vision_io::select_best_resolution(
                width as usize,
                height as usize,
                &params.candidates,
            )
            .ok_or_else(|| format!("image {i}: the processor lists no candidate resolutions"))?
        } else {
            (params.image_size, params.image_size)
        };
        let (tiles_w, tiles_h) = (bw / params.image_size, bh / params.image_size);
        patch_bytes = patch_bytes
            .checked_add(per_tile_bytes * (1 + (tiles_w * tiles_h) as u64))
            .ok_or_else(|| "image preprocessing size overflows".to_string())?;
        if patch_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {patch_bytes} bytes of preprocessed patches; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
        counts.push(turbospark_vision_io::deepseek_vl2_image_tokens(
            tiles_w,
            tiles_h,
            params.merged_per_side(),
        ));
    }
    Ok(counts)
}

/// Decode and tile every image for the SigLIP tower, in request order.
pub(crate) fn siglip_preprocess_all(
    encoded: &[Vec<u8>],
    params: &DeepseekVl2Params,
) -> Result<Vec<DeepseekVl2Tiles>, String> {
    let crop = encoded.len() <= 2;
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::deepseek_vl2_preprocess(&decoded, params, crop)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// The Inkling 2 preflight: from the headers alone, check the per-request
/// source-pixel budget and return each image's tile count under the cap.
pub(crate) fn inkling2_preflight_all(
    encoded: &[Vec<u8>],
    max_tokens: usize,
) -> Result<Vec<usize>, String> {
    let mut source_pixels = 0u64;
    let mut counts = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        let (h, w) =
            turbospark_vision_io::inkling2_capped_dims(height as usize, width as usize, max_tokens)
                .map_err(|e| format!("image {i}: {e}"))?;
        let (rows, cols) = turbospark_vision_io::inkling2_tile_grid(h, w);
        counts.push(rows * cols);
    }
    Ok(counts)
}

/// Decode (transparency composited onto the reference's checkerboard) and
/// preprocess every Inkling 2 image.
pub(crate) fn inkling2_preprocess_all(
    encoded: &[Vec<u8>],
    max_tokens: usize,
) -> Result<Vec<turbospark_vision_io::Inkling2Patches>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::inkling2_decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::inkling2_preprocess(&decoded, max_tokens)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// The InternVL preflight: from the headers alone, check the per-request
/// source-pixel and patch-byte budgets and return each image's
/// placeholder-run length, which its tile grid decides.
pub(crate) fn internvl_preflight_all(
    encoded: &[Vec<u8>],
    layout: &turbospark_vision_io::InternVlLayout,
) -> Result<Vec<usize>, String> {
    // One projector token stands for `merge^2` patches of `3 * patch^2` f32s.
    let bytes_per_token =
        (3 * (layout.patch * layout.merge).pow(2) * std::mem::size_of::<f32>()) as u64;
    let mut source_pixels = 0u64;
    let mut patch_bytes = 0u64;
    let mut counts = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        let tokens = layout
            .tokens_for(width as usize, height as usize)
            .map_err(|e| format!("image {i}: {e}"))?;
        patch_bytes = patch_bytes.saturating_add(tokens as u64 * bytes_per_token);
        if patch_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {patch_bytes} bytes of preprocessed patches; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
        counts.push(tokens);
    }
    Ok(counts)
}

/// Decode and tile every image for the InternViT tower, in request order.
pub(crate) fn internvl_preprocess_all(
    encoded: &[Vec<u8>],
    layout: &turbospark_vision_io::InternVlLayout,
) -> Result<Vec<turbospark_vision_io::InternVlTiles>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::internvl_preprocess(&decoded, layout.patch, &layout.params)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// The DeepSeek-OCR preflight: from the headers alone, check the per-request
/// source-pixel and view-byte budgets, and return each image's
/// placeholder-run length (the base view's run: 273 positions at 1024, 1057
/// at 2048).
pub(crate) fn deepseek_ocr_preflight_all(
    encoded: &[Vec<u8>],
    params: &turbospark_vision_io::DeepseekOcrParams,
) -> Result<Vec<usize>, String> {
    let per_view_bytes =
        (params.base_size * params.base_size * 3 * std::mem::size_of::<f32>()) as u64;
    let mut source_pixels = 0u64;
    let mut view_bytes = 0u64;
    let mut counts = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (width, height) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        source_pixels = source_pixels
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "image pixel count overflows".to_string())?;
        if source_pixels > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "images contain {source_pixels} source pixels; the per-request limit is {MAX_SOURCE_PIXELS_PER_REQUEST}"
            ));
        }
        view_bytes += per_view_bytes;
        if view_bytes > MAX_PATCH_BYTES_PER_REQUEST {
            return Err(format!(
                "images need {view_bytes} bytes of preprocessed views; the per-request limit is {MAX_PATCH_BYTES_PER_REQUEST}"
            ));
        }
        counts.push(params.image_tokens());
    }
    Ok(counts)
}

/// Decode and pad every image for the DeepSeek-OCR tower, in request order.
pub(crate) fn deepseek_ocr_preprocess_all(
    encoded: &[Vec<u8>],
    params: &turbospark_vision_io::DeepseekOcrParams,
) -> Result<Vec<turbospark_vision_io::DeepseekOcrView>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::deepseek_ocr_preprocess(&decoded, params)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// Decode and preprocess every image for the Gemma 4 tower, in request order.
pub(crate) fn gemma4_preprocess_all(
    encoded: &[Vec<u8>],
    max_soft_tokens: usize,
) -> Result<Vec<Gemma4Patches>, String> {
    encoded
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let decoded = turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?;
            turbospark_vision_io::gemma4_preprocess(&decoded, max_soft_tokens)
                .map_err(|e| format!("image {i}: {e}"))
        })
        .collect()
}

/// Decode every image and lay out its pages for Unlimited-OCR-2, in request
/// order, under the same aggregate pixel cap as the other towers.
pub(crate) fn uocr2_pages_all(encoded: &[Vec<u8>]) -> Result<Vec<Uocr2Page>, String> {
    let mut total = 0u64;
    let mut images = Vec::with_capacity(encoded.len());
    for (i, bytes) in encoded.iter().enumerate() {
        let (w, h) =
            turbospark_vision_io::image_dimensions(bytes).map_err(|e| format!("image {i}: {e}"))?;
        total += u64::from(w) * u64::from(h);
        if total > MAX_SOURCE_PIXELS_PER_REQUEST {
            return Err(format!(
                "the images in this request exceed {MAX_SOURCE_PIXELS_PER_REQUEST} source pixels"
            ));
        }
        images.push(
            turbospark_vision_io::decode_image_bytes(bytes)
                .map_err(|e| format!("image {i}: {e}"))?,
        );
    }
    Ok(turbospark_vision_io::uocr2_pages(&images))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(max_pixels: usize) -> PreprocessParams {
        PreprocessParams {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            in_channels: 3,
            min_pixels: 65_536,
            max_pixels,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            rescale_factor: 1.0 / 255.0,
            resize: Default::default(),
        }
    }

    fn gray_png(width: u32, height: u32) -> Vec<u8> {
        let image = image::GrayImage::from_pixel(width, height, image::Luma([0]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageLuma8(image)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        bytes.into_inner()
    }

    #[test]
    fn preflight_refuses_aggregate_patch_memory_before_preprocessing() {
        let png = gray_png(2048, 2048);
        let err = preflight_all(&[png.clone(), png], &params(16_777_216)).unwrap_err();
        assert!(err.contains("preprocessed patches"), "{err}");
        assert!(err.contains("134217728"), "{err}");
    }

    /// The Gemma 4 preflight reports the soft-token count the preprocessing
    /// will produce, from the header alone, and holds the same pixel limit.
    #[test]
    fn gemma4_preflight_counts_soft_tokens_and_holds_the_pixel_limit() {
        let png = gray_png(640, 480);
        assert_eq!(
            gemma4_preflight_all(std::slice::from_ref(&png), 280).unwrap(),
            vec![266]
        );
        let pre = gemma4_preprocess_all(&[png], 280).unwrap();
        assert_eq!(pre[0].soft_tokens(), 266);
        let big = gray_png(4096, 4096);
        let err = gemma4_preflight_all(&[big.clone(), big], 280).unwrap_err();
        assert!(err.contains("source pixels"), "{err}");
    }

    /// The CLIP preflight charges a fixed patch budget per image (the crop is
    /// the same whatever the source size), holds the aggregate pixel limit
    /// from headers alone, and the preprocess yields the 24x24 grid.
    #[test]
    fn clip_preflight_holds_the_limits_and_preprocess_yields_the_fixed_grid() {
        let params = turbospark_vision_io::ClipPreprocessParams {
            size: 336,
            layout: turbospark_vision_io::ClipLayout::Crop,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            rescale_factor: 1.0 / 255.0,
            pinpoints: Vec::new(),
        };
        let png = gray_png(640, 480);
        clip_preflight_all(std::slice::from_ref(&png), &params).unwrap();
        let out = clip_preprocess_all(&[png], &params).unwrap();
        assert_eq!((out[0].grid, out[0].num_patches()), (24, 576));
        // 4096 x 4096 is 16,777,216 source pixels: one fits, two do not.
        let big = gray_png(4096, 4096);
        let err = clip_preflight_all(&[big.clone(), big], &params).unwrap_err();
        assert!(err.contains("source pixels"), "{err}");
    }

    #[test]
    fn a_base64_data_url_decodes() {
        // "hello" in standard base64.
        assert_eq!(
            decode_data_url("data:image/png;base64,aGVsbG8=").unwrap(),
            b"hello"
        );
    }

    /// Padding is optional and whitespace is skipped, because clients differ
    /// on both and neither changes the bytes.
    #[test]
    fn padding_and_whitespace_are_tolerated() {
        assert_eq!(
            decode_data_url("data:image/png;base64,aGVsbG8").unwrap(),
            b"hello"
        );
        assert_eq!(
            decode_data_url("data:image/png;base64,aGVs\n bG8=").unwrap(),
            b"hello"
        );
    }

    /// **The refusal that keeps this server from becoming an HTTP client.**
    #[test]
    fn a_remote_url_is_refused_and_names_what_to_send() {
        let err = decode_data_url("https://example.com/cat.png").unwrap_err();
        assert!(err.contains("does not fetch remote"), "{err}");
        assert!(err.contains("data:"), "{err}");
    }

    /// A percent-encoded data URL is a DIFFERENT decoding; reading it as
    /// base64 yields garbage pixels rather than an error, so the encoding is
    /// checked rather than assumed.
    #[test]
    fn a_non_base64_data_url_is_refused() {
        let err = decode_data_url("data:image/png,%89PNG").unwrap_err();
        assert!(err.contains("not base64"), "{err}");
    }

    #[test]
    fn an_invalid_character_is_named_with_its_offset() {
        let err = decode_data_url("data:image/png;base64,aGVs!G8=").unwrap_err();
        assert!(err.contains("invalid base64"), "{err}");
    }

    /// F25: a URI scheme is case-insensitive by RFC 3986, and `;base64` is
    /// an ordinary token on the media-type side of the comma with no
    /// case-sensitivity rule of its own -- but this server used to require
    /// both spelled exactly lowercase.
    #[test]
    fn the_scheme_and_base64_token_are_case_insensitive() {
        assert_eq!(
            decode_data_url("DATA:image/png;BASE64,aGVsbG8=").unwrap(),
            b"hello"
        );
        assert_eq!(
            decode_data_url("Data:image/png;Base64,aGVsbG8=").unwrap(),
            b"hello"
        );
    }

    /// F25: RFC 4648's URL-safe alphabet (`-`/`_` for `+`/`/`) must decode
    /// the same bytes as the standard one -- some client libraries emit it
    /// for embedded images even though nothing here needs the property it
    /// exists for (no percent-encoding of `+`/`/`).
    #[test]
    fn the_url_safe_alphabet_decodes_the_same_bytes_as_standard() {
        // Swapping every `+`/`/` for `-`/`_` in a real standard-base64
        // payload must decode to the identical bytes.
        assert_eq!(
            base64_decode("+/+/").unwrap(),
            base64_decode("-_-_").unwrap()
        );
    }

    /// A megabyte data URL must not end up in a 400 body verbatim.
    #[test]
    fn a_long_url_is_elided_in_the_error() {
        let long = format!("https://example.com/{}", "a".repeat(5000));
        let err = decode_data_url(&long).unwrap_err();
        assert!(err.len() < 200, "error was {} bytes", err.len());
        assert!(err.contains(&format!("{} bytes", long.len())), "{err}");
    }

    /// `elide` used to slice at a raw byte offset (`&url[..60]`), which
    /// panics if byte 60 is not a char boundary. `"h"` plus thirty `"\u{00e9}"`
    /// (2 bytes each) puts the 30th `\u{00e9}` at bytes 59-60, so byte 60 sits
    /// mid-character -- exactly the case a naive slice cannot survive.
    #[test]
    fn a_multibyte_character_straddling_the_truncation_point_does_not_panic() {
        let url = format!("h{}", "\u{00e9}".repeat(30));
        assert!(!url.is_char_boundary(60), "fixture must straddle byte 60");
        let err = decode_data_url(&url).unwrap_err();
        assert!(err.contains("does not fetch remote"), "{err}");
    }
}
