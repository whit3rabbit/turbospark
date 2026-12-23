//! Image bytes to RGB8 pixels.
//!
//! Kept separate from [`mod@crate::preprocess`] on purpose, and the reason is a
//! testing constraint rather than tidiness: **JPEG decode is not bit-compatible
//! across decoders**. Pillow and the `image` crate disagree on individual
//! samples of the same JPEG (different IDCT and chroma upsampling), so a parity
//! fixture sourced from a JPEG would compare this crate's arithmetic against
//! the reference's arithmetic PLUS a decoder difference, and a failure could
//! not be attributed. Every oracle fixture therefore starts from synthetic
//! pixels generated identically on both sides, and decode is exercised by its
//! own tests against its own invariants.

use std::io::Cursor;

use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder};

use crate::error::VisionIoError;

/// Cap on either side of a decoded image.
///
/// Not a format limit. It bounds the allocation a hostile or corrupt file can
/// ask for before any of the pixel work starts. This still admits the
/// checkpoint's 4,064-pixel extreme while bounding an RGB8 decode to 48 MiB.
pub const MAX_IMAGE_DIM: u32 = 4_096;

fn decode_error(e: impl std::fmt::Display) -> VisionIoError {
    VisionIoError::Decode {
        detail: e.to_string(),
    }
}

fn limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(u64::from(MAX_IMAGE_DIM) * u64::from(MAX_IMAGE_DIM) * 4);
    limits
}

/// A decoder that has read the header only, and the image's EXIF orientation.
/// A tag that cannot be read counts as none.
fn open(bytes: &[u8]) -> Result<(impl ImageDecoder + '_, Orientation), VisionIoError> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(decode_error)?;
    reader.limits(limits());
    let mut decoder = reader.into_decoder().map_err(decode_error)?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    Ok((decoder, orientation))
}

/// Read an image's dimensions without allocating its pixel buffer.
///
/// These are the DISPLAYED `(width, height)`, after the EXIF orientation, so
/// they match what [`decode_image_bytes`] returns. The same strict decoder
/// limits are installed first, so callers can budget a whole request before
/// decoding any image.
pub fn image_dimensions(bytes: &[u8]) -> Result<(u32, u32), VisionIoError> {
    let (decoder, orientation) = open(bytes)?;
    let (width, height) = decoder.dimensions();
    Ok(match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (height, width),
        _ => (width, height),
    })
}

/// Decode under this module's limits and turn the image upright.
///
/// Every reference loader runs `ImageOps.exif_transpose` before its processor.
/// Without it a portrait phone photo reaches the model on its side.
pub(crate) fn decode_upright(bytes: &[u8]) -> Result<DynamicImage, VisionIoError> {
    let (decoder, orientation) = open(bytes)?;
    // `ImageReader::decode` checks the output buffer against the allocation
    // limit. `into_decoder` does not, and a 16-bit PNG can pass the side caps
    // at twice that size.
    limits()
        .reserve(decoder.total_bytes())
        .map_err(decode_error)?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(decode_error)?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// Decoded pixels, 8 bits per sample, three interleaved channels, row-major.
///
/// Interleaved rather than planar because that is what every decoder hands
/// back, and the only consumer ([`crate::preprocess()`]) reads it with an
/// explicit stride either way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8Image {
    pub width: usize,
    pub height: usize,
    /// `height * width * 3` samples, `(y, x, c)` order.
    pub data: Vec<u8>,
}

impl Rgb8Image {
    /// Wrap an existing buffer, checking it against the stated dimensions.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, VisionIoError> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| VisionIoError::InvalidDimensions {
                detail: format!("{width}x{height} overflows a pixel count"),
            })?;
        if data.len() != expected {
            return Err(VisionIoError::InvalidDimensions {
                detail: format!(
                    "{width}x{height} RGB8 needs {expected} samples, got {}",
                    data.len()
                ),
            });
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// One sample, by pixel coordinate and channel.
    pub fn sample(&self, y: usize, x: usize, c: usize) -> u8 {
        self.data[(y * self.width + x) * 3 + c]
    }
}

/// Decode an encoded image, converting to RGB8, with its EXIF orientation
/// applied.
///
/// Grayscale is broadcast to three channels and an alpha channel is dropped,
/// both by `to_rgb8`, matching the reference processor's `convert("RGB")`.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<Rgb8Image, VisionIoError> {
    let rgb = decode_upright(bytes)?.to_rgb8();
    // Shape the buffer by the decoded image's own dims, not a header probe: a
    // probe that disagreed with the decode (same pixel count, swapped sides)
    // would pass the length check and silently mis-stride every row.
    let (width, height) = rgb.dimensions();
    Rgb8Image::new(width as usize, height as usize, rgb.into_raw())
}

/// Read and decode an image file.
pub fn decode_image_file(path: &std::path::Path) -> Result<Rgb8Image, VisionIoError> {
    let bytes = std::fs::read(path).map_err(|e| VisionIoError::Decode {
        detail: format!("{}: {e}", path.display()),
    })?;
    decode_image_bytes(&bytes)
}
