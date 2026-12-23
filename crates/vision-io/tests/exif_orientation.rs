//! The EXIF orientation tag is applied at decode, as the reference loaders do
//! (`ImageOps.exif_transpose` in mlx-vlm and transformers), so a phone photo
//! reaches the model upright.

use image::ImageEncoder;
use turbospark_vision_io::{
    decode_image_bytes, image_dimensions, inkling2_decode_image_bytes, VisionIoError,
};

/// A little-endian TIFF block holding only tag 0x0112.
fn exif(orientation: u8) -> Vec<u8> {
    let mut v = b"II*\0\x08\0\0\0\x01\0".to_vec();
    v.extend([0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0]);
    v.extend([0; 4]);
    v
}

fn png(orientation: u8, w: u32, h: u32, color: image::ExtendedColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = image::codecs::png::PngEncoder::new(&mut out);
    encoder
        .set_exif_metadata(exif(orientation))
        .expect("png exif");
    encoder.write_image(data, w, h, color).expect("encodes");
    out
}

#[test]
fn every_orientation_matches_pil_exif_transpose() {
    // A 3x2 image whose red channel is the raster index times 40. The expected
    // rows are Pillow 13.0.0's own `exif_transpose` output for the same file.
    let expected: [(u8, u32, u32, [u8; 6]); 8] = [
        (1, 3, 2, [0, 1, 2, 3, 4, 5]),
        (2, 3, 2, [2, 1, 0, 5, 4, 3]),
        (3, 3, 2, [5, 4, 3, 2, 1, 0]),
        (4, 3, 2, [3, 4, 5, 0, 1, 2]),
        (5, 2, 3, [0, 3, 1, 4, 2, 5]),
        (6, 2, 3, [3, 0, 4, 1, 5, 2]),
        (7, 2, 3, [5, 2, 4, 1, 3, 0]),
        (8, 2, 3, [2, 5, 1, 4, 0, 3]),
    ];
    let rgb: Vec<u8> = (0..6).flat_map(|i| [i * 40, 0, 0]).collect();
    let rgba: Vec<u8> = (0..6).flat_map(|i| [i * 40, 0, 0, 255]).collect();
    for (orientation, w, h, want) in expected {
        let rgb = png(orientation, 3, 2, image::ExtendedColorType::Rgb8, &rgb);
        let rgba = png(orientation, 3, 2, image::ExtendedColorType::Rgba8, &rgba);
        for (what, got) in [
            ("shared", decode_image_bytes(&rgb).unwrap()),
            ("inkling2 rgb", inkling2_decode_image_bytes(&rgb).unwrap()),
            ("inkling2 rgba", inkling2_decode_image_bytes(&rgba).unwrap()),
        ] {
            let red: Vec<u8> = got.data.chunks_exact(3).map(|p| p[0] / 40).collect();
            assert_eq!(
                (got.width as u32, got.height as u32, red.as_slice()),
                (w, h, want.as_slice()),
                "{what}, orientation {orientation}"
            );
        }
        // The server sizes its token budget from the header alone.
        assert_eq!(image_dimensions(&rgb).unwrap(), (w, h), "{orientation}");
    }
}

#[test]
fn a_rotated_phone_jpeg_decodes_upright() {
    // Stored 40x16 with a white left end; orientation 6 puts it at the top.
    let (w, h) = (40u32, 16u32);
    let data: Vec<u8> = (0..w * h)
        .flat_map(|i| [if i % w < 8 { 255 } else { 0 }; 3])
        .collect();
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95);
    encoder.set_exif_metadata(exif(6)).expect("jpeg exif");
    encoder
        .write_image(&data, w, h, image::ExtendedColorType::Rgb8)
        .expect("encodes");

    assert_eq!(image_dimensions(&bytes).unwrap(), (16, 40));
    let got = decode_image_bytes(&bytes).unwrap();
    assert_eq!((got.width, got.height), (16, 40));
    assert!(got.sample(2, 2, 0) > 200 && got.sample(2, 13, 0) > 200);
    assert!(got.sample(37, 2, 0) < 50 && got.sample(37, 13, 0) < 50);
}

/// Reading the orientation goes around `ImageReader::decode`, which is what
/// checked the output buffer against the 64 MiB cap.
#[test]
fn a_sixteen_bit_image_past_the_allocation_cap_is_still_refused() {
    let mut bytes = png(1, 1, 1, image::ExtendedColorType::Rgba16, &[0; 8]);
    for at in [16, 20] {
        bytes[at..at + 4].copy_from_slice(&4096u32.to_be_bytes());
    }
    let mut crc = 0xffff_ffffu32;
    for &byte in &bytes[12..29] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    bytes[29..33].copy_from_slice(&(!crc).to_be_bytes());

    for result in [
        decode_image_bytes(&bytes),
        inkling2_decode_image_bytes(&bytes),
    ] {
        match result {
            Err(VisionIoError::Decode { detail }) => {
                assert!(detail.contains("limit"), "{detail}")
            }
            other => panic!("expected the allocation limit, got {other:?}"),
        }
    }
}
