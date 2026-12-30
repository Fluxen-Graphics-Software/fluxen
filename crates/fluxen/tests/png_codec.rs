#![cfg(feature = "png")]

use fluxen::{
    png::{DecodeLimits, PngError, decode_rgba8, encode_rgba8},
    prelude::{AlphaMode, ColorSpace, PixelFormat},
};
use std::io::Cursor;

const LIMITS: DecodeLimits = DecodeLimits {
    max_width: 3,
    max_height: 2,
    max_alloc: 1024 * 1024,
};

// Independent RGB fixture also used by the FFmpeg still reader.
const RGB: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0x12, 0x16, 0xf1,
    0x4d, 0x00, 0x00, 0x00, 0x1d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xe0, 0x31, 0xf3, 0x4b,
    0xa9, 0x9a, 0xb0, 0xf1, 0xe4, 0x73, 0x86, 0x7f, 0x8c, 0xb2, 0x02, 0x35, 0x5f, 0x9e, 0xac, 0x91,
    0x03, 0x00, 0x50, 0x0d, 0x08, 0xaa, 0xd4, 0x20, 0x7f, 0x69, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

#[test]
fn decodes_rgb_in_row_order_and_supplies_opaque_alpha() {
    let image = decode_rgba8(Cursor::new(RGB), LIMITS).unwrap();
    assert_eq!((image.width, image.height), (3, 2));
    assert_eq!(image.pixel_format, PixelFormat::Rgba8);
    assert_eq!(image.color.color_space, ColorSpace::Srgb);
    assert_eq!(image.color.alpha_mode, AlphaMode::Straight);
    assert_eq!(
        image.pixels,
        [
            12, 54, 78, 255, 100, 122, 144, 255, 177, 201, 231, 255, 254, 1, 29, 255, 16, 124, 244,
            255, 228, 172, 30, 255,
        ]
    );
}

#[test]
fn round_trip_preserves_hidden_rgb_and_perceptual_srgb_tag() {
    let pixels = [
        255, 0, 9, 0, 0, 235, 0, 128, 30, 90, 255, 255, 4, 3, 2, 1, 24, 51, 60, 78, 201, 93, 26,
        200,
    ];
    let mut bytes = Vec::new();
    encode_rgba8(&mut bytes, 3, 2, &pixels).unwrap();
    let mut chunks = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n").unwrap();
    let mut tags = Vec::new();
    loop {
        let length = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        let kind = &chunks[4..8];
        if kind == b"IDAT" {
            break;
        }
        if kind == b"sRGB" {
            tags.push(&chunks[8..8 + length]);
        }
        chunks = &chunks[12 + length..];
    }
    assert_eq!(tags, [&[0u8][..]]);
    let image = decode_rgba8(Cursor::new(bytes), LIMITS).unwrap();
    assert_eq!((image.width, image.height), (3, 2));
    assert_eq!(image.pixels, pixels);
}

#[test]
fn rejects_bad_layouts_before_writing_and_bounds_decoding() {
    for (width, height, pixels) in [(0, 1, &[][..]), (1, 1, &[0; 3][..]), (1, 1, &[0; 5][..])] {
        let mut bytes = Vec::new();
        assert!(matches!(
            encode_rgba8(&mut bytes, width, height, pixels),
            Err(PngError::InvalidLayout(_))
        ));
        assert!(bytes.is_empty());
    }
    for limits in [
        DecodeLimits {
            max_width: 2,
            ..LIMITS
        },
        DecodeLimits {
            max_height: 1,
            ..LIMITS
        },
        DecodeLimits {
            max_alloc: 1,
            ..LIMITS
        },
    ] {
        assert!(decode_rgba8(Cursor::new(RGB), limits).is_err());
    }
    for input in [&b"not a PNG"[..], &RGB[..40]] {
        assert!(decode_rgba8(Cursor::new(input), LIMITS).is_err());
    }
}
