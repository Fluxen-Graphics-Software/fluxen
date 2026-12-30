//! Revision-one Dusk source through the public, backend-independent facade.
use fluxen::algorithms::dusk_rgba8_v1;
use fluxen::prelude::{AlphaMode, ColorSpace, PixelFormat};

#[test]
fn dusk_revision_one_preserves_layout_coverage_and_landmarks() {
    let image = dusk_rgba8_v1();
    image.validate().unwrap();
    assert_eq!((image.width, image.height), (960, 540));
    assert_eq!(image.pixel_format, PixelFormat::Rgba8);
    assert_eq!(image.color.color_space, ColorSpace::Srgb);
    assert_eq!(image.color.alpha_mode, AlphaMode::Straight);
    assert_eq!(image.pixels.len(), 2_073_600);
    assert!(image.pixels.chunks_exact(4).all(|rgba| rgba[3] == 255));

    // Fixed byte witnesses across the sky, sun, ridges, shoreline and water.
    for (x, y, expected) in [
        (0, 0, [25, 27, 65, 255]),
        (480, 100, [60, 55, 78, 255]),
        (78, 198, [83, 64, 101, 255]),
        (615, 238, [252, 192, 102, 255]),
        (517, 283, [87, 56, 95, 255]),
        (416, 334, [45, 39, 76, 255]),
        (0, 356, [25, 28, 55, 255]),
        (959, 357, [93, 53, 94, 255]),
        (615, 420, [72, 46, 81, 255]),
        (480, 455, [64, 45, 85, 255]),
        (0, 539, [23, 28, 58, 255]),
        (959, 539, [24, 29, 68, 255]),
    ] {
        let offset = 4 * (y * 960 + x);
        assert_eq!(
            &image.pixels[offset..offset + 4],
            &expected,
            "pixel ({x}, {y})"
        );
    }
}

#[test]
fn dusk_restarts_the_same_grain_sequence_for_each_request() {
    let first = dusk_rgba8_v1();
    let second = dusk_rgba8_v1();
    assert!(
        first.pixels == second.pixels,
        "Dusk bytes changed between requests"
    );
}
