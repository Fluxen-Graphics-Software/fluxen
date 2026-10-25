use motionforge::frame::ImageBuffer;
use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, PixelFormat};

#[test]
fn facade_exposes_a_cpu_buffer_without_ffmpeg_or_internal_crates() {
    let image = ImageBuffer::rgba8(
        1,
        1,
        vec![12, 34, 56, 255],
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .unwrap();

    assert_eq!(image.pixel_format, PixelFormat::Rgba8);
    assert_eq!(image.pixels, [12, 34, 56, 255]);
}
