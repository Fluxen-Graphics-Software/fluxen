use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace, ImageBuffer, PixelFormat};

#[test]
fn image_buffer_accepts_user_owned_rgba8_bytes_without_media_features() {
    let image = ImageBuffer::rgba8(
        2,
        1,
        vec![255, 0, 0, 255, 0, 255, 0, 255],
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .unwrap();

    assert_eq!(image.pixel_format, PixelFormat::Rgba8);
    assert_eq!(image.pixels.len(), 8);
    assert_eq!(image.as_frame_desc().index, 0);
}
