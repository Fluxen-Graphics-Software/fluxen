use std::path::PathBuf;

use motionforge::color::Curves;
use motionforge::io::{
    Error, FrameEnvelope, FrameRate, FrameSink, FrameWriter, ImageDocument, ImagePlane, Output,
    PackedImage, PlaneSelection, Result, SequenceFormat,
};
use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FramePayload};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input_path = root.join("color_management/input/hdr-rgba.exr");
    let output_path = root.join("color_management/output/hdr-curves.exr");
    let before_preview_path = root.join("color_management/output/before-%03d.png");
    let preview_path = root.join("color_management/output/preview-%03d.png");

    let mut document = ImageDocument::read(&input_path)?;
    let selection = PlaneSelection::new("beauty", ["R", "G", "B", "A"]);
    let plane = document.select_plane(selection.clone())?;
    let input_bytes = plane.rgba32_float_bytes();
    write_preview(
        &before_preview_path,
        document.width,
        document.height,
        &input_bytes,
    )?;
    let curves = Curves::new(
        [0.0, 0.0, 0.15, 0.9, 1.0],
        [0.0, 0.05, 0.2, 0.95, 1.0],
        [0.0, 0.4, 0.8, 0.98, 1.0],
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed_bytes = curves
        .apply_rgba32_float_bytes(&input_bytes, document.width, document.height)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed_plane = ImagePlane::from_rgba32_float_bytes(
        document.width,
        document.height,
        ["R", "G", "B", "A"],
        &processed_bytes,
    )?;
    document.replace_plane(&selection, &processed_plane)?;
    document.write(&output_path)?;
    write_preview(
        &preview_path,
        document.width,
        document.height,
        &processed_bytes,
    )?;
    println!("processed float EXR with visible per-channel curves");
    Ok(())
}

fn write_preview(pattern: &std::path::Path, width: u32, height: u32, bytes: &[u8]) -> Result<()> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    let (pixels_float, _) = bytes.as_chunks::<16>();
    for pixel in pixels_float {
        for channel in 0..3 {
            let value = f32::from_ne_bytes(pixel[channel * 4..channel * 4 + 4].try_into().unwrap());
            let value = value.max(0.0);
            pixels.push((value / (1.0 + value) * 255.0).round() as u8);
        }
        pixels.push(255);
    }
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: pattern.to_path_buf(),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&FrameEnvelope::new(
        0,
        0.0,
        FramePayload::Packed(PackedImage::rgba8(
            width,
            height,
            pixels,
            ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
        )?),
    )?)?;
    writer.finish()?;
    Ok(())
}
