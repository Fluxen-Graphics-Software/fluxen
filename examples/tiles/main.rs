//! Process an image sequence through a halo-aware tiled CPU reference.

use std::path::PathBuf;

use motionforge::{
    BorderPolicy, CachePaths, Error, FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter,
    GaussianBlur, Input, Output, Result, SequenceFormat, TileShape, blur_rgba8_tiled,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("tiles/input/frame-%03d.png");
    let output = root.join("tiles/output/frame-%03d.png");
    let cache = CachePaths::from_stem(root.join("tiles/output/cache"));
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(cache),
    )?;
    let blur =
        GaussianBlur::new(2, 1.2).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let shape = TileShape::new(64, 64, blur.radius)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut writer = None;
    let mut count = 0_u64;

    while let Some(frame) = stream.next_envelope()? {
        let packed = frame.packed()?;
        let pixels = blur_rgba8_tiled(
            &packed.pixels,
            packed.width,
            packed.height,
            blur,
            shape,
            BorderPolicy::Clamp,
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        if writer.is_none() {
            writer = Some(FrameWriter::open(Output::Sequence {
                pattern: output.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1)?,
                start_number: 1,
            })?);
        }
        let frame = motionforge::FrameEnvelope::new(
            frame.index,
            frame.pts_seconds,
            motionforge::FramePayload::Packed(motionforge::PackedImage {
                pixels,
                ..packed.clone()
            }),
        )?;
        writer
            .as_mut()
            .expect("writer initialized before writing")
            .write_envelope(&frame)?;
        count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!(
        "tiled blur processed {count} frames with halo {}",
        shape.halo
    );
    Ok(())
}
