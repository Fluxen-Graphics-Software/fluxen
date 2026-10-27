use std::path::PathBuf;

use motionforge::graph::EffectChainNode;
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Error, FrameEnvelope, FramePayload, FrameRate, FrameSink,
    FrameWriter, GaussianBlur, GaussianBlurEffect, GraphSession, ImageBuffer, Output, RenderGraph,
    Result, SequenceFormat,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let width = 320;
    let height = 180;
    let image = ImageBuffer::rgba8(width, height, gradient(width, height), color())?;
    let descriptor = image.as_frame_desc();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, image.pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(
            EffectChainNode::new(input).with_effect(GaussianBlurEffect::new(
                GaussianBlur::new(3, 1.2)
                    .map_err(|error| Error::InvalidArgument(error.to_string()))?,
            )),
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 2)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed = session
        .process(descriptor, image.pixels)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let result = FrameEnvelope::new(
        0,
        0.0,
        FramePayload::Packed(ImageBuffer::rgba8(
            width,
            height,
            processed.pixels,
            color(),
        )?),
    )?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("low_level_graph/output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&result)?;
    writer.finish()?;
    println!("built and executed a low-level graph with one blur pass");
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                160,
                255,
            ]);
        }
    }
    pixels
}
