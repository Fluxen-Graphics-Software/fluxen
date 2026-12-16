use std::path::{Path, PathBuf};

use motionforge::algorithms::{Glow, GlowMode};
use motionforge::graph::{
    GlowNode, GraphInputs, GraphOutputs, GraphSessionInput, InputBinding, InputResource,
    OutputBinding, OutputResource, RenderGraph,
};
use motionforge::io::{
    Error, FrameEnvelope, FramePayload, FrameSink, FrameWriter, Output, PackedImage, Result,
    StillImageFormat,
};
use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace};
use motionforge::{GraphOutputValue, GraphSession};

fn main() -> Result<()> {
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("glow/output");
    std::fs::create_dir_all(&output)?;

    let ordinary = fixture(160, 108, |x, y| match (x, y) {
        (43..=53, 45..=55) => [255, 231, 182, 255],
        (107..=117, 52..=62) => [136, 105, 85, 255],
        _ => [0, 0, 0, 255],
    })?;
    render(&output, "ordinary", ordinary, GlowMode::Add)?;

    let edge = fixture(161, 109, |x, y| match (x, y) {
        (0..=8, 0..=8) => [185, 240, 255, 255],
        (7..=8, 9..=10) => [244, 40, 211, 0],
        (54..=62, 48..=56) => [255, 224, 175, 96],
        (107..=115, 48..=56) => [255, 224, 175, 255],
        (139..=149, 85..=95) => [250, 255, 243, 0],
        _ => [0, 0, 0, 255],
    })?;
    render(&output, "edge", edge, GlowMode::Screen)?;

    println!(
        "Glow wrote the ordinary and edge input/output pairs to {}",
        output.display()
    );
    Ok(())
}

fn fixture(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Result<PackedImage> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend(pixel(x, y));
        }
    }
    PackedImage::rgba8(
        width,
        height,
        pixels,
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .map_err(Into::into)
}

fn render(root: &Path, name: &str, image: PackedImage, mode: GlowMode) -> Result<()> {
    let source = FrameEnvelope::new(0, 0.0, FramePayload::Packed(image))?;
    write_png(&root.join(format!("{name}-input.png")), &source)?;

    let descriptor = source.descriptor()?;
    let image = source.into_packed()?;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let config = Glow::new(12, 1.1, Some(0.4), mode)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(GlowNode::new(input, config))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "source",
        InputResource::Texture(input),
    )])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "glow",
        OutputResource::Texture(output),
    )])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new_with_inputs(graph, inputs, "source", outputs, 1)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    session
        .submit_inputs(
            descriptor,
            &[GraphSessionInput {
                name: "source",
                pixels: &image.pixels,
            }],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let completed = loop {
        if let Some(frame) = session
            .poll_outputs_completed()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        {
            break frame;
        }
        std::thread::yield_now();
    };
    let output = completed
        .outputs
        .into_iter()
        .next()
        .ok_or_else(|| Error::InvalidArgument("Glow graph did not return its output".into()))?;
    let GraphOutputValue::Texture {
        descriptor: output_desc,
        pixels,
    } = output.value
    else {
        return Err(Error::InvalidArgument(
            "Glow graph output is not a full texture".into(),
        ));
    };
    let result = FrameEnvelope::new(
        completed.descriptor.index,
        completed.descriptor.timestamp.0,
        FramePayload::Packed(PackedImage::from_raw(
            output_desc.extent.width,
            output_desc.extent.height,
            output_desc.format,
            pixels,
            completed.descriptor.color,
        )?),
    )?;
    write_png(&root.join(format!("{name}-glow.png")), &result)
}

fn write_png(path: &Path, frame: &FrameEnvelope) -> Result<()> {
    let mut writer = FrameWriter::open(Output::Image {
        path: path.to_owned(),
        format: StillImageFormat::Png,
    })?;
    writer.write_envelope(frame)?;
    writer.finish()
}
