use std::path::{Path, PathBuf};

use motionforge::algorithms::Bloom;
use motionforge::graph::{
    BloomNode, GraphInputs, GraphOutputs, GraphSessionInput, InputBinding, InputResource,
    OutputBinding, OutputResource, RenderGraph,
};
use motionforge::io::{
    Error, FrameEnvelope, FramePayload, FrameSink, FrameWriter, Output, PackedImage, Result,
    StillImageFormat,
};
use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace};
use motionforge::{GraphOutputValue, GraphSession};

const THRESHOLD: f32 = 0.5;
const SOFT_KNEE: f32 = 0.23;
const INTENSITY: f32 = 1.5;

fn main() -> Result<()> {
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bloom/output");
    std::fs::create_dir_all(&output)?;

    let ordinary = fixture(240, 128, |x, y| match (x, y) {
        (35..=47, 54..=66) => [255, 239, 204, 255],
        (153..=165, 54..=66) => [173, 173, 173, 255],
        _ => [0, 0, 0, 255],
    })?;
    let ordinary = FrameEnvelope::new(0, 0.0, FramePayload::Packed(ordinary))?;
    write_png(&output.join("ordinary-input.png"), &ordinary)?;
    for (name, radius, knee) in [
        ("ordinary-narrow", 2, 0.0),
        ("ordinary-hard", 8, 0.0),
        ("ordinary-soft", 8, SOFT_KNEE),
    ] {
        render(&output.join(format!("{name}.png")), &ordinary, radius, knee)?;
    }

    let edge = fixture(177, 113, |x, y| match (x, y) {
        (0..=8, 0..=8) => [183, 240, 255, 255],
        (7..=8, 9..=10) => [244, 40, 211, 0],
        (48..=55, 48..=55) => [255, 230, 185, 96],
        (112..=119, 48..=55) => [255, 230, 185, 255],
        (146..=152, 85..=92) => [249, 255, 243, 0],
        _ => [0, 0, 0, 255],
    })?;
    let edge = FrameEnvelope::new(0, 0.0, FramePayload::Packed(edge))?;
    write_png(&output.join("edge-input.png"), &edge)?;
    render(&output.join("edge-soft.png"), &edge, 4, SOFT_KNEE)?;

    println!(
        "Bloom wrote its fixtures and rendered variants to {}",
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

fn render(path: &Path, source: &FrameEnvelope, radius: u32, knee: f32) -> Result<()> {
    let descriptor = source.descriptor()?;
    let image = source.packed()?;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let config = Bloom::new(radius, INTENSITY, THRESHOLD, knee)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(BloomNode::new(input, config))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "source",
        InputResource::Texture(input),
    )])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "bloom",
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
    let output =
        completed.outputs.into_iter().next().ok_or_else(|| {
            Error::InvalidArgument("Bloom graph did not return its output".into())
        })?;
    let GraphOutputValue::Texture {
        descriptor: output_desc,
        pixels,
    } = output.value
    else {
        return Err(Error::InvalidArgument(
            "Bloom graph output is not a full texture".into(),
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
    write_png(path, &result)
}

fn write_png(path: &Path, frame: &FrameEnvelope) -> Result<()> {
    let mut writer = FrameWriter::open(Output::Image {
        path: path.to_owned(),
        format: StillImageFormat::Png,
    })?;
    writer.write_envelope(frame)?;
    writer.finish()
}
