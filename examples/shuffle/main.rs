use std::path::PathBuf;

use motionforge::graph::{
    GraphInputs, GraphSessionInput, InputBinding, InputResource, OutputBinding, OutputResource,
};
use motionforge::io::{
    FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output, SequenceFormat,
};
use motionforge::{
    Error, FrameEnvelope, FramePayload, GraphOutputValue, GraphOutputs, GraphSession, PackedImage,
    RenderGraph, Result,
    algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource},
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shuffle");
    let primary_path = root.join("input/primary-%03d.png");
    let secondary_path = root.join("input/secondary-%03d.png");
    let mut primary_stream = FrameSequence::open_auto(
        Input::sequence(&primary_path, FrameRate::new(1, 1)?, 1),
        None,
    )?;
    let mut secondary_stream = FrameSequence::open_auto(
        Input::sequence(&secondary_path, FrameRate::new(1, 1)?, 1),
        None,
    )?;
    let primary_frame = primary_stream
        .next_envelope()?
        .ok_or_else(|| Error::InvalidArgument("Shuffle primary fixture is empty".into()))?;
    let secondary_frame = secondary_stream
        .next_envelope()?
        .ok_or_else(|| Error::InvalidArgument("Shuffle secondary fixture is empty".into()))?;
    let primary = primary_frame.packed()?.clone();
    let secondary = secondary_frame.packed()?.clone();
    if (primary.width, primary.height) != (secondary.width, secondary.height) {
        return Err(Error::InvalidArgument(
            "Shuffle fixtures must have matching dimensions".into(),
        ));
    }

    let mut graph = RenderGraph::new();
    let texture_desc = primary_frame.descriptor()?.image;
    let primary_texture = graph
        .import_texture(texture_desc)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let secondary_texture = graph
        .import_texture(texture_desc)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output_texture = graph
        .attach(
            motionforge::graph::ShuffleNode::new(
                primary_texture,
                ChannelShuffle::identity()
                    .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
                    .with_green(ShuffleSource::Primary(RgbaChannel::Alpha))
                    .with_blue(ShuffleSource::Black)
                    .with_alpha(ShuffleSource::Primary(RgbaChannel::Alpha)),
            )
            .with_secondary(secondary_texture),
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary_texture)),
        InputBinding::new("secondary", InputResource::Texture(secondary_texture)),
    ])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "shuffled",
        OutputResource::Texture(output_texture),
    )])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new_with_inputs(graph, inputs, "primary", outputs, 1)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let descriptor = primary_frame
        .descriptor()
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    session
        .submit_inputs(
            descriptor,
            &[
                GraphSessionInput {
                    name: "primary",
                    pixels: &primary.pixels,
                },
                GraphSessionInput {
                    name: "secondary",
                    pixels: &secondary.pixels,
                },
            ],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let batch = loop {
        if let Some(batch) = session
            .poll_outputs_completed()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        {
            break batch;
        }
        std::thread::yield_now();
    };
    let Some(output) = batch
        .outputs
        .iter()
        .find(|output| output.name == "shuffled")
    else {
        return Err(Error::InvalidArgument(
            "Shuffle graph did not return its named output".into(),
        ));
    };
    let GraphOutputValue::Texture { pixels, .. } = &output.value else {
        return Err(Error::InvalidArgument(
            "Shuffle graph output must be an RGBA texture".into(),
        ));
    };
    let output_frame = FrameEnvelope::new(
        batch.descriptor.index,
        batch.descriptor.timestamp.0,
        FramePayload::Packed(PackedImage {
            pixels: pixels.clone(),
            color: batch.descriptor.color,
            ..primary.clone()
        }),
    )?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&output_frame)?;
    writer.finish()?;
    println!(
        "Shuffle example wrote {}",
        root.join("output/frame-001.png").display()
    );
    Ok(())
}
