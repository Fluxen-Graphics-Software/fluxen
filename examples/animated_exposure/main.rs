use std::{path::PathBuf, process::Command};

use motionforge::GraphSession;
use motionforge::algorithms::Exposure;
use motionforge::graph::{
    ExposureNode, GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue, RenderGraph,
};
use motionforge::io::{
    Error, FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output, Result,
    SequenceFormat,
};
use motionforge::io::{FrameEnvelope, FramePayload, PackedImage};

const STOPS_PER_FRAME: [f32; 4] = [-1.0, 0.0, 0.75, 1.5];

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("animated_exposure");
    let input_pattern = root.join("input/frame-%03d.png");
    let output_pattern = root.join("output/frame-%03d.png");
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input_pattern, FrameRate::new(4, 1)?, 1),
        None,
    )?;
    let Some(first) = stream.next_envelope()? else {
        return Err(Error::InvalidArgument(
            "animated Exposure example has no input frames".into(),
        ));
    };

    let first_descriptor = first.descriptor()?;
    let first_pixels = first.packed()?.pixels.clone();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(first_descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, first_pixels)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(ExposureNode::with_animatable_stops(
            input,
            Exposure::new(0.0).map_err(|error| Error::InvalidArgument(error.to_string()))?,
        ))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let parameter = graph
        .parameters_for_output(output)
        .into_iter()
        .find(|slot| slot.name == "exposure.stops")
        .ok_or_else(|| Error::InvalidArgument("Exposure stops slot is missing".into()))?
        .id;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let frame_rate = stream.frame_rate().unwrap_or(FrameRate::new(4, 1)?);
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: output_pattern,
        format: SequenceFormat::Png,
        frame_rate,
        start_number: 1,
    })?;

    process(
        &mut session,
        &mut writer,
        first,
        parameter,
        STOPS_PER_FRAME[0],
    )?;
    let mut processed_frames = 1;
    while let Some(frame) = stream.next_envelope()? {
        let stops = STOPS_PER_FRAME
            .get(processed_frames)
            .copied()
            .ok_or_else(|| Error::InvalidArgument("unexpected extra input frame".into()))?;
        process(&mut session, &mut writer, frame, parameter, stops)?;
        processed_frames += 1;
    }
    if processed_frames != STOPS_PER_FRAME.len() {
        return Err(Error::InvalidArgument(format!(
            "expected {} input frames, processed {processed_frames}",
            STOPS_PER_FRAME.len()
        )));
    }
    writer.finish()?;
    run_cli_keyframe_example(&root)?;
    println!("animated Exposure wrote {processed_frames} frames to output/");
    Ok(())
}

fn run_cli_keyframe_example(root: &std::path::Path) -> Result<()> {
    let executable = std::env::var_os("MFORGE_BIN").ok_or_else(|| {
        Error::InvalidArgument(
            "set MFORGE_BIN to a built mforge executable to run the CLI keyframe example".into(),
        )
    })?;
    let generated_output = root.join("cli-output");
    if generated_output.exists() {
        std::fs::remove_dir_all(&generated_output).map_err(|error| {
            Error::InvalidArgument(format!(
                "failed to clear previous CLI example output {}: {error}",
                generated_output.display()
            ))
        })?;
    }
    let status = Command::new(executable)
        .args([
            "-i",
            "input=examples/animated_exposure/input/frame-%03d.png",
            "-vf",
            "exposure=stops=0",
            "-o",
            "examples/animated_exposure/cli-output/frame-%03d.png",
            "--animation",
            "examples/animated_exposure/animation.mfg.anim.json",
        ])
        .current_dir(
            root.parent()
                .and_then(std::path::Path::parent)
                .expect("example manifest has a workspace parent"),
        )
        .status()
        .map_err(|error| Error::InvalidArgument(format!("failed to start mforge: {error}")))?;
    if !status.success() {
        return Err(Error::InvalidArgument(format!(
            "mforge keyframe example exited with {status}"
        )));
    }
    Ok(())
}

fn process(
    session: &mut GraphSession,
    writer: &mut FrameWriter,
    frame: FrameEnvelope,
    parameter: motionforge::graph::GraphParameterId,
    stops: f32,
) -> Result<()> {
    let descriptor = frame.descriptor()?;
    let pixels = frame.packed()?.pixels.clone();
    let snapshot = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
        parameter,
        GraphParameterValue::F32(stops),
    )])
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    session
        .submit_with_parameters(descriptor, pixels, snapshot)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed = loop {
        if let Some(processed) = session
            .poll_completed()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        {
            break processed;
        }
        std::thread::yield_now();
    };
    let image = PackedImage::rgba8(
        processed.descriptor.image.extent.width,
        processed.descriptor.image.extent.height,
        processed.pixels,
        processed.descriptor.color,
    )?;
    let output = FrameEnvelope::new(
        processed.descriptor.index,
        processed.descriptor.timestamp.0,
        FramePayload::Packed(image),
    )?;
    writer.write_envelope(&output)
}
