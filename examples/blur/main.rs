use std::path::PathBuf;

use motionforge::{
    CachePaths, EffectChain, Error, Executor, FrameEnvelope, FrameRate, FrameSequence, FrameSink,
    FrameStream, FrameWriter, GaussianBlur, GaussianBlurEffect, Input, Output, RenderGraph, Result,
    SequenceFormat, WgpuBackend,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("blur/input/frame-%03d.png");
    let output = root.join("blur/output/frame-%03d.png");
    let cache = CachePaths::from_stem(root.join("blur/output/cache"));
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(cache),
    )?;
    let mut executor = Executor::new(
        WgpuBackend::new().map_err(|error| Error::InvalidArgument(error.to_string()))?,
    );
    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(
        GaussianBlur::new(3, 1.2).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    let mut writer = None;
    let mut count = 0_u64;

    while let Some(frame) = stream.next_envelope()? {
        let frame = process_frame(frame, &mut executor, &mut effects)?;
        if writer.is_none() {
            writer = Some(FrameWriter::open(Output::Sequence {
                pattern: output.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1)?,
                start_number: 1,
            })?);
        }
        writer
            .as_mut()
            .expect("writer initialized before writing")
            .write_envelope(&frame)?;
        count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("blur example processed {count} frames");
    Ok(())
}

fn process_frame(
    frame: FrameEnvelope,
    executor: &mut Executor<WgpuBackend>,
    effects: &mut EffectChain,
) -> Result<FrameEnvelope> {
    let descriptor = frame.descriptor()?;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, frame.packed()?.pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = effects
        .build(&mut graph, input)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let plan = graph
        .finish()
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    executor
        .execute(&descriptor, &plan)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let pixels = executor
        .backend_mut()
        .readback_rgba8(output, frame.packed()?.width, frame.packed()?.height)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let packed = frame.packed()?.clone();
    FrameEnvelope::new(
        frame.index,
        frame.pts_seconds,
        motionforge::FramePayload::Packed(motionforge::PackedImage { pixels, ..packed }),
    )
}
