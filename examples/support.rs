#![allow(dead_code)]

use std::path::{Path, PathBuf};

use motionforge::graph::{GraphNode, RenderGraph};
use motionforge::io::{
    CachePaths, Error, FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter, Input,
    Output, Result, SequenceFormat,
};
use motionforge::{
    Frame, FrameEnvelope, FramePayload, GraphSession, ImageBuffer, TextureId, Timestamp,
};

pub fn run_sequence<F>(example: &str, build: F) -> Result<()>
where
    F: FnOnce(&mut RenderGraph, TextureId) -> Result<TextureId>,
{
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join(example).join("input/frame-%03d.png");
    let output = root.join(example).join("output/frame-%03d.png");
    let cache = CachePaths::from_stem(root.join(example).join("output/cache"));
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(cache),
    )?;
    let Some(first) = stream.next_envelope()? else {
        return Ok(());
    };
    let descriptor = first.descriptor()?;
    let mut graph = RenderGraph::new();
    let input_texture = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input_texture, first.packed()?.pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output_texture = build(&mut graph, input_texture)?;
    let mut session = GraphSession::new(graph, input_texture, output_texture, 3)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut writer = None;
    let mut count = 0_u64;

    write_processed(&mut session, first, &mut writer, &output)?;
    count += 1;
    while let Some(frame) = stream.next_envelope()? {
        write_processed(&mut session, frame, &mut writer, &output)?;
        count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("{example} example processed {count} frames through RenderGraph");
    Ok(())
}

pub fn run_video<F>(example: &str, input: PathBuf, output: PathBuf, build: F) -> Result<()>
where
    F: FnOnce(&mut RenderGraph, TextureId) -> Result<TextureId>,
{
    let mut stream = FrameSequence::open_auto(Input::video(input), None)?;
    let Some(first) = stream.next_envelope()? else {
        return Ok(());
    };
    let descriptor = first.descriptor()?;
    let mut graph = RenderGraph::new();
    let input_texture = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input_texture, first.packed()?.pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output_texture = build(&mut graph, input_texture)?;
    let mut session = GraphSession::new(graph, input_texture, output_texture, 3)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let frame_rate = stream.frame_rate().unwrap_or(FrameRate::new(30, 1)?);
    let mut writer = None;
    let mut count = 0_u64;

    write_processed_with_output(
        &mut session,
        first,
        &mut writer,
        Output::Video {
            path: output.clone(),
            frame_rate,
            codec: motionforge::io::VideoCodec::Ffv1,
        },
    )?;
    count += 1;
    while let Some(frame) = stream.next_envelope()? {
        write_processed_with_output(
            &mut session,
            frame,
            &mut writer,
            Output::Video {
                path: output.clone(),
                frame_rate,
                codec: motionforge::io::VideoCodec::Ffv1,
            },
        )?;
        count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("{example} decoded, processed, and encoded {count} frames through RenderGraph");
    Ok(())
}

fn write_processed(
    session: &mut GraphSession,
    frame: FrameEnvelope,
    writer: &mut Option<FrameWriter>,
    output: &Path,
) -> Result<()> {
    write_processed_with_output(
        session,
        frame,
        writer,
        Output::Sequence {
            pattern: output.to_path_buf(),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(4, 1)?,
            start_number: 1,
        },
    )
}

fn write_processed_with_output(
    session: &mut GraphSession,
    frame: FrameEnvelope,
    writer: &mut Option<FrameWriter>,
    output: Output,
) -> Result<()> {
    let packed = frame.packed()?.clone();
    let image = ImageBuffer::rgba8(packed.width, packed.height, packed.pixels, packed.color)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let owned = Frame::new(image, frame.index, Timestamp(frame.pts_seconds))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed = session
        .process_frame(owned)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output_frame = FrameEnvelope::new(
        processed.index,
        processed.timestamp.0,
        FramePayload::Packed(processed.image),
    )?;
    if writer.is_none() {
        *writer = Some(FrameWriter::open(output)?);
    }
    writer
        .as_mut()
        .expect("writer initialized before writing")
        .write_envelope(&output_frame)
}

pub fn attach<N>(graph: &mut RenderGraph, node: N) -> Result<TextureId>
where
    N: GraphNode<Output = TextureId>,
    N::Error: std::fmt::Display,
{
    graph
        .attach(node)
        .map_err(|error| Error::InvalidArgument(error.to_string()))
}
