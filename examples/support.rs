use std::path::PathBuf;

use motionforge::io::{
    CachePaths, Error, FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter, Input,
    Output, Result, SequenceFormat,
};
use motionforge::{Frame, FrameEnvelope, FramePayload, ImageBuffer, Timestamp, WgpuPipeline};

pub fn run_sequence(example: &str, mut pipeline: WgpuPipeline) -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join(example).join("input/frame-%03d.png");
    let output = root.join(example).join("output/frame-%03d.png");
    let cache = CachePaths::from_stem(root.join(example).join("output/cache"));
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(cache),
    )?;
    let mut writer = None;
    let mut count = 0_u64;

    while let Some(frame) = stream.next_envelope()? {
        let frame = process_frame(frame, &mut pipeline)?;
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
    println!("{example} example processed {count} frames");
    Ok(())
}

fn process_frame(frame: FrameEnvelope, pipeline: &mut WgpuPipeline) -> Result<FrameEnvelope> {
    let packed = frame.packed()?;
    let input = ImageBuffer::rgba8(
        packed.width,
        packed.height,
        packed.pixels.clone(),
        packed.color,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let input = Frame::new(input, frame.index, Timestamp(frame.pts_seconds))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = pipeline
        .process_frame(input)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    FrameEnvelope::new(
        output.index,
        output.timestamp.0,
        FramePayload::Packed(output.image),
    )
}
