use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};

use motionforge::advanced::{EffectChain, WgpuProcessingSession};
use motionforge::{
    CachePaths, Error, FrameEnvelope, FrameRate, FrameSequence, FrameSink, FrameStream,
    FrameWriter, GaussianBlur, GaussianBlurEffect, Input, Output, PackedImage, Result,
    SequenceFormat,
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
    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(
        GaussianBlur::new(3, 1.2).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    let mut session = WgpuProcessingSession::new(effects, 3)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut writer = None;
    let mut pending = VecDeque::new();
    let mut count = 0_u64;

    while let Some(frame) = stream.next_envelope()? {
        let descriptor = frame.descriptor()?;
        let packed = frame.packed()?.clone();
        session
            .submit_borrowed(descriptor, &packed.pixels)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        pending.push_back((frame.index, frame.pts_seconds, packed));
        if session.pending_len() == session.capacity() {
            count += write_completed(&mut session, &mut pending, &mut writer, &output)?;
        }
    }
    count += write_completed(&mut session, &mut pending, &mut writer, &output)?;

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("blur example processed {count} frames through WgpuProcessingSession");
    Ok(())
}

fn write_completed(
    session: &mut WgpuProcessingSession,
    pending: &mut VecDeque<(u64, f64, PackedImage)>,
    writer: &mut Option<FrameWriter>,
    output: &Path,
) -> Result<u64> {
    let mut count = 0;
    for processed in session
        .finish()
        .map_err(|error| Error::InvalidArgument(error.to_string()))?
    {
        let (index, pts_seconds, packed) = pending
            .pop_front()
            .expect("one metadata entry exists for every submitted frame");
        let frame = FrameEnvelope::new(
            index,
            pts_seconds,
            motionforge::FramePayload::Packed(PackedImage {
                pixels: processed.pixels,
                ..packed
            }),
        )?;
        if writer.is_none() {
            *writer = Some(FrameWriter::open(Output::Sequence {
                pattern: output.to_path_buf(),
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
    Ok(count)
}
