use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};

use motionforge::advanced::{EffectChain, WgpuProcessingSession};
use motionforge::{
    Error, FrameEnvelope, FrameRate, FrameSink, FrameStream, FrameWriter, GaussianBlur,
    GaussianBlurEffect, Input, Output, PackedImage, Result, VideoCodec,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("video_pipeline/input/source.nut");
    let output = root.join("video_pipeline/output/processed.nut");
    let mut stream = motionforge::FrameSequence::open_auto(Input::video(input), None)?;
    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(
        GaussianBlur::new(2, 1.0).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    let mut session = WgpuProcessingSession::new(effects, 3)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut pending = VecDeque::new();
    let mut writer = None;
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
    println!("video pipeline decoded, processed, and encoded {count} frames");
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
            *writer = Some(FrameWriter::open(Output::Video {
                path: output.to_path_buf(),
                frame_rate: FrameRate::new(4, 1)?,
                codec: VideoCodec::Ffv1,
            })?);
        }
        writer
            .as_mut()
            .expect("writer initialized")
            .write_envelope(&frame)?;
        count += 1;
    }
    Ok(count)
}
