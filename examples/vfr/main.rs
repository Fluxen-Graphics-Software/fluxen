//! Write a lossless packet-level VFR stream with caller-owned presentation timestamps.

use std::path::PathBuf;

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameEnvelope, FramePayload, PackedImage, Result,
    TimeBase, VideoCodec, VideoPacketWriter,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = root.join("vfr/output/irregular.nut");
    let mut writer =
        VideoPacketWriter::open(&output, VideoCodec::Ffv1, TimeBase::new(1, 1_000_000)?)?;
    for (index, pts_seconds) in [0.0, 1.0 / 7.0, 5.0 / 7.0].into_iter().enumerate() {
        writer.write_envelope(&FrameEnvelope::new(
            index as u64,
            pts_seconds,
            FramePayload::Packed(PackedImage::rgba8(
                64,
                36,
                frame(index as u8),
                ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
            )?),
        )?)?;
    }
    writer.finish()?;
    println!("wrote exact VFR packet stream to {}", output.display());
    Ok(())
}

fn frame(index: u8) -> Vec<u8> {
    (0..36_u32)
        .flat_map(|y| {
            (0..64_u32).flat_map(move |x| [x as u8, y as u8, index.saturating_mul(80), 255])
        })
        .collect()
}
