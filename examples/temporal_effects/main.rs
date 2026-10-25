//! Demonstrate the standalone temporal reference operations and rolling-shutter correction.

use std::path::{Path, PathBuf};

use motionforge::{
    FrameEnvelope, FrameInterpolation, FramePayload, FrameRate, FrameSink, FrameWriter, Output,
    PackedImage, Result, RollingShutterCorrection, SequenceFormat, TemporalBlend, TemporalDenoise,
    interpolate_rgba8, rolling_shutter_rgba8, temporal_blend_rgba8, temporal_denoise_rgba8,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let current = gradient(24);
    let history = gradient(12);
    let blend = temporal_blend_rgba8(
        &current,
        &history,
        WIDTH,
        HEIGHT,
        TemporalBlend::new(0.65).expect("valid blend policy"),
    )
    .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let denoised = temporal_denoise_rgba8(
        &current,
        &history,
        WIDTH,
        HEIGHT,
        TemporalDenoise::new(0.7, 0.08).expect("valid denoise policy"),
    )
    .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let interpolated = interpolate_rgba8(
        &history,
        &current,
        WIDTH,
        HEIGHT,
        FrameInterpolation::new(0.5).expect("valid interpolation position"),
    )
    .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let rolling = rolling_shutter_rgba8(
        &current,
        WIDTH,
        HEIGHT,
        RollingShutterCorrection::new(8.0, 2.0, 0.8).expect("valid rolling-shutter model"),
    )
    .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;

    write_sequence(&root, "temporal_effects/output/blend", &[blend])?;
    write_sequence(&root, "temporal_effects/output/denoise", &[denoised])?;
    write_sequence(
        &root,
        "temporal_effects/output/interpolated",
        &[interpolated],
    )?;
    write_sequence(&root, "temporal_effects/output/rolling-shutter", &[rolling])?;
    println!("wrote temporal blend, denoise, interpolation, and rolling-shutter outputs");
    Ok(())
}

fn write_sequence(root: &Path, stem: &str, frames: &[Vec<u8>]) -> Result<()> {
    let pattern = root.join(format!("{stem}-%03d.png"));
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern,
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(4, 1)?,
        start_number: 1,
    })?;
    for (index, pixels) in frames.iter().enumerate() {
        writer.write_envelope(&FrameEnvelope::new(
            index as u64,
            index as f64 / 4.0,
            FramePayload::Packed(PackedImage::rgba8(
                WIDTH,
                HEIGHT,
                pixels.clone(),
                motionforge::ColorMetadata {
                    color_space: motionforge::ColorSpace::Srgb,
                    alpha_mode: motionforge::AlphaMode::Straight,
                },
            )?),
        )?)?;
    }
    writer.finish()
}

fn gradient(offset: u8) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            pixels.extend_from_slice(&[
                (x.saturating_mul(255).checked_div(WIDTH - 1).unwrap_or(0)) as u8,
                (y.saturating_mul(255).checked_div(HEIGHT - 1).unwrap_or(0)) as u8,
                80_u8.saturating_add(offset),
                255,
            ]);
        }
    }
    pixels
}
