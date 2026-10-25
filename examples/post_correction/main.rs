use std::path::PathBuf;

use motionforge::color::{
    BrightnessContrast, BrightnessContrastEffect, Curves, CurvesEffect, Exposure, ExposureEffect,
    Gamma, GammaEffect, Levels, LevelsEffect, LiftGammaGain, LiftGammaGainEffect, Saturation,
    SaturationEffect, Sharpen, SharpenEffect, Vibrance, VibranceEffect, WhiteBalance,
    WhiteBalanceEffect,
};
use motionforge::io::{
    CachePaths, Error, FrameRate, FrameSequence, FrameSink, FrameStream, FrameWriter, Input,
    Output, Result, SequenceFormat,
};
use motionforge::{FrameEnvelope, FramePayload, GaussianBlur, GaussianBlurEffect, Pipeline};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("post_correction/input/frame-%03d.png");
    let output = root.join("post_correction/output/frame-%03d.png");
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(CachePaths::from_stem(
            root.join("post_correction/output/cache"),
        )),
    )?;
    let mut pipeline =
        Pipeline::wgpu().map_err(|error| Error::InvalidArgument(error.to_string()))?;

    pipeline.push(LevelsEffect::new(
        Levels::new(0.02, 0.98, 1.04, 0.0, 1.0)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(ExposureEffect::new(
        Exposure::new(0.18).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(BrightnessContrastEffect::new(
        BrightnessContrast::new(0.015, 1.08)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(GammaEffect::new(
        Gamma::new(0.96).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(WhiteBalanceEffect::new(
        WhiteBalance::new(6100.0, 0.04)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(LiftGammaGainEffect::new(
        LiftGammaGain::new([0.005, 0.002, 0.0], [1.0, 0.99, 0.98], [1.02, 1.0, 0.98])
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(SaturationEffect::new(
        Saturation::new(1.12).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(VibranceEffect::new(
        Vibrance::new(0.18).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(CurvesEffect::new(
        Curves::new(
            [0.0, 0.16, 0.5, 0.84, 1.0],
            [0.0, 0.2, 0.52, 0.88, 1.0],
            [0.0, 0.24, 0.56, 0.9, 1.0],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(GaussianBlurEffect::new(
        GaussianBlur::new(1, 0.35).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    pipeline.push(SharpenEffect::new(
        Sharpen::new(0.7).map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));

    let mut writer = None;
    let mut count = 0_u64;
    while let Some(frame) = stream.next_envelope()? {
        let output_image = pipeline
            .process(frame.packed()?.clone())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let output_frame = FrameEnvelope::new(
            frame.index,
            frame.pts_seconds,
            FramePayload::Packed(output_image),
        )?;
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
            .write_envelope(&output_frame)?;
        count += 1;
    }
    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("post_correction high-level pipeline processed {count} frames");
    Ok(())
}
