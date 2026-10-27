#[path = "../support.rs"]
mod support;

use motionforge::{
    BrightnessContrast, ColorGrade, ColorGradeEffect, Curves, CurvesEffect, Error, Exposure, Gamma,
    HueRotate, ImageDesc, Levels, LiftGammaGain, MemoryBudget, Pipeline, Result, Saturation,
    Vibrance, WhiteBalance,
};

fn main() -> Result<()> {
    let levels = Levels::new(0.05, 0.95, 1.1, 0.0, 1.0)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let exposure =
        Exposure::new(0.35).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let brightness_contrast = BrightnessContrast::new(0.02, 1.12)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let grade = ColorGrade::builder()
        .levels(levels)
        .exposure(exposure)
        .brightness_contrast(brightness_contrast)
        .gamma(Gamma::new(1.05).map_err(|error| Error::InvalidArgument(error.to_string()))?)
        .white_balance(
            WhiteBalance::new(6800.0, 0.02)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?,
        )
        .lift_gamma_gain(
            LiftGammaGain::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.02, 1.0, 0.98])
                .map_err(|error| Error::InvalidArgument(error.to_string()))?,
        )
        .saturation(
            Saturation::new(1.08).map_err(|error| Error::InvalidArgument(error.to_string()))?,
        )
        .vibrance(Vibrance::new(0.12).map_err(|error| Error::InvalidArgument(error.to_string()))?)
        .hue_rotate(HueRotate::default())
        .build();
    let mut pipeline =
        Pipeline::wgpu().map_err(|error| Error::InvalidArgument(error.to_string()))?;
    pipeline.push(ColorGradeEffect::new(grade));
    pipeline.push(CurvesEffect::new(
        Curves::new(
            [0.0, 0.22, 0.52, 0.82, 1.0],
            [0.0, 0.2, 0.5, 0.8, 1.0],
            [0.0, 0.28, 0.58, 0.86, 1.0],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?,
    ));
    let image = ImageDesc::rgba8_color(640, 360)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let budget = MemoryBudget::new(64 * 1024 * 1024);
    budget
        .check(image.texture.byte_size().unwrap_or(0))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    println!(
        "semantic image: {:?}, {} bytes",
        image.kind,
        image.texture.byte_size().unwrap()
    );
    support::run_sequence("color", pipeline)
}
