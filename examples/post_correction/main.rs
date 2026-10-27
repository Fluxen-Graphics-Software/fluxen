#[path = "../support.rs"]
mod support;

use motionforge::color::{
    BrightnessContrast, BrightnessContrastEffect, Curves, CurvesEffect, Exposure, ExposureEffect,
    Gamma, GammaEffect, Levels, LevelsEffect, LiftGammaGain, LiftGammaGainEffect, Saturation,
    SaturationEffect, Sharpen, SharpenEffect, Vibrance, VibranceEffect, WhiteBalance,
    WhiteBalanceEffect,
};
use motionforge::graph::EffectChainNode;
use motionforge::io::Result;
use motionforge::{Error, GaussianBlur, GaussianBlurEffect};

fn main() -> Result<()> {
    let levels = Levels::new(0.02, 0.98, 1.04, 0.0, 1.0)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let exposure =
        Exposure::new(0.18).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let brightness_contrast = BrightnessContrast::new(0.015, 1.08)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let gamma = Gamma::new(0.96).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let white_balance = WhiteBalance::new(6100.0, 0.04)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let lift_gamma_gain =
        LiftGammaGain::new([0.005, 0.002, 0.0], [1.0, 0.99, 0.98], [1.02, 1.0, 0.98])
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let saturation =
        Saturation::new(1.12).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let vibrance =
        Vibrance::new(0.18).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let curves = Curves::new(
        [0.0, 0.16, 0.5, 0.84, 1.0],
        [0.0, 0.2, 0.52, 0.88, 1.0],
        [0.0, 0.24, 0.56, 0.9, 1.0],
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let blur =
        GaussianBlur::new(1, 0.35).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let sharpen = Sharpen::new(0.7).map_err(|error| Error::InvalidArgument(error.to_string()))?;

    support::run_sequence("post_correction", move |graph, input| {
        let node = EffectChainNode::new(input)
            .with_effect(LevelsEffect::new(levels))
            .with_effect(ExposureEffect::new(exposure))
            .with_effect(BrightnessContrastEffect::new(brightness_contrast))
            .with_effect(GammaEffect::new(gamma))
            .with_effect(WhiteBalanceEffect::new(white_balance))
            .with_effect(LiftGammaGainEffect::new(lift_gamma_gain))
            .with_effect(SaturationEffect::new(saturation))
            .with_effect(VibranceEffect::new(vibrance))
            .with_effect(CurvesEffect::new(curves))
            .with_effect(GaussianBlurEffect::new(blur))
            .with_effect(SharpenEffect::new(sharpen));
        support::attach(graph, node)
    })
}
