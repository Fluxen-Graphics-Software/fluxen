//! Small, hand-computed RGBA8 fixtures shared by the host and graph entry points.

#[cfg(feature = "wgpu")]
mod support;
#[cfg(feature = "wgpu")]
use support::session_or_skip;

use fluxen::algorithms::{RollingShutterCorrection, rolling_shutter_rgba8};
use fluxen::color::{
    BrightnessContrast, ColorGrade, Gamma, Levels, Lut3d, Sharpen, TransferFunction,
    color_grade_rgba8, color_grade_with_lut_rgba8, levels_rgba8,
};
#[cfg(feature = "wgpu")]
use fluxen::{
    color::Lut3dEffect,
    graph::{
        ColorGradeNode, EffectChainNode, GammaNode, GraphSession, LevelsNode, Lut3dNode,
        RenderGraph, RollingShutterNode, SharpenNode, TextureId,
    },
    prelude::{AlphaMode, ColorMetadata, ColorSpace, Frame, ImageBuffer, Timestamp},
};

#[cfg(feature = "wgpu")]
fn assert_graph_pixels(
    label: &str,
    width: u32,
    height: u32,
    pixels: &[u8],
    expected: &[u8],
    attach: impl FnOnce(&mut RenderGraph, TextureId) -> TextureId,
) {
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    };
    let image = ImageBuffer::rgba8(width, height, pixels.to_vec(), color).unwrap();
    let frame = Frame::new(image, 0, Timestamp(0.0)).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(frame.descriptor().image).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let output = attach(&mut graph, input);
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    let actual = session.process_frame(frame).unwrap().image.pixels;
    assert_eq!(actual, expected, "{label} on {width}×{height}");
}

#[test]
fn identity_lut_decodes_and_encodes_the_requested_transfer() {
    use TransferFunction::{Hlg, Linear, Pq, Srgb};

    let lut = Lut3d::identity(2).unwrap();
    let input = [0, 128, 255, 137];
    // Code 128/255 through the sRGB, ST 2084 and HLG curves, rounded to the closest byte.
    for (from, to, midtone) in [
        (Linear, Linear, 128),
        (Srgb, Linear, 55),
        (Linear, Srgb, 188),
        (Pq, Linear, 2),
        (Hlg, Linear, 21),
        (Linear, Pq, 236),
        (Linear, Hlg, 222),
    ] {
        let expected = [0, midtone, 255, 137];
        let cpu = lut
            .apply_rgba8_with_transfer(&input, 1, 1, from, to)
            .unwrap();
        assert_eq!(cpu, expected, "host LUT {from:?} to {to:?}");
        #[cfg(feature = "wgpu")]
        assert_graph_pixels(
            &format!("LUT {from:?} to {to:?}"),
            1,
            1,
            &input,
            &expected,
            |graph, id| {
                let effect = Lut3dEffect::new(lut.clone()).with_transfer_functions(from, to);
                graph.attach(Lut3dNode::from_effect(id, effect)).unwrap()
            },
        );
    }
}

#[test]
fn rolling_shutter_rounds_source_coordinates_away_from_zero_at_ties() {
    let input = [10, 0, 0, 11, 20, 0, 0, 22, 30, 0, 0, 33, 40, 0, 0, 44];
    let fractional = [20, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 33];
    let ties = [20, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 0, 40, 0, 0, 44];
    let flipped = [30, 0, 0, 33, 40, 0, 0, 44, 10, 0, 0, 11, 20, 0, 0, 22];
    for (height, dx, dy, expected) in [
        (2, 0.75, 0.0, &fractional[..]),
        (2, 0.5, 0.0, &ties[..]),
        (2, 0.0, 0.75, &flipped[..]),
        (1, 1.0, 1.0, &input[..8]),
    ] {
        let pixels = &input[..expected.len()];
        let correction = RollingShutterCorrection::new(dx, dy, 1.0).unwrap();
        let cpu = rolling_shutter_rgba8(pixels, 2, height, correction).unwrap();
        let label = format!("rolling shutter dx={dx} dy={dy} height={height}");
        assert_eq!(cpu, expected, "{label}");
        #[cfg(feature = "wgpu")]
        assert_graph_pixels(&label, 2, height, pixels, expected, |graph, id| {
            graph
                .attach(RollingShutterNode::new(id, correction))
                .unwrap()
        });
    }
}

#[test]
fn sharpen_replicates_all_eight_taps_at_image_edges() {
    let sharpen = Sharpen::new(1.0).unwrap();
    let constant = [64, 64, 64, 100];
    let edge = [64, 0, 32, 90, 0, 64, 32, 20];
    // Each end of a two-pixel row has five copies of itself and three of its neighbor.
    let sharpened = [88, 0, 32, 90, 0, 88, 32, 20];
    for (width, pixels, expected) in [
        (1, &constant[..], &constant[..]),
        (2, &edge[..], &sharpened[..]),
    ] {
        let cpu = sharpen.apply_rgba8(pixels, width, 1).unwrap();
        assert_eq!(cpu, expected, "host sharpen at width {width}");
        #[cfg(feature = "wgpu")]
        assert_graph_pixels("sharpen", width, 1, pixels, expected, |graph, id| {
            graph.attach(SharpenNode::new(id, sharpen)).unwrap()
        });
    }
}

#[test]
fn grade_clips_negative_channels_before_gamma_with_and_without_a_lut() {
    let grade = ColorGrade::builder()
        .brightness_contrast(BrightnessContrast::new(-0.5, 1.0).unwrap())
        .gamma(Gamma::new(0.5).unwrap())
        .build();
    let lut = Lut3d::identity(2).unwrap();
    let input = [0, 128, 255, 171];
    let expected = [0, 0, 64, 171];
    assert_eq!(color_grade_rgba8(&input, 1, 1, grade).unwrap(), expected);
    assert_eq!(
        color_grade_with_lut_rgba8(&input, 1, 1, grade, &lut).unwrap(),
        expected
    );
    #[cfg(feature = "wgpu")]
    for with_lut in [false, true] {
        let label = format!("grade with_lut={with_lut}");
        assert_graph_pixels(&label, 1, 1, &input, &expected, |graph, id| {
            let node = ColorGradeNode::new(id, grade);
            let node = if with_lut {
                node.with_lut(lut.clone())
            } else {
                node
            };
            graph.attach(node).unwrap()
        });
    }
}

#[test]
fn levels_uses_two_uniform_vectors_and_retains_gamma_and_output_range() {
    let levels = Levels::new(0.25, 0.75, 2.0, 0.125, 0.875).unwrap();
    let layout = [0.25_f32, 0.75, 2.0, 0.0, 0.125, 0.875, 0.0, 0.0];
    assert_eq!(
        levels.parameters(),
        layout.map(f32::to_ne_bytes).as_flattened()
    );
    let input = [0, 128, 255, 177];
    let expected = [32, 168, 223, 177];
    assert_eq!(levels_rgba8(&input, 1, 1, levels).unwrap(), expected);
    #[cfg(feature = "wgpu")]
    assert_graph_pixels(
        "levels and identity gamma",
        1,
        1,
        &input,
        &expected,
        |graph, id| {
            let adjusted = graph.attach(LevelsNode::new(id, levels)).unwrap();
            graph
                .attach(GammaNode::new(adjusted, Gamma::default()))
                .unwrap()
        },
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn effect_chain_quantizes_exposure_before_brightness_and_contrast() {
    use fluxen::color::{BrightnessContrastEffect, Exposure, ExposureEffect};

    let input = [200, 100, 20, 91];
    // Exposure saturates the red channel at 255 before subtracting 63.75 from RGB.
    let expected = [191, 136, 0, 91];
    assert_graph_pixels(
        "exposure then brightness",
        1,
        1,
        &input,
        &expected,
        |graph, id| {
            let chain = EffectChainNode::new(id)
                .with_effect(ExposureEffect::new(Exposure::new(1.0).unwrap()))
                .with_effect(BrightnessContrastEffect::new(
                    BrightnessContrast::new(-0.25, 1.0).unwrap(),
                ));
            graph.attach(chain).unwrap()
        },
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn effect_chain_uses_the_previous_quantized_pixel_for_each_luma() {
    use fluxen::color::{
        HueRotate, HueRotateEffect, Saturation, SaturationEffect, Vibrance, VibranceEffect,
    };

    let input = [128, 0, 0, 47];
    // Saturation 2 gives [229,0,0]. Vibrance −1 then gives [211,5,5].
    assert_graph_pixels(
        "saturation then vibrance",
        1,
        1,
        &input,
        &[211, 5, 5, 47],
        |graph, id| {
            let chain = EffectChainNode::new(id)
                .with_effect(SaturationEffect::new(Saturation::new(2.0).unwrap()))
                .with_effect(VibranceEffect::new(Vibrance::new(-1.0).unwrap()));
            graph.attach(chain).unwrap()
        },
    );
    // Vibrance 1 gives [178,0,0]. A half turn maps green and blue to 2 × 178 × 0.2126.
    assert_graph_pixels(
        "vibrance then hue",
        1,
        1,
        &input,
        &[0, 76, 76, 47],
        |graph, id| {
            let chain = EffectChainNode::new(id)
                .with_effect(VibranceEffect::new(Vibrance::new(1.0).unwrap()))
                .with_effect(HueRotateEffect::new(HueRotate::new(180.0).unwrap()));
            graph.attach(chain).unwrap()
        },
    );
}
