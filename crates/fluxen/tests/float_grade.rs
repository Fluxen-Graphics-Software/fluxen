//! Standalone signed RGB grading on a straight scene-linear RGBA32Float grid.
use fluxen::algorithms::{FloatGrade, FloatImageError};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{TextureDesc, TextureUsage};

#[cfg(feature = "wgpu")]
mod support;

const OFFSET: [f32; 3] = [0.25, -0.5, 0.];
const GAIN: [f32; 3] = [2., -0.5, 1.];
const GAMMA: [f32; 3] = [1., 1., 2.];

fn source() -> TextureDesc {
    TextureDesc::rgba32_float_2d(17, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
}

#[test]
fn grade_controls_are_checked_per_channel() {
    assert!(FloatGrade::new([-8., 0., 8.], [-8., 0., 8.], [0.01, 1., 8.]).is_ok());
    for channel in 0..3 {
        for value in [-8.01, 8.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut offset = OFFSET;
            offset[channel] = value;
            assert!(matches!(
                FloatGrade::new(offset, GAIN, GAMMA),
                Err(FloatImageError::InvalidGrade)
            ));
            let mut gain = GAIN;
            gain[channel] = value;
            assert!(matches!(
                FloatGrade::new(OFFSET, gain, GAMMA),
                Err(FloatImageError::InvalidGrade)
            ));
        }
        for value in [
            -1.,
            0.,
            0.009,
            8.01,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut gamma = GAMMA;
            gamma[channel] = value;
            assert!(matches!(
                FloatGrade::new(OFFSET, GAIN, gamma),
                Err(FloatImageError::InvalidGrade)
            ));
        }
    }
}

#[test]
fn grade_rejects_bad_resources_before_registering_a_shader() {
    let grade = FloatGrade::new(OFFSET, GAIN, GAMMA).unwrap();
    let mut graph = RenderGraph::new();
    let encoded = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, source().usage))
        .unwrap();
    let unsampled = graph
        .import_texture(TextureDesc::rgba32_float_2d(17, 3, TextureUsage::COPY_DST))
        .unwrap();
    for id in [encoded, unsampled] {
        assert!(grade.add_to_graph(&mut graph, id).is_err());
    }
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 2);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
}

#[test]
fn grade_uses_three_aligned_rgb_uniforms_and_one_float_pass() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(source()).unwrap();
    let output = FloatGrade::new(OFFSET, GAIN, GAMMA)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    assert_ne!(output, input);
    assert_eq!(
        graph.texture_desc(output).unwrap(),
        TextureDesc::rgba32_float_2d(
            17,
            3,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        )
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.shader_sources().count(), 1);
    let [Pass::Compute(pass)] = plan.passes() else {
        panic!("expected one compute pass");
    };
    assert_eq!(pass.shader.as_str(), "fluxen.float-grade.v1");
    assert!(
        plan.shader_source(&pass.shader)
            .unwrap()
            .contains("rgba32float")
    );
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.parameters,
        [0.25_f32, -0.5, 0., 0., 2., -0.5, 1., 0., 1., 1., 2., 0.]
            .map(f32::to_ne_bytes)
            .concat()
    );
}

#[cfg(feature = "wgpu")]
fn readback(grade: FloatGrade, pixels: &[[f32; 4]; 51]) -> Option<Vec<[f32; 4]>> {
    use fluxen::graph::GraphSession;
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(source()).unwrap();
    let output = grade.add_to_graph(&mut graph, input).unwrap();
    let mut session = support::session_or_skip(GraphSession::for_frames(graph, input, output, 1))?;
    let frame = FrameDesc {
        image: source(),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        index: 7,
        timestamp: Timestamp(0.25),
    };
    let packed = pixels
        .iter()
        .flatten()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    session.submit(frame, packed).unwrap();
    let frames = session.finish().unwrap();
    assert_eq!(frames.len(), 1);
    let result = &frames[0];
    assert_eq!(result.descriptor.image.extent, frame.image.extent);
    assert_eq!(result.descriptor.image.format, frame.image.format);
    assert_eq!(result.descriptor.color, frame.color);
    assert_eq!(result.descriptor.index, frame.index);
    assert_eq!(result.descriptor.timestamp, frame.timestamp);
    assert_eq!(result.pixels.len(), 51 * 16);
    Some(
        result
            .pixels
            .as_chunks::<16>()
            .0
            .iter()
            .map(|pixel| {
                let words = pixel.as_chunks::<4>().0;
                std::array::from_fn(|i| f32::from_ne_bytes(words[i]))
            })
            .collect(),
    )
}

#[cfg(feature = "wgpu")]
#[test]
fn signed_grade_keeps_hidden_rgb_alpha_and_hdr_across_partial_groups() {
    let mut pixels = [[0.; 4]; 51];
    for (index, pixel) in pixels.iter_mut().enumerate() {
        *pixel = [
            index as f32 * 0.25 - 4.,
            0.5 - index as f32 * 0.125,
            index as f32 - 20.,
            [0., 0.25, 1.][index % 3],
        ];
    }
    pixels[0] = [-1.25, 4.5, 9., 0.25];
    pixels[50] = [0.25, -1.5, -4., 0.];
    let grade = FloatGrade::new(OFFSET, GAIN, GAMMA).unwrap();
    let Some(actual) = readback(grade, &pixels) else {
        return;
    };
    for (i, (input, output)) in pixels.iter().zip(&actual).enumerate() {
        // Exact binary fractions for the two affine channels, including signed gain.
        assert_eq!(output[0], 2. * input[0] + 0.5, "red at {i}");
        assert_eq!(output[1], 0.25 - 0.5 * input[1], "green at {i}");
        let blue = f64::from(input[2]);
        let expected = blue.abs().sqrt().copysign(blue);
        assert!(output[2].is_finite());
        if blue == 0. {
            assert_eq!(output[2], 0., "blue at {i}");
        } else {
            let error = (f64::from(output[2]) - expected).abs();
            assert!(error <= 2.0e-6 * expected.abs(), "blue at {i}: {error}");
        }
        assert_eq!(output[3].to_bits(), input[3].to_bits(), "alpha at {i}");
    }
    assert_eq!(actual[0][..2], [-2., -2.]);
    assert_eq!(actual[50][..2], [1., 1.]);
}

#[cfg(feature = "wgpu")]
#[test]
fn identity_is_exact_and_per_channel_gamma_is_independent() {
    let mut pixels = [[-1.25, 0.5, 4.000_976_6, 0.]; 51];
    pixels[50] = [2., -0.25, -3., 0.75];
    let identity = FloatGrade::new([0.; 3], [1.; 3], [1.; 3]).unwrap();
    let Some(actual) = readback(identity, &pixels) else {
        return;
    };
    assert_eq!(actual, pixels);

    let grade = FloatGrade::new([0.; 3], [1., -1., 0.], [0.5, 2., 0.01]).unwrap();
    let Some(curved) = readback(grade, &pixels) else {
        return;
    };
    let expected = [-1.5625, -std::f64::consts::FRAC_1_SQRT_2, 0.];
    for (index, pixel) in curved.iter().enumerate() {
        let target = if index == 50 { [4., 0.5, 0.] } else { expected };
        for channel in 0..2 {
            let error = (f64::from(pixel[channel]) - target[channel]).abs();
            assert!(
                error <= 2.0e-6 * target[channel].abs(),
                "pixel {index}, channel {channel}"
            );
        }
        assert_eq!(pixel[2], 0.);
        assert_eq!(pixel[3].to_bits(), pixels[index][3].to_bits());
    }
}
