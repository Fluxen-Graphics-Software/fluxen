use motionforge::algorithms::{ChannelShuffle, RgbaChannel, ShuffleError, ShuffleSource};
use motionforge::graph::{Pass, RenderGraph, ShuffleNode};
use motionforge::{
    AlphaMode, ChannelRole, ColorMetadata, ColorSpace, Extent, ImageDesc, ImageKind, PixelFormat,
    TextureDesc, TextureUsage,
};

fn image_desc(width: u32, height: u32, color: ColorMetadata) -> ImageDesc {
    ImageDesc::new(
        TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED)
        },
        ImageKind::Color,
        color,
        vec![
            ChannelRole::Red,
            ChannelRole::Green,
            ChannelRole::Blue,
            ChannelRole::Alpha,
        ],
    )
    .expect("RGBA8 color metadata should be valid")
}

fn primary_color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Linear,
        alpha_mode: AlphaMode::Premultiplied,
    }
}

fn secondary_color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    }
}

fn selector_words(sources: [u32; 4]) -> Vec<u8> {
    sources.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn compute_passes(plan: &motionforge::RenderPlan) -> Vec<&motionforge::ComputePass> {
    plan.passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .collect()
}

#[test]
fn facade_config_encodes_four_rgba_selectors_in_output_channel_order() {
    let config = ChannelShuffle::identity()
        .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
        .with_green(ShuffleSource::Primary(RgbaChannel::Alpha))
        .with_blue(ShuffleSource::Black)
        .with_alpha(ShuffleSource::White);
    let primary_desc = image_desc(17, 9, primary_color());
    let secondary_desc = image_desc(17, 9, secondary_color());
    let mut graph = RenderGraph::new();
    let primary = graph.import_image(primary_desc.clone()).unwrap();
    let secondary = graph.import_image(secondary_desc).unwrap();

    let output = graph
        .attach(ShuffleNode::new(primary, config).with_secondary(secondary))
        .expect("two-input RGBA shuffle should attach through the public facade");
    let output_image = graph.image_desc(output).unwrap();
    assert_eq!(output_image.kind, primary_desc.kind);
    assert_eq!(output_image.color, primary_desc.color);
    assert_eq!(output_image.channels, primary_desc.channels);
    assert_eq!(output_image.texture.extent, Extent::new_2d(17, 9));
    assert_eq!(output_image.texture.format, PixelFormat::Rgba8);

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1, "Shuffle is one graph compute pass");
    let passes = compute_passes(&plan);
    let [pass] = passes.as_slice() else {
        panic!("Shuffle should lower to exactly one compute pass");
    };
    assert_eq!(pass.reads, [primary, secondary]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters, selector_words([6, 3, 8, 9]));
    assert!(
        plan.shader_sources()
            .any(|(shader, _)| shader == &pass.shader)
    );
}

#[test]
fn identity_mapping_uses_one_primary_input_even_when_unused_secondary_is_provided() {
    let desc = image_desc(17, 9, primary_color());
    let mut graph = RenderGraph::new();
    let primary = graph.import_image(desc.clone()).unwrap();
    let unused_secondary = graph
        .import_image(image_desc(17, 9, secondary_color()))
        .unwrap();

    let output = graph
        .attach(
            ShuffleNode::new(primary, ChannelShuffle::identity()).with_secondary(unused_secondary),
        )
        .expect("an unused secondary binding should be ignored");
    assert_eq!(graph.image_desc(output).unwrap().color, desc.color);
    let plan = graph.finish().unwrap();
    let passes = compute_passes(&plan);
    let [pass] = passes.as_slice() else {
        panic!("single-input Shuffle should lower to one compute pass");
    };
    assert_eq!(pass.reads, [primary]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters, selector_words([0, 1, 2, 3]));

    let mut dual_graph = RenderGraph::new();
    let dual_primary = dual_graph.import_image(desc.clone()).unwrap();
    let dual_secondary = dual_graph
        .import_image(image_desc(17, 9, secondary_color()))
        .unwrap();
    let dual_config =
        ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Blue));
    dual_graph
        .attach(ShuffleNode::new(dual_primary, dual_config).with_secondary(dual_secondary))
        .unwrap();
    let dual_plan = dual_graph.finish().unwrap();
    let dual_passes = compute_passes(&dual_plan);
    let [dual_pass] = dual_passes.as_slice() else {
        panic!("two-input Shuffle should lower to one compute pass");
    };
    assert_ne!(pass.shader, dual_pass.shader);
    assert!(
        dual_plan
            .shader_sources()
            .any(|(shader, _)| shader == &dual_pass.shader)
    );
}

#[test]
fn secondary_selector_without_secondary_texture_returns_typed_error_without_mutation() {
    let mut graph = RenderGraph::new();
    let primary = graph
        .import_image(image_desc(17, 9, primary_color()))
        .unwrap();
    let config = ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Red));

    let error = graph
        .attach(ShuffleNode::new(primary, config))
        .expect_err("secondary selectors require a secondary texture");
    assert!(matches!(error, ShuffleError::MissingSecondaryInput));
    assert_eq!(
        graph.texture_desc(primary).unwrap().extent,
        Extent::new_2d(17, 9)
    );
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[test]
fn incompatible_secondary_extent_returns_typed_error_without_declaring_passes() {
    let mut graph = RenderGraph::new();
    let primary = graph
        .import_image(image_desc(17, 9, primary_color()))
        .unwrap();
    let secondary = graph
        .import_image(image_desc(16, 9, secondary_color()))
        .unwrap();
    let config = ChannelShuffle::identity().with_blue(ShuffleSource::Secondary(RgbaChannel::Green));

    let error = graph
        .attach(ShuffleNode::new(primary, config).with_secondary(secondary))
        .expect_err("pixelwise channel shuffle requires equal extents");
    assert!(matches!(error, ShuffleError::ExtentMismatch { .. }));
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[test]
fn non_rgba8_primary_returns_typed_error_without_declaring_passes() {
    let mut graph = RenderGraph::new();
    let primary = graph
        .import_texture(TextureDesc {
            format: PixelFormat::Rgba16Float,
            ..TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
        })
        .unwrap();

    let error = graph
        .attach(ShuffleNode::new(primary, ChannelShuffle::identity()))
        .expect_err("the RGBA8 shuffle shader must reject other storage formats");
    assert!(matches!(error, ShuffleError::UnsupportedFormat { .. }));
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[cfg(feature = "wgpu")]
mod gpu_oracle {
    use super::*;
    use motionforge::graph::{Executor, SubmissionStatus};
    use motionforge::wgpu::WgpuBackend;
    use motionforge::{FrameDesc, Timestamp};

    fn backend_or_skip(test_name: &str) -> Option<WgpuBackend> {
        match WgpuBackend::new() {
            Ok(backend) => Some(backend),
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("skipping {test_name}: no wgpu adapter: {error}");
                None
            }
            Err(error) => {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but {test_name} could not initialize: {error}")
            }
        }
    }

    fn execute(
        backend: WgpuBackend,
        width: u32,
        height: u32,
        primary_pixels: Vec<u8>,
        secondary_pixels: Vec<u8>,
        config: ChannelShuffle,
    ) -> Vec<u8> {
        let primary_desc = image_desc(width, height, primary_color());
        let secondary_desc = image_desc(width, height, secondary_color());
        let mut graph = RenderGraph::new();
        let primary = graph.import_image(primary_desc.clone()).unwrap();
        let secondary = graph.import_image(secondary_desc).unwrap();
        graph.add_upload(primary, primary_pixels).unwrap();
        graph.add_upload(secondary, secondary_pixels).unwrap();
        let output = graph
            .attach(ShuffleNode::new(primary, config).with_secondary(secondary))
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: primary_desc.texture,
            color: primary_desc.color,
            timestamp: Timestamp(0.0),
            index: 0,
        };

        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut ticket = executor
            .backend_mut()
            .begin_readback_for_submission(&submission, output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
        actual
    }

    fn pixels_17x9(width: u32, height: u32, seed: u8) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let value = seed.wrapping_add((x * 13 + y * 29) as u8);
                pixels.extend_from_slice(&[
                    value,
                    value.wrapping_mul(3),
                    value.wrapping_add(71),
                    4 + ((x * 7 + y * 5) % 83) as u8,
                ]);
            }
        }
        pixels
    }

    #[test]
    fn gpu_17x9_two_input_shuffle_matches_exact_independent_rgba_oracle() {
        let Some(backend) = backend_or_skip("17x9 RGBA Shuffle oracle") else {
            return;
        };
        let width = 17;
        let height = 9;
        let primary = pixels_17x9(width, height, 11);
        let secondary = pixels_17x9(width, height, 97);
        let config = ChannelShuffle::identity()
            .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
            .with_green(ShuffleSource::Primary(RgbaChannel::Alpha))
            .with_blue(ShuffleSource::Black)
            .with_alpha(ShuffleSource::Primary(RgbaChannel::Alpha));
        let mut expected = Vec::with_capacity(primary.len());
        for (primary_pixel, secondary_pixel) in primary
            .as_chunks::<4>()
            .0
            .iter()
            .zip(secondary.as_chunks::<4>().0.iter())
        {
            expected.extend_from_slice(&[
                secondary_pixel[2],
                primary_pixel[3],
                0,
                primary_pixel[3],
            ]);
        }

        let actual = execute(backend, width, height, primary, secondary, config);
        assert_eq!(actual.len(), expected.len());
        assert_eq!(
            actual, expected,
            "17x9 RGBA Shuffle must match every selected source channel exactly"
        );
    }

    #[test]
    fn gpu_1x1_shuffle_preserves_literal_values_and_alpha_metadata_contract() {
        let Some(backend) = backend_or_skip("1x1 RGBA Shuffle oracle") else {
            return;
        };
        let primary = vec![31, 47, 83, 19];
        let secondary = vec![101, 137, 173, 211];
        let config = ChannelShuffle::identity()
            .with_red(ShuffleSource::White)
            .with_green(ShuffleSource::Secondary(RgbaChannel::Red))
            .with_blue(ShuffleSource::Primary(RgbaChannel::Green))
            .with_alpha(ShuffleSource::Black);

        let actual = execute(backend, 1, 1, primary, secondary, config);
        assert_eq!(actual, [255, 101, 47, 0]);
    }
}
