#![cfg(feature = "wgpu")]

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, ImageBuffer, Pass, PixelFormat, TextureDesc,
    TextureUsage,
    algorithms::{AffineWarp, FocusStack, warp_rgba8_affine},
    graph::{MultifocusError, MultifocusNode, MultifocusOutput, RenderGraph, SobelNode},
};

#[test]
fn multifocus_is_available_through_the_facade_and_rejects_one_input() {
    let descriptor = TextureDesc::rgba8_2d(19, 13, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let inputs = [
        graph.import_texture(descriptor).unwrap(),
        graph.import_texture(descriptor).unwrap(),
    ];
    let output = FocusStack::new(4)
        .unwrap()
        .add_to_graph(&mut graph, &inputs)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_ne!(output, inputs[0]);
    assert!(plan.passes().len() > 10);

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    assert!(
        FocusStack::new(2)
            .unwrap()
            .add_to_graph(&mut graph, &[input])
            .is_err()
    );
}

#[test]
fn multifocus_graph_node_lowers_configured_native_frames_and_reports_registration() {
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 96;
    const MAXIMUM_ITERATIONS: usize = 200;
    const SHARPNESS: f32 = 0.75;

    let reference_pixels = textured_fixture(WIDTH, HEIGHT);
    let moving_to_reference = similarity_about_center(WIDTH, HEIGHT, 0.012, 1.01, 1.25, -0.75);
    let moving_pixels = warp_rgba8_affine(&reference_pixels, WIDTH, HEIGHT, moving_to_reference)
        .expect("known transform should create a deterministic registration fixture");
    let inputs = vec![
        rgba8_image(WIDTH, HEIGHT, reference_pixels),
        rgba8_image(WIDTH, HEIGHT, moving_pixels),
    ];
    let source_color = inputs[0].color;

    let mut graph = RenderGraph::new();
    let attachment_start = std::time::Instant::now();
    let output: MultifocusOutput = graph
        .attach(
            MultifocusNode::new(inputs)
                .with_maximum_iterations(MAXIMUM_ITERATIONS)
                .with_automatic_crop(true)
                .with_crop_inset_fraction(0.015)
                .with_focus_levels(3)
                .with_sharpness(SHARPNESS)
                .with_contrast_enhancement(true),
        )
        .expect("valid frames and settings should attach as one graph operation");
    let attachment_elapsed = attachment_start.elapsed();
    assert!(
        output.preparation_duration <= attachment_elapsed,
        "reported CPU preparation {:?} exceeds total graph attachment {:?}",
        output.preparation_duration,
        attachment_elapsed
    );
    let plan = graph.finish().expect("multifocus graph should compile");

    assert_eq!(output.color, source_color);
    assert_eq!(output.registrations.len(), 2);
    assert_eq!(output.registrations[0].iterations_used, 0);
    assert_eq!(output.registrations[0].confidence, 1.0);
    assert_eq!(output.registrations[0].overlap_ratio, 1.0);
    for (index, registration) in output.registrations.iter().enumerate().skip(1) {
        assert!(
            (1..=MAXIMUM_ITERATIONS).contains(&registration.iterations_used),
            "registration {index} used {} iterations outside the configured budget",
            registration.iterations_used
        );
        assert!(
            registration.confidence.is_finite() && (0.65..=1.0).contains(&registration.confidence),
            "registration {index} has invalid confidence {}",
            registration.confidence
        );
        assert!(
            registration.overlap_ratio.is_finite()
                && (0.5..=1.0).contains(&registration.overlap_ratio),
            "registration {index} has invalid overlap {}",
            registration.overlap_ratio
        );
        assert!(
            registration
                .output_to_input
                .x
                .into_iter()
                .all(f32::is_finite)
        );
        assert!(
            registration
                .output_to_input
                .y
                .into_iter()
                .all(f32::is_finite)
        );
    }
    let expected_frame_2 =
        compose_translation(inverse_similarity(moving_to_reference), output.crop_origin);
    assert_mapping_residual_below(
        output.registrations[1].output_to_input,
        expected_frame_2,
        output.extent.width,
        output.extent.height,
        0.5,
    );

    assert!(output.extent.width < WIDTH && output.extent.height < HEIGHT);
    assert_eq!(output.extent.depth, 1);
    let output_resource = plan
        .textures()
        .iter()
        .find(|resource| resource.id == output.texture)
        .expect("the public output texture must be declared by the plan");
    assert_eq!(output_resource.desc.extent, output.extent);
    assert_eq!(output_resource.desc.format, PixelFormat::Rgba8);

    let affine_passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) if pass.shader.as_str() == "motionforge.warp.affine" => Some(pass),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(affine_passes.len(), 2);
    assert!(affine_passes.iter().all(|pass| {
        pass.workgroups
            == [
                output.extent.width.div_ceil(16),
                output.extent.height.div_ceil(16),
                1,
            ]
            && pass.parameters.len() == 40
            && pass.reads.len() == 1
            && pass.writes.len() == 1
    }));
    assert!(
        plan.shader_sources()
            .any(|(shader, _)| { shader.as_str() == "motionforge.focus.downsample" })
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.focus.downsample"
                && pass.label.contains("level 2")
    )));
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.sharpen"
                && f32::from_ne_bytes(pass.parameters[0..4].try_into().unwrap()) == SHARPNESS
    )));
    assert!(
        plan.shader_sources()
            .any(|(shader, _)| { shader.as_str() == "motionforge.statistics.auto-levels-lut" })
    );
}

#[test]
fn multifocus_reuses_ordered_graph_inputs_without_static_uploads() {
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 96;
    let reference_pixels = textured_fixture(WIDTH, HEIGHT);
    let moving_pixels = warp_rgba8_affine(
        &reference_pixels,
        WIDTH,
        HEIGHT,
        similarity_about_center(WIDTH, HEIGHT, 0.012, 1.01, 1.25, -0.75),
    )
    .expect("fixture transform should be valid");
    let images = [
        rgba8_image(WIDTH, HEIGHT, reference_pixels),
        rgba8_image(WIDTH, HEIGHT, moving_pixels),
    ];
    let descriptor = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input_textures = (0..images.len())
        .map(|_| graph.import_texture(descriptor).unwrap())
        .collect::<Vec<_>>();
    let borrowed_images = images.iter().collect::<Vec<_>>();
    let output = graph
        .attach(
            MultifocusNode::from_borrowed_images(borrowed_images)
                .with_input_textures(input_textures.clone())
                .with_focus_levels(3),
        )
        .expect("graph-bound Multifocus inputs should attach");
    let downstream = graph
        .attach(SobelNode::new(output.texture))
        .expect("Multifocus output should compose with Sobel");
    let plan = graph.finish().expect("graph-bound inputs should compile");

    assert_eq!(output.extent.depth, 1);
    assert_ne!(downstream, output.texture);
    let affine_passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) if pass.shader.as_str() == "motionforge.warp.affine" => Some(pass),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(affine_passes.len(), input_textures.len());
    for (index, (pass, input)) in affine_passes.iter().zip(&input_textures).enumerate() {
        assert_eq!(pass.reads, [*input], "source {index} resource identity");
        assert_eq!(
            pass.writes.len(),
            1,
            "source {index} produces one aligned image"
        );
    }
    assert!(
        plan.passes().iter().all(
            |pass| !matches!(pass, Pass::Upload { texture, .. } if input_textures.contains(texture))
        ),
        "caller-owned dynamic graph inputs must not add static source uploads"
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.sobel.gradient"
                && pass.reads == [output.texture]
                && pass.writes == [downstream]
    )));
}

#[test]
fn multifocus_invalid_inputs_fail_without_mutating_the_graph() {
    let single_input = rgba8_image(32, 24, textured_fixture(32, 24));
    let mut graph = RenderGraph::new();
    assert!(
        graph
            .attach(MultifocusNode::new(vec![single_input]))
            .is_err()
    );
    let plan = graph
        .finish()
        .expect("failed multifocus attachment must leave a valid empty graph");
    assert!(plan.passes().is_empty());
    assert!(plan.textures().is_empty());

    let mismatched_inputs = vec![
        rgba8_image(32, 24, textured_fixture(32, 24)),
        rgba8_image(31, 24, textured_fixture(31, 24)),
    ];
    let mut graph = RenderGraph::new();
    assert!(
        graph
            .attach(MultifocusNode::new(mismatched_inputs))
            .is_err()
    );
    let plan = graph
        .finish()
        .expect("failed extent validation must leave a valid empty graph");
    assert!(plan.passes().is_empty());
    assert!(plan.textures().is_empty());
}

#[test]
fn multifocus_invalid_sharpness_is_rejected_before_registration_and_graph_mutation() {
    let pixels = vec![0; 32 * 24 * 4];
    let images = vec![
        rgba8_image(32, 24, pixels.clone()),
        rgba8_image(32, 24, pixels),
    ];
    let mut graph = RenderGraph::new();

    let error = graph
        .attach(MultifocusNode::new(images).with_sharpness(f32::NAN))
        .expect_err("non-finite sharpness must be rejected");
    assert!(matches!(error, MultifocusError::Sharpness(_)));

    let plan = graph
        .finish()
        .expect("invalid multifocus settings must leave the graph valid");
    assert!(plan.passes().is_empty());
    assert!(plan.textures().is_empty());
}

fn rgba8_image(width: u32, height: u32, pixels: Vec<u8>) -> ImageBuffer {
    ImageBuffer::rgba8(
        width,
        height,
        pixels,
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .expect("fixture dimensions and RGBA8 bytes must agree")
}

fn textured_fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0_u8; (width * height * 4) as usize];
    let mut state = 0x9e37_79b9_u32;
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let broad = ((x * 37 + y * 71 + (x * y) % 127) % 83) as u8;
            let value = 48_u8
                .saturating_add(broad)
                .saturating_add((state >> 27) as u8);
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn similarity_about_center(
    width: u32,
    height: u32,
    angle: f32,
    scale: f32,
    shift_x: f32,
    shift_y: f32,
) -> AffineWarp {
    let (sine, cosine) = angle.sin_cos();
    let a = scale * cosine;
    let b = scale * sine;
    let center_x = (width as f32 - 1.0) * 0.5;
    let center_y = (height as f32 - 1.0) * 0.5;
    AffineWarp::new(
        [a, -b, center_x - a * center_x + b * center_y + shift_x],
        [b, a, center_y - b * center_x - a * center_y + shift_y],
    )
}

fn inverse_similarity(transform: AffineWarp) -> AffineWarp {
    let determinant = transform.x[0] * transform.y[1] - transform.x[1] * transform.y[0];
    let a = transform.y[1] / determinant;
    let b = -transform.x[1] / determinant;
    let c = -transform.y[0] / determinant;
    let d = transform.x[0] / determinant;
    AffineWarp::new(
        [a, b, -(a * transform.x[2] + b * transform.y[2])],
        [c, d, -(c * transform.x[2] + d * transform.y[2])],
    )
}

fn compose_translation(transform: AffineWarp, offset: [f32; 2]) -> AffineWarp {
    AffineWarp::new(
        [
            transform.x[0],
            transform.x[1],
            transform.x[0] * offset[0] + transform.x[1] * offset[1] + transform.x[2],
        ],
        [
            transform.y[0],
            transform.y[1],
            transform.y[0] * offset[0] + transform.y[1] * offset[1] + transform.y[2],
        ],
    )
}

fn assert_mapping_residual_below(
    actual: AffineWarp,
    expected: AffineWarp,
    width: u32,
    height: u32,
    maximum_rms: f32,
) {
    let center = [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5];
    let points = [
        [0.0, 0.0],
        [(width - 1) as f32, 0.0],
        [0.0, (height - 1) as f32],
        [(width - 1) as f32, (height - 1) as f32],
        center,
    ];
    let squared_error = points.iter().map(|point| {
        let actual_x = actual.x[0] * point[0] + actual.x[1] * point[1] + actual.x[2];
        let actual_y = actual.y[0] * point[0] + actual.y[1] * point[1] + actual.y[2];
        let expected_x = expected.x[0] * point[0] + expected.x[1] * point[1] + expected.x[2];
        let expected_y = expected.y[0] * point[0] + expected.y[1] * point[1] + expected.y[2];
        (actual_x - expected_x).powi(2) + (actual_y - expected_y).powi(2)
    });
    let rms = (squared_error.sum::<f32>() / points.len() as f32).sqrt();
    assert!(
        rms <= maximum_rms,
        "mapped point RMS {rms:.4}px exceeds {maximum_rms:.4}px"
    );
}
