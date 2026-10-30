use super::*;
use motionforge_gpu::Pass;

#[test]
fn production_shader_assets_are_non_empty_and_have_compute_entry_points() {
    let sources = [
        TEMPORAL_BLEND_WGSL,
        BLEND_WGSL,
        COLOR_CONVERSION_WGSL,
        LEVELS_WGSL,
        EXPOSURE_WGSL,
        BRIGHTNESS_CONTRAST_WGSL,
        GAMMA_WGSL,
        WHITE_BALANCE_WGSL,
        LIFT_GAMMA_GAIN_WGSL,
        SATURATION_WGSL,
        VIBRANCE_WGSL,
        HUE_ROTATE_WGSL,
        COLOR_GRADE_WGSL,
        COLOR_GRADE_LUT_WGSL,
        LUT3D_WGSL,
        WARP_AFFINE_WGSL,
        WARP_PROJECTIVE_WGSL,
        WARP_BILINEAR_TRANSLATION_WGSL,
        WARP_TRANSLATION_WGSL,
        SOBEL_WGSL,
        GAUSSIAN_HORIZONTAL_WGSL,
        GAUSSIAN_VERTICAL_WGSL,
        FFT_STAGE_WGSL,
        FFT_BIT_REVERSE_WGSL,
        PHASE_CORRELATION_LUMA_WGSL,
        PHASE_CORRELATION_CROSS_POWER_WGSL,
        DENSE_OPTICAL_FLOW_WGSL,
        DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL,
        DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL,
        DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL,
        MORPHOLOGY_WGSL,
        MORPHOLOGY_ARITHMETIC_WGSL,
    ];
    assert!(
        sources
            .iter()
            .all(|source| !source.trim().is_empty() && source.contains("@compute"))
    );
}

#[test]
fn focus_stack_declares_a_complete_multiscale_graph_for_non_aligned_inputs() {
    let width = 19;
    let height = 13;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let inputs = [
        graph.import_texture(descriptor).unwrap(),
        graph.import_texture(descriptor).unwrap(),
    ];
    let output = FocusStack::new(4)
        .unwrap()
        .add_to_graph(&mut graph, &inputs)
        .unwrap();
    let output_desc = graph.texture_desc(output).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, inputs[0]);
    assert_eq!(plan.passes().len(), 25);
    let compute = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(pass) => pass,
            _ => panic!("focus-stack graph must contain compute passes only"),
        })
        .collect::<Vec<_>>();
    assert!(compute.iter().all(|pass| pass.writes.len() == 1));
    assert!(
        compute
            .iter()
            .all(|pass| pass.workgroups[0] > 0 && pass.workgroups[1] > 0)
    );
    let conversions = compute
        .iter()
        .filter(|pass| pass.label.starts_with("focus float conversion"))
        .collect::<Vec<_>>();
    assert_eq!(conversions.len(), 2);
    assert!(conversions.iter().all(|pass| pass.shader
        == ShaderId::new("motionforge.focus.convert")
        && pass.reads.len() == 1
        && pass.parameters.len() == 16
        && pass.workgroups == [2, 1, 1]));
    let downsample = compute
        .iter()
        .find(|pass| pass.label.contains("image 0 level 1"))
        .unwrap();
    assert_eq!(
        downsample.shader,
        ShaderId::new("motionforge.focus.downsample")
    );
    assert_eq!(downsample.workgroups, [1, 1, 1]);
    assert_eq!(
        downsample.parameters,
        [19_u32, 13, 10, 7]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus Laplacian"))
            .count(),
        6
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus weights initialize"))
            .count(),
        3
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus weights and Laplacian blend"))
            .count(),
        3
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus pyramid reconstruct"))
            .count(),
        3
    );
    let accumulation = compute
        .iter()
        .find(|pass| pass.label.starts_with("focus weights and Laplacian blend"))
        .unwrap();
    assert_eq!(
        accumulation.shader,
        ShaderId::new("motionforge.focus.accumulate")
    );
    assert_eq!(accumulation.reads.len(), 2);
    assert_eq!(accumulation.parameters.len(), 16);
    let reconstruction = compute
        .iter()
        .find(|pass| pass.label.starts_with("focus pyramid reconstruct"))
        .unwrap();
    assert_eq!(
        reconstruction.shader,
        ShaderId::new("motionforge.focus.reconstruct")
    );
    assert_eq!(reconstruction.reads.len(), 3);
    assert_eq!(reconstruction.parameters.len(), 16);
    assert_eq!(output_desc.format, PixelFormat::Rgba8);
    assert_eq!(output_desc.extent, Extent::new_2d(width, height));
}

#[test]
fn focus_stack_accumulates_arbitrary_frame_counts_with_two_sampled_inputs_per_pass() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(3, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let inputs = (0..15)
        .map(|_| graph.import_texture(descriptor).unwrap())
        .collect::<Vec<_>>();
    FocusStack::new(1)
        .unwrap()
        .add_to_graph(&mut graph, &inputs)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 30);
    assert!(plan.passes().iter().all(|pass| match pass {
        Pass::Compute(pass) => pass.reads.len() <= 2,
        _ => false,
    }));
}

#[test]
fn focus_stack_cpu_reference_selects_the_sharper_registered_detail() {
    let width = 16;
    let height = 12;
    let mut soft = vec![128_u8; width * height * 4];
    let mut sharp = soft.clone();
    for y in 3..9 {
        for x in 3..13 {
            let offset = (y * width + x) * 4;
            let value = if x % 2 == 0 { 240 } else { 16 };
            sharp[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    for pixel in soft.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let output = focus_stack_rgba8(
        &[soft.clone(), sharp.clone()],
        width as u32,
        height as u32,
        3,
    )
    .unwrap();
    let region_energy = |image: &[u8]| -> u32 {
        (4..8)
            .flat_map(|y| (5..10).map(move |x| (y * width + x) * 4))
            .map(|offset| image[offset].abs_diff(image[offset + 4]) as u32)
            .sum()
    };
    assert!(region_energy(&output) > 5 * region_energy(&soft));
    assert_eq!(
        focus_stack_rgba8(&[Vec::new(), Vec::new()], 0, 1, 2),
        Err(FocusStackError::InvalidExtent)
    );
}

#[test]
fn panorama_registration_builds_a_gpu_peak_reduction_to_one_rgba32_control_texel() {
    let width = 8;
    let height = 8;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let reduction = PanoramaRegistration::new(width, height)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();
    let final_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == reduction)
        .unwrap()
        .desc;
    assert_eq!(final_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(final_desc.extent, Extent::new_2d(1, 1));

    let panorama_passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(compute)
                if compute.shader.as_str().starts_with("motionforge.panorama.") =>
            {
                Some(compute)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(panorama_passes.len(), 8);
    assert_eq!(
        panorama_passes
            .iter()
            .map(|pass| pass.shader.as_str())
            .collect::<Vec<_>>(),
        [
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_filter",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_pack",
        ]
    );
    for shader in [
        "motionforge.panorama.peak_reduce",
        "motionforge.panorama.peak_filter",
        "motionforge.panorama.peak_pack",
    ] {
        assert!(plan.shader_source(&ShaderId::new(shader)).is_some());
    }

    let peak_reduce_passes = panorama_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader == ShaderId::new("motionforge.panorama.peak_reduce"))
        .collect::<Vec<_>>();
    assert_eq!(peak_reduce_passes.len(), 6);
    let expected_reduce_extents = [
        Extent::new_2d(4, 4),
        Extent::new_2d(2, 2),
        Extent::new_2d(1, 1),
        Extent::new_2d(4, 4),
        Extent::new_2d(2, 2),
        Extent::new_2d(1, 1),
    ];
    let expected_reduce_parameters = [
        [8_u32, 8, 4, 4, 1],
        [4, 4, 2, 2, 0],
        [2, 2, 1, 1, 0],
        [8, 8, 4, 4, 1],
        [4, 4, 2, 2, 0],
        [2, 2, 1, 1, 0],
    ];
    for ((pass, expected_extent), expected_parameters) in peak_reduce_passes
        .iter()
        .zip(expected_reduce_extents)
        .zip(expected_reduce_parameters)
    {
        assert_eq!(pass.reads.len(), 1);
        assert_eq!(pass.writes.len(), 1);
        assert_eq!(pass.parameters.len(), 20);
        assert_eq!(
            pass.parameters,
            expected_parameters
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(pass.workgroups, [1, 1, 1]);
        let descriptor = plan
            .textures()
            .iter()
            .find(|texture| texture.id == pass.writes[0])
            .unwrap()
            .desc;
        assert_eq!(descriptor.format, PixelFormat::Rgba32Float);
        assert_eq!(descriptor.extent, expected_extent);
    }

    let filter = panorama_passes[3];
    assert_eq!(filter.reads.len(), 2);
    assert_eq!(filter.writes.len(), 1);
    assert_eq!(filter.reads[1], peak_reduce_passes[2].writes[0]);
    let correlation_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == filter.reads[0])
        .unwrap()
        .desc;
    assert_eq!(correlation_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(correlation_desc.extent, Extent::new_2d(width, height));
    assert_eq!(filter.parameters.len(), 16);
    assert_eq!(
        filter.parameters,
        [width, height, 2, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(filter.workgroups, [1, 1, 1]);
    let filter_output = plan
        .textures()
        .iter()
        .find(|texture| texture.id == filter.writes[0])
        .unwrap()
        .desc;
    assert_eq!(filter_output.format, PixelFormat::Rgba32Float);
    assert_eq!(filter_output.extent, Extent::new_2d(width, height));
    assert_eq!(peak_reduce_passes[3].reads, filter.writes);
    let peak_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == peak_reduce_passes[2].writes[0])
        .unwrap()
        .desc;
    assert_eq!(peak_desc.extent, Extent::new_2d(1, 1));
    assert_eq!(peak_desc.format, PixelFormat::Rgba32Float);

    let pack = panorama_passes[7];
    assert_eq!(pack.reads.len(), 2);
    assert_eq!(
        pack.reads,
        vec![
            peak_reduce_passes[2].writes[0],
            peak_reduce_passes[5].writes[0]
        ]
    );
    assert_eq!(pack.writes, vec![reduction]);
    assert_eq!(pack.parameters.len(), 16);
    assert_eq!(
        pack.parameters,
        [width, height, 0, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(pack.workgroups, [1, 1, 1]);
}

#[test]
fn panorama_registration_decodes_translation_and_rejects_invalid_or_ambiguous_records() {
    let registration = PanoramaRegistration::new(16, 8).unwrap();
    let alignment = registration
        .decode(&panorama_peak_record(3.0, -1.0, 0.8, 0.2))
        .unwrap();
    assert_eq!(alignment.translation(), MotionVector { dx: 3, dy: -1 });
    assert!((alignment.confidence() - 0.75).abs() <= f32::EPSILON);

    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.8, 0.8)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.001, 0.00098)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.00005, 0.0)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&[0_u8; 15]),
        Err(PanoramaError::InvalidPeakRecord { .. })
    ));
}

#[test]
fn panorama_registration_rejects_extents_that_cannot_support_peak_suppression() {
    assert!(matches!(
        PanoramaRegistration::new(8, 4),
        Err(PanoramaError::InsufficientRegistrationExtent {
            width: 8,
            height: 4,
            minimum: 8,
        })
    ));
}

#[test]
fn panorama_registration_rejects_a_diagonal_peak_with_less_than_thirty_percent_overlap() {
    let registration = PanoramaRegistration::new(8, 8).unwrap();
    assert!(matches!(
        registration.decode(&panorama_peak_record(4.0, 4.0, 0.8, 0.2)),
        Err(PanoramaError::InsufficientOverlap { .. })
    ));
}

#[test]
fn panorama_stitch_graph_declares_union_canvas_shift_direction_and_gpu_blend() {
    let width = 8;
    let height = 8;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let alignment = PanoramaRegistration::new(width, height)
        .unwrap()
        .decode(&panorama_peak_record(2.0, 0.0, 0.8, 0.2))
        .unwrap();
    let output = PanoramaStitch::new(2)
        .unwrap()
        .add_to_graph(&mut graph, reference, current, alignment)
        .unwrap();
    let output_desc = graph.texture_desc(output.texture).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(output.extent, Extent::new_2d(10, 8));
    assert_eq!(output.origin, (-2, 0));
    assert_eq!(output_desc.extent, output.extent);
    assert_eq!(output_desc.format, PixelFormat::Rgba8);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(stitch) = &plan.passes()[0] else {
        panic!("panorama composition must be declared as a graph compute pass");
    };
    assert_eq!(stitch.shader, ShaderId::new("motionforge.panorama.stitch"));
    assert_eq!(stitch.reads, vec![reference, current]);
    assert_eq!(stitch.writes, vec![output.texture]);
    assert_eq!(stitch.workgroups, [1, 1, 1]);
    assert_eq!(
        stitch.parameters,
        [
            8_u32,
            8,
            10,
            8,
            (-2_i32) as u32,
            0,
            (-2_i32) as u32,
            0,
            2,
            0,
            0,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>()
    );
}

#[test]
fn panorama_cpu_reference_places_current_capture_opposite_its_measured_scene_shift() {
    let width = 8;
    let height = 4;
    let reference = solid_rgba8(width, height, [240, 16, 16, 128]);
    let current = solid_rgba8(width, height, [16, 16, 240, 64]);
    let panorama = stitch_panorama_rgba8(
        &reference,
        &current,
        width as u32,
        height as u32,
        MotionVector { dx: 2, dy: 0 },
        2,
    )
    .unwrap();

    assert_eq!(panorama.origin, (-2, 0));
    assert_eq!(panorama.extent, Extent::new_2d(10, 4));
    assert_eq!(panorama.pixels.len(), 10 * 4 * 4);
    assert_eq!(
        panorama_pixel(&panorama.pixels, 10, 0, 1),
        [16, 16, 240, 64]
    );
    assert_eq!(
        panorama_pixel(&panorama.pixels, 10, 9, 1),
        [240, 16, 16, 128]
    );
    let overlap_center = panorama_pixel(&panorama.pixels, 10, 5, 1);
    assert!(overlap_center[0] > 16 && overlap_center[2] > 16);
    assert_eq!(overlap_center[3], 96);
}

#[test]
fn panorama_cpu_reference_rejects_non_overlapping_translation_and_bad_inputs() {
    let image = solid_rgba8(8, 4, [32, 64, 96, 255]);
    assert!(matches!(
        stitch_panorama_rgba8(&image, &image, 8, 4, MotionVector { dx: 8, dy: 0 }, 2,),
        Err(PanoramaError::InsufficientOverlap { .. })
    ));
    assert!(
        stitch_panorama_rgba8(
            &image[..image.len() - 4],
            &image,
            8,
            4,
            MotionVector { dx: 1, dy: 0 },
            2,
        )
        .is_err()
    );
}

fn panorama_peak_record(dx: f32, dy: f32, peak: f32, runner_up: f32) -> [u8; 16] {
    let mut record = [0_u8; 16];
    for (index, value) in [dx, dy, peak, runner_up].into_iter().enumerate() {
        record[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    record
}

fn solid_rgba8(width: usize, height: usize, color: [u8; 4]) -> Vec<u8> {
    color.repeat(width * height)
}

fn panorama_pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let offset = (y * width + x) * 4;
    pixels[offset..offset + 4].try_into().unwrap()
}

#[test]
fn morphology_gpu_graph_declares_typed_grayscale_operations() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = GrayscaleMorphologyConfig::new(MorphologyRadius::square(1).unwrap());

    let output = MorphologyConfig::from(config)
        .add_to_graph(&mut graph, input, MorphologyOperation::Dilate)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("morphology must lower to a texture compute pass");
    };
    assert_eq!(pass.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters.len(), 64);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.morphology")),
        Some(MORPHOLOGY_WGSL)
    );
}

#[test]
fn morphology_gpu_graph_declares_binary_parameters_and_composite_topology() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());

    let output = MorphologyConfig::from(config)
        .add_transform_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 2);
    let Pass::Compute(first) = &plan.passes()[0] else {
        panic!("opening must begin with erosion");
    };
    let Pass::Compute(second) = &plan.passes()[1] else {
        panic!("opening must end with dilation");
    };
    assert_eq!(first.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(second.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(first.parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(first.parameters[36..40].try_into().unwrap()),
        128
    );
    assert_eq!(
        u32::from_ne_bytes(first.parameters[32..36].try_into().unwrap()),
        1
    );
    assert_eq!(first.writes.len(), 1);
    assert_eq!(second.reads, first.writes);
}

#[test]
fn morphology_gpu_graph_declares_arithmetic_composites_and_supports_binary_primitives() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            7,
            5,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());

    let primitive = MorphologyConfig::from(config)
        .add_to_graph(&mut graph, input, MorphologyOperation::Dilate)
        .unwrap();
    let composite = MorphologyConfig::from(config)
        .add_transform_to_graph(&mut graph, input, MorphologyTransform::Gradient)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(primitive, input);
    assert_ne!(composite, input);
    assert_eq!(plan.passes().len(), 4);
    let Pass::Compute(binary) = &plan.passes()[0] else {
        panic!("binary primitive must be a compute pass");
    };
    assert_eq!(binary.parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(binary.parameters[32..36].try_into().unwrap()),
        1
    );
    let Pass::Compute(arithmetic) = &plan.passes()[3] else {
        panic!("gradient must end with arithmetic pass");
    };
    assert_eq!(
        arithmetic.shader,
        ShaderId::new("motionforge.morphology.arithmetic")
    );
    assert_eq!(arithmetic.reads.len(), 2);
    assert_eq!(arithmetic.writes, vec![composite]);
}

#[test]
fn morphology_binary_parameter_abi_carries_threshold_and_alpha_policy() {
    let mut config = BinaryMorphologyConfig::new(96, MorphologyRadius::square(1).unwrap());
    config.alpha = MorphologyAlphaPolicy::Process;
    let parameters = config.parameters(MorphologyOperation::Erode, 1, 1);
    assert_eq!(parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(parameters[32..36].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_ne_bytes(parameters[36..40].try_into().unwrap()),
        96
    );
    assert_eq!(
        u32::from_ne_bytes(parameters[24..28].try_into().unwrap()),
        2
    );
}

#[test]
fn gpu_statistics_equalization_plan_declares_complete_rgba8_pipeline() {
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_equalization(EqualizationConfig)
        .expect("RGBA8 equalization must be supported");

    assert_eq!(plan.extent(), Extent::new_2d(17, 13));
    assert_eq!(plan.format(), PixelFormat::Rgba8);
    assert_eq!(
        plan.stages().as_slice(),
        &[
            StatisticsStage::ClearHistogram,
            StatisticsStage::BuildHistogram,
            StatisticsStage::ReduceHistogram,
            StatisticsStage::BuildLut,
            StatisticsStage::ApplyLut,
        ]
    );
    assert_eq!(plan.dispatches()[1].workgroups(), [2, 1, 1]);
    assert_eq!(plan.dispatches()[2].workgroups(), [1, 1, 1]);
    assert!(
        plan.shader_source(StatisticsStage::BuildHistogram)
            .contains("atomicAdd")
    );
    assert!(
        plan.shader_source(StatisticsStage::ApplyLut)
            .contains("textureStore")
    );
}

#[test]
fn gpu_statistics_auto_levels_plan_contains_percentile_parameters() {
    let config = AutoLevelsGpuConfig::new(0.01, 0.99).expect("valid percentiles");
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_auto_levels(config)
        .expect("RGBA8 auto-levels must be supported");

    assert_eq!(
        plan.stages().as_slice(),
        &[
            StatisticsStage::ClearHistogram,
            StatisticsStage::BuildHistogram,
            StatisticsStage::ReduceHistogram,
            StatisticsStage::BuildLut,
            StatisticsStage::ApplyLut,
        ]
    );
    assert_eq!(plan.parameters().low_percentile, 0.01);
    assert_eq!(plan.parameters().high_percentile, 0.99);
    assert_eq!(plan.parameters().bins, 256);
}

#[test]
fn gpu_statistics_rejects_non_rgba8_formats_without_fallback() {
    for format in [
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ] {
        let error = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), format)
            .build_equalization(EqualizationConfig)
            .expect_err("unsupported formats must not silently use a CPU fallback");

        assert_eq!(error, StatisticsGpuError::UnsupportedFormat { format });
    }
}

#[test]
fn gpu_statistics_wgsl_assets_parse_and_validate() {
    for stage in StatisticsStage::ALL {
        let source = stage.shader_source();
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("WGSL parse failed for {stage:?}: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("WGSL validation failed for {stage:?}: {error}"));
    }
}

#[test]
fn gpu_watershed_contract_is_bounded_and_shader_validates() {
    let config = GpuWatershedConfig::new(37, 20, 64).expect("valid watershed config");
    assert_eq!(config.workgroups(), [3, 2, 1]);
    let module = naga::front::wgsl::parse_str(config.shader_source())
        .expect("GPU watershed WGSL must parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("GPU watershed WGSL must validate");
    assert!(GpuWatershedConfig::new(1, 1, 0).is_err());
    assert_eq!(config.tie_policy_word(), 0);
    assert_eq!(
        config
            .with_tie_policy(GpuWatershedTiePolicy::HighestMarker)
            .tie_policy_word(),
        1
    );
}

#[test]
fn gpu_statistics_histogram_and_lut_plans_keep_storage_resources_explicit() {
    let histogram = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), PixelFormat::Rgba8)
        .build_histogram()
        .expect("RGBA8 histogram must be supported");
    assert_eq!(histogram.stages().len(), 3);
    assert_eq!(
        histogram.dispatches()[0].resources(),
        &[StatisticsResource::Histogram, StatisticsResource::Partials]
    );

    let lut = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), PixelFormat::Rgba8)
        .build_lut()
        .expect("RGBA8 LUT must be supported");
    assert_eq!(lut.stages().len(), 4);
    assert_eq!(lut.dispatches()[3].stage(), StatisticsStage::BuildLut);
}

#[test]
fn gpu_equalization_builds_a_mixed_texture_storage_graph() {
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_equalization(EqualizationConfig)
        .unwrap();
    let pixels = vec![128_u8; 17 * 13 * 4];
    let (graph, output) = plan
        .into_equalization_graph(pixels)
        .expect("equalization graph must be executable");
    assert_eq!(graph.textures().len(), 2);
    assert_eq!(graph.buffers().len(), 3);
    assert_eq!(graph.passes().len(), 6);
    let motionforge_gpu::Pass::MixedCompute(last) = graph.passes().last().unwrap() else {
        panic!("equalization output must be a mixed pass");
    };
    assert_eq!(last.writes, vec![output]);
    assert!(
        graph
            .passes()
            .iter()
            .any(|pass| matches!(pass, motionforge_gpu::Pass::MixedCompute(_)))
    );
}

#[test]
fn gpu_statistics_rejects_invalid_extents_and_percentiles() {
    let error = GpuStatisticsGraphBuilder::new(Extent::new_2d(0, 1), PixelFormat::Rgba8)
        .build_histogram()
        .expect_err("zero-sized images cannot produce dispatches");
    assert_eq!(error, StatisticsGpuError::InvalidExtent);

    assert!(AutoLevelsGpuConfig::new(0.5, 0.5).is_err());
    assert!(AutoLevelsGpuConfig::new(-0.1, 0.9).is_err());
}

#[test]
fn production_shader_assets_parse_and_validate_as_wgsl() {
    let sources = [
        ("temporal_blend", TEMPORAL_BLEND_WGSL),
        ("temporal_denoise", TEMPORAL_DENOISE_WGSL),
        ("interpolate", INTERPOLATE_WGSL),
        ("blend", BLEND_WGSL),
        ("apply_mask", APPLY_MASK_WGSL),
        ("color_conversion", COLOR_CONVERSION_WGSL),
        ("levels", LEVELS_WGSL),
        ("exposure", EXPOSURE_WGSL),
        ("brightness_contrast", BRIGHTNESS_CONTRAST_WGSL),
        ("gamma", GAMMA_WGSL),
        ("white_balance", WHITE_BALANCE_WGSL),
        ("lift_gamma_gain", LIFT_GAMMA_GAIN_WGSL),
        ("saturation", SATURATION_WGSL),
        ("vibrance", VIBRANCE_WGSL),
        ("hue_rotate", HUE_ROTATE_WGSL),
        ("color_grade", COLOR_GRADE_WGSL),
        ("color_grade_lut", COLOR_GRADE_LUT_WGSL),
        ("lut3d", LUT3D_WGSL),
        ("warp_affine", WARP_AFFINE_WGSL),
        ("warp_projective", WARP_PROJECTIVE_WGSL),
        ("warp_bilinear_translation", WARP_BILINEAR_TRANSLATION_WGSL),
        ("warp_translation", WARP_TRANSLATION_WGSL),
        ("rolling_shutter", ROLLING_SHUTTER_WGSL),
        ("sobel", SOBEL_WGSL),
        ("gaussian_horizontal", GAUSSIAN_HORIZONTAL_WGSL),
        ("gaussian_vertical", GAUSSIAN_VERTICAL_WGSL),
        ("morphology", MORPHOLOGY_WGSL),
        ("fft_stage", FFT_STAGE_WGSL),
        ("fft_bit_reverse", FFT_BIT_REVERSE_WGSL),
        ("phase_correlation_luma", PHASE_CORRELATION_LUMA_WGSL),
        (
            "phase_correlation_cross_power",
            PHASE_CORRELATION_CROSS_POWER_WGSL,
        ),
        ("dense_optical_flow", DENSE_OPTICAL_FLOW_WGSL),
        (
            "dense_optical_flow_horizontal_primary",
            DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL,
        ),
        (
            "dense_optical_flow_horizontal_secondary",
            DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL,
        ),
        (
            "dense_optical_flow_vertical_solve",
            DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL,
        ),
        ("lens_flare", LENS_FLARE_WGSL),
        ("lens_flare_occluded", LENS_FLARE_OCCLUDED_WGSL),
        ("lens_flare_multi", LENS_FLARE_MULTI_WGSL),
        ("lens_flare_multi_occluded", LENS_FLARE_MULTI_OCCLUDED_WGSL),
        (
            "lens_flare_multi_confidence",
            LENS_FLARE_MULTI_CONFIDENCE_WGSL,
        ),
        (
            "luminance_source_reduction",
            LUMINANCE_SOURCE_REDUCTION_WGSL,
        ),
        ("luminance_source", LUMINANCE_SOURCE_WGSL),
    ];

    for (name, source) in sources {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("WGSL parse failed for {name}: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("WGSL validation failed for {name}: {error}"));
    }
}

#[test]
fn color_conversion_round_trips_srgb_and_alpha_modes() {
    let input = [128, 64, 32, 128];
    let to_linear_premultiplied = ColorConversion::new(
        TransferFunction::Srgb,
        TransferFunction::Linear,
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
    );
    let to_srgb_straight = ColorConversion::new(
        TransferFunction::Linear,
        TransferFunction::Srgb,
        AlphaMode::Premultiplied,
        AlphaMode::Straight,
    );
    let intermediate = to_linear_premultiplied.apply_rgba8(&input, 1, 1).unwrap();
    let output = to_srgb_straight.apply_rgba8(&intermediate, 1, 1).unwrap();
    assert_eq!(output[3], input[3]);
    for (actual, expected) in output[..3].iter().zip(input[..3].iter()) {
        assert!((*actual as i16 - *expected as i16).abs() <= 2);
    }
}

#[test]
fn color_conversion_graph_preserves_image_semantics() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_image(ImageDesc::rgba8_color(32, 24).unwrap())
        .unwrap();
    let output = ColorConversion::new(
        TransferFunction::Srgb,
        TransferFunction::Linear,
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
    )
    .add_to_graph(&mut graph, input)
    .unwrap();
    let image = graph.image_desc(output).unwrap();
    assert_eq!(image.color.color_space, ColorSpace::Linear);
    assert_eq!(image.color.alpha_mode, AlphaMode::Premultiplied);
    assert_eq!(graph.finish().unwrap().passes().len(), 1);
}

#[test]
fn blur_preserves_constant_image() {
    let input = vec![128_u8; 4 * 4 * 4];
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let output = blur_rgba8(&input, 4, 4, config).unwrap();
    assert_eq!(output, input);
}

#[test]
fn tiled_blur_matches_full_frame_clamp_reference() {
    let width = 19;
    let height = 13;
    let input = (0..width * height * 4)
        .map(|index| ((index * 17) % 256) as u8)
        .collect::<Vec<_>>();
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let full = blur_rgba8(&input, width, height, config).unwrap();
    let tiled = blur_rgba8_tiled(
        &input,
        width,
        height,
        config,
        TileShape::new(7, 5, 2).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(tiled, full);
}

#[test]
fn tiled_blur_requires_a_kernel_sized_halo() {
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let error = blur_rgba8_tiled(
        &[0; 4 * 4 * 4],
        4,
        4,
        config,
        TileShape::new(2, 2, 1).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap_err();
    assert_eq!(
        error,
        BlurError::InsufficientHalo {
            required: 2,
            actual: 1,
        }
    );
}

#[test]
fn workgroups_cover_partial_tiles() {
    let config = GaussianBlur::new(1, 1.0).unwrap();
    assert_eq!(
        config.workgroups(Extent::new_2d(17, 33), [16, 16]),
        [2, 3, 1]
    );
}

#[test]
fn cross_correlation_finds_integer_translation() {
    let width = 8;
    let height = 6;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17) % 251) as u8;
            reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                value,
                value / 2,
                255 - value,
                255,
            ]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width - 1 {
            let source = (y * width + x) * 4;
            let destination = (y * width + x + 1) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let estimate =
        cross_correlate_rgba8(&reference, &current, width as u32, height as u32, 2).unwrap();
    assert_eq!((estimate.dx, estimate.dy), (1, 0));
    assert!(estimate.score > 0.99);
    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
    assert!(estimate.confidence() > 0.99);
}

#[test]
fn phase_correlation_finds_periodic_translation() {
    let width = 8;
    let height = 8;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17) % 251) as u8;
            reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                value,
                value / 2,
                255 - value,
                255,
            ]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let estimate =
        phase_correlate_rgba8(&reference, &current, width as u32, height as u32).unwrap();
    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
    assert!(estimate.confidence() > 0.9);
}

#[test]
fn correlation_surface_readback_extracts_peak_and_validates_shape() {
    let width = 8_u32;
    let height = 8_u32;
    let mut surface = vec![0_u8; (width * height * 16) as usize];
    let peak = ((height * 7 + 1) * 16) as usize;
    surface[peak..peak + 4].copy_from_slice(&0.97_f32.to_ne_bytes());
    let estimate = translation_from_correlation_surface(&surface, width, height).unwrap();

    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: -1 });
    assert!((estimate.confidence() - 0.97).abs() < f32::EPSILON);
    assert_eq!(
        translation_from_correlation_surface(&surface[..surface.len() - 1], width, height),
        Err(MotionError::CorrelationSurfaceLength {
            expected: surface.len(),
            actual: surface.len() - 1,
        })
    );
}

#[test]
fn dense_optical_flow_estimates_a_small_translation() {
    let width = 32_usize;
    let height = 24_usize;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 19 + y * 37 + (x * y) % 29) % 251) as u8;
            let offset = (y * width + x) * 4;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let field =
        dense_optical_flow_rgba8(&reference, &current, width as u32, height as u32, 3).unwrap();
    let center = field.get(16, 12).unwrap();
    assert_eq!(field.descriptor().extent, Extent::new_2d(32, 24));
    assert!((center.dx - 1.0).abs() < 0.4, "dx was {}", center.dx);
    assert!(center.dy.abs() < 0.4, "dy was {}", center.dy);
    assert!(center.confidence > 0.1);
    assert_eq!(field.get(width as u32, 0), None);
}

#[test]
fn dense_optical_flow_matches_independent_scalar_reference_across_radii() {
    let width = 53_u32;
    let height = 39_u32;
    let reference = deterministic_flow_texture(width, height, 0x1234_5678);
    let current = deterministic_flow_texture(width, height, 0x9abc_def0);

    for radius in [1, 3, 5] {
        let actual = dense_optical_flow_rgba8(&reference, &current, width, height, radius).unwrap();
        let expected = scalar_dense_flow_reference(&reference, &current, width, height, radius);
        assert_eq!(actual.extent(), (width, height));
        assert_eq!(actual.values().len(), expected.len());
        for (index, (actual, expected)) in actual.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_eq!(
                actual.confidence == 0.0,
                expected.confidence == 0.0,
                "singular classification mismatch at ({x}, {y}) for radius {radius}: actual={actual:?}, expected={expected:?}"
            );
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "dy");
            assert_flow_component_close(
                actual.confidence,
                expected.confidence,
                x,
                y,
                radius,
                "confidence",
            );

            let border = radius + 1;
            if x < border || y < border || x + border >= width || y + border >= height {
                assert_eq!(
                    *actual,
                    DenseMotionVector::default(),
                    "non-estimable border must stay zero at ({x}, {y}) for radius {radius}"
                );
            }
        }

        let tiled = dense_optical_flow_rgba8_tiled(
            &reference,
            &current,
            width,
            height,
            radius,
            TileShape::new(13, 11, radius + 1).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
        assert_eq!(tiled.values().len(), expected.len());
        for (index, (actual, expected)) in tiled.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "tiled dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "tiled dy");
            assert_flow_component_close(
                actual.confidence,
                expected.confidence,
                x,
                y,
                radius,
                "tiled confidence",
            );
        }
    }
}

#[test]
fn dense_optical_flow_matches_scalar_reference_for_flat_singular_inputs() {
    let width = 31_u32;
    let height = 23_u32;
    let reference = vec![0_u8; (width * height * 4) as usize];
    let current = (0..width * height)
        .flat_map(|_| [40, 40, 40, 255])
        .collect::<Vec<_>>();

    for radius in [1, 3, 5] {
        let actual = dense_optical_flow_rgba8(&reference, &current, width, height, radius).unwrap();
        let expected = scalar_dense_flow_reference(&reference, &current, width, height, radius);
        assert_eq!(actual.values().len(), expected.len());
        for (index, (actual, expected)) in actual.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "flat dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "flat dy");
            assert_eq!(
                actual.confidence, 0.0,
                "singular flat window confidence at ({x}, {y}), radius {radius}"
            );
        }
    }
}

fn deterministic_flow_texture(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..width * height)
        .flat_map(|index| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let x = index % width;
            let y = index / width;
            let red = ((state ^ x.wrapping_mul(37)) & 0xff) as u8;
            let green = ((state.rotate_left(9) ^ y.wrapping_mul(53)) & 0xff) as u8;
            let blue = ((state.rotate_right(7) ^ (x * 11 + y * 17)) & 0xff) as u8;
            [red, green, blue, (index.wrapping_mul(29) & 0xff) as u8]
        })
        .collect()
}

fn scalar_dense_flow_reference(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Vec<DenseMotionVector> {
    let to_luminance = |image: &[u8]| {
        image
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * f32::from(pixel[0])
                    + 0.587 * f32::from(pixel[1])
                    + 0.114 * f32::from(pixel[2])
            })
            .collect::<Vec<_>>()
    };
    let reference_luma = to_luminance(reference);
    let current_luma = to_luminance(current);
    let mut result = vec![DenseMotionVector::default(); (width * height) as usize];
    let radius = radius as i32;

    for y in radius + 1..height as i32 - radius - 1 {
        for x in radius + 1..width as i32 - radius - 1 {
            let mut xx = 0.0_f32;
            let mut xy = 0.0_f32;
            let mut yy = 0.0_f32;
            let mut xt = 0.0_f32;
            let mut yt = 0.0_f32;
            let mut gradient_energy = 0.0_f32;
            for sample_y in (y - radius)..=(y + radius) {
                for sample_x in (x - radius)..=(x + radius) {
                    let center = (sample_y as u32 * width + sample_x as u32) as usize;
                    let left = center - 1;
                    let right = center + 1;
                    let top = center - width as usize;
                    let bottom = center + width as usize;
                    let ix = (reference_luma[right] - reference_luma[left]) * 0.5;
                    let iy = (reference_luma[bottom] - reference_luma[top]) * 0.5;
                    let it = current_luma[center] - reference_luma[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }

            let determinant = xx * yy - xy * xy;
            if determinant > 1.0e-6 {
                let dx = (xy * yt - yy * xt) / determinant;
                let dy = (xy * xt - xx * yt) / determinant;
                let confidence =
                    (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
                result[(y as u32 * width + x as u32) as usize] =
                    DenseMotionVector { dx, dy, confidence };
            }
        }
    }
    result
}

fn assert_flow_component_close(
    actual: f32,
    expected: f32,
    x: u32,
    y: u32,
    radius: u32,
    component: &str,
) {
    let tolerance = 5e-4 + 5e-4 * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{component} differs at ({x}, {y}), radius {radius}: actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
    );
}

#[test]
fn tiled_dense_optical_flow_matches_full_frame_reference() {
    let width = 37_usize;
    let height = 29_usize;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 23 + y * 31 + (x * y) % 41) % 251) as u8;
            let offset = (y * width + x) * 4;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let full = dense_optical_flow_rgba8(&reference, &current, 37, 29, 3).unwrap();
    let tiled = dense_optical_flow_rgba8_tiled(
        &reference,
        &current,
        37,
        29,
        3,
        TileShape::new(11, 9, 4).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(tiled, full);
}

#[test]
fn tiled_dense_optical_flow_requires_gradient_halo() {
    let input = vec![0_u8; 16 * 16 * 4];
    let error = dense_optical_flow_rgba8_tiled(
        &input,
        &input,
        16,
        16,
        3,
        TileShape::new(8, 8, 3).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap_err();
    assert_eq!(error, MotionError::InvalidFlowWindow);
}

#[test]
fn dense_motion_reduces_to_a_confidence_weighted_trajectory() {
    let make_field = |dx: f32, dy: f32| {
        DenseMotionField::new(
            2,
            1,
            vec![
                DenseMotionVector {
                    dx,
                    dy,
                    confidence: 1.0,
                },
                DenseMotionVector {
                    dx: 100.0,
                    dy: 100.0,
                    confidence: 0.1,
                },
            ],
        )
    };
    let trajectory =
        trajectory_from_dense_motion(&[make_field(2.0, 0.5), make_field(1.0, -0.5)], 0.5).unwrap();
    assert_eq!(trajectory.len(), 3);
    assert_eq!(trajectory[1], TrajectoryPoint { x: 2.0, y: 0.5 });
    assert_eq!(trajectory[2], TrajectoryPoint { x: 3.0, y: 0.0 });
}

#[test]
fn gpu_dense_optical_flow_builds_a_two_input_float_field() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(32, 24, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = DenseOpticalFlow::new(32, 24, 3)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.dense_optical_flow")),
        Some(DENSE_OPTICAL_FLOW_WGSL)
    );
}

#[test]
fn gpu_dense_optical_flow_declares_two_horizontal_maps_and_a_vertical_solve() {
    let width = 37_u32;
    let height = 29_u32;
    let radius = 5_u32;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = DenseOpticalFlow::new(width, height, radius)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let output_desc = graph.texture_desc(output).unwrap();
    assert_eq!(
        output_desc,
        TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE,)
    );
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.passes().len(),
        3,
        "large-radius flow uses three passes"
    );
    let [
        Pass::Compute(horizontal_primary),
        Pass::Compute(horizontal_secondary),
        Pass::Compute(vertical_solve),
    ] = plan.passes()
    else {
        panic!("dense-flow candidate must be exactly three compute passes");
    };
    assert_eq!(
        horizontal_primary.shader.as_str(),
        "motionforge.dense_optical_flow.horizontal_primary"
    );
    assert_eq!(
        horizontal_secondary.shader.as_str(),
        "motionforge.dense_optical_flow.horizontal_secondary"
    );
    assert_eq!(
        vertical_solve.shader.as_str(),
        "motionforge.dense_optical_flow.vertical_solve"
    );
    assert_eq!(horizontal_primary.reads, [reference, current]);
    assert_eq!(horizontal_secondary.reads, [reference, current]);
    assert_eq!(horizontal_primary.writes.len(), 1);
    assert_eq!(horizontal_secondary.writes.len(), 1);
    let primary_map = horizontal_primary.writes[0];
    let secondary_map = horizontal_secondary.writes[0];
    assert_ne!(primary_map, secondary_map);
    assert_eq!(vertical_solve.reads, [primary_map, secondary_map]);
    assert_eq!(vertical_solve.writes, [output]);

    let expected_workgroups = [width.div_ceil(16), height.div_ceil(16), 1];
    let expected_parameters = [
        width.to_ne_bytes(),
        height.to_ne_bytes(),
        radius.to_ne_bytes(),
        0_u32.to_ne_bytes(),
    ]
    .concat();
    for pass in [horizontal_primary, horizontal_secondary, vertical_solve] {
        assert_eq!(pass.workgroups, expected_workgroups);
        assert_eq!(pass.parameters, expected_parameters);
        assert!(
            plan.shader_source(&pass.shader)
                .is_some_and(|source| !source.is_empty())
        );
    }

    let map_desc =
        TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    for texture in [primary_map, secondary_map] {
        assert_eq!(
            plan.textures()
                .iter()
                .find(|resource| resource.id == texture)
                .unwrap()
                .desc,
            map_desc
        );
    }
    assert_eq!(
        plan.textures().len(),
        5,
        "two inputs, two moment maps, and one result must be declared"
    );
    for texture in [primary_map, secondary_map, output] {
        assert_eq!(
            plan.textures()
                .iter()
                .find(|resource| resource.id == texture)
                .unwrap()
                .desc
                .format,
            PixelFormat::Rgba32Float
        );
    }

    let inspection = plan.allocation_inspection();
    let primary_lifetime = inspection.texture(primary_map).unwrap().lifetime;
    let secondary_lifetime = inspection.texture(secondary_map).unwrap().lifetime;
    let output_lifetime = inspection.texture(output).unwrap().lifetime;
    assert_eq!(primary_lifetime.first_use, Some(0));
    assert_eq!(primary_lifetime.last_use, Some(2));
    assert_eq!(secondary_lifetime.first_use, Some(1));
    assert_eq!(secondary_lifetime.last_use, Some(2));
    assert_eq!(output_lifetime.first_use, Some(2));
    assert_eq!(output_lifetime.last_use, Some(2));
    assert!(primary_lifetime.overlaps(secondary_lifetime));
    assert_eq!(
        inspection.peak_live_textures(),
        4,
        "two external inputs plus two live moment maps form the peak"
    );
}

#[test]
fn fft_round_trips_a_two_dimensional_signal() {
    let input = (0..16)
        .map(|index| Complex32::new(index as f32 * 0.25, (index % 3) as f32 - 1.0))
        .collect::<Vec<_>>();
    let spectrum = fft_2d(&input, 4, 4).unwrap();
    let output = ifft_2d(&spectrum, 4, 4).unwrap();

    for (actual, expected) in output.iter().zip(input.iter()) {
        assert!((actual.re - expected.re).abs() < 0.0001);
        assert!((actual.im - expected.im).abs() < 0.0001);
    }
}

#[test]
fn fft_rejects_invalid_shapes_and_lengths() {
    assert_eq!(fft_2d(&[], 0, 4), Err(FftError::ZeroExtent));
    assert_eq!(
        fft_2d(&[Complex32::default(); 9], 3, 3),
        Err(FftError::NonPowerOfTwo)
    );
    assert_eq!(
        fft_2d(&[Complex32::default(); 3], 2, 2),
        Err(FftError::InputLength {
            expected: 4,
            actual: 3,
        })
    );
}

#[test]
fn gpu_fft_builds_separable_radix_two_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = Fft2d::forward(4, 4)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 6);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.fft.stage")),
        Some(FFT_STAGE_WGSL)
    );
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(plan.passes().iter().all(|pass| {
        matches!(pass, motionforge_gpu::Pass::Compute(compute) if
            matches!(compute.parameters.len(), 16 | 32))
    }));
}

#[test]
fn gpu_phase_correlation_builds_the_complete_graph() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = PhaseCorrelation::new(4, 4)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 21);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(
        plan.shader_source(&ShaderId::new("motionforge.phase_correlation.cross_power"))
            .is_some()
    );
}

#[test]
fn blur_builds_two_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = GaussianBlur::new(2, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(matches!(
        (&plan.passes()[0], &plan.passes()[1]),
        (
            motionforge_gpu::Pass::Compute(horizontal),
            motionforge_gpu::Pass::Compute(vertical),
        ) if horizontal.label == "gaussian blur horizontal"
            && horizontal.reads == vec![input]
            && horizontal.writes == vec![plan.textures()[1].id]
            && horizontal.shader.as_str() == "motionforge.gaussian.horizontal"
            && horizontal.workgroups == [2, 2, 1]
            && vertical.label == "gaussian blur vertical"
            && vertical.reads == vec![plan.textures()[1].id]
            && vertical.writes == vec![output]
            && vertical.shader.as_str() == "motionforge.gaussian.vertical"
            && vertical.workgroups == [2, 2, 1]
    ));
}

#[test]
fn sobel_detects_a_vertical_edge() {
    let mut input = vec![0_u8; 5 * 5 * 4];
    for y in 0..5 {
        for x in 3..5 {
            input[(y * 5 + x) * 4..(y * 5 + x) * 4 + 3].fill(255);
            input[(y * 5 + x) * 4 + 3] = 255;
        }
    }
    let output = sobel_rgba8(&input, 5, 5).unwrap();
    assert!(output[(2 * 5 + 2) * 4] > 200);
    assert_eq!(output[(2 * 5 + 2) * 4 + 3], input[(2 * 5 + 2) * 4 + 3]);
}

#[test]
fn sobel_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = Sobel.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    let motionforge_gpu::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("Sobel must emit a compute pass");
    };
    assert_eq!(pass.label, "sobel gradient");
    assert_eq!(pass.reads, vec![input]);
    assert_eq!(pass.writes, vec![output]);
    assert_eq!(pass.shader.as_str(), "motionforge.sobel.gradient");
    assert_eq!(pass.workgroups, [2, 2, 1]);
    assert_eq!(pass.parameters, Sobel.parameters(Extent::new_2d(32, 24)));
}

#[test]
fn translation_warp_samples_with_transparent_border() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    let output = warp_rgba8_translation(&input, 2, 2, TranslationWarp::new(1, 0)).unwrap();
    assert_eq!(
        output,
        vec![4, 5, 6, 255, 0, 0, 0, 0, 10, 11, 12, 255, 0, 0, 0, 0,]
    );
}

#[test]
fn translation_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = TranslationWarp::new(-2, 3)
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
    ));
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.translation")),
        Some(WARP_TRANSLATION_WGSL)
    );
}

#[test]
fn bilinear_translation_warp_interpolates_and_uses_transparent_border() {
    let input = vec![0, 0, 0, 255, 100, 100, 100, 255];
    let output =
        warp_rgba8_bilinear_translation(&input, 2, 1, BilinearTranslationWarp::new(0.5, 0.0))
            .unwrap();
    assert_eq!(output, vec![50, 50, 50, 255, 50, 50, 50, 128]);
}

#[test]
fn bilinear_translation_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = BilinearTranslationWarp::new(0.25, -1.5)
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
    ));
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.bilinear-translation")),
        Some(WARP_BILINEAR_TRANSLATION_WGSL)
    );
}

#[test]
fn affine_warp_identity_preserves_pixels() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    assert_eq!(
        warp_rgba8_affine(&input, 2, 2, AffineWarp::identity()).unwrap(),
        input
    );
}

#[test]
fn affine_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = AffineWarp::new([1.0, 0.0, 0.25], [0.0, 1.0, -1.5])
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.affine")),
        Some(WARP_AFFINE_WGSL)
    );
}

#[test]
fn projective_warp_identity_preserves_pixels() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    assert_eq!(
        warp_rgba8_projective(&input, 2, 2, ProjectiveWarp::identity()).unwrap(),
        input
    );
    assert!(ProjectiveWarp::new([0.0; 9]).is_err());
}

#[test]
fn projective_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(motionforge_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = ProjectiveWarp::new([1.0, 0.0, 0.25, 0.0, 1.0, -1.5, 0.001, 0.0, 1.0])
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.projective")),
        Some(WARP_PROJECTIVE_WGSL)
    );
}

#[test]
fn temporal_blend_validates_weight_and_blends_rgba8_pixels() {
    assert!(TemporalBlend::new(-0.1).is_err());
    assert!(TemporalBlend::new(f32::NAN).is_err());
    let config = TemporalBlend::new(0.25).unwrap();
    let current = [100, 50, 0, 255];
    let history = [0, 50, 100, 255];

    assert_eq!(
        temporal_blend_rgba8(&current, &history, 1, 1, config).unwrap(),
        vec![75, 50, 25, 255]
    );
}

#[test]
fn temporal_blend_rejects_invalid_input_lengths() {
    let config = TemporalBlend::new(0.5).unwrap();
    assert_eq!(
        temporal_blend_rgba8(&[0; 3], &[0; 4], 1, 1, config),
        Err(TemporalError::InputLength {
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        temporal_blend_rgba8(&[0; 4], &[0; 3], 1, 1, config),
        Err(TemporalError::InputLength {
            expected: 4,
            actual: 3
        })
    );
}

#[test]
fn temporal_denoise_rejects_outliers_and_interpolates_between_frames() {
    let denoise = TemporalDenoise::new(0.5, 0.1).unwrap();
    assert_eq!(
        temporal_denoise_rgba8(&[100, 100, 100, 255], &[90, 90, 90, 255], 1, 1, denoise).unwrap(),
        vec![95, 95, 95, 255]
    );
    assert_eq!(
        temporal_denoise_rgba8(&[255, 0, 0, 255], &[0, 255, 0, 255], 1, 1, denoise).unwrap(),
        vec![255, 0, 0, 255]
    );
    let interpolation = FrameInterpolation::new(0.25).unwrap();
    assert_eq!(
        interpolate_rgba8(&[0, 20, 40, 255], &[100, 60, 20, 255], 1, 1, interpolation).unwrap(),
        vec![25, 30, 35, 255]
    );
}

#[test]
fn trajectory_smoothing_is_centered_and_validates_samples() {
    let samples = [
        TrajectoryPoint { x: 0.0, y: 0.0 },
        TrajectoryPoint { x: 3.0, y: 6.0 },
        TrajectoryPoint { x: 6.0, y: 12.0 },
    ];
    assert_eq!(
        smooth_trajectory(&samples, 1).unwrap(),
        vec![
            TrajectoryPoint { x: 1.5, y: 3.0 },
            TrajectoryPoint { x: 3.0, y: 6.0 },
            TrajectoryPoint { x: 4.5, y: 9.0 },
        ]
    );
    assert_eq!(
        smooth_trajectory(&samples, 0),
        Err(TrajectoryError::ZeroRadius)
    );
    assert_eq!(
        smooth_trajectory(
            &[TrajectoryPoint {
                x: f32::INFINITY,
                y: 0.0,
            }],
            1,
        ),
        Err(TrajectoryError::NonFiniteSample)
    );
}

#[test]
fn stabilization_corrections_target_the_smoothed_path() {
    let samples = [
        TrajectoryPoint { x: 0.0, y: 0.0 },
        TrajectoryPoint { x: 3.0, y: 6.0 },
        TrajectoryPoint { x: 6.0, y: 12.0 },
    ];
    let config = StabilizationConfig::new(1).unwrap();
    assert_eq!(
        stabilization_corrections(&samples, config).unwrap(),
        vec![
            TrajectoryPoint { x: 1.5, y: 3.0 },
            TrajectoryPoint { x: 0.0, y: 0.0 },
            TrajectoryPoint { x: -1.5, y: -3.0 },
        ]
    );
    assert_eq!(
        StabilizationConfig::new(0),
        Err(TrajectoryError::ZeroRadius)
    );
}

#[test]
fn stabilization_transform_encodes_centered_zoom_and_correction() {
    let transform = StabilizationTransform::new(
        TrajectoryPoint { x: 2.0, y: -3.0 },
        StabilizationCrop::Zoom(2.0),
    )
    .unwrap();
    let affine = transform.affine(Extent::new_2d(100, 80));
    assert_eq!(affine.x, [0.5, 0.0, 23.0]);
    assert_eq!(affine.y, [0.0, 0.5, 23.0]);
    assert_eq!(
        StabilizationTransform::new(TrajectoryPoint::default(), StabilizationCrop::Zoom(0.0)),
        Err(TrajectoryError::InvalidZoom)
    );
}

#[test]
fn deflicker_exposure_moves_measured_luminance_toward_target() {
    let config = Deflicker::new(0.5, 1.0).unwrap();
    let exposure = config.exposure(0.25).unwrap();
    assert!((exposure.stops - 1.0).abs() < f32::EPSILON);
    assert_eq!(
        Deflicker::new(1.1, 1.0),
        Err(ColorEffectError::InvalidDeflicker)
    );
}

#[test]
fn rolling_shutter_reference_preserves_center_row_and_validates_model() {
    let config = RollingShutterCorrection::new(2.0, 0.0, 1.0).unwrap();
    let input = (0..12_u8)
        .flat_map(|value| [value, value, value, 255])
        .collect::<Vec<_>>();
    let output = rolling_shutter_rgba8(&input, 4, 3, config).unwrap();
    assert_eq!(&output[16..20], &input[16..20]);
    assert!(RollingShutterCorrection::new(0.0, 0.0, 2.0).is_err());
}

#[test]
fn blend_reference_matches_basic_modes_and_alpha_compositing() {
    let background = [64, 128, 192, 255];
    let foreground = [128, 64, 32, 255];
    assert_eq!(
        blend_rgba8(
            &background,
            &foreground,
            1,
            1,
            Blend::new(BlendMode::Multiply, 1.0).unwrap(),
        )
        .unwrap(),
        vec![32, 32, 24, 255]
    );
    assert_eq!(
        blend_rgba8(
            &background,
            &foreground,
            1,
            1,
            Blend::new(BlendMode::Screen, 0.0).unwrap(),
        )
        .unwrap(),
        background
    );

    let translucent = [255, 0, 0, 128];
    let result = blend_rgba8(
        &[0, 0, 255, 255],
        &translucent,
        1,
        1,
        Blend::new(BlendMode::Normal, 1.0).unwrap(),
    )
    .unwrap();
    assert_eq!(result[3], 255);
    assert!(result[0] > 120 && result[2] > 120);
}

#[test]
fn hsl_conversion_round_trips_primary_colors() {
    assert_eq!(super::blend::hsl_to_rgb((0.0, 1.0, 0.5)), [1.0, 0.0, 0.0]);
    assert_eq!(
        super::blend::hsl_to_rgb((1.0 / 3.0, 1.0, 0.5)),
        [0.0, 1.0, 0.0]
    );
    assert_eq!(
        super::blend::hsl_to_rgb((2.0 / 3.0, 1.0, 0.5)),
        [0.0, 0.0, 1.0]
    );
}

#[test]
fn dissolve_reference_is_deterministic_and_opacity_sensitive() {
    let background = (0..16).flat_map(|_| [0, 0, 0, 255]).collect::<Vec<_>>();
    let foreground = (0..16)
        .flat_map(|_| [255, 255, 255, 255])
        .collect::<Vec<_>>();
    let sparse = blend_rgba8(
        &background,
        &foreground,
        4,
        4,
        Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
    )
    .unwrap();
    let dense = blend_rgba8(
        &background,
        &foreground,
        4,
        4,
        Blend::new(BlendMode::Dissolve, 0.75).unwrap(),
    )
    .unwrap();
    assert_eq!(
        sparse,
        blend_rgba8(
            &background,
            &foreground,
            4,
            4,
            Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
        )
        .unwrap()
    );
    assert!(
        sparse
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] == 255)
            .count()
            <= dense
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] == 255)
                .count()
    );
}

#[test]
fn blend_rejects_invalid_opacity_and_builds_one_graph_pass() {
    assert_eq!(
        Blend::new(BlendMode::Screen, f32::NAN),
        Err(BlendError::InvalidOpacity)
    );
    let mut graph = RenderGraph::new();
    let background = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let output = Blend::new(BlendMode::Overlay, 0.75)
        .unwrap()
        .add_to_graph(&mut graph, background, foreground)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.blend")),
        Some(BLEND_WGSL)
    );
}
