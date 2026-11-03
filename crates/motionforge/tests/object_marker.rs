use motionforge::algorithms::HslThreshold;
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};

#[test]
fn hsl_threshold_declares_mask_pass_for_partial_workgroups() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let threshold = HslThreshold::new([350.0, 10.0], [0.5, 1.0], [0.2, 0.8]).unwrap();
    let output = threshold.add_to_graph(&mut graph, input).unwrap();
    assert_ne!(input, output);
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.hsl_threshold")
    );
    assert_eq!(pass.parameters.len(), 32);
    assert_eq!(&pass.parameters[8..12], &350.0_f32.to_ne_bytes());
}

#[test]
fn hsl_threshold_rejects_nonfinite_and_invalid_ranges() {
    assert!(HslThreshold::new([0.0, 360.0], [1.0, 0.0], [0.0, 1.0]).is_err());
    assert!(HslThreshold::new([f32::NAN, 10.0], [0.0, 1.0], [0.0, 1.0]).is_err());
}

#[test]
fn gpu_contour_decoder_rejects_incomplete_or_invalid_gpu_records() {
    use motionforge::algorithms::{GpuContourDecodeError, add_object_contour_edges_to_graph};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert_eq!(output.byte_len, 2 * 4 * 4);
    assert!(matches!(
        output.decode(&[], Some(&[])),
        Err(GpuContourDecodeError::UnexpectedLabels)
    ));
    assert!(matches!(
        output.decode(&[], None),
        Err(GpuContourDecodeError::WordCount {
            expected: 8,
            actual: 0
        })
    ));
    let duplicate_rank = [
        0_u32,
        0x8000_0000,
        0,
        0x8000_0000,
        0,
        0x8000_0002,
        0,
        0x8000_0003,
    ];
    assert!(matches!(
        output.decode(&duplicate_rank, None),
        Err(GpuContourDecodeError::InvalidRing { cycle_id: 0 })
    ));
    let full_width_ranks = [0_u32, 0, 0, 1, 0, 0x8000_0000, 0, 0x8000_0001];
    let rings = output.decode(&full_width_ranks, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 2);

    let mut failed = vec![0; 8];
    failed[0] = u32::MAX - 2;
    failed[1] = 2;
    assert!(matches!(
        output.decode(&failed, None),
        Err(GpuContourDecodeError::InvalidEdgeState { slot: 0, state: 2 })
    ));
    let mut duplicate_rank = [u32::MAX, 0, u32::MAX, 0, u32::MAX, 0, u32::MAX, 0];
    duplicate_rank[0..2].copy_from_slice(&[4, 0x8000_0000]);
    duplicate_rank[2..4].copy_from_slice(&[4, 0x8000_0000]);
    assert!(matches!(
        output.decode(&duplicate_rank, None),
        Err(GpuContourDecodeError::InvalidRing { cycle_id: 4 })
    ));
}

#[test]
fn adaptive_threshold_declares_resource_and_uniform_contract() {
    use motionforge::algorithms::GaussianAdaptiveThreshold;
    assert!(GaussianAdaptiveThreshold::new(0, 0.0).is_err());
    assert!(GaussianAdaptiveThreshold::new(16, 0.0).is_err());
    assert!(GaussianAdaptiveThreshold::new(1, f32::NAN).is_err());
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = GaussianAdaptiveThreshold::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.gaussian_adaptive_threshold")
    );
    assert_eq!(&pass.parameters[8..12], &4_u32.to_ne_bytes());
    assert_eq!(&pass.parameters[12..16], &1.0_f32.to_ne_bytes());
}

#[test]
fn elliptical_opening_declares_order_and_shape() {
    use motionforge::algorithms::{BinaryMorphologyConfig, MorphologyRadius, MorphologyTransform};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(first) = &plan.passes()[0] else {
        panic!("expected erode")
    };
    let motionforge::graph::Pass::Compute(second) = &plan.passes()[1] else {
        panic!("expected dilate")
    };
    assert_eq!(first.reads, [input]);
    assert_eq!(second.reads, first.writes);
    assert_eq!(second.writes, [output]);
    assert_eq!(first.workgroups, [2, 1, 1]);
    assert_eq!(&first.parameters[16..20], &1_u32.to_ne_bytes());
    assert_eq!(&second.parameters[16..20], &0_u32.to_ne_bytes());
    assert_eq!(&first.parameters[40..44], &1_u32.to_ne_bytes());
    assert_eq!(&second.parameters[40..44], &1_u32.to_ne_bytes());
}

#[cfg(feature = "scientific")]
#[test]
fn fills_holes_through_public_facade() {
    use motionforge::scientific::{BinaryMask, fill_holes};
    let mask = BinaryMask::from_bools(
        3,
        3,
        vec![true, true, true, true, false, true, true, true, true],
    )
    .unwrap();
    assert!(fill_holes(&mask).is_foreground(1, 1));
}

#[cfg(feature = "scientific")]
#[test]
fn external_contours_are_available_through_the_facade() {
    use motionforge::scientific::{BinaryMask, object_contours};
    let mask = BinaryMask::from_bools(4, 4, vec![true; 16]).unwrap();
    let contours = object_contours(&mask).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].area, 9.0);
    assert_eq!(contours[0].vertices.len(), 4);
}

#[test]
fn gpu_distance_uses_the_exact_linear_path_with_storage_bounded_full_hd_resources() {
    use motionforge::algorithms::add_object_distance_to_graph;
    use motionforge::graph::{Access, Pass};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_distance_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let Pass::MixedCompute(first) = &plan.passes()[0] else {
        panic!("expected horizontal mixed compute stage")
    };
    let Pass::MixedCompute(second) = &plan.passes()[1] else {
        panic!("expected vertical mixed compute stage")
    };
    assert_eq!(first.reads, [input]);
    assert_eq!(first.writes.len(), 1);
    assert_eq!(second.reads, first.writes);
    assert_eq!(second.writes, [output]);
    assert_eq!(first.workgroups, [1, 3, 1]);
    assert_eq!(second.workgroups, [3, 1, 1]);
    assert_eq!(
        first.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_rows")
    );
    assert_eq!(
        second.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_columns")
    );
    assert_eq!(
        first.parameters,
        [17_u32, 3, 0, 3].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        second.parameters,
        [17_u32, 3, 0, 17].map(u32::to_le_bytes).concat()
    );
    assert_eq!(first.buffer_bindings.len(), 1);
    assert_eq!(second.buffer_bindings.len(), 1);
    assert_eq!(first.buffer_bindings[0].slot, 2);
    assert_eq!(first.buffer_bindings[0].access, Access::ReadWrite);
    assert_eq!(second.buffer_bindings[0].slot, 2);
    assert_eq!(second.buffer_bindings[0].access, Access::ReadWrite);
    let row_buffer = plan
        .buffers()
        .iter()
        .find(|resource| resource.id == first.buffer_bindings[0].buffer)
        .unwrap();
    let envelope_buffer = plan
        .buffers()
        .iter()
        .find(|resource| resource.id == second.buffer_bindings[0].buffer)
        .unwrap();
    assert_eq!(
        first.buffer_bindings[0].buffer,
        second.buffer_bindings[0].buffer
    );
    assert_eq!(row_buffer.desc.size, 17 * 3 * 8);
    assert_eq!(envelope_buffer.desc.size, 17 * 3 * 8);
    assert_eq!(plan.textures().len(), 3);
    assert_eq!(plan.passes().len(), 2);
    assert!(matches!(plan.passes()[0], Pass::MixedCompute(_)));
    assert!(matches!(plan.passes()[1], Pass::MixedCompute(_)));

    let mut over_previous_threshold_graph = RenderGraph::new();
    let over_previous_threshold_input = over_previous_threshold_graph
        .import_texture(TextureDesc::rgba8_2d(2049, 1, TextureUsage::SAMPLED))
        .unwrap();
    let over_previous_threshold_output = add_object_distance_to_graph(
        &mut over_previous_threshold_graph,
        over_previous_threshold_input,
    )
    .unwrap();
    let over_previous_threshold_plan = over_previous_threshold_graph.finish().unwrap();
    assert_eq!(over_previous_threshold_plan.passes().len(), 2);
    let Pass::MixedCompute(rows) = &over_previous_threshold_plan.passes()[0] else {
        panic!("2049x1 distance transform must use the exact linear row pass")
    };
    let Pass::MixedCompute(columns) = &over_previous_threshold_plan.passes()[1] else {
        panic!("2049x1 distance transform must use the exact linear column pass")
    };
    assert_eq!(
        rows.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_rows")
    );
    assert_eq!(
        columns.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_columns")
    );
    assert_eq!(rows.reads, [over_previous_threshold_input]);
    assert_eq!(rows.writes.len(), 1);
    assert_eq!(columns.reads, rows.writes);
    assert_eq!(columns.writes, [over_previous_threshold_output]);
    assert_eq!(rows.workgroups, [1, 1, 1]);
    assert_eq!(columns.workgroups, [257, 1, 1]);
    assert_eq!(
        rows.parameters,
        [2049_u32, 1, 0, 1].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        columns.parameters,
        [2049_u32, 1, 0, 2049].map(u32::to_le_bytes).concat()
    );

    let mut full_hd_graph = RenderGraph::new();
    let full_hd_input = full_hd_graph
        .import_texture(TextureDesc::rgba8_2d(3840, 2160, TextureUsage::SAMPLED))
        .unwrap();
    let full_hd_output = add_object_distance_to_graph(&mut full_hd_graph, full_hd_input).unwrap();
    let full_hd_plan = full_hd_graph.finish().unwrap();
    assert_eq!(full_hd_plan.passes().len(), 2);
    let Pass::MixedCompute(rows) = &full_hd_plan.passes()[0] else {
        panic!("3840x2160 distance transform must use the exact linear row pass")
    };
    let Pass::MixedCompute(columns) = &full_hd_plan.passes()[1] else {
        panic!("3840x2160 distance transform must use the exact linear column pass")
    };
    assert_eq!(
        rows.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_rows")
    );
    assert_eq!(
        columns.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_columns")
    );
    assert_eq!(rows.reads, [full_hd_input]);
    assert_eq!(rows.writes.len(), 1);
    assert_eq!(columns.reads, rows.writes);
    assert_eq!(columns.writes, [full_hd_output]);
    assert_eq!(rows.workgroups, [1, 2160, 1]);
    assert_eq!(columns.workgroups, [480, 1, 1]);
    assert_eq!(
        rows.parameters,
        [3840_u32, 2160, 0, 2160].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        columns.parameters,
        [3840_u32, 2160, 0, 3840].map(u32::to_le_bytes).concat()
    );

    let row_buffer = full_hd_plan
        .buffers()
        .iter()
        .find(|resource| resource.id == rows.buffer_bindings[0].buffer)
        .unwrap();
    let envelope_buffer = full_hd_plan
        .buffers()
        .iter()
        .find(|resource| resource.id == columns.buffer_bindings[0].buffer)
        .unwrap();
    let guaranteed_storage_binding_limit = 128 * 1024 * 1024;
    assert_eq!(
        rows.buffer_bindings[0].buffer,
        columns.buffer_bindings[0].buffer
    );
    assert_eq!(row_buffer.desc.size, 3840_u64 * 2160 * 8);
    assert_eq!(envelope_buffer.desc.size, 3840_u64 * 2160 * 8);
    assert!(row_buffer.desc.size <= guaranteed_storage_binding_limit);
    assert!(envelope_buffer.desc.size <= guaranteed_storage_binding_limit);
    assert_eq!(full_hd_plan.textures().len(), 3);
    assert!(matches!(full_hd_plan.passes()[0], Pass::MixedCompute(_)));
    assert!(matches!(full_hd_plan.passes()[1], Pass::MixedCompute(_)));

    let mut over_binding_limit_graph = RenderGraph::new();
    let over_binding_limit_input = over_binding_limit_graph
        .import_texture(TextureDesc::rgba8_2d(4096, 4097, TextureUsage::SAMPLED))
        .unwrap();
    let over_binding_limit_output =
        add_object_distance_to_graph(&mut over_binding_limit_graph, over_binding_limit_input)
            .unwrap();
    let over_binding_limit_plan = over_binding_limit_graph.finish().unwrap();
    let [
        Pass::MixedCompute(rows),
        Pass::MixedCompute(columns_first),
        Pass::MixedCompute(columns_last),
    ] = over_binding_limit_plan.passes()
    else {
        panic!("4096x4097 must use exact chunked separable distance passes")
    };
    assert_eq!(
        rows.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_linear_rows")
    );
    assert_eq!(rows.reads, [over_binding_limit_input]);
    assert_eq!(rows.writes.len(), 1);
    assert_eq!(
        rows.parameters,
        [4096_u32, 4097, 0, 4097].map(u32::to_le_bytes).concat()
    );
    for columns in [columns_first, columns_last] {
        assert_eq!(
            columns.shader,
            motionforge::graph::ShaderId::new("motionforge.object_distance_linear_columns")
        );
        assert_eq!(columns.reads, rows.writes);
        assert_eq!(columns.writes, [over_binding_limit_output]);
        assert_eq!(
            columns.buffer_bindings[0].buffer,
            rows.buffer_bindings[0].buffer
        );
    }
    assert_eq!(
        columns_first.parameters,
        [4096_u32, 4097, 0, 4095].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        columns_last.parameters,
        [4096_u32, 4097, 4095, 1].map(u32::to_le_bytes).concat()
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn object_distance_gpu_preserves_all_channels_for_edge_and_partial_extents() {
    use motionforge::algorithms::add_object_distance_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };

    let fixtures = [
        (1, 1, vec![0_u8, 17, 33, 255]),
        (1, 1, vec![255_u8, 17, 33, 255]),
        (13, 9, distance_fixture(13, 9, |_, _| true)),
        (13, 9, distance_fixture(13, 9, |_, _| false)),
        (5, 1, distance_fixture(5, 1, |x, _| x == 0 || x == 4)),
        (1, 17, distance_fixture(1, 17, |_, y| y == 0 || y == 16)),
        (17, 3, distance_fixture(17, 3, |x, y| (x, y) == (8, 1))),
        (31, 7, distance_fixture(31, 7, |x, y| (x + 2 * y) % 13 == 0)),
        (32, 9, distance_fixture(32, 9, |x, y| (x, y) == (16, 4))),
        (
            33,
            11,
            distance_fixture(33, 11, |x, y| (x * 7 + y * 11) % 17 < 3),
        ),
        (
            2048,
            1,
            distance_fixture(2048, 1, |x, _| x == 0 || x == 2047),
        ),
        (
            2049,
            1,
            distance_fixture(2049, 1, |x, _| x == 0 || x == 2048),
        ),
    ];

    for (width, height, pixels) in fixtures {
        let mut graph = RenderGraph::new();
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let distance = add_object_distance_to_graph(&mut graph, input).unwrap();
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "distance",
            OutputResource::Texture(distance),
        )])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(session) => session,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required: {error}");
                }
                eprintln!("skipping Object Marker distance GPU contract: {error}");
                return;
            }
        };
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_outputs(frame, pixels.clone()).unwrap();
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        let GraphOutputValue::Texture { pixels: actual, .. } = &batch.outputs[0].value else {
            panic!("expected distance texture readback");
        };
        assert_eq!(actual.len(), (width * height * 16) as usize);
        let background = (0..pixels.len())
            .step_by(4)
            .filter_map(|offset| (pixels[offset] < 128).then_some((offset / 4) as u32))
            .collect::<Vec<_>>();
        for index in 0..(width * height) as usize {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let expected_distance = background
                .iter()
                .map(|site| {
                    let dx = x as i64 - (*site % width) as i64;
                    let dy = y as i64 - (*site / width) as i64;
                    (dx * dx + dy * dy) as f32
                })
                .min_by(f32::total_cmp)
                .map(f32::sqrt)
                .unwrap_or(f32::INFINITY);
            let channel = |component: usize| {
                let offset = index * 16 + component * 4;
                f32::from_ne_bytes(actual[offset..offset + 4].try_into().unwrap())
            };
            let actual_distance = channel(0);
            let distance_tolerance = 2.0 * f32::EPSILON * expected_distance.abs().max(1.0);
            assert!(
                (actual_distance == expected_distance)
                    || (actual_distance - expected_distance).abs() <= distance_tolerance,
                "distance mismatch at ({x},{y}) in {width}x{height}: {actual_distance} != {expected_distance}"
            );
            assert_eq!(channel(1), 0.0, "green channel at ({x},{y})");
            assert_eq!(channel(2), 0.0, "blue channel at ({x},{y})");
            assert_eq!(
                channel(3),
                if pixels[index * 4] >= 128 { 1.0 } else { 0.0 },
                "foreground alpha at ({x},{y})"
            );
        }
    }
}

fn distance_fixture(width: u32, height: u32, is_background: impl Fn(u32, u32) -> bool) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let value = if is_background(x, y) { 127 } else { 128 };
            pixels.extend_from_slice(&[value, 17, 33, 255]);
        }
    }
    pixels
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_report_convergence_without_host_intermediate_steps() {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};
    let width = 5;
    let height = 1;
    for (iterations, converged) in [(1, false), (5, true)] {
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        let pixels = [
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
        ]
        .concat();
        graph.add_upload(input, pixels.clone()).unwrap();
        let output = add_object_components_to_graph(&mut graph, input, iterations).unwrap();
        let mut session =
            match GraphSession::new_buffer_output(graph, input, output, BufferRange::new(0, 24), 1)
            {
                Ok(s) => s,
                Err(error) => {
                    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                        panic!("GPU required: {error}");
                    }
                    eprintln!("skipping GPU components: {error}");
                    return;
                }
            };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_buffer(frame, pixels).unwrap();
        let values = loop {
            if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
                break result.into_u32s().unwrap();
            }
            std::thread::yield_now();
        };
        assert_eq!(
            values[5] == 0,
            converged,
            "incorrect convergence for {iterations} iterations: {values:?}"
        );
        if converged {
            assert_eq!(&values[..5], [1, 1, 1, 1, 1]);
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_marker_fallback_preserves_components_without_peaks() {
    use motionforge::algorithms::{
        add_object_components_to_graph, add_object_marker_fallback_to_graph,
    };
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let mask_desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mask = graph.import_texture(mask_desc).unwrap();
    let pixels = [
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
    ]
    .concat();
    graph.add_upload(mask, pixels.clone()).unwrap();
    let peak = graph.import_texture(mask_desc).unwrap();
    graph
        .add_upload(
            peak,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
            ]
            .concat(),
        )
        .unwrap();
    let dist = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let values = [2.0_f32, 1.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(|v| [v, 0.0, 0.0, 1.0])
        .flat_map(f32::to_ne_bytes)
        .collect();
    graph.add_upload(dist, values).unwrap();
    let labels = add_object_components_to_graph(&mut graph, mask, 5).unwrap();
    let output = add_object_marker_fallback_to_graph(&mut graph, dist, peak, labels).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("peaks", OutputResource::Texture(output)),
        OutputBinding::new("labels", OutputResource::Buffer(labels)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, mask, outputs, 1) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping marker fallback: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: mask_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
        panic!("expected peak texture")
    };
    assert_eq!(
        *pixels,
        [
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255]
        ]
        .concat()
    );
    let GraphOutputValue::Buffer(labels) = &batch.outputs[1].value else {
        panic!("expected component buffer")
    };
    assert_eq!(labels.as_bytes()[20..24], 0_u32.to_ne_bytes());
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_reports_boundary_and_convergence() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(5);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, markers, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        [2, 2, u32::MAX, 6, 6, 0],
        "watershed ownership, boundary or convergence mismatch"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_separates_even_width_objects() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 6;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(6);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, markers, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 28),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        [2, 2, 2, u32::MAX, 7, 7, 0],
        "watershed ownership, boundary or convergence mismatch"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_propagates_unconverged_component_status() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(5);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let components = add_object_components_to_graph(&mut graph, foreground, 1).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values[5], 2,
        "unconverged foreground components must not appear successful"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_preserves_outer_foreground_extent() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 3;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(15);
    for index in [6, 7, 8] {
        pixels[index * 4..index * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker = graph.import_texture(desc).unwrap();
    let mut marker_pixels = [0, 0, 0, 255].repeat(15);
    marker_pixels[28..32].copy_from_slice(&[255, 255, 255, 255]);
    graph.add_upload(marker, marker_pixels).unwrap();
    let components = add_object_components_to_graph(&mut graph, foreground, 5).unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 64),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed extent: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let labels = loop {
        if let Some((_, v)) = session.poll_buffer_completed().unwrap() {
            break v.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        &labels[6..9],
        &[9, 9, 9],
        "foreground extent should remain assigned"
    );
    assert_eq!(labels[15], 0);
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_autosplit_pipeline_separates_touching_disks() {
    use motionforge::algorithms::{
        BinaryMorphologyConfig, GaussianBlur, MorphologyRadius, MorphologyTransform,
        add_object_components_to_graph, add_object_distance_to_graph,
        add_object_marker_fallback_to_graph, add_object_peaks_to_graph,
        add_object_watershed_to_graph,
    };
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 17;
    let height = 11;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = (x as i32 - 5).pow(2) + (y as i32 - 5).pow(2) <= 16
                || (x as i32 - 11).pow(2) + (y as i32 - 5).pow(2) <= 16;
            if inside {
                let index = ((y * width + x) * 4) as usize;
                pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let opened = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let distance = add_object_distance_to_graph(&mut graph, opened).unwrap();
    let peaks = add_object_peaks_to_graph(&mut graph, distance, 2).unwrap();
    let smooth = GaussianBlur::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, distance)
        .unwrap();
    let components = add_object_components_to_graph(&mut graph, opened, 32).unwrap();
    let safe_peaks =
        add_object_marker_fallback_to_graph(&mut graph, smooth, peaks, components).unwrap();
    let markers = add_object_components_to_graph(&mut graph, safe_peaks, 32).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, opened, markers, components, 32).unwrap();
    let bytes = u64::from(width * height + 1) * 4;
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, bytes),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU autosplit: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let labels = loop {
        if let Some((_, v)) = session.poll_buffer_completed().unwrap() {
            break v.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        labels[(width * height) as usize],
        0,
        "autosplit failed to converge"
    );
    let left = labels[(5 * width + 5) as usize];
    let right = labels[(5 * width + 11) as usize];
    assert!(
        left > 1 && left != u32::MAX && right > 1 && right != u32::MAX && left != right,
        "disk centers need distinct labels: left={left}, right={right}"
    );
    assert!(
        labels.contains(&u32::MAX),
        "split must expose watershed boundary"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_hole_fill_preserves_external_background_and_reports_budget() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    for (iterations, converged) in [(1, false), (10, true)] {
        let width = 5;
        let height = 5;
        let mut pixels = [0, 0, 0, 255].repeat(25);
        for y in 1..4 {
            for x in 1..4 {
                if (x, y) != (2, 2) {
                    let index = (y * 5 + x) * 4;
                    pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let (image, status) =
            add_object_fill_holes_to_graph(&mut graph, input, iterations).unwrap();
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(image)),
            OutputBinding::new("status", OutputResource::Buffer(status)),
        ])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(s) => s,
            Err(e) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required: {e}");
                }
                eprintln!("skipping GPU hole fill: {e}");
                return;
            }
        };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_outputs(frame, pixels).unwrap();
        let batch = loop {
            if let Some(b) = session.poll_outputs_completed().unwrap() {
                break b;
            }
            std::thread::yield_now();
        };
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("expected image")
        };
        let GraphOutputValue::Buffer(status) = &batch.outputs[1].value else {
            panic!("expected status")
        };
        let labels = status.as_bytes();
        let code = u32::from_ne_bytes(labels[100..104].try_into().unwrap());
        assert_eq!(
            code == 0,
            converged,
            "unexpected convergence status: {code}"
        );
        if converged {
            assert_eq!(&pixels[48..52], &[255, 255, 255, 255]);
            assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
        } else {
            assert!(
                pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| *p == [0, 0, 0, 255]),
                "incomplete result must be visibly invalid"
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_hole_fill_uses_four_connected_background() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    for (iterations, converged) in [(10, true)] {
        let width = 5;
        let height = 5;
        let mut pixels = [255, 255, 255, 255].repeat(25);
        pixels[0..4].copy_from_slice(&[0, 0, 0, 255]);
        pixels[24..28].copy_from_slice(&[0, 0, 0, 255]);
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let (image, status) =
            add_object_fill_holes_to_graph(&mut graph, input, iterations).unwrap();
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(image)),
            OutputBinding::new("status", OutputResource::Buffer(status)),
        ])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(s) => s,
            Err(e) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required: {e}");
                }
                eprintln!("skipping GPU hole fill: {e}");
                return;
            }
        };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_outputs(frame, pixels).unwrap();
        let batch = loop {
            if let Some(b) = session.poll_outputs_completed().unwrap() {
                break b;
            }
            std::thread::yield_now();
        };
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("expected image")
        };
        let GraphOutputValue::Buffer(status) = &batch.outputs[1].value else {
            panic!("expected status")
        };
        let labels = status.as_bytes();
        let code = u32::from_ne_bytes(labels[100..104].try_into().unwrap());
        assert_eq!(
            code == 0,
            converged,
            "unexpected convergence status: {code}"
        );
        if converged {
            assert_eq!(&pixels[24..28], &[255, 255, 255, 255]);
            assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
        } else {
            assert!(
                pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| *p == [0, 0, 0, 255]),
                "incomplete result must be visibly invalid"
            );
        }
    }
}

#[test]
fn gpu_object_components_rejects_unbounded_graph_budget() {
    use motionforge::algorithms::add_object_components_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    assert!(
        add_object_components_to_graph(&mut graph, input, 4097).is_err(),
        "unbounded iteration budgets must be rejected"
    );
}

#[test]
fn gpu_hole_fill_invalid_budget_does_not_partially_modify_graph() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    assert!(add_object_fill_holes_to_graph(&mut graph, input, 4097).is_err());
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "rejected graph operation must not leave a partial invert pass"
    );
}

#[test]
fn gpu_object_boundary_declares_graph_resource_contract() {
    use motionforge::algorithms::add_object_boundary_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_boundary_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.object_boundary")
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_contours_trace_rectangle() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(16);
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU contours: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, r)) = session.poll_buffer_completed().unwrap() {
            break r.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 32);
    assert_eq!(rings[0].label, None);
    for corner in [(0, 0), (4, 0), (4, 4), (0, 4)] {
        assert!(rings[0].vertices.iter().any(|p| (p.x, p.y) == corner));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_contours_preserve_hole_and_nested_island_cycles() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(11, 11, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(121);
    for y in 1..10 {
        for x in 1..10 {
            if x == 1 || x == 9 || y == 1 || y == 9 {
                let i = (y * 11 + x) * 4;
                pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    for y in 4..7 {
        for x in 4..7 {
            let i = (y * 11 + x) * 4;
            pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU contours: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, r)) = session.poll_buffer_completed().unwrap() {
            break r.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 3, "outer ring, hole ring, and nested island");
    let mut areas: Vec<_> = rings.iter().map(|ring| ring.signed_area2).collect();
    areas.sort_unstable();
    assert_eq!(areas, [-98, 18, 162]);
    assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
}

#[test]
fn gpu_contours_plan_extents_above_the_previous_portable_pixel_ceiling() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(2048, 1366, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input)
        .expect("graph construction must not impose a device-independent contour pixel cap");
    assert_eq!(contours.width, 2048);
    assert_eq!(contours.height, 1366);
    assert_eq!(contours.byte_len, 2_797_568_u64 * 32);

    let plan = graph.finish().unwrap();
    assert!(
        plan.passes().iter().any(|pass| matches!(
            pass,
            motionforge::graph::Pass::BufferCompute(compute)
                if compute.shader == motionforge::graph::ShaderId::new("motionforge.object_cell_edges.cycle_jump")
        )),
        "the above-ceiling contour plan must retain its GPU cycle-ranking stage"
    );
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.desc.size == contours.byte_len)
    );
    assert!(
        plan.buffers()
            .iter()
            .all(|buffer| buffer.desc.size <= contours.byte_len)
    );
}

#[test]
fn gpu_contours_plan_extents_above_the_legacy_30_bit_successor_limit() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(268_435_456, 1, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input)
        .expect("full-width successor storage must remove the packed 30-bit limit");
    assert_eq!(contours.byte_len, 268_435_456_u64 * 32);
    let plan = graph.finish().unwrap();
    assert!(!plan.passes().is_empty(), "the large plan must be declared");
    assert_eq!(
        plan.buffers().len(),
        7,
        "five SoA work arrays, counts, and output"
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .filter(|buffer| buffer.desc.size == 4_294_967_296)
            .count(),
        6,
        "four successor/cycle generations, rank scratch, and cycle counts use one u32 per edge"
    );
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.desc.size == 8_589_934_592)
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::graph::Pass::BufferCompute(compute)
            if compute.shader == motionforge::graph::ShaderId::new("motionforge.object_cell_edges.rank_jump")
                && compute.bindings.len() == 4
    )));
}

#[test]
fn gpu_contours_plan_extents_above_the_previous_rank_marker_limit() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(536_870_913, 1, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input)
        .expect("full-width rank values must no longer be restricted to 31 bits");
    assert_eq!(contours.byte_len, 536_870_913_u64 * 32);
    let plan = graph.finish().unwrap();
    assert_eq!(plan.buffers().len(), 7);
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.desc.size == contours.byte_len)
    );
}

#[test]
fn gpu_contours_accept_exact_u32_edge_and_area_representation_limit() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::graph::Pass;

    let width = 0x3fff_ffff_u32;
    let edge_count = width * 4;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, 1, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input)
        .expect("maximum sentinel-safe full-u32 rank domain must compile");
    assert_eq!(edge_count, 0xffff_fffc);
    assert_eq!(contours.byte_len, u64::from(width) * 32);

    let plan = graph.finish().unwrap();
    let compact = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.object_cell_edges.compact" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("maximum contour plan includes the output compaction shader");
    assert_eq!(compact.workgroups, [edge_count.div_ceil(256), 1, 1]);
    assert_eq!(
        compact.parameters,
        [width, 1, edge_count, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.desc.size == contours.byte_len)
    );
}

#[test]
fn gpu_contour_4k_plan_exposes_adapter_dispatch_limit_before_execution() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::graph::Pass;

    let width = 3840;
    let height = 2160;
    let edge_count = width * height * 4;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    add_object_contour_edges_to_graph(&mut graph, input).unwrap();

    let plan = graph.finish().unwrap();
    let link = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.label == "link object cell edges" => Some(pass),
            _ => None,
        })
        .expect("4K contour plan includes the linear edge-link dispatch");

    assert_eq!(edge_count.div_ceil(256), 129_600);
    assert_eq!(link.workgroups, [129_600, 1, 1]);
}

#[test]
fn gpu_contour_4k_adapter_preflight_rejects_before_resource_allocation() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::graph::RenderGraph;
    use motionforge::prelude::{TextureDesc, TextureUsage};

    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping 4K contour capability test: {error}");
            return;
        }
    };
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(3840, 2160, TextureUsage::SAMPLED))
        .unwrap();
    add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    let error = backend
        .preflight_plan_capabilities(&plan)
        .expect_err("4K contour dispatch exceeds this adapter's workgroup axis limit");
    assert!(matches!(
        error,
        motionforge::WgpuBackendError::WorkgroupsTooLarge {
            axis: 0,
            requested: 129_600,
            ..
        }
    ));
}

#[test]
fn gpu_contours_reject_extents_beyond_u32_edge_identity_transactionally() {
    use motionforge::algorithms::{ObjectThresholdError, add_object_contour_edges_to_graph};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(0x4000_0000, 1, TextureUsage::SAMPLED))
        .unwrap();
    assert!(matches!(
        add_object_contour_edges_to_graph(&mut graph, input),
        Err(ObjectThresholdError::ContourIndexLimit {
            pixels: 0x4000_0000,
            maximum_pixels: 0x3fff_ffff,
        })
    ));
    let plan = graph.finish().unwrap();
    assert!(
        plan.passes().is_empty(),
        "overflow must fail before scheduling"
    );
    assert!(
        plan.buffers().is_empty(),
        "overflow must fail before allocation planning"
    );
}

#[test]
fn gpu_contours_pack_internal_edges_and_size_the_wire_output() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1024, 1, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert_eq!(contours.byte_len, 1024 * 32);

    let plan = graph.finish().unwrap();
    assert!(plan.buffers().iter().all(|buffer| buffer.desc.size > 0));
    assert_eq!(
        plan.buffers()
            .iter()
            .filter(|buffer| buffer.desc.size == 1024 * 16)
            .count(),
        6,
        "direct-index successor/cycle/rank scratch and cycle counts use one word per edge"
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .map(|buffer| buffer.desc.size)
            .sum::<u64>(),
        1024 * 128,
        "the SoA plan accounts for 128 logical buffer bytes per input pixel"
    );
    for (name, expected) in [
        ("motionforge.object_cell_edges.emit", 2),
        ("motionforge.object_cell_edges.link", 2),
        ("motionforge.object_cell_edges.cycle_jump", 4),
        ("motionforge.object_cell_edges.accumulate_counts", 3),
        ("motionforge.object_cell_edges.rank_init", 4),
        ("motionforge.object_cell_edges.rank_jump", 4),
        ("motionforge.object_cell_edges.rank_normalize", 5),
        ("motionforge.object_cell_edges.compact", 5),
    ] {
        let bindings = plan
            .passes()
            .iter()
            .find_map(|pass| match pass {
                motionforge::graph::Pass::BufferCompute(compute)
                    if compute.shader == motionforge::graph::ShaderId::new(name) =>
                {
                    Some(compute.bindings.len())
                }
                motionforge::graph::Pass::MixedCompute(compute)
                    if compute.shader == motionforge::graph::ShaderId::new(name) =>
                {
                    Some(compute.buffer_bindings.len())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing contour stage {name}"));
        assert_eq!(bindings, expected, "storage bindings for {name}");
    }
}

#[test]
fn gpu_contours_accept_a_640_by_360_showcase_extent() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    use std::time::Instant;
    let (width, height) = (640_u32, 360_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 10..height - 10 {
        for x in 10..width - 10 {
            let index = ((y * width + x) * 4) as usize;
            pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert!(output.byte_len < 128 * 1024 * 1024);
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU 640x360 contour: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let start = Instant::now();
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let elapsed = start.elapsed();
    let active: Vec<_> = words
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|r| r[0] != u32::MAX && r[0] != u32::MAX - 2 && r[0] != u32::MAX - 1)
        .collect();
    assert_eq!(
        active.len(),
        4,
        "collinear boundary edges are compacted on GPU"
    );
    let cycle = 4 * (10 * width + 10);
    assert!(active.iter().all(|record| record[0] == cycle));
    let mut ranks: Vec<_> = active.iter().map(|record| record[1]).collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [0, 620, 960, 1580]);
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 2 * 620 * 340);
    eprintln!(
        "GPU cell-edge 640x360 elapsed_ms={:.3} bytes={}",
        elapsed.as_secs_f64() * 1000.0,
        output.byte_len
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_contours_accept_1920_by_1080_rectangle_with_bounded_edge_buffer() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    use std::time::Instant;
    let (width, height) = (1920_u32, 1080_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 10..height - 10 {
        for x in 10..width - 10 {
            let index = ((y * width + x) * 4) as usize;
            pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert!(output.byte_len < 128 * 1024 * 1024);
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU 1920x1080 contour: {error}");
            return;
        }
    };
    let start = Instant::now();
    session
        .submit_buffer(
            FrameDesc {
                image: desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let elapsed = start.elapsed();
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 2 * 1900 * 1060);
    eprintln!(
        "GPU cell-edge 1920x1080 elapsed_ms={:.3} bytes={}",
        elapsed.as_secs_f64() * 1000.0,
        output.byte_len
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_cycles_are_ordered_and_resolve_diagonal_saddles() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(4);
    for index in [0, 3] {
        pixels[index * 4..index * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU cell-edge cycles: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        words.len(),
        32,
        "two u32 fields per edge slot; declared byte range is {}",
        output.byte_len
    );
    let records = words.as_chunks::<2>().0;
    let first: Vec<_> = records[..4]
        .iter()
        .filter(|record| {
            record[0] != u32::MAX && record[0] != u32::MAX - 2 && record[0] != u32::MAX - 1
        })
        .collect();
    let second: Vec<_> = records[12..16]
        .iter()
        .filter(|record| {
            record[0] != u32::MAX && record[0] != u32::MAX - 2 && record[0] != u32::MAX - 1
        })
        .collect();
    assert_eq!(
        first.len(),
        4,
        "first diagonal pixel has four exposed sides"
    );
    assert_eq!(
        second.len(),
        4,
        "second diagonal pixel has four exposed sides"
    );
    assert!(first.iter().all(|record| record[0] == first[0][0]));
    assert!(second.iter().all(|record| record[0] == second[0][0]));
    assert_ne!(first[0][0], second[0][0], "saddles form separate cycles");
    for cycle in [first, second] {
        let mut ranks: Vec<_> = cycle.iter().map(|record| record[1]).collect();
        ranks.sort_unstable();
        assert_eq!(ranks, [0, 1, 2, 3], "cycle order is GPU assigned");
    }
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 2);
    assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
    assert!(rings.iter().all(|ring| ring.signed_area2 == 2));
}

#[test]
fn gpu_label_contours_reject_mismatched_label_buffers_without_partial_graph() {
    use motionforge::algorithms::{ObjectThresholdError, add_object_label_contour_edges_to_graph};
    use motionforge::{BufferDesc, BufferUsage};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(3, 2, TextureUsage::SAMPLED))
        .unwrap();
    let labels = graph
        .create_buffer(BufferDesc::new(4, BufferUsage::STORAGE))
        .unwrap();
    assert!(matches!(
        add_object_label_contour_edges_to_graph(&mut graph, input, labels),
        Err(ObjectThresholdError::InvalidRange)
    ));
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "invalid label buffer must be rejected before graph mutation"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_autosplit_produces_ordered_polygons_without_host_staging() {
    use motionforge::algorithms::{
        BinaryMorphologyConfig, GaussianBlur, MorphologyRadius, MorphologyTransform,
        add_object_components_to_graph, add_object_distance_to_graph,
        add_object_label_contour_edges_to_graph, add_object_marker_fallback_to_graph,
        add_object_peaks_to_graph, add_object_watershed_to_graph,
    };
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphOutputs,
        GraphSession, OutputBinding, OutputResource, Timestamp,
    };
    let width = 17;
    let height = 11;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = (x as i32 - 5).pow(2) + (y as i32 - 5).pow(2) <= 16
                || (x as i32 - 11).pow(2) + (y as i32 - 5).pow(2) <= 16;
            if inside {
                let index = ((y * width + x) * 4) as usize;
                pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let opened = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let distance = add_object_distance_to_graph(&mut graph, opened).unwrap();
    let peaks = add_object_peaks_to_graph(&mut graph, distance, 2).unwrap();
    let smooth = GaussianBlur::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, distance)
        .unwrap();
    let components = add_object_components_to_graph(&mut graph, opened, 32).unwrap();
    let safe_peaks =
        add_object_marker_fallback_to_graph(&mut graph, smooth, peaks, components).unwrap();
    let markers = add_object_components_to_graph(&mut graph, safe_peaks, 32).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, opened, markers, components, 32).unwrap();
    let contours = add_object_label_contour_edges_to_graph(&mut graph, opened, output).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(motionforge::BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(output)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU autosplit: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edge_readback) = outputs.next().unwrap().value else {
        panic!("expected contour edge output");
    };
    let GraphOutputValue::Buffer(label_readback) = outputs.next().unwrap().value else {
        panic!("expected watershed label output");
    };
    let edges = edge_readback.into_u32s().unwrap();
    let labels = label_readback.into_u32s().unwrap();
    let rings = contours.decode(&edges, Some(&labels)).unwrap();
    assert_eq!(rings.len(), 2, "expected two GPU per-label cycles");
    let mut ring_labels: Vec<_> = rings.iter().map(|ring| ring.label.unwrap()).collect();
    ring_labels.sort_unstable();
    ring_labels.dedup();
    assert_eq!(
        ring_labels.len(),
        2,
        "each object gets a separate label ring"
    );
    assert!(rings.iter().all(|ring| ring.vertices.len() >= 4));
    assert!(rings.iter().all(|ring| ring.signed_area2 > 0));
}
