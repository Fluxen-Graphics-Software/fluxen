use motionforge::graph::{
    ObjectMarkerCleanupShape, ObjectMarkerComponentSolver, ObjectMarkerConfig,
    ObjectMarkerMaskSource, ObjectMarkerNode, RenderGraph,
};
use motionforge::prelude::{TextureDesc, TextureUsage};

#[test]
fn object_marker_node_declares_named_gpu_outputs_and_rejects_invalid_budget_without_mutation() {
    assert_eq!(ObjectMarkerConfig::default().threshold, 128);
    assert_eq!(ObjectMarkerConfig::default().cleanup_radius, 1);
    assert_eq!(ObjectMarkerConfig::default().peak_radius, 2);
    assert_eq!(
        ObjectMarkerConfig::default().mask_source,
        ObjectMarkerMaskSource::Luminance
    );
    assert_eq!(
        ObjectMarkerConfig::default().cleanup_shape,
        ObjectMarkerCleanupShape::Ellipse
    );
    assert_eq!(
        ObjectMarkerConfig::default().component_solver,
        ObjectMarkerComponentSolver::Synchronous
    );
    assert_eq!(
        ObjectMarkerConfig::default().component_iteration_budget,
        256
    );
    assert_eq!(
        ObjectMarkerConfig::default().watershed_iteration_budget,
        256
    );
    assert!(ObjectMarkerConfig::default().include_contours);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let error = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_iteration_budget: 0,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::graph::ObjectMarkerError::InvalidSetting { .. }
    ));
    let error = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                watershed_iteration_budget: 0,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::graph::ObjectMarkerError::InvalidSetting { .. }
    ));
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                peak_radius: 3,
                component_iteration_budget: 3,
                watershed_iteration_budget: 7,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    assert_eq!(
        graph.buffer_desc(output.labels_and_status).unwrap().size,
        (17 * 9 + 1) * 4
    );
    let contours = output.contours.unwrap();
    assert_eq!(contours.label_buffer, Some(output.labels_and_status));
    assert_eq!(contours.width, 17);
    assert_eq!(contours.height, 9);
    assert_eq!(contours.byte_len, 17 * 9 * 4 * 8);

    let plan = graph.finish().unwrap();
    let compute_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let buffer_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::BufferCompute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let mixed_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::MixedCompute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let compute = |shader: &str| {
        compute_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing compute shader {shader}"))
    };
    let buffer = |shader: &str| {
        buffer_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing buffer shader {shader}"))
    };
    let mixed = |shader: &str| {
        mixed_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing mixed shader {shader}"))
    };

    let opening: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.morphology")
        .collect();
    assert_eq!(opening.len(), 2);
    assert_eq!(opening[0].reads, [input]);
    assert_eq!(opening[1].reads, opening[0].writes);
    assert_eq!(opening[0].writes, opening[1].reads);
    assert_eq!(opening[0].workgroups, [2, 1, 1]);
    assert_eq!(&opening[0].parameters[8..12], &1_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[16..20], &1_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[20..24], &0_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[40..44], &1_u32.to_ne_bytes());
    assert_eq!(&opening[1].parameters[16..20], &0_u32.to_ne_bytes());

    let mut configurable_graph = RenderGraph::new();
    let configurable_input = configurable_graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    configurable_graph
        .attach(ObjectMarkerNode::with_config(
            configurable_input,
            ObjectMarkerConfig {
                mask_source: ObjectMarkerMaskSource::RedChannel,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                component_solver: ObjectMarkerComponentSolver::PointerJumping,
                component_iteration_budget: 3,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let configurable_plan = configurable_graph.finish().unwrap();
    let configurable_opening = configurable_plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::Compute(pass)
                if pass.shader.as_str() == "motionforge.morphology" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(configurable_opening.len(), 2);
    assert_eq!(
        &configurable_opening[0].parameters[20..24],
        &1_u32.to_ne_bytes()
    );
    assert_eq!(
        &configurable_opening[0].parameters[40..44],
        &0_u32.to_ne_bytes()
    );
    let pointer_jump_rounds = configurable_plan
        .passes()
        .iter()
        .filter(|pass| match pass {
            motionforge::graph::Pass::BufferCompute(pass) => {
                pass.shader.as_str() == "motionforge.object_components_pointer_jump"
            }
            _ => false,
        })
        .count();
    assert_eq!(
        pointer_jump_rounds, 6,
        "two component operations × 3 rounds"
    );

    let distance_rows = mixed("motionforge.object_distance_linear_rows");
    let distance_columns = mixed("motionforge.object_distance_linear_columns");
    assert_eq!(distance_rows.reads, opening[1].writes);
    assert_eq!(distance_columns.reads, distance_rows.writes);
    assert_eq!(distance_rows.workgroups, [1, 9, 1]);
    assert_eq!(distance_columns.workgroups, [3, 1, 1]);

    let gaussian_horizontal: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.gaussian.horizontal")
        .collect();
    let gaussian_vertical: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.gaussian.vertical")
        .collect();
    assert_eq!(gaussian_horizontal.len(), 1);
    assert_eq!(gaussian_vertical.len(), 1);
    assert_eq!(gaussian_horizontal[0].reads, distance_columns.writes);
    assert_eq!(gaussian_vertical[0].reads, gaussian_horizontal[0].writes);
    let smoothed_distance = gaussian_vertical[0].writes[0];

    let peaks = compute("motionforge.object_distance_peaks");
    assert_eq!(peaks.reads, [smoothed_distance, distance_columns.writes[0]]);
    assert_eq!(peaks.workgroups, [2, 1, 1]);
    assert_eq!(&peaks.parameters[..4], &3_u32.to_ne_bytes());

    let fallback = mixed("motionforge.object_marker_fallback");
    assert_eq!(fallback.reads, peaks.writes);
    assert_eq!(fallback.workgroups, [2, 1, 1]);
    assert_eq!(fallback.parameters, []);
    let component_initializers: Vec<_> = mixed_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.object_components_init")
        .collect();
    assert_eq!(component_initializers.len(), 2);
    assert_eq!(component_initializers[0].reads, opening[1].writes);
    assert_eq!(component_initializers[1].reads, fallback.writes);

    for shader in [
        "motionforge.object_marker_max",
        "motionforge.object_marker_argmax",
    ] {
        let pass = mixed(shader);
        assert_eq!(
            pass.reads,
            [smoothed_distance],
            "marker fallback must reuse the distance texture already blurred for peak detection"
        );
    }
    assert!(
        component_initializers
            .iter()
            .all(|pass| pass.workgroups == [2, 1, 1])
    );
    assert_eq!(
        buffer_passes
            .iter()
            .filter(|pass| pass.shader.as_str() == "motionforge.object_components_propagate")
            .count(),
        6
    );
    assert!(
        buffer_passes
            .iter()
            .filter(|pass| pass.shader.as_str() == "motionforge.object_components_propagate")
            .all(|pass| pass.workgroups == [2, 1, 1] && pass.parameters.is_empty())
    );

    let watershed_init = mixed("motionforge.object_watershed_init");
    assert_eq!(watershed_init.reads, opening[1].writes);
    assert_eq!(watershed_init.workgroups, [2, 1, 1]);
    let watershed_iterations: Vec<_> = buffer_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.object_watershed_propagate")
        .collect();
    assert_eq!(watershed_iterations.len(), 71);
    assert!(
        watershed_iterations
            .iter()
            .all(|pass| pass.workgroups == [2, 1, 1] && pass.parameters.is_empty())
    );
    let repeat_region = &plan.runtime_repeat_regions()[0];
    assert_eq!(repeat_region.rounds_per_chunk, 64);
    assert_eq!(repeat_region.chunks_per_submission, 4);
    assert_eq!(repeat_region.initial_passes.len(), 2);
    assert_eq!(repeat_region.passes.len(), 66);
    assert_eq!(repeat_region.condition_buffer, output.labels_and_status);
    assert_eq!(repeat_region.condition_offset, (17 * 9 * 4) as u64);
    assert!(repeat_region.maximum_repeats >= (17_u64 * 9).div_ceil(64));
    let watershed_check = buffer("motionforge.object_watershed_check");
    assert!(watershed_check.writes.contains(&output.labels_and_status));
    assert_eq!(watershed_check.workgroups, [2, 1, 1]);

    let contour_emit = mixed("motionforge.object_cell_edges.emit_labeled");
    assert_eq!(contour_emit.reads, opening[1].writes);
    assert_eq!(contour_emit.buffer_reads, [output.labels_and_status]);
    assert_eq!(contour_emit.workgroups, [2, 1, 1]);
    let contour_compact = mixed("motionforge.object_cell_edges.compact");
    assert_eq!(contour_compact.buffer_reads.len(), 2);
    assert_eq!(contour_compact.buffer_writes.len(), 1);
    assert_eq!(contour_compact.workgroups, [3, 1, 1]);
    assert!(
        mixed_passes.iter().all(|pass| {
            pass.shader.as_str() != "motionforge.object_cell_edges.accumulate_area"
        })
    );
    assert_eq!(output.extent.width, 17);
    assert_eq!(output.extent.height, 9);
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_mask_source_selects_luminance_or_red_channel() {
    let width = 17_u32;
    let height = 17_u32;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 3..14 {
        for x in 3..14 {
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }

    let luminance =
        match execute_gpu_object_marker(width, height, &pixels, ObjectMarkerConfig::default()) {
            Some(labels) => labels,
            None => return,
        };
    let red = match execute_gpu_object_marker(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            mask_source: ObjectMarkerMaskSource::RedChannel,
            include_contours: false,
            ..ObjectMarkerConfig::default()
        },
    ) {
        Some(labels) => labels,
        None => return,
    };
    let red_pointer_jump = match execute_gpu_object_marker(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            mask_source: ObjectMarkerMaskSource::RedChannel,
            component_solver: ObjectMarkerComponentSolver::PointerJumping,
            component_iteration_budget: 24,
            include_contours: false,
            ..ObjectMarkerConfig::default()
        },
    ) {
        Some(labels) => labels,
        None => return,
    };
    let center = (height / 2 * width + width / 2) as usize;
    assert_eq!(
        luminance[center], 1,
        "red-only pixels are background under the luminance threshold"
    );
    assert_ne!(
        red[center], 1,
        "red-channel mode must retain the red foreground block"
    );
    assert_eq!(red[red.len() - 1], 0, "red-channel fixture must converge");
    assert_eq!(
        red_pointer_jump, red,
        "pointer-jump component solver must preserve converged Object Marker labels"
    );
}

#[cfg(feature = "wgpu")]
fn execute_gpu_object_marker(
    width: u32,
    height: u32,
    pixels: &[u8],
    config: ObjectMarkerConfig,
) -> Option<Vec<u32>> {
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let result = graph
        .attach(ObjectMarkerNode::with_config(input, config))
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "labels",
        OutputResource::Buffer(result.labels_and_status),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for Object Marker mask-source test: {error}");
            }
            eprintln!("skipping Object Marker mask-source GPU test: {error}");
            return None;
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
    session.submit_outputs(frame, pixels.to_vec()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let GraphOutputValue::Buffer(labels) = batch.outputs.into_iter().next().unwrap().value else {
        panic!("Object Marker labels must be a buffer");
    };
    Some(labels.into_u32s().unwrap())
}

#[test]
fn contour_decoder_derives_signed_area_from_compact_ranked_vertices() {
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(motionforge::BufferDesc::new(
            128,
            motionforge::BufferUsage::STORAGE | motionforge::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let contours = motionforge::algorithms::GpuObjectContourEdges {
        buffer,
        byte_len: 2 * 2 * 4 * 2 * 4,
        width: 2,
        height: 2,
        label_buffer: None,
    };
    let mut words = vec![0; 32];
    words[..8].copy_from_slice(&[
        7,
        0x8000_0000,
        7,
        0x8000_0001,
        7,
        0x8000_0002,
        7,
        0x8000_0003,
    ]);

    let rings = contours.decode(&words, None).unwrap();

    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].cycle_id, 7);
    assert_eq!(
        rings[0].vertices,
        [
            motionforge::algorithms::GpuContourPoint { x: 0, y: 0 },
            motionforge::algorithms::GpuContourPoint { x: 1, y: 0 },
            motionforge::algorithms::GpuContourPoint { x: 1, y: 1 },
            motionforge::algorithms::GpuContourPoint { x: 0, y: 1 },
        ]
    );
    assert_eq!(rings[0].signed_area2, 2);
}

#[test]
fn object_components_check_reduces_parallel_tile_flags_into_the_existing_status_word() {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::graph::{Access, Pass};

    let (width, height, budget) = (17_u32, 9_u32, 3_u32);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let labels_and_status = add_object_components_to_graph(&mut graph, input, budget).unwrap();
    let result_size = u64::from(width * height + 1) * 4;
    assert_eq!(
        graph.buffer_desc(labels_and_status).unwrap().size,
        result_size
    );

    let plan = graph.finish().unwrap();
    let check = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_check" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("parallel component comparison pass");
    assert_eq!(check.workgroups, [2, 1, 1]);
    assert!(check.parameters.is_empty());
    let result_binding = check
        .bindings
        .iter()
        .find(|binding| binding.buffer == labels_and_status)
        .expect("check pass copies component labels into the returned buffer");
    assert_eq!(result_binding.access, Access::Write);
    let partial_binding = check
        .bindings
        .iter()
        .find(|binding| binding.slot == 4)
        .expect("one changed flag is written per workgroup");
    assert_eq!(partial_binding.access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == partial_binding.buffer)
            .expect("partial status resource is in the graph")
            .desc
            .size,
        8,
        "two 16x16 workgroups require two u32 convergence flags"
    );

    let reduce = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_check_reduce" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("status reduction pass");
    assert_eq!(reduce.workgroups, [1, 1, 1]);
    assert!(reduce.parameters.is_empty());
    assert_eq!(reduce.reads, [partial_binding.buffer]);
    assert_eq!(reduce.writes, [labels_and_status]);
    assert_eq!(reduce.bindings.len(), 2);
    assert_eq!(reduce.bindings[0].slot, 0);
    assert_eq!(reduce.bindings[0].buffer, partial_binding.buffer);
    assert_eq!(reduce.bindings[0].access, Access::Read);
    assert_eq!(reduce.bindings[1].slot, 1);
    assert_eq!(reduce.bindings[1].buffer, labels_and_status);
    assert_eq!(reduce.bindings[1].access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == labels_and_status)
            .expect("returned label/status resource is in the graph")
            .desc
            .size,
        result_size,
        "the status word remains appended to the labels in the same buffer"
    );
}

#[test]
fn object_watershed_check_reduces_tile_flags_with_status_and_boundary_contract() {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::graph::{Access, Pass, ShaderId};
    use motionforge::{BufferDesc, BufferUsage};

    let (width, height, budget) = (17_u32, 9_u32, 3_u32);
    let pixel_count = width * height;
    let output_size = u64::from(pixel_count + 1) * 4;
    let mut graph = RenderGraph::new();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let marker_desc = BufferDesc::new(output_size, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(marker_desc).unwrap();
    let components = graph.create_buffer(marker_desc).unwrap();
    graph
        .add_buffer_upload(markers, vec![0; output_size as usize])
        .unwrap();
    graph
        .add_buffer_upload(components, vec![0; output_size as usize])
        .unwrap();
    let labels_and_status =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, budget).unwrap();
    assert_eq!(
        graph.buffer_desc(labels_and_status).unwrap().size,
        output_size
    );

    let plan = graph.finish().unwrap();
    let check = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_watershed_check" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("tiled watershed label/status check");
    assert_eq!(check.workgroups, [2, 1, 1]);
    assert!(check.parameters.is_empty());
    assert!(check.reads.contains(&markers));
    assert!(check.reads.contains(&components));
    assert_eq!(check.writes, [labels_and_status, check.bindings[6].buffer]);
    let partial_flags = check.bindings[6].buffer;
    assert_eq!(check.bindings[0].access, Access::Read);
    assert_eq!(check.bindings[1].access, Access::Read);
    assert_eq!(check.bindings[2].buffer, markers);
    assert_eq!(check.bindings[2].access, Access::Read);
    assert_eq!(check.bindings[3].buffer, labels_and_status);
    assert_eq!(check.bindings[3].access, Access::Write);
    assert_eq!(check.bindings[4].access, Access::Read);
    assert_eq!(check.bindings[5].buffer, components);
    assert_eq!(check.bindings[5].access, Access::Read);
    assert_eq!(check.bindings[6].slot, 6);
    assert_eq!(check.bindings[6].access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == partial_flags)
            .expect("tile flags are declared in the graph")
            .desc
            .size,
        8,
        "one packed changed/unreached/foreground/marker flag word per tile"
    );

    let check_source = plan
        .shader_source(&ShaderId::new("motionforge.object_watershed_check"))
        .expect("tiled watershed check shader source");
    assert!(check_source.contains("0xffffffffu"));
    assert!(check_source.contains("value > 1u"));
    assert!(check_source.contains("other < value"));

    let reduce = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_watershed_check_reduce" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("parallel watershed status reduction");
    assert_eq!(reduce.workgroups, [1, 1, 1]);
    assert!(reduce.parameters.is_empty());
    assert_eq!(reduce.reads, [partial_flags, markers, components]);
    assert_eq!(reduce.writes, [labels_and_status]);
    assert_eq!(reduce.bindings.len(), 4);
    for (binding, slot, buffer) in [
        (&reduce.bindings[0], 0, partial_flags),
        (&reduce.bindings[1], 1, markers),
        (&reduce.bindings[2], 2, components),
    ] {
        assert_eq!(binding.slot, slot);
        assert_eq!(binding.buffer, buffer);
        assert_eq!(binding.access, Access::Read);
    }
    assert_eq!(reduce.bindings[3].slot, 3);
    assert_eq!(reduce.bindings[3].buffer, labels_and_status);
    assert_eq!(reduce.bindings[3].access, Access::Write);
    let reduce_source = plan
        .shader_source(&ShaderId::new("motionforge.object_watershed_check_reduce"))
        .expect("watershed status reducer shader source");
    assert!(reduce_source.contains("@workgroup_size(128)"));
    assert!(reduce_source.contains("markers"));
    assert!(reduce_source.contains("components"));
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_status_precedence_is_preserved_by_parallel_reduction() {
    let all_foreground = vec![true; 5];
    let mut seeded_markers = vec![0; 6];
    seeded_markers[0] = 1;
    let mut split_foreground = vec![false; 5];
    split_foreground[0] = true;
    split_foreground[1] = true;
    split_foreground[3] = true;
    split_foreground[4] = true;
    let mut split_components = vec![0; 6];
    for index in [0, 1, 3, 4] {
        split_components[index] = 1;
    }

    let cases = [
        (
            "budget exhausted outranks unreached pixels",
            all_foreground.clone(),
            seeded_markers,
            vec![1, 1, 1, 1, 1, 0],
            1,
            1,
        ),
        (
            "unreached disconnected foreground with a marker",
            split_foreground,
            vec![1, 0, 0, 0, 0, 0],
            split_components,
            5,
            3,
        ),
        (
            "missing marker outranks unreached pixels",
            all_foreground,
            vec![0; 6],
            vec![1, 1, 1, 1, 1, 0],
            1,
            4,
        ),
    ];

    for (name, foreground, markers, components, budget, expected_status) in cases {
        let output = match execute_gpu_watershed_case(&foreground, &markers, &components, budget) {
            Some(output) => output,
            None => return,
        };
        assert_eq!(
            output[5], expected_status,
            "{name}: watershed status precedence changed; labels={output:?}"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_matches_synchronous_cpu_reference_across_tiles_and_budgets() {
    let cases = [
        corridor_fixture(),
        thin_fixture(35, 3),
        thin_fixture(3, 35),
        full_foreground_fixture(33, 17, &[(0, 8), (32, 8)]),
        full_foreground_fixture(29, 23, &[(1, 1), (27, 1), (14, 21)]),
        disconnected_fixture(),
        WatershedFixture::new("all background", 17, 17, vec![false; 17 * 17]),
        WatershedFixture::new(
            "full foreground without markers",
            17,
            17,
            vec![true; 17 * 17],
        ),
        irregular_fixture(31, 27),
    ];

    for fixture in cases {
        for budget in [1, 2, 3, 5, 64] {
            let expected = cpu_watershed_reference(&fixture, budget);
            let actual = execute_gpu_watershed_image(
                fixture.width,
                fixture.height,
                &fixture.foreground,
                &fixture.markers,
                &fixture.components,
                budget,
            )
            .unwrap_or_else(|| {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU=1 requires watershed fixture {} at budget {budget}",
                    fixture.name
                )
            });
            assert_eq!(
                actual.len(),
                expected.len(),
                "{} budget {budget}",
                fixture.name
            );
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual,
                    expected,
                    "{} budget {budget} at ({}, {}): expected {expected}, got {actual}",
                    fixture.name,
                    index as u32 % fixture.width,
                    index as u32 / fixture.width,
                );
            }
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_foreground_pixel_count_is_a_sufficient_and_tight_round_bound() {
    let (width, height) = (17_u32, 17_u32);
    let mut foreground = vec![false; (width * height) as usize];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            foreground[(y * width + x) as usize] = true;
        }
        if y + 1 < height {
            let connector_x = if (y / 2).is_multiple_of(2) {
                width - 1
            } else {
                0
            };
            foreground[((y + 1) * width + connector_x) as usize] = true;
        }
    }
    let fixture = WatershedFixture::new("17x17 foreground serpentine", width, height, foreground)
        .seed(0, 0, 1);
    let foreground_pixels = fixture.foreground.iter().filter(|pixel| **pixel).count() as u32;
    let before_bound = foreground_pixels - 1;

    let exhausted = cpu_watershed_reference(&fixture, before_bound);
    let converged = cpu_watershed_reference(&fixture, foreground_pixels);
    assert_eq!(
        exhausted.last(),
        Some(&1),
        "bound minus one must still be changing"
    );
    assert_eq!(
        converged.last(),
        Some(&0),
        "foreground pixel count must converge"
    );

    for (name, budget, expected) in [
        ("tight predecessor", before_bound, exhausted),
        ("universal foreground count", foreground_pixels, converged),
    ] {
        let actual = execute_gpu_watershed_image(
            width,
            height,
            &fixture.foreground,
            &fixture.markers,
            &fixture.components,
            budget,
        )
        .unwrap_or_else(|| panic!("MOTIONFORGE_REQUIRE_GPU=1 requires {name} watershed run"));
        assert_eq!(actual, expected, "{name}, budget {budget}");
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_runtime_converges_beyond_4096_rounds() {
    use motionforge::algorithms::add_object_watershed_to_graph_until_converged;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferUsage, GraphOutputValue, GraphSession, ReportValue};

    let (width, height) = (4097_u32, 1_u32);
    let fixture =
        WatershedFixture::new("4097-pixel corridor", width, height, vec![true; 4097]).seed(0, 0, 1);
    let expected = cpu_watershed_reference(&fixture, width);
    assert_eq!(expected.last(), Some(&0));
    let pixels = vec![255_u8; (width * height * 4) as usize];
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        ((width * height + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_to_graph_until_converged(
        &mut graph, foreground, markers, components, 256,
    )
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "watershed",
        OutputResource::Buffer(output),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, foreground, outputs, 2) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for >4096-round watershed proof: {error}");
            }
            eprintln!("SKIP: >4096-round watershed GPU unavailable: {error}");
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
    session.submit_outputs(frame, pixels.clone()).unwrap();
    session
        .submit_outputs(FrameDesc { index: 1, ..frame }, pixels)
        .unwrap();
    for expected_index in 0..2 {
        let mut poll_count = 0_u64;
        let batch = loop {
            poll_count += 1;
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        assert_eq!(batch.descriptor.index, expected_index);
        assert!(
            matches!(
                batch.report.submissions,
                ReportValue::Available(submissions) if submissions <= 6
            ),
            "4097-round convergence should use grouped GPU continuation submissions; got {:?}",
            batch.report.submissions
        );
        assert!(
            matches!(batch.report.submissions, ReportValue::Available(submissions) if poll_count >= submissions as u64),
            "runtime continuation must make progress across nonblocking polls: {poll_count} polls for {:?}",
            batch.report.submissions
        );
        let GraphOutputValue::Buffer(output) = batch.outputs.into_iter().next().unwrap().value
        else {
            panic!("expected watershed buffer output");
        };
        assert_eq!(
            output.into_u32s().unwrap(),
            expected,
            "runtime continuation must match CPU recurrence without reusing leased frame resources"
        );
    }
}

#[cfg(feature = "wgpu")]
struct WatershedFixture {
    name: &'static str,
    width: u32,
    height: u32,
    foreground: Vec<bool>,
    markers: Vec<u32>,
    components: Vec<u32>,
}

#[cfg(feature = "wgpu")]
impl WatershedFixture {
    fn new(name: &'static str, width: u32, height: u32, foreground: Vec<bool>) -> Self {
        let pixel_count = (width * height) as usize;
        assert_eq!(foreground.len(), pixel_count);
        let mut components = foreground
            .iter()
            .map(|is_foreground| u32::from(*is_foreground))
            .collect::<Vec<_>>();
        components.push(0);
        let markers = vec![0; pixel_count + 1];
        Self {
            name,
            width,
            height,
            foreground,
            markers,
            components,
        }
    }

    fn seed(mut self, x: u32, y: u32, label: u32) -> Self {
        let index = (y * self.width + x) as usize;
        assert!(self.foreground[index], "seed must lie on the foreground");
        self.markers[index] = label;
        self
    }
}

#[cfg(feature = "wgpu")]
fn corridor_fixture() -> WatershedFixture {
    let (width, height) = (19, 17);
    let mut foreground = vec![false; (width * height) as usize];
    for x in 0..width {
        foreground[(8 * width + x) as usize] = true;
    }
    for y in 0..height {
        foreground[(y * width + 9) as usize] = true;
    }
    WatershedFixture::new(
        "edge-reaching corridor across tile boundary",
        width,
        height,
        foreground,
    )
    .seed(0, 8, 1)
}

#[cfg(feature = "wgpu")]
fn thin_fixture(width: u32, height: u32) -> WatershedFixture {
    WatershedFixture::new(
        if width > height {
            "thin horizontal channel"
        } else {
            "thin vertical channel"
        },
        width,
        height,
        vec![true; (width * height) as usize],
    )
    .seed(0, 0, 1)
}

#[cfg(feature = "wgpu")]
fn full_foreground_fixture(width: u32, height: u32, seeds: &[(u32, u32)]) -> WatershedFixture {
    let mut fixture = WatershedFixture::new(
        if seeds.len() == 2 {
            "equidistant fronts across workgroup boundary"
        } else {
            "three fronts with unequal distances"
        },
        width,
        height,
        vec![true; (width * height) as usize],
    );
    for (index, (x, y)) in seeds.iter().copied().enumerate() {
        fixture.markers[(y * width + x) as usize] = index as u32 + 1;
    }
    fixture
}

#[cfg(feature = "wgpu")]
fn disconnected_fixture() -> WatershedFixture {
    let (width, height) = (21, 19);
    let mut foreground = vec![false; (width * height) as usize];
    for y in 2..17 {
        for x in 2..9 {
            foreground[(y * width + x) as usize] = true;
        }
        for x in 12..19 {
            foreground[(y * width + x) as usize] = true;
        }
    }
    WatershedFixture::new(
        "disconnected foreground with an unseeded basin",
        width,
        height,
        foreground,
    )
    .seed(5, 9, 1)
}

#[cfg(feature = "wgpu")]
fn irregular_fixture(width: u32, height: u32) -> WatershedFixture {
    let foreground = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let value = x.wrapping_mul(17) ^ y.wrapping_mul(31) ^ (x * y).wrapping_add(7);
                value % 7 != 0 || x == 15 || y == 13
            })
        })
        .collect();
    WatershedFixture::new("deterministic irregular mask", width, height, foreground).seed(1, 1, 1)
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_reference(fixture: &WatershedFixture, iterations: u32) -> Vec<u32> {
    let count = fixture.foreground.len();
    let width = fixture.width as usize;
    let height = fixture.height as usize;
    let mut current = fixture
        .foreground
        .iter()
        .enumerate()
        .map(|(index, is_foreground)| {
            if !is_foreground {
                1
            } else if fixture.markers[index] != 0 {
                fixture.markers[index] + 1
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let mut previous = current.clone();

    for _ in 0..iterations {
        let mut next = current.clone();
        for index in 0..count {
            if current[index] != 0 {
                continue;
            }
            let x = index % width;
            let y = index / width;
            let neighbors = [
                (x > 0).then_some(index.wrapping_sub(1)),
                (x + 1 < width).then_some(index + 1),
                (y > 0).then_some(index.wrapping_sub(width)),
                (y + 1 < height).then_some(index + width),
            ];
            let mut owner = 0;
            let mut conflict = false;
            for neighbor in neighbors.into_iter().flatten() {
                let label = current[neighbor];
                if label <= 1 || label == u32::MAX {
                    continue;
                }
                if owner != 0 && owner != label {
                    conflict = true;
                } else {
                    owner = label;
                }
            }
            next[index] = if conflict { u32::MAX } else { owner };
        }
        previous = std::mem::replace(&mut current, next);
    }

    let changed = current != previous;
    let has_unreached = current.contains(&0);
    let has_component_pixels = fixture.components[..count]
        .iter()
        .any(|component| *component != 0);
    let has_markers = fixture.markers[..count].iter().any(|label| *label != 0);
    let upstream_failure = fixture.components[count] != 0 || fixture.markers[count] != 0;
    let mut output = current.clone();
    for index in 0..count {
        let label = current[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let neighbors = [
            (x > 0).then_some(index.wrapping_sub(1)),
            (x + 1 < width).then_some(index + 1),
            (y > 0).then_some(index.wrapping_sub(width)),
            (y + 1 < height).then_some(index + width),
        ];
        if neighbors.into_iter().flatten().any(|neighbor| {
            let other = current[neighbor];
            other > 1 && other != u32::MAX && other < label
        }) {
            output[index] = u32::MAX;
        }
    }
    let mut status = 0;
    if has_unreached {
        status = 3;
    }
    if changed {
        status = 1;
    }
    if has_component_pixels && !has_markers {
        status = 4;
    }
    if upstream_failure {
        status = 2;
    }
    output.push(status);
    output
}

#[cfg(feature = "wgpu")]
fn execute_gpu_watershed_image(
    width: u32,
    height: u32,
    foreground_mask: &[bool],
    marker_labels: &[u32],
    component_labels: &[u32],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphSession};

    let pixel_count = (width * height) as usize;
    assert_eq!(foreground_mask.len(), pixel_count);
    assert_eq!(marker_labels.len(), pixel_count + 1);
    assert_eq!(component_labels.len(), pixel_count + 1);
    let image_pixels = foreground_mask
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        ((pixel_count + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            marker_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            component_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, iterations)
            .unwrap();
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable for {width}x{height} watershed: {error}");
            }
            eprintln!("SKIP: watershed GPU unavailable for {width}x{height}: {error}");
            return None;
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
    session.submit_buffer(frame, image_pixels).unwrap();
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_default_budget_converges_on_large_foreground_disk() {
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphOutputValue, GraphSession};

    let (width, height) = (320_u32, 320_u32);
    let center = (width / 2, height / 2);
    let radius = 150_i32;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let dx = x as i32 - center.0 as i32;
            let dy = y as i32 - center.1 as i32;
            if dx * dx + dy * dy <= radius * radius {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let center_row_start = (center.1 * width * 4) as usize;
    let vertical_diameter = pixels[center_row_start..center_row_start + (width * 4) as usize]
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[0] != 0)
        .count();
    assert!(vertical_diameter > 256);

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let marker = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                watershed_iteration_budget: 1,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let contours = marker.contours.expect("default config declares contours");
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(marker.labels_and_status)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping large-disk Object Marker GPU test: {error}");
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
        panic!("expected contour edge buffer");
    };
    let GraphOutputValue::Buffer(label_readback) = outputs.next().unwrap().value else {
        panic!("expected watershed label and status buffer");
    };
    let edges = edge_readback.into_u32s().unwrap();
    let labels_and_status = label_readback.into_u32s().unwrap();
    let pixel_count = (width * height) as usize;
    assert_eq!(labels_and_status.len(), pixel_count + 1);
    assert_eq!(
        labels_and_status[pixel_count], 0,
        "high-level Object Marker execution must continue in GPU chunks until stable"
    );
    assert!(
        labels_and_status[..pixel_count]
            .iter()
            .any(|&label| label != 0),
        "converged watershed must produce at least one non-background basin label"
    );
    assert_ne!(
        labels_and_status[(center.1 * width + center.0) as usize],
        0,
        "the disk center must belong to a foreground basin"
    );

    let rings = contours
        .decode(&edges, Some(&labels_and_status))
        .expect("converged labels and GPU contour records must decode");
    assert!(
        !rings.is_empty(),
        "the foreground disk must produce at least one contour ring"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_match_independent_eight_connected_flood_fill() {
    let mut fixtures = vec![
        ("empty", 19, 13, vec![0; 19 * 13], 1),
        ("full", 19, 13, vec![1; 19 * 13], 20),
        ("full-16x16-opposite-corners", 16, 16, vec![1; 16 * 16], 2),
        (
            "full-partial-19x17-opposite-corners",
            19,
            17,
            vec![1; 19 * 17],
            4,
        ),
    ];

    let mut one_tile_serpentine = vec![0; 16 * 16];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            one_tile_serpentine[y * 16 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            one_tile_serpentine[(y + 1) * 16 + connector_x] = 1;
        }
    }
    fixtures.push((
        "one-tile-serpentine",
        16,
        16,
        one_tile_serpentine.clone(),
        140,
    ));

    let mut diagonal = vec![0; 19 * 17];
    diagonal[15 * 19 + 15] = 1;
    diagonal[16 * 19 + 16] = 1;
    diagonal[2 * 19 + 2] = 1;
    let four_connected = cpu_component_labels(19, 17, &diagonal, false);
    let eight_connected = cpu_component_labels(19, 17, &diagonal, true);
    assert_ne!(four_connected[15 * 19 + 15], four_connected[16 * 19 + 16]);
    assert_eq!(eight_connected[15 * 19 + 15], eight_connected[16 * 19 + 16]);
    fixtures.push(("diagonal-eight-connected", 19, 17, diagonal, 3));

    let mut snake = vec![0; 17 * 17];
    for row in 0..8 {
        let y = 1 + row * 2;
        for step in 0..15 {
            let x = if row % 2 == 0 { 1 + step } else { 15 - step };
            snake[y * 17 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 1 };
            snake[(y + 1) * 17 + connector_x] = 1;
        }
    }
    fixtures.push(("long-thin-serpentine", 17, 17, snake, 140));

    let mut tile_edges = vec![0; 19 * 19];
    tile_edges[19 + 1] = 1;
    tile_edges[4 * 19 + 15] = 1;
    tile_edges[4 * 19 + 16] = 1;
    tile_edges[15 * 19 + 4] = 1;
    tile_edges[16 * 19 + 4] = 1;
    tile_edges[15 * 19 + 15] = 1;
    tile_edges[16 * 19 + 16] = 1;
    fixtures.push(("disconnected-tile-edge-joins", 19, 19, tile_edges, 20));

    for (name, width, height, mask, budget) in fixtures {
        let expected = cpu_component_labels(width, height, &mask, true);
        let actual = match execute_gpu_components(width as u32, height as u32, &mask, budget) {
            Some(labels) => labels,
            None => return,
        };
        let status = actual[actual.len() - 1];
        assert_eq!(status, 0, "{name}: CCL did not converge");
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "{name}: GPU labels differ from independent 8-connected flood fill"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_pointer_jump_matches_flood_fill_and_reports_exhaustion() {
    let mut serpentine = vec![0; 16 * 16];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            serpentine[y * 16 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            serpentine[(y + 1) * 16 + connector_x] = 1;
        }
    }

    let mut cross_tile_serpentine = vec![0; 33 * 33];
    for y in (0..33).step_by(2) {
        for x in 0..33 {
            cross_tile_serpentine[y * 33 + x] = 1;
        }
        if y + 1 < 33 {
            let connector_x = if (y / 2) % 2 == 0 { 32 } else { 0 };
            cross_tile_serpentine[(y + 1) * 33 + connector_x] = 1;
        }
    }
    let mut diagonal = vec![0; 19 * 17];
    for coordinate in 0..17 {
        diagonal[coordinate * 19 + coordinate] = 1;
    }
    let fragmented = (0..33 * 29)
        .map(|index| {
            let x = index % 33;
            let y = index / 33;
            u8::from((x * 17 + y * 29 + x * y * 11) % 23 < 9)
        })
        .collect::<Vec<_>>();
    let fixtures = [
        ("empty", 19, 13, vec![0; 19 * 13], 24),
        ("full-partial", 19, 17, vec![1; 19 * 17], 24),
        ("serpentine", 16, 16, serpentine.clone(), 24),
        (
            "checkerboard",
            19,
            17,
            (0..19 * 17).map(|index| u8::from(index % 2 == 0)).collect(),
            24,
        ),
        ("diagonal-eight-connected", 19, 17, diagonal, 24),
        ("fragmented-partial-workgroups", 33, 29, fragmented, 48),
        (
            "cross-tile-serpentine",
            33,
            33,
            cross_tile_serpentine.clone(),
            48,
        ),
    ];
    for (name, width, height, mask, budget) in fixtures {
        let expected = cpu_component_labels(width, height, &mask, true);
        let actual =
            match execute_gpu_components_pointer_jump(width as u32, height as u32, &mask, budget) {
                Some(labels) => labels,
                None => return,
            };
        assert_eq!(
            actual.last(),
            Some(&0),
            "{name}: pointer-jump solver did not converge"
        );
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "{name}: pointer-jump labels differ from independent 8-connected flood fill"
        );
    }

    let exhausted = match execute_gpu_components_pointer_jump(33, 33, &cross_tile_serpentine, 24) {
        Some(labels) => labels,
        None => return,
    };
    assert_eq!(
        exhausted.last(),
        Some(&1),
        "short cross-tile budget must report exhaustion"
    );
    assert_eq!(
        exhausted,
        cpu_component_pointer_jump_reference(33, 33, &cross_tile_serpentine, 24),
        "short cross-tile budget must preserve the pointer-jump recurrence"
    );

    let partial = match execute_gpu_components_pointer_jump(16, 16, &serpentine, 1) {
        Some(labels) => labels,
        None => return,
    };
    let expected_partial = cpu_component_pointer_jump_reference(16, 16, &serpentine, 1);
    assert_eq!(
        partial, expected_partial,
        "one-round intermediate labels/status"
    );
    assert_eq!(partial.last(), Some(&1), "one round must report exhaustion");
}

#[test]
fn object_components_pointer_jump_plan_declares_budget_and_shader_contract() {
    use motionforge::algorithms::add_object_components_pointer_jump_to_graph;
    use motionforge::graph::{Pass, ShaderId};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(19, 17, TextureUsage::SAMPLED))
        .unwrap();
    let labels = add_object_components_pointer_jump_to_graph(&mut graph, input, 3).unwrap();
    let plan = graph.finish().unwrap();
    let passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_pointer_jump" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        passes.len(),
        3,
        "one graph pass per configured pointer-jump round"
    );
    assert!(passes.iter().all(|pass| pass.workgroups == [2, 2, 1]));
    assert!(passes.iter().all(|pass| pass.parameters.is_empty()));
    assert_eq!(passes[0].bindings.len(), 3);
    assert_eq!(passes[0].bindings[0].slot, 0);
    assert_eq!(passes[0].bindings[1].slot, 1);
    assert_eq!(passes[0].bindings[2].slot, 2);
    assert!(
        plan.shader_source(&ShaderId::new("motionforge.object_components_pointer_jump"))
            .is_some()
    );
    assert!(plan.buffers().iter().any(|buffer| buffer.id == labels));
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_preserve_finite_budget_on_one_tile_serpentine() {
    let width = 16;
    let height = 16;
    let mut mask = vec![0; width * height];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            mask[y * width + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            mask[(y + 1) * width + connector_x] = 1;
        }
    }

    let actual = match execute_gpu_components(width as u32, height as u32, &mask, 1) {
        Some(labels) => labels,
        None => return,
    };
    let expected = cpu_component_tile_relaxation(&mask, width, height, 30);
    assert_eq!(
        actual[actual.len() - 1],
        1,
        "one global round must remain unconverged"
    );
    assert_eq!(
        &actual[..mask.len()],
        expected.as_slice(),
        "one global round must preserve all 30 synchronous local relaxations"
    );
    assert_ne!(
        expected[14 * width],
        1,
        "the minimum label must not cross the entire one-tile serpentine in 30 steps"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_preserve_cross_tile_finite_budget_recurrence() {
    let (width, height) = (33_usize, 33_usize);
    let mut mask = vec![0_u8; width * height];
    for y in 0..height {
        let row = y / 2;
        if y % 2 == 0 {
            for step in 0..width {
                let x = if row % 2 == 0 { step } else { width - 1 - step };
                mask[y * width + x] = 1;
            }
        } else if row < height / 2 {
            let x = if row % 2 == 0 { width - 1 } else { 0 };
            mask[y * width + x] = 1;
        }
    }
    for y in 0..height {
        for x in 0..width {
            if (x * 17 + y * 31 + x * y * 7) % 13 < 4 {
                mask[y * width + x] = 1;
            }
        }
    }

    for budget in [1_u32, 2, 3, 5] {
        let expected = cpu_component_budget_recurrence(width, height, &mask, budget, 8);
        let actual = match execute_gpu_components(width as u32, height as u32, &mask, budget) {
            Some(labels) => labels,
            None => return,
        };
        assert_eq!(
            actual, expected,
            "tile activity changed labels or status at finite budget {budget}"
        );
    }
}

fn cpu_component_budget_recurrence(
    width: usize,
    height: usize,
    mask: &[u8],
    budget: u32,
    connectivity: u32,
) -> Vec<u32> {
    let mut current = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    let mut previous = current.clone();

    for _ in 0..budget {
        let mut next = current.clone();
        for tile_y in (0..height).step_by(16) {
            for tile_x in (0..width).step_by(16) {
                let tile_width = (width - tile_x).min(16);
                let tile_height = (height - tile_y).min(16);
                let mut first = vec![0_u32; 256];
                let mut second = vec![0_u32; 256];
                for local_y in 0..tile_height {
                    for local_x in 0..tile_width {
                        let x = tile_x + local_x;
                        let y = tile_y + local_y;
                        let index = y * width + x;
                        let mut label = current[index];
                        if label != 0 {
                            for dy in -1_i32..=1 {
                                for dx in -1_i32..=1 {
                                    if (dx == 0 && dy == 0)
                                        || (connectivity == 4 && dx != 0 && dy != 0)
                                    {
                                        continue;
                                    }
                                    let neighbor_x = local_x as i32 + dx;
                                    let neighbor_y = local_y as i32 + dy;
                                    if (0..16).contains(&neighbor_x)
                                        && (0..16).contains(&neighbor_y)
                                    {
                                        continue;
                                    }
                                    let global_x = x as i32 + dx;
                                    let global_y = y as i32 + dy;
                                    if global_x >= 0
                                        && global_y >= 0
                                        && global_x < width as i32
                                        && global_y < height as i32
                                    {
                                        let neighbor =
                                            current[global_y as usize * width + global_x as usize];
                                        if neighbor != 0 {
                                            label = label.min(neighbor);
                                        }
                                    }
                                }
                            }
                        }
                        first[local_y * 16 + local_x] = label;
                    }
                }

                let mut source_is_first = true;
                for _ in 0..30 {
                    let source = if source_is_first { &first } else { &second };
                    let mut target = source.clone();
                    for local_y in 0..tile_height {
                        for local_x in 0..tile_width {
                            let local_index = local_y * 16 + local_x;
                            let mut label = source[local_index];
                            if label == 0 {
                                continue;
                            }
                            for dy in -1_i32..=1 {
                                for dx in -1_i32..=1 {
                                    if (dx == 0 && dy == 0)
                                        || (connectivity == 4 && dx != 0 && dy != 0)
                                    {
                                        continue;
                                    }
                                    let neighbor_x = local_x as i32 + dx;
                                    let neighbor_y = local_y as i32 + dy;
                                    if (0..16).contains(&neighbor_x)
                                        && (0..16).contains(&neighbor_y)
                                    {
                                        let neighbor =
                                            source[neighbor_y as usize * 16 + neighbor_x as usize];
                                        if neighbor != 0 {
                                            label = label.min(neighbor);
                                        }
                                    }
                                }
                            }
                            target[local_index] = label;
                        }
                    }
                    let changed = target != *source;
                    if source_is_first {
                        second = target;
                    } else {
                        first = target;
                    }
                    source_is_first = !source_is_first;
                    if !changed {
                        break;
                    }
                }
                let result = if source_is_first { &first } else { &second };
                for local_y in 0..tile_height {
                    for local_x in 0..tile_width {
                        let index = (tile_y + local_y) * width + tile_x + local_x;
                        next[index] = result[local_y * 16 + local_x];
                    }
                }
            }
        }
        previous = current;
        current = next;
    }

    let mut result = current;
    result.push(u32::from(previous != result));
    result
}

fn cpu_component_tile_relaxation(
    mask: &[u8],
    width: usize,
    height: usize,
    rounds: usize,
) -> Vec<u32> {
    let mut labels = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    for _ in 0..rounds {
        let mut next = labels.clone();
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                if labels[index] == 0 {
                    continue;
                }
                let y_start = y.saturating_sub(1);
                let y_end = (y + 1).min(height - 1);
                let x_start = x.saturating_sub(1);
                let x_end = (x + 1).min(width - 1);
                for neighbor_y in y_start..=y_end {
                    for neighbor_x in x_start..=x_end {
                        let neighbor = labels[neighbor_y * width + neighbor_x];
                        if neighbor != 0 {
                            next[index] = next[index].min(neighbor);
                        }
                    }
                }
            }
        }
        if next == labels {
            break;
        }
        labels = next;
    }
    labels
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_converge_large_disk_with_default_budget() {
    let (width, height) = (320_u32, 320_u32);
    let center = (width / 2, height / 2);
    let radius = 150_i32;
    let mut mask = vec![0; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let dx = x as i32 - center.0 as i32;
            let dy = y as i32 - center.1 as i32;
            if dx * dx + dy * dy <= radius * radius {
                mask[(y * width + x) as usize] = 1;
            }
        }
    }

    let labels = match execute_gpu_components(width, height, &mask, 256) {
        Some(labels) => labels,
        None => return,
    };
    assert_eq!(
        labels.last().copied(),
        Some(0),
        "the isolated component stage must converge within its 256-round budget"
    );
    let expected = cpu_component_labels(width as usize, height as usize, &mask, true);
    assert_eq!(
        &labels[..expected.len()],
        expected.as_slice(),
        "GPU labels differ from independent 8-connected flood fill"
    );
}

fn execute_gpu_components(
    width: u32,
    height: u32,
    mask: &[u8],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels = add_object_components_to_graph(&mut graph, input, iterations).unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU connected-components fixture: {error}");
            return None;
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
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
fn execute_gpu_components_pointer_jump(
    width: u32,
    height: u32,
    mask: &[u8],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_components_pointer_jump_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels =
        add_object_components_pointer_jump_to_graph(&mut graph, input, iterations).unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU pointer-jump connected-components fixture: {error}");
            return None;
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
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

fn cpu_component_pointer_jump_reference(
    width: usize,
    height: usize,
    mask: &[u8],
    iterations: u32,
) -> Vec<u32> {
    let mut current = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    let mut changed = false;
    for _ in 0..iterations {
        let mut next = current.clone();
        changed = false;
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                if current[index] == 0 {
                    continue;
                }
                let mut best = current[index].min(current[current[index] as usize - 1]);
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }
                        let neighbor = current[ny as usize * width + nx as usize];
                        if neighbor != 0 {
                            best = best.min(neighbor).min(current[neighbor as usize - 1]);
                        }
                    }
                }
                next[index] = best;
                changed |= best != current[index];
            }
        }
        current = next;
        if !changed {
            break;
        }
    }
    current.push(u32::from(changed));
    current
}

#[test]
fn cpu_pointer_jump_reference_converges_for_every_four_by_four_mask() {
    let (width, height) = (4, 4);
    for bits in 0_u32..(1 << (width * height)) {
        let mask = (0..width * height)
            .map(|index| u8::from(bits & (1 << index) != 0))
            .collect::<Vec<_>>();
        let actual = cpu_component_pointer_jump_reference(width, height, &mask, 16);
        let expected = cpu_component_labels(width, height, &mask, true);
        assert_eq!(
            actual.last(),
            Some(&0),
            "4x4 mask {bits:#06x} did not converge"
        );
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "4x4 mask {bits:#06x} differs from flood-fill labels"
        );
    }
}

#[cfg(feature = "wgpu")]
fn execute_gpu_watershed_case(
    foreground_mask: &[bool],
    marker_labels: &[u32],
    component_labels: &[u32],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphSession};

    let (width, height) = (5_u32, 1_u32);
    assert_eq!(foreground_mask.len(), 5);
    assert_eq!(marker_labels.len(), 6);
    assert_eq!(component_labels.len(), 6);
    let image_pixels = foreground_mask
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        (marker_labels.len() * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            marker_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            component_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, iterations)
            .unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for watershed status precedence: {error}");
            }
            eprintln!("skipping GPU watershed status precedence fixture: {error}");
            return None;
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
    session.submit_buffer(frame, image_pixels).unwrap();
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

fn cpu_component_labels(
    width: usize,
    height: usize,
    mask: &[u8],
    eight_connected: bool,
) -> Vec<u32> {
    use std::collections::VecDeque;

    assert_eq!(mask.len(), width * height);
    let mut labels = vec![0; mask.len()];
    for seed in 0..mask.len() {
        if mask[seed] == 0 || labels[seed] != 0 {
            continue;
        }
        let label = seed as u32 + 1;
        labels[seed] = label;
        let mut queue = VecDeque::from([seed]);
        while let Some(index) = queue.pop_front() {
            let x = (index % width) as isize;
            let y = (index / width) as isize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx == 0 && dy == 0) || (!eight_connected && dx != 0 && dy != 0) {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    let neighbor = ny as usize * width + nx as usize;
                    if mask[neighbor] != 0 && labels[neighbor] == 0 {
                        labels[neighbor] = label;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    labels
}
