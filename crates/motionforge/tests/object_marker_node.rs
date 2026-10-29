use motionforge::graph::{ObjectMarkerConfig, ObjectMarkerNode, RenderGraph};
use motionforge::prelude::{TextureDesc, TextureUsage};

#[test]
fn object_marker_node_declares_named_gpu_outputs_and_rejects_invalid_budget_without_mutation() {
    assert_eq!(ObjectMarkerConfig::default().threshold, 128);
    assert_eq!(ObjectMarkerConfig::default().cleanup_radius, 1);
    assert_eq!(ObjectMarkerConfig::default().peak_radius, 2);
    assert_eq!(ObjectMarkerConfig::default().iteration_budget, 256);
    assert!(ObjectMarkerConfig::default().include_contours);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let error = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                iteration_budget: 0,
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
                iteration_budget: 7,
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
    assert_eq!(contours.byte_len, 17 * 9 * 4 * 12);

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
    assert_eq!(&opening[1].parameters[16..20], &0_u32.to_ne_bytes());

    let distance_rows = compute("motionforge.object_distance_rows");
    let distance_columns = compute("motionforge.object_distance_columns");
    assert_eq!(distance_rows.reads, opening[1].writes);
    assert_eq!(distance_columns.reads, distance_rows.writes);
    assert_eq!(distance_rows.workgroups, [2, 1, 1]);
    assert_eq!(distance_columns.workgroups, [2, 1, 1]);
    let peaks = compute("motionforge.object_distance_peaks");
    assert!(peaks.reads.contains(&distance_columns.writes[0]));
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
        14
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
    assert_eq!(watershed_iterations.len(), 7);
    assert!(
        watershed_iterations
            .iter()
            .all(|pass| pass.workgroups == [2, 1, 1] && pass.parameters.is_empty())
    );
    let watershed_check = buffer("motionforge.object_watershed_check");
    assert!(watershed_check.writes.contains(&output.labels_and_status));
    assert_eq!(watershed_check.workgroups, [1, 1, 1]);

    let contour_emit = mixed("motionforge.object_cell_edges.emit_labeled");
    assert_eq!(contour_emit.reads, opening[1].writes);
    assert_eq!(contour_emit.buffer_reads, [output.labels_and_status]);
    assert_eq!(contour_emit.workgroups, [2, 1, 1]);
    assert_eq!(output.extent.width, 17);
    assert_eq!(output.extent.height, 9);
}
