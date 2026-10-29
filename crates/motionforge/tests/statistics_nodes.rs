use motionforge::graph::{
    AutoLevelsNode, EqualizationNode, GpuEqualizationGraphOutput, GpuHistogramGraphOutput,
    HistogramNode, WatershedNode, WatershedOutput,
};
use motionforge::{
    AutoLevelsGpuConfig, BufferDesc, BufferUsage, EqualizationConfig, Extent,
    GpuStatisticsGraphBuilder, GpuWatershedConfig, GpuWatershedTiePolicy, Pass, PixelFormat,
    RenderGraph, ResourceDimension, StatisticsGpuError, StatisticsGraphError, TextureDesc,
    TextureUsage,
};

fn rgba8_input(graph: &mut RenderGraph, width: u32, height: u32) -> motionforge::TextureId {
    graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .expect("valid input texture")
}

fn watershed_buffer(
    graph: &mut RenderGraph,
    size: u64,
    usage: BufferUsage,
) -> motionforge::BufferId {
    graph
        .import_buffer(BufferDesc::new(size, usage))
        .expect("valid watershed buffer")
}

#[test]
fn equalization_node_preserves_mixed_gpu_resource_contract() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 13);

    let output: GpuEqualizationGraphOutput = graph
        .attach(EqualizationNode::new(input, EqualizationConfig))
        .expect("equalization node must attach");
    let plan = graph.finish().expect("graph must finish");

    let shader_names = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(pass) => pass.shader.as_str(),
            Pass::MixedCompute(pass) => pass.shader.as_str(),
            Pass::BufferCompute(pass) => pass.shader.as_str(),
            other => panic!("unexpected equalization pass {other:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(
        shader_names,
        [
            "motionforge.statistics.clear",
            "motionforge.statistics.build-histogram",
            "motionforge.statistics.reduce",
            "motionforge.statistics.equalization-lut",
            "motionforge.statistics.apply-lut",
        ]
    );
    assert_eq!(plan.passes().len(), 5);
    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == output.image)
            .unwrap()
            .desc
            .extent,
        Extent::new_2d(17, 13)
    );
    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == output.image)
            .unwrap()
            .desc
            .format,
        PixelFormat::Rgba8
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == output.histogram)
            .unwrap()
            .desc
            .size,
        256 * 4
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == output.lut)
            .unwrap()
            .desc
            .size,
        256 * 4
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == output.partials)
            .unwrap()
            .desc
            .size,
        2_u64 * 256 * 4
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::MixedCompute(pass) if pass.writes == vec![output.image]
            && pass.buffer_reads.contains(&output.lut)
    )));
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::MixedCompute(pass)
            if pass.shader.as_str() == "motionforge.statistics.build-histogram"
                && pass.workgroups == [2, 1, 1]
    )));
}

#[test]
fn histogram_node_exposes_buffer_outputs_without_hiding_them_as_texture() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 13);

    let output: GpuHistogramGraphOutput = graph
        .attach(HistogramNode::new(input))
        .expect("histogram node must attach");
    let plan = graph.finish().expect("graph must finish");

    let shader_names = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(pass) => pass.shader.as_str(),
            Pass::MixedCompute(pass) => pass.shader.as_str(),
            Pass::BufferCompute(pass) => pass.shader.as_str(),
            other => panic!("unexpected histogram pass {other:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(
        shader_names,
        [
            "motionforge.statistics.clear",
            "motionforge.statistics.build-histogram",
            "motionforge.statistics.reduce",
        ]
    );
    assert_eq!(plan.passes().len(), 3);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == output.histogram)
            .unwrap()
            .desc
            .size,
        256 * 4
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == output.partials)
            .unwrap()
            .desc
            .size,
        2_u64 * 256 * 4
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        Pass::MixedCompute(pass)
            if pass.shader.as_str() == "motionforge.statistics.build-histogram"
                && pass.workgroups == [2, 1, 1]
    )));
}

#[test]
fn auto_levels_node_preserves_percentile_lut_parameters() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 13);
    let config = AutoLevelsGpuConfig::new(0.05, 0.95).unwrap();

    let output = graph
        .attach(AutoLevelsNode::new(input, config))
        .expect("auto-levels node must attach");
    let plan = graph.finish().expect("graph must finish");
    assert_eq!(plan.passes().len(), 5);
    let lut_pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.statistics.auto-levels-lut" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("auto-levels must use the percentile LUT shader");

    assert_eq!(lut_pass.parameters.len(), 16);
    assert_eq!(
        f32::from_bits(u32::from_ne_bytes(
            lut_pass.parameters[0..4].try_into().unwrap()
        )),
        0.05
    );
    assert_eq!(
        f32::from_bits(u32::from_ne_bytes(
            lut_pass.parameters[4..8].try_into().unwrap()
        )),
        0.95
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .filter(|resource| resource.id == output.lut)
            .count(),
        1
    );
}

#[test]
fn bounded_watershed_node_declares_in_place_labels_and_all_iterations() {
    let mut graph = RenderGraph::new();
    let pixels = 5 * 3;
    let labels = watershed_buffer(
        &mut graph,
        pixels * 4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    );
    let foreground = watershed_buffer(&mut graph, pixels * 4, BufferUsage::STORAGE);
    let config = GpuWatershedConfig::new(5, 3, 4)
        .unwrap()
        .with_tie_policy(GpuWatershedTiePolicy::HighestMarker);

    let output: WatershedOutput = graph
        .attach(WatershedNode::new(labels, foreground, config))
        .expect("watershed node must attach");
    let plan = graph.finish().expect("graph must finish");

    assert_eq!(output.labels, labels);
    assert_eq!(output.max_iterations, 4);
    assert_eq!(output.tie_policy, GpuWatershedTiePolicy::HighestMarker);
    let watershed_passes = plan
        .passes()
        .iter()
        .filter(|pass| matches!(pass, Pass::MixedCompute(pass) if pass.shader.as_str() == "motionforge.gpu-watershed"))
        .count();
    assert_eq!(watershed_passes, 4);
}

#[test]
fn statistics_nodes_reject_unsupported_format_transactionally() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();

    let error = graph
        .attach(EqualizationNode::new(input, EqualizationConfig))
        .unwrap_err();

    assert_eq!(
        error,
        StatisticsGraphError::Plan(StatisticsGpuError::UnsupportedFormat {
            format: PixelFormat::Rgba32Float,
        })
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
}

#[test]
fn statistics_nodes_reject_non_2d_input_transactionally() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_3d(
            8,
            8,
            2,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();

    let error = graph.attach(HistogramNode::new(input)).unwrap_err();

    assert_eq!(
        error,
        StatisticsGraphError::UnsupportedInputDimension {
            actual: ResourceDimension::D3,
        }
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
}

#[test]
fn statistics_nodes_reject_foreign_input_transactionally() {
    let mut graph = RenderGraph::new();
    let mut foreign_graph = RenderGraph::new();
    let foreign_input = rgba8_input(&mut foreign_graph, 8, 8);

    let error = graph.attach(HistogramNode::new(foreign_input)).unwrap_err();

    assert!(matches!(
        error,
        StatisticsGraphError::Graph(motionforge::GraphError::UnknownTexture { .. })
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.textures().is_empty());
    assert!(plan.passes().is_empty());
}

#[test]
fn auto_levels_node_preserves_typed_configuration_error_transactionally() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 8, 8);
    let invalid_config = AutoLevelsGpuConfig {
        low_percentile: 0.95,
        high_percentile: 0.05,
    };

    let error = graph
        .attach(AutoLevelsNode::new(input, invalid_config))
        .unwrap_err();

    assert!(matches!(
        error,
        StatisticsGraphError::Plan(StatisticsGpuError::InvalidPercentiles { .. })
    ));
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
}

#[test]
fn statistics_builder_remains_available_as_the_lowering_source() {
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_equalization(EqualizationConfig)
        .expect("existing GPU statistics builder must remain usable");
    assert_eq!(plan.extent(), Extent::new_2d(17, 13));
}
