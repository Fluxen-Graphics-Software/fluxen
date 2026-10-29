use motionforge::graph::{
    DenseOpticalFlowNode, FftNode, FlareSourceExtractionNode, FlareVisibilityNode,
    PhaseCorrelationNode, RollingShutterNode, StabilizationNode, TemporalBlendNode,
    TemporalDenoiseNode,
};
use motionforge::{
    Extent, FlareSource, FlareSourceSet, PixelFormat, RenderGraph, RollingShutterCorrection,
    StabilizationCrop, StabilizationTransform, TemporalBlend, TemporalDenoise, TextureDesc,
    TextureId, TextureUsage, TrajectoryPoint,
};

fn rgba8_input(graph: &mut RenderGraph, width: u32, height: u32) -> TextureId {
    graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap()
}

fn rgba32_input(graph: &mut RenderGraph, width: u32, height: u32) -> TextureId {
    graph
        .import_texture(TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap()
}

#[test]
fn motion_nodes_preserve_explicit_input_topology_and_metadata() {
    let mut graph = RenderGraph::new();
    let reference = rgba8_input(&mut graph, 16, 8);
    let current = rgba8_input(&mut graph, 16, 8);

    let flow = graph
        .attach(DenseOpticalFlowNode::new(reference, current, 16, 8, 1).unwrap())
        .unwrap();
    let correlation = graph
        .attach(PhaseCorrelationNode::new(reference, current, 16, 8).unwrap())
        .unwrap();
    let plan = graph.finish().unwrap();

    let flow_desc = plan
        .textures()
        .iter()
        .find(|resource| resource.id == flow.texture)
        .unwrap()
        .desc;
    assert_eq!(flow_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(flow_desc.extent, flow.field.extent);
    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == correlation)
            .unwrap()
            .desc
            .format,
        PixelFormat::Rgba32Float
    );
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::Pass::Compute(pass)
            if pass.reads == vec![reference, current]
                && pass.writes == vec![flow.texture]
                && pass.shader.as_str() == "motionforge.dense_optical_flow"
                && pass.workgroups == [1, 1, 1]
                && pass.parameters == [
                    16_u32.to_ne_bytes(),
                    8_u32.to_ne_bytes(),
                    1_u32.to_ne_bytes(),
                    0_u32.to_ne_bytes(),
                ].concat()
    )));
    assert_eq!(flow.field.extent, motionforge::Extent::new_2d(16, 8));
    assert_eq!(
        flow.field.convention,
        motionforge::MotionVectorConvention::ReferenceToCurrent
    );
    assert_eq!(
        flow.field.units,
        motionforge::MotionVectorUnits::PixelsPerFrame
    );
    assert_eq!(flow.confidence.extent, flow.field.extent);
    assert!(flow.confidence.normalized);
    assert_eq!(flow.pixel_format, PixelFormat::Rgba32Float);
}

#[test]
fn fft_node_declares_direction_and_extent_through_existing_builder() {
    let mut graph = RenderGraph::new();
    let input = rgba32_input(&mut graph, 8, 4);
    let output = graph
        .attach(FftNode::forward(input, 8, 4).unwrap())
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == output)
            .unwrap()
            .desc
            .extent,
        Extent::new_2d(8, 4)
    );
    assert!(
        plan.shader_sources()
            .any(|(shader, _)| shader.as_str() == "motionforge.fft.stage")
    );
    assert!(plan.passes().len() >= 7);
}

#[test]
fn rolling_shutter_and_stabilization_nodes_preserve_transform_parameters() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 9);
    let rolling = RollingShutterCorrection::new(1.5, -0.75, 0.5).unwrap();
    let rolling_output = graph
        .attach(RollingShutterNode::new(input, rolling))
        .unwrap();
    let transform = StabilizationTransform::new(
        TrajectoryPoint { x: 2.0, y: -1.0 },
        StabilizationCrop::Zoom(1.1),
    )
    .unwrap();
    let stabilized = graph
        .attach(StabilizationNode::new(rolling_output, transform))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(rolling_output, input);
    assert_ne!(stabilized, rolling_output);
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.warp.rolling-shutter"
    )));
}

#[test]
fn temporal_named_nodes_require_history_and_attach_as_graph_nodes() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 9);
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let denoise = graph
        .attach(
            TemporalDenoiseNode::new(input, TemporalDenoise::new(0.5, 0.1).unwrap())
                .with_history(history),
        )
        .unwrap();
    let blend = graph
        .attach(
            TemporalBlendNode::new(denoise, TemporalBlend::new(0.25).unwrap())
                .with_history(history),
        )
        .unwrap();
    let plan = graph.finish().unwrap();

    assert!(plan.history_textures().contains(&history));
    assert_eq!(plan.passes().len(), 2);
    assert_ne!(blend, input);
}

#[test]
fn flare_auxiliary_nodes_use_explicit_source_and_confidence_resources() {
    let mut graph = RenderGraph::new();
    let input = rgba8_input(&mut graph, 17, 9);
    let confidence = graph
        .attach(FlareSourceExtractionNode::new(input, 0.8, 0.1).unwrap())
        .unwrap();
    let sources = FlareSourceSet::new(vec![FlareSource::new(0.25, 0.5).unwrap()]).unwrap();
    let visibility = graph
        .attach(FlareVisibilityNode::new(confidence, sources, 0.5, 0.1).unwrap())
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == confidence)
            .unwrap()
            .desc
            .format,
        PixelFormat::Rgba32Float
    );
    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == visibility)
            .unwrap()
            .desc
            .extent,
        Extent::new_2d(8, 1)
    );
}

#[test]
fn invalid_algorithm_node_attachment_is_typed_and_transactional() {
    let mut graph = RenderGraph::new();
    let mut foreign_graph = RenderGraph::new();
    let foreign_input = rgba8_input(&mut foreign_graph, 17, 9);
    let model = RollingShutterCorrection::new(1.0, 0.0, 0.5).unwrap();

    let error = graph.attach(RollingShutterNode::new(foreign_input, model));
    assert!(matches!(
        error,
        Err(motionforge::GraphError::UnknownTexture { .. })
    ));
    assert!(graph.finish().unwrap().passes().is_empty());
}
