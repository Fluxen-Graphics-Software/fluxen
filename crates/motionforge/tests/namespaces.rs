use motionforge::advanced::EffectChain;
use motionforge::algorithms::{Blend, BlendMode, GaussianBlur};
use motionforge::effects::GaussianBlurEffect;
use motionforge::graph::{
    AutoTilePolicy, BlendNode, EffectChainNode, ExecutionReport, ExecutionSelection, Executor,
    GraphNode, GraphOutputs, OutputBinding, OutputResource, PlanStep, PointwiseOperation,
    PointwiseSemantics, RenderGraph, ReportUnavailable, ReportValue, SubmissionStatus,
    TilePassCompatibility, TileShape, UnaryNode,
};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use motionforge::testing::{TraceBackend, TraceEvent};

#[test]
fn canonical_namespaces_build_and_execute_a_pipeline() {
    let blur = GaussianBlur::new(1, 1.0).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(GaussianBlurEffect::new(blur));
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(TraceBackend::new());
    let mut submission = executor.execute(&frame, &plan).unwrap();

    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    assert_ne!(output, input);
    assert!(matches!(
        executor.backend().events().last(),
        Some(TraceEvent::Submit { index: 0 })
    ));
}

#[test]
fn shader_sources_have_a_dedicated_advanced_path() {
    assert!(motionforge::algorithms::shaders::CURVES_WGSL.contains("@compute"));
}

#[test]
fn io_namespace_exposes_a_typed_single_png_output() {
    let output = motionforge::io::Output::Image {
        path: "result.png".into(),
        format: motionforge::io::StillImageFormat::Png,
    };
    assert!(matches!(output, motionforge::io::Output::Image { .. }));
    assert_eq!(motionforge::io::StillImageFormat::Png.extension(), "png");
}

#[test]
fn graph_namespace_exposes_custom_pointwise_semantics() {
    let semantics = PointwiseSemantics::for_operation(PointwiseOperation::Exposure);
    assert_eq!(semantics.operation, PointwiseOperation::Exposure);
    assert!(!semantics.side_effects);

    let mut graph = RenderGraph::new();
    graph
        .register_pointwise_wgsl(
            motionforge::graph::ShaderId::new("test.exposure"),
            "@compute @workgroup_size(1) fn main() {}",
            semantics,
        )
        .unwrap();
}

#[test]
fn graph_namespace_exposes_automatic_execution_selection() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    graph
        .add_compute_pass(motionforge::graph::ComputePass {
            label: "tileable facade copy".into(),
            shader: motionforge::graph::ShaderId::new("motionforge.tileable.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let policy = AutoTilePolicy::new(
        1,
        TileShape::new(4, 4, 0).unwrap(),
        motionforge::Roi::new(0, 0, 8, 8).unwrap(),
        motionforge::BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(policy.max_output_bytes, 1);

    assert!(matches!(
        plan.select_execution(output, policy).unwrap(),
        ExecutionSelection::Tiled(_)
    ));
}

#[test]
fn graph_namespace_exposes_multi_input_blending() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let background = graph.import_texture(descriptor).unwrap();
    let foreground = graph.import_texture(descriptor).unwrap();
    let config = Blend::new(BlendMode::Screen, 0.75).unwrap();

    let output = graph
        .attach(BlendNode::new(background, foreground, config))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, background);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn graph_namespace_exposes_unary_effect_adapter() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = UnaryNode::new(
        input,
        GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()),
    )
    .attach(&mut graph)
    .unwrap();

    assert_ne!(output, input);
    assert_eq!(graph.finish().unwrap().passes().len(), 2);
}

#[test]
fn graph_namespace_composes_effect_chains_around_multi_input_nodes() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let background = graph.import_texture(descriptor).unwrap();
    let foreground = graph.import_texture(descriptor).unwrap();
    let mut pre = EffectChainNode::new(background);
    pre.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    let preprocessed = graph.attach(pre).unwrap();
    let blended = graph
        .attach(BlendNode::new(
            preprocessed,
            foreground,
            Blend::new(BlendMode::Screen, 0.5).unwrap(),
        ))
        .unwrap();
    let mut post = EffectChainNode::new(blended);
    post.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    let output = graph.attach(post).unwrap();

    assert_ne!(output, blended);
    assert_eq!(graph.finish().unwrap().passes().len(), 5);
}

#[test]
fn facade_exposes_ordered_outputs_steps_and_unavailable_report() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = UnaryNode::new(
        input,
        GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()),
    )
    .attach(&mut graph)
    .unwrap();
    let plan = graph.finish().unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "image",
        OutputResource::Texture(output),
    )])
    .unwrap();

    assert_eq!(outputs.bindings()[0].name, "image");
    assert!(matches!(plan.steps()[0], PlanStep::Pass { .. }));
    assert!(matches!(
        ExecutionReport::unavailable().submissions,
        ReportValue::Unavailable(ReportUnavailable::NotExecuted)
    ));
    assert_eq!(
        TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: 1,
        }
        .halo_radius(),
        1
    );
}

#[cfg(feature = "onnx")]
#[test]
fn facade_exposes_cuda_zero_copy_contract_in_root_inference_and_graph_namespaces() {
    let runtime = motionforge::CudaZeroCopyRuntime::contract("test-runtime");
    assert_eq!(runtime.runtime_abi(), "test-runtime");

    let _: motionforge::CudaZeroCopyError = motionforge::CudaZeroCopyError::FeatureDisabled;
    let _: motionforge::inference::CudaZeroCopyCertificate;
    let _: motionforge::graph::CudaZeroCopyRuntime;
}
