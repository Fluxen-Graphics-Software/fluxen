use fluxen::advanced::EffectChain;
use fluxen::algorithms::{Blend, BlendMode, GaussianBlur};
use fluxen::effects::GaussianBlurEffect;
use fluxen::graph::{
    AutoTilePolicy, BlendNode, EffectChainNode, ExecutionReport, ExecutionSelection, Executor,
    GraphNode, GraphOutputs, OutputBinding, OutputResource, PlanStep, PointwiseOperation,
    PointwiseSemantics, RenderGraph, ReportUnavailable, ReportValue, SubmissionStatus,
    TilePassCompatibility, TileShape, UnaryNode,
};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use fluxen::testing::{TraceBackend, TraceEvent};

#[test]
fn graph_builder_contracts_share_identity_across_facade_paths() {
    use std::any::TypeId;

    use fluxen::graph::{GraphError, GraphNode};

    assert_eq!(
        TypeId::of::<RenderGraph>(),
        TypeId::of::<fluxen::RenderGraph>()
    );
    assert_eq!(
        TypeId::of::<RenderGraph>(),
        TypeId::of::<fluxen::gpu::RenderGraph>()
    );
    assert_eq!(
        TypeId::of::<GraphError>(),
        TypeId::of::<fluxen::GraphError>()
    );
    assert_eq!(
        TypeId::of::<GraphError>(),
        TypeId::of::<fluxen::gpu::GraphError>()
    );
    assert_eq!(
        TypeId::of::<dyn GraphNode<Output = (), Error = GraphError>>(),
        TypeId::of::<dyn fluxen::gpu::GraphNode<Output = (), Error = GraphError>>()
    );
}

#[test]
fn graph_signatures_and_advanced_bridges_keep_their_type_identity() {
    use std::any::TypeId;

    use fluxen::advanced::{HostStagedExecutionWithBridge, HostTensorBridge};
    use fluxen::graph::{AllocationAliasDecision, AllocationAliasError, ScalarType, TensorLayout};
    use fluxen::testing::TraceError;

    type AliasResult = Result<AllocationAliasDecision, AllocationAliasError>;
    type LegacyAliasResult =
        Result<fluxen::gpu::AllocationAliasDecision, fluxen::gpu::AllocationAliasError>;
    type BridgeResult = HostStagedExecutionWithBridge<TraceError, TraceError, TraceError>;
    type LegacyBridgeResult =
        fluxen::gpu::HostStagedExecutionWithBridge<TraceError, TraceError, TraceError>;

    assert_eq!(
        TypeId::of::<AliasResult>(),
        TypeId::of::<LegacyAliasResult>()
    );
    assert_eq!(
        TypeId::of::<ScalarType>(),
        TypeId::of::<fluxen::ScalarType>()
    );
    assert_eq!(
        TypeId::of::<TensorLayout>(),
        TypeId::of::<fluxen::TensorLayout>()
    );
    assert_eq!(
        TypeId::of::<BridgeResult>(),
        TypeId::of::<LegacyBridgeResult>()
    );
    assert_eq!(
        TypeId::of::<dyn HostTensorBridge<TraceBackend, Error = TraceError>>(),
        TypeId::of::<dyn fluxen::gpu::HostTensorBridge<TraceBackend, Error = TraceError>>()
    );
}

#[test]
fn graph_contracts_share_identity_with_the_existing_facade_exports() {
    use std::any::TypeId;
    assert_eq!(
        TypeId::of::<fluxen::graph::BackendCapabilities>(),
        TypeId::of::<fluxen::BackendCapabilities>()
    );
    assert_eq!(
        TypeId::of::<fluxen::graph::BufferId>(),
        TypeId::of::<fluxen::BufferId>()
    );
    assert_eq!(
        TypeId::of::<fluxen::graph::StepId>(),
        TypeId::of::<fluxen::StepId>()
    );
    assert_eq!(
        TypeId::of::<fluxen::graph::StepId>(),
        TypeId::of::<fluxen::gpu::StepId>()
    );
    assert_eq!(
        TypeId::of::<PlanStep<'static>>(),
        TypeId::of::<fluxen::PlanStep<'static>>()
    );
    assert_eq!(
        TypeId::of::<PlanStep<'static>>(),
        TypeId::of::<fluxen::gpu::PlanStep<'static>>()
    );
    assert_eq!(
        TypeId::of::<fluxen::graph::PlanSteps<'static>>(),
        TypeId::of::<fluxen::PlanSteps<'static>>()
    );
    assert_eq!(
        TypeId::of::<fluxen::graph::PlanSteps<'static>>(),
        TypeId::of::<fluxen::gpu::PlanSteps<'static>>()
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn graph_sessions_and_wrapped_errors_are_available_under_graph() {
    use fluxen::graph::{GraphError, GraphOutputBatch, GraphSession, ProcessingSessionError};
    use std::{any::TypeId, error::Error};
    assert_eq!(
        TypeId::of::<GraphSession>(),
        TypeId::of::<fluxen::GraphSession>()
    );
    assert_eq!(
        TypeId::of::<GraphOutputBatch>(),
        TypeId::of::<fluxen::GraphOutputBatch>()
    );
    let error = ProcessingSessionError::from(GraphError::EmptyOutputSelection);
    assert!(matches!(
        error.source().and_then(|e| e.downcast_ref::<GraphError>()),
        Some(GraphError::EmptyOutputSelection)
    ));
}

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
    assert!(fluxen::algorithms::shaders::CURVES_WGSL.contains("@compute"));
}

#[cfg(feature = "ffmpeg")]
#[test]
fn io_namespace_exposes_a_typed_single_png_output() {
    let output = fluxen::io::Output::Image {
        path: "result.png".into(),
        format: fluxen::io::StillImageFormat::Png,
    };
    assert!(matches!(output, fluxen::io::Output::Image { .. }));
    assert_eq!(fluxen::io::StillImageFormat::Png.extension(), "png");
}

#[test]
fn graph_namespace_exposes_custom_pointwise_semantics() {
    let semantics = PointwiseSemantics::for_operation(PointwiseOperation::Exposure);
    assert_eq!(semantics.operation, PointwiseOperation::Exposure);
    assert!(!semantics.side_effects);

    let mut graph = RenderGraph::new();
    graph
        .register_pointwise_wgsl(
            fluxen::graph::ShaderId::new("test.exposure"),
            "@compute @workgroup_size(1) fn main() {}",
            semantics,
        )
        .unwrap();
}

#[test]
fn graph_tile_types_keep_their_legacy_identity() {
    use fluxen::graph::{
        Roi, RoiError, TileCoord, TileDispatch, TileError, TileGrid, TileGridError, TileIter,
        TilePass, TileWindow,
    };
    use std::any::TypeId;

    type Schedule = (
        Roi,
        RoiError,
        TileCoord,
        TileError,
        TileGrid,
        TileGridError,
        TileIter,
        TileWindow,
        TilePass,
        TileDispatch,
    );
    type LegacySchedule = (
        fluxen::Roi,
        fluxen::RoiError,
        fluxen::TileCoord,
        fluxen::TileError,
        fluxen::TileGrid,
        fluxen::TileGridError,
        fluxen::TileIter,
        fluxen::TileWindow,
        fluxen::gpu::TilePass,
        fluxen::gpu::TileDispatch,
    );
    assert_eq!(TypeId::of::<Schedule>(), TypeId::of::<LegacySchedule>());
}

#[test]
fn graph_namespace_exposes_automatic_execution_selection() {
    use fluxen::graph::{
        BorderPolicy, Roi, TileCoord, TileDispatch, TileGrid, TileIter, TilePass, TileWindow,
    };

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
    let shader = fluxen::graph::ShaderId::new("motionforge.tileable.copy");
    graph
        .add_compute_pass(fluxen::graph::ComputePass {
            label: "tileable facade copy".into(),
            shader: shader.clone(),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let policy = AutoTilePolicy::new(
        1,
        TileShape::new(3, 3, 1).unwrap(),
        Roi::new(0, 0, 8, 8).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(policy.max_output_bytes, 1);
    let ExecutionSelection::Tiled(tiles) = plan.select_execution(output, policy).unwrap() else {
        panic!("a 256-byte output exceeds the one-byte threshold");
    };
    let grid: TileGrid = tiles.grid();
    let coords: TileIter = grid.tiles();
    let windows: &[TileWindow] = tiles.windows();
    let passes: &[TilePass] = tiles.tile_passes();
    let dispatches: &[TileDispatch] = tiles.dispatches();
    assert_eq!(tiles.output(), output);
    assert_eq!(passes.len(), 1);
    assert_eq!(passes[0].pass_index, 0);
    assert_eq!(passes[0].shader, shader);
    assert_eq!(
        passes[0].compatibility,
        TilePassCompatibility::Pointwise {
            workgroup_size: [16, 16, 1]
        }
    );
    assert_eq!((windows.len(), dispatches.len()), (9, 9));
    assert!(coords.eq(windows.iter().map(|window| window.coord)));
    for (index, dispatch) in dispatches.iter().enumerate() {
        assert_eq!(dispatch.tile_index(), index);
        assert_eq!(dispatch.pass_index(), 0);
        assert_eq!(dispatch.window(), windows[index]);
        assert_eq!(dispatch.border_policy(), BorderPolicy::Clamp);
        assert_eq!(dispatch.workgroups(), [1, 1, 1]);
    }
    let corner = TileWindow {
        coord: TileCoord { x: 2, y: 2 },
        core: Roi::new(6, 6, 2, 2).unwrap(),
        source: Roi::new(5, 5, 3, 3).unwrap(),
        padding: [0, 0, 1, 1],
    };
    assert_eq!(windows[8], corner);
    let partial = plan
        .lower_tiles(output, grid, Roi::new(7, 7, 2, 2).unwrap())
        .unwrap();
    assert_eq!(partial.windows(), &[corner]);
    assert_eq!(partial.dispatches().len(), 1);
    assert_eq!(partial.dispatches()[0].tile_index(), 0);
    assert_eq!(partial.dispatches()[0].window(), corner);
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
    fn first_step(plan: &fluxen::graph::RenderPlan) -> Option<PlanStep<'_>> {
        let steps: fluxen::graph::PlanSteps<'_> = plan.steps();
        steps.get(0)
    }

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
    assert!(matches!(first_step(&plan), Some(PlanStep::Pass { .. })));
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
    let runtime = fluxen::CudaZeroCopyRuntime::contract("test-runtime");
    assert_eq!(runtime.runtime_abi(), "test-runtime");

    let _: fluxen::CudaZeroCopyError = fluxen::CudaZeroCopyError::FeatureDisabled;
    let _: fluxen::inference::CudaZeroCopyCertificate;
    let _: fluxen::graph::CudaZeroCopyRuntime;
}
