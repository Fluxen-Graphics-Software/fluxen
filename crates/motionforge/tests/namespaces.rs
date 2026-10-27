use motionforge::advanced::EffectChain;
use motionforge::algorithms::{Blend, BlendMode, GaussianBlur};
use motionforge::effects::GaussianBlurEffect;
use motionforge::graph::{
    BlendNode, Executor, GraphNode, RenderGraph, SubmissionStatus, UnaryNode,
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
fn graph_namespace_exposes_multi_input_blending() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let background = graph.import_texture(descriptor).unwrap();
    let foreground = graph.import_texture(descriptor).unwrap();
    let config = Blend::new(BlendMode::Screen, 0.75).unwrap();

    let output = BlendNode::new(background, foreground, config)
        .attach(&mut graph)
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
