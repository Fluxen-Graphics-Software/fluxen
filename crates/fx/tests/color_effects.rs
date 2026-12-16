use motionforge_algorithms::{
    BrightnessContrast, ColorGrade, Curves, Exposure, Gamma, GaussianBlur, HueRotate, Levels,
    LiftGammaGain, Lut3d, Saturation, Sharpen, Vibrance, WhiteBalance,
};
use motionforge_core::{Extent, TextureDesc, TextureUsage};
use motionforge_fx::{
    BrightnessContrastEffect, ColorGradeEffect, CurvesEffect, DispatchShape, EffectChain,
    ExposureEffect, GammaEffect, GaussianBlurEffect, HueRotateEffect, LevelsEffect,
    LiftGammaGainEffect, Lut3dEffect, SaturationEffect, ShaderEffect, SharpenEffect,
    VibranceEffect, WhiteBalanceEffect,
};
use motionforge_gpu::{Pass, RenderGraph};

#[test]
fn color_effects_compose_as_portable_graph_nodes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(LevelsEffect::new(Levels::default()));
    chain.push(ExposureEffect::new(Exposure::new(0.5).unwrap()));
    chain.push(BrightnessContrastEffect::new(
        BrightnessContrast::new(0.05, 1.1).unwrap(),
    ));

    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.shader_sources().count(), 1);
    assert_eq!(
        plan.shader_sources().next().unwrap().0.as_str(),
        "motionforge.color-grade-chain"
    );
}

#[test]
fn existing_effects_remain_composable_with_color_effects() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(LevelsEffect::new(Levels::default()));
    chain.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));

    chain.build(&mut graph, input).unwrap();
    assert_eq!(graph.finish().unwrap().passes().len(), 3);
}

#[test]
fn professional_color_effects_compose_as_public_nodes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(GammaEffect::new(Gamma::new(1.1).unwrap()));
    chain.push(WhiteBalanceEffect::new(
        WhiteBalance::new(7200.0, 0.05).unwrap(),
    ));
    chain.push(LiftGammaGainEffect::new(
        LiftGammaGain::new([0.0; 3], [1.0; 3], [1.0; 3]).unwrap(),
    ));
    chain.push(SaturationEffect::new(Saturation::new(1.1).unwrap()));
    chain.push(VibranceEffect::new(Vibrance::new(0.2).unwrap()));
    chain.push(HueRotateEffect::new(HueRotate::new(10.0).unwrap()));

    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.shader_sources().count(), 1);
    assert_eq!(
        plan.shader_sources().next().unwrap().0.as_str(),
        "motionforge.color-grade-chain"
    );
}

#[test]
fn non_canonical_color_order_remains_a_semantic_barrier() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(GammaEffect::new(Gamma::new(1.1).unwrap()));
    chain.push(LevelsEffect::new(Levels::default()));

    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.shader_sources().count(), 2);
}

#[test]
fn curves_are_available_as_a_backend_neutral_effect_node() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(CurvesEffect::new(
        Curves::new(
            [0.0, 0.1, 0.5, 0.9, 1.0],
            [0.0, 0.2, 0.5, 0.8, 1.0],
            [0.0; 5],
        )
        .unwrap(),
    ));
    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.shader_sources().count(), 1);
}

#[test]
fn color_grade_is_one_fused_graph_node() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let grade = ColorGrade::builder()
        .gamma(Gamma::new(1.1).unwrap())
        .white_balance(WhiteBalance::new(7200.0, 0.05).unwrap())
        .saturation(Saturation::new(1.1).unwrap())
        .build();
    let mut chain = EffectChain::new();
    chain.push(ColorGradeEffect::new(grade));

    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.shader_sources().count(), 1);
}

#[test]
fn color_grade_with_lut_remains_one_compute_pass_plus_one_upload() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(ColorGradeEffect::new(ColorGrade::default()).with_lut(Lut3d::identity(2).unwrap()));

    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 2);
    assert!(matches!(plan.passes()[0], Pass::Upload { .. }));
    match &plan.passes()[1] {
        Pass::Compute(pass) => assert_eq!(pass.reads.len(), 2),
        pass => panic!("expected LUT compute pass, got {pass:?}"),
    }
}

#[test]
fn shader_effect_builds_a_3d_dispatch_through_the_public_effect_contract() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_3d(
            17,
            9,
            5,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let shape = DispatchShape::new([8, 4, 2]).unwrap();
    assert_eq!(shape.workgroups(Extent::new_3d(17, 9, 5)), [3, 3, 3]);

    let mut chain = EffectChain::new();
    chain.push(
        ShaderEffect::new("test.volume", "volume shader")
            .with_parameters(vec![0; 16])
            .with_dispatch_shape(shape),
    );

    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    let workgroups = match &plan.passes()[0] {
        motionforge_gpu::Pass::Compute(pass) => pass.workgroups,
        motionforge_gpu::Pass::Upload { .. }
        | motionforge_gpu::Pass::BufferUpload { .. }
        | motionforge_gpu::Pass::BufferCompute(_)
        | motionforge_gpu::Pass::IndirectBufferCompute(_)
        | motionforge_gpu::Pass::MixedCompute(_)
        | motionforge_gpu::Pass::ExternalInference(_)
        | motionforge_gpu::Pass::CopyTexture { .. } => panic!("expected a compute pass"),
    };
    assert_eq!(workgroups, [3, 3, 3]);
}

#[test]
fn lut_effect_declares_a_3d_sampled_resource_without_extra_compute_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(Lut3dEffect::new(Lut3d::identity(2).unwrap()));

    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.shader_sources().count(), 1);
}

#[test]
fn sharpen_is_a_single_public_compute_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(SharpenEffect::new(Sharpen::new(0.8).unwrap()));
    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
}
