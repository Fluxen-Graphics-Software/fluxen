use motionforge::{
    EffectChain, GaussianBlur, GaussianBlurEffect, RenderGraph, ShaderId, SobelEffect, TextureDesc,
    TextureUsage,
};

#[test]
fn application_code_can_build_a_graph_through_motionforge_only() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();

    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    effects.push(SobelEffect);
    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        ShaderId::new("motionforge.test").as_str(),
        "motionforge.test"
    );
}
