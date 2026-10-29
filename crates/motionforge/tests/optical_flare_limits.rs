use motionforge::advanced::EffectError;
use motionforge::algorithms::{
    FlareColor, FlareElement, FlareSource, LensFlare, MAX_GPU_FLARE_ELEMENTS, lens_flare_rgba8,
};
use motionforge::graph::{OpticalFlareNode, RenderGraph};
use motionforge::{TextureDesc, TextureUsage};

fn flare_with_elements(count: usize) -> LensFlare {
    LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        (0..count)
            .map(|_| FlareElement::Glow {
                radius: 0.2,
                intensity: 0.1,
                color: FlareColor::WARM_WHITE,
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn gpu_graph_rejects_more_than_eight_flare_elements_without_mutating_graph() {
    let flare = flare_with_elements(9);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();

    let result = graph.attach(OpticalFlareNode::new(input, flare));
    assert!(
        result.is_err(),
        "GPU lowering must not silently ignore flare elements after the eighth"
    );
    assert!(matches!(
        result,
        Err(EffectError::TooManyFlareElements {
            actual: 9,
            maximum: MAX_GPU_FLARE_ELEMENTS
        })
    ));

    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty(), "rejected attachment added a pass");
    assert_eq!(
        plan.textures().len(),
        1,
        "rejected attachment added a texture"
    );
}

#[test]
fn cpu_flare_reference_keeps_support_for_more_than_eight_elements() {
    let input = vec![0; 17 * 9 * 4];
    let eight = flare_with_elements(8);
    let nine = flare_with_elements(9);

    let eight_output = lens_flare_rgba8(&input, 17, 9, &eight).unwrap();
    let nine_output = lens_flare_rgba8(&input, 17, 9, &nine).unwrap();
    let center_red = (4 * 17 + 8) * 4;

    assert_eq!(eight.elements().len(), 8);
    assert_eq!(nine.elements().len(), 9);
    assert!(
        nine_output[center_red] > eight_output[center_red],
        "CPU rendering must include the ninth configured element"
    );
}
