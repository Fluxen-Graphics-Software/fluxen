//! Public, scene-linear float operators and independent readback cases.
use fluxen::algorithms::{
    FloatExposure, FloatImageError, FloatOver, FloatPlanarPin, ProjectiveWarp,
};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{TextureDesc, TextureUsage};

#[cfg(feature = "wgpu")]
mod support;

const EXTENT: [u32; 2] = [17, 3];

fn source() -> TextureDesc {
    TextureDesc::rgba32_float_2d(17, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
}

fn pin() -> FloatPlanarPin {
    let map = ProjectiveWarp::new([1., 0., -0.5, 0., 1., 0., 0., 0., 1.]).unwrap();
    FloatPlanarPin::new(map, EXTENT).unwrap()
}

#[test]
fn invalid_controls_and_inputs_leave_the_graph_untouched() {
    for stops in [-3.01, 3.01, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            FloatExposure::new(stops),
            Err(FloatImageError::InvalidStops)
        ));
    }
    for opacity in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            FloatOver::new(opacity),
            Err(FloatImageError::InvalidOpacity)
        ));
    }
    for matrix in [
        [1., 0., 0., 0., 1., 0., -0.125, 0., 1.],
        [1., 0., 0., 0., 1., 0., 0., 0., 0.],
        [1., 0., f32::NAN, 0., 1., 0., 0., 0., 1.],
    ] {
        assert!(matches!(
            FloatPlanarPin::new(ProjectiveWarp { matrix }, EXTENT),
            Err(FloatImageError::InvalidProjection)
        ));
    }
    assert!(FloatPlanarPin::new(ProjectiveWarp::identity(), [0, 3]).is_err());
    let mut graph = RenderGraph::new();
    let a = graph.import_texture(source()).unwrap();
    let b = graph
        .import_texture(TextureDesc::rgba32_float_2d(16, 3, source().usage))
        .unwrap();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, source().usage))
        .unwrap();
    let unsampled = graph
        .import_texture(TextureDesc::rgba32_float_2d(17, 3, TextureUsage::COPY_DST))
        .unwrap();
    let over = FloatOver::new(1.).unwrap();
    assert!(over.add_to_graph(&mut graph, a, a, a, Some(b)).is_err());
    assert!(over.add_to_graph(&mut graph, a, a, mask, None).is_err());
    assert!(pin().add_to_graph(&mut graph, b).is_err());
    assert!(
        FloatExposure::new(-3.)
            .unwrap()
            .add_to_graph(&mut graph, unsampled)
            .is_err()
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 4);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
}

#[test]
fn graph_layout_retains_float_bindings_and_uniforms() {
    let mut graph = RenderGraph::new();
    let [a, b, matte, holdout] = std::array::from_fn(|_| graph.import_texture(source()).unwrap());
    let exposure = FloatExposure::new(3.)
        .unwrap()
        .add_to_graph(&mut graph, a)
        .unwrap();
    let warped = pin().add_to_graph(&mut graph, exposure).unwrap();
    let over = FloatOver::new(0.5).unwrap();
    let unblocked = over
        .add_to_graph(&mut graph, warped, b, matte, None)
        .unwrap();
    let blocked = over
        .add_to_graph(&mut graph, warped, b, matte, Some(holdout))
        .unwrap();
    let plan = graph.finish().unwrap();
    let target = TextureDesc::rgba32_float_2d(
        17,
        3,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    let specs = [
        (
            "fluxen.float-exposure.v1",
            vec![a],
            exposure,
            vec![8., 0., 0., 0.],
        ),
        (
            "fluxen.float-planar-pin.v1",
            vec![exposure],
            warped,
            vec![1., 0., -0.5, 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        ),
        (
            "fluxen.float-over.v1",
            vec![warped, b, matte, matte],
            unblocked,
            vec![0.5, 0., 0., 0.],
        ),
        (
            "fluxen.float-over.v1",
            vec![warped, b, matte, holdout],
            blocked,
            vec![0.5, 1., 0., 0.],
        ),
    ];
    assert_eq!(plan.passes().len(), specs.len());
    assert_eq!(plan.textures().len(), 8);
    assert_eq!(plan.shader_sources().count(), 3);
    for ((pass, resource), (shader, reads, output, uniforms)) in
        plan.passes().iter().zip(&plan.textures()[4..]).zip(specs)
    {
        let Pass::Compute(pass) = pass else {
            panic!("expected a compute dispatch")
        };
        assert_eq!(pass.shader.as_str(), shader);
        assert!(
            plan.shader_source(&pass.shader)
                .unwrap()
                .contains("rgba32float")
        );
        assert_eq!(pass.reads, reads);
        assert_eq!(pass.writes, [output]);
        assert_eq!(
            pass.parameters,
            uniforms
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(pass.workgroups, [2, 1, 1]);
        assert_eq!(resource.id, output);
        assert_eq!(resource.desc, target);
        assert!(!resource.external);
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn readback_preserves_hdr_straight_alpha_and_transparent_borders() {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let mut graph = RenderGraph::new();
    let [a, b, matte, holdout] = std::array::from_fn(|_| graph.import_texture(source()).unwrap());
    let exposure = FloatExposure::new(1.)
        .unwrap()
        .add_to_graph(&mut graph, a)
        .unwrap();
    let warped = pin().add_to_graph(&mut graph, a).unwrap();
    let offset = ProjectiveWarp::new([1., 0., -1., 0., 1., 0., 0., 0., 1.]).unwrap();
    let shifted = FloatPlanarPin::new(offset, EXTENT)
        .unwrap()
        .add_to_graph(&mut graph, a)
        .unwrap();
    let over = FloatOver::new(0.5).unwrap();
    let plain = over.add_to_graph(&mut graph, a, b, matte, None).unwrap();
    let blocked = over
        .add_to_graph(&mut graph, a, b, matte, Some(holdout))
        .unwrap();
    let names = ["front", "back", "matte", "holdout"];
    let inputs = GraphInputs::try_new(
        names
            .into_iter()
            .zip([a, b, matte, holdout])
            .map(|(name, id)| InputBinding::new(name, InputResource::Texture(id)))
            .collect(),
    )
    .unwrap();
    let targets = [
        ("gain", exposure),
        ("pin", warped),
        ("shift", shifted),
        ("plain", plain),
        ("blocked", blocked),
    ];
    let outputs = GraphOutputs::try_new(
        targets
            .into_iter()
            .map(|(name, id)| OutputBinding::new(name, OutputResource::Texture(id)))
            .collect(),
    )
    .unwrap();
    let Some(mut session) = support::session_or_skip(GraphSession::new_with_inputs(
        graph, inputs, "front", outputs, 1,
    )) else {
        return;
    };
    let frame = FrameDesc {
        image: source(),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        index: 9,
        timestamp: Timestamp(0.25),
    };
    let front = [4.000_976_6_f32, -2.25, 0.125, 1.];
    let back = [1., 3., -1., 0.5];
    let mut planes = [
        [front; 51],
        [back; 51],
        [[0., 0., 0., 1.]; 51],
        [[8., 0., 0., 0.5]; 51],
    ];
    for y in 0..3 {
        let i = y * 17;
        planes[0][i + 1] = [100., 200., -4., 0.];
        planes[0][i + 2] = [8., 0., -2., 0.25];
        planes[1][i + 1][3] = 0.;
        planes[1][i + 2][3] = 0.;
        planes[2][i + 3] = [1., 1., 1., 0.];
        planes[3][i + 4][3] = 1.;
    }
    let bytes = planes.map(|plane| {
        plane
            .into_iter()
            .flatten()
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>()
    });
    let uploads = std::array::from_fn::<_, 4, _>(|i| GraphSessionInput {
        name: names[i],
        pixels: &bytes[i],
    });
    session.submit_inputs(frame, &uploads).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, frame);
    assert_eq!(batch.outputs.len(), targets.len());
    let target_desc = TextureDesc::rgba32_float_2d(
        17,
        3,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    for (output, (name, id)) in batch.outputs.iter().zip(targets) {
        assert_eq!(output.name, name);
        assert_eq!(output.resource, OutputResource::Texture(id));
        let GraphOutputValue::Texture { pixels, descriptor } = &output.value else {
            panic!("expected a float image");
        };
        assert_eq!(*descriptor, target_desc);
        assert_eq!(pixels.len(), 51 * 16);
        for (i, bytes) in pixels.chunks_exact(16).enumerate() {
            let x = i % 17;
            let expected = match (name, x) {
                ("gain", 1) => [200., 400., -8., 0.],
                ("gain", 2) => [16., 0., -4., 0.25],
                ("gain", _) => [8.001_953, -4.5, 0.25, 1.],
                ("shift", 0 | 2) => [0.; 4],
                ("shift", 3) => [8., 0., -2., 0.25],
                ("shift", _) => front,
                ("pin", 0 | 1) => [front[0], -2.25, 0.125, 0.5],
                ("pin", 2) => [8., 0., -2., 0.125],
                // The half-pixel tap combines alpha 1/4 and 1, so straight RGB weights are 1:4.
                ("pin", 3) => [4.8_f32 + 0.000_781_25, -1.8, -0.3, 0.625],
                ("pin", _) => front,
                ("plain" | "blocked", 1) => [0.; 4],
                ("plain", 2) => [8., 0., -2., 0.125],
                ("blocked", 2) => [8., 0., -2., 0.0625],
                ("plain" | "blocked", 3) | ("blocked", 4) => back,
                // Straight color ratios are 2:1 and 2:3 respectively.
                ("plain", _) => [3.000_651, -0.5, -0.25, 0.75],
                ("blocked", _) => [2.200_390_6, 0.9, -0.55, 0.625],
                _ => unreachable!(),
            };
            for (c, (component, wanted)) in bytes.chunks_exact(4).zip(expected).enumerate() {
                let actual = f32::from_ne_bytes(component.try_into().unwrap());
                let ulps = if c == 3 || name == "gain" { 0 } else { 2 };
                assert!(
                    actual.is_finite() && actual.to_bits().abs_diff(wanted.to_bits()) <= ulps,
                    "{name} pixel {i} channel {c}: got {actual}, expected {wanted}"
                );
            }
        }
    }
}
