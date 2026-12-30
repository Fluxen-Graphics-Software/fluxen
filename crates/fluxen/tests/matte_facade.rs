//! Typed RGBA8 matte operations through the public facade.
use fluxen::algorithms::{Keyer, MatteError, Roto};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{PixelFormat, TextureDesc, TextureUsage};

#[cfg(feature = "wgpu")]
mod support;

const SQUARE: [[f32; 2]; 4] = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];

fn input(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    )
}

#[test]
fn rejects_invalid_controls_and_unusable_resources_without_partial_graphs() {
    for value in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert_eq!(Keyer::new([0; 3], value, 0.0), Err(MatteError::InvalidKey));
        assert_eq!(Keyer::new([0; 3], 0.0, value), Err(MatteError::InvalidKey));
    }
    for value in [-1.0, 257.0, f32::NAN] {
        assert_eq!(
            Roto::new(&SQUARE, true, value),
            Err(MatteError::InvalidFeather)
        );
    }
    for points in [
        vec![[0.0; 2]; 2],
        vec![[0.0; 2]; 33],
        vec![[0.0; 2], [0.5; 2], [1.0; 2]],
        vec![[0.0; 2], [0.0, 1.0], [1.1, 0.0]],
        vec![[0.0; 2], [0.0, 1.0], [f32::NAN, 0.0]],
    ] {
        assert_eq!(
            Roto::new(&points, false, 0.0),
            Err(MatteError::InvalidPolygon)
        );
    }
    let key = Keyer::new([255; 3], 1.0, 0.0).unwrap();
    let mask = Roto::new(&SQUARE, true, 256.0).unwrap();
    for desc in [
        TextureDesc {
            format: PixelFormat::R32Float,
            ..input(2, 2)
        },
        TextureDesc {
            usage: TextureUsage::COPY_DST,
            ..input(2, 2)
        },
    ] {
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(desc).unwrap();
        assert!(matches!(
            key.add_to_graph(&mut graph, source),
            Err(MatteError::Graph(_))
        ));
        assert!(matches!(
            mask.add_to_graph(&mut graph, source),
            Err(MatteError::Graph(_))
        ));
        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures().len(), 1);
        assert!(plan.passes().is_empty());
        assert_eq!(plan.shader_sources().count(), 0);
    }
}

#[test]
fn typed_passes_preserve_extent_and_encode_the_exact_parameter_blocks() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(input(17, 19)).unwrap();
    let key = Keyer::new([7, 51, 230], 0.2, 0.4).unwrap();
    let mask = Roto::new(&SQUARE, true, 2.0).unwrap();
    let keyed = key.add_to_graph(&mut graph, source).unwrap();
    let matte = mask.add_to_graph(&mut graph, source).unwrap();
    let plan = graph.finish().unwrap();
    let target = TextureDesc::rgba8_2d(
        17,
        19,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    assert_eq!(plan.textures().len(), 3);
    for (resource, id) in plan.textures().iter().skip(1).zip([keyed, matte]) {
        assert_eq!(resource.id, id);
        assert_eq!(resource.desc, target);
        assert!(!resource.external);
    }
    let [Pass::Compute(key_pass), Pass::Compute(roto_pass)] = plan.passes() else {
        panic!("expected two independent compute passes");
    };
    for (pass, shader, output) in [
        (key_pass, "fluxen.keyer.v1", keyed),
        (roto_pass, "fluxen.roto.v1", matte),
    ] {
        assert_eq!(pass.shader.as_str(), shader);
        assert!(
            plan.shader_source(&pass.shader)
                .unwrap()
                .contains("rgba8unorm")
        );
        assert_eq!(pass.reads, [source]);
        assert_eq!(pass.writes, [output]);
        assert_eq!(pass.workgroups, [2, 2, 1]);
    }
    let key_bytes: Vec<_> = [7.0_f32, 51.0, 230.0, 0.2, 0.4, 0.0, 0.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    assert_eq!(Keyer::UNIFORM_BYTES, 32);
    assert_eq!(key_pass.parameters, key_bytes);
    assert_eq!(Roto::UNIFORM_BYTES, 528);
    let mut polygon = vec![0_u8; 528];
    polygon[..4].copy_from_slice(&4_u32.to_ne_bytes());
    polygon[4..8].copy_from_slice(&1_u32.to_ne_bytes());
    polygon[8..12].copy_from_slice(&2.0_f32.to_ne_bytes());
    let edges = [
        [0.25_f32, 0.25, 0.75, 0.25],
        [0.75, 0.25, 0.75, 0.75],
        [0.75, 0.75, 0.25, 0.75],
        [0.25, 0.75, 0.25, 0.25],
    ];
    for (dst, v) in polygon[16..80]
        .chunks_exact_mut(4)
        .zip(edges.into_iter().flatten())
    {
        dst.copy_from_slice(&v.to_ne_bytes());
    }
    assert_eq!(roto_pass.parameters, polygon);
}

#[cfg(feature = "wgpu")]
#[test]
fn key_and_polygon_produce_independent_rgba8_readbacks() {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let mut graph = RenderGraph::new();
    let source = graph.import_texture(input(17, 19)).unwrap();
    let keyed = Keyer::new([0; 3], 0.2, 0.4)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap();
    let contour = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.25],
        [0.25, 0.25],
        [0.25, 1.0],
        [0.0, 1.0],
    ];
    let matte = Roto::new(&contour, false, 0.0)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("image", OutputResource::Texture(keyed)),
        OutputBinding::new("mask", OutputResource::Texture(matte)),
    ])
    .unwrap();
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "source",
        InputResource::Texture(source),
    )])
    .unwrap();
    let Some(mut session) = support::session_or_skip(GraphSession::new_with_inputs(
        graph, inputs, "source", outputs, 1,
    )) else {
        return;
    };
    let frame = FrameDesc {
        image: input(17, 19),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.5),
        index: 12,
    };
    let mut pixels = [[0, 0, 0, 220]; 17 * 19];
    pixels[1] = [51, 51, 51, 200];
    pixels[2] = [102, 102, 102, 180];
    pixels[3] = [153, 153, 153, 160];
    pixels[4] = [0, 255, 0, 120];
    pixels[322] = [255, 0, 0, 0];
    session
        .submit_inputs(
            frame,
            &[GraphSessionInput {
                name: "source",
                pixels: pixels.as_flattened(),
            }],
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, frame);
    let [image, mask] = batch.outputs.as_slice() else {
        panic!("expected image and mask");
    };
    for (output, name, texture) in [(image, "image", keyed), (mask, "mask", matte)] {
        assert_eq!(output.name, name);
        assert_eq!(output.resource, OutputResource::Texture(texture));
    }
    let GraphOutputValue::Texture { pixels: rgba, .. } = &image.value else {
        panic!("expected the keyed texture");
    };
    let GraphOutputValue::Texture {
        pixels: coverage, ..
    } = &mask.value
    else {
        panic!("expected the matte texture");
    };
    let mut expected = pixels;
    for pixel in &mut expected {
        pixel[3] = 0;
    }
    expected[2][3] = 90;
    expected[3][3] = 160;
    expected[4][3] = 113;
    assert_eq!(rgba.as_slice(), expected.as_flattened());
    assert_eq!(coverage.len(), 17 * 19 * 4);
    for (index, pixel) in coverage.chunks_exact(4).enumerate() {
        let (x, y) = (index % 17, index / 17);
        let value = if x < 4 || y < 5 { 255 } else { 0 };
        assert_eq!(pixel, &[value; 4], "coverage at ({x}, {y})");
    }
}
