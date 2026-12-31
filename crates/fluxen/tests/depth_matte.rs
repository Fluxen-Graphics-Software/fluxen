//! Direct camera-depth to coverage through the public graph facade.
use fluxen::algorithms::scene::{DepthMatte, DepthMatteError};
use fluxen::graph::{GraphError, Pass, RenderGraph, ShaderId};
use fluxen::prelude::{PixelFormat, TextureDesc, TextureUsage};
use fluxen::{AlphaMode, ChannelRole, ColorMetadata, ColorSpace, ImageDesc, ImageKind};

#[cfg(feature = "wgpu")]
mod support;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 9;

fn depth() -> ImageDesc {
    ImageDesc::new(
        TextureDesc {
            format: PixelFormat::R32Float,
            ..TextureDesc::rgba8_2d(
                WIDTH,
                HEIGHT,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            )
        },
        ImageKind::Depth,
        ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        vec![ChannelRole::Depth],
    )
    .unwrap()
}

#[test]
fn limits_and_feather_are_bounded_before_attachment() {
    for (near, far, feather) in [
        (0., 5., 1.),
        (2., 2., 0.),
        (4., 2., 0.),
        (2., 100001., 0.),
        (f32::NAN, 5., 0.),
        (2., f32::INFINITY, 0.),
        (2., 6., -1.),
        (2., 6., 2.01),
        (2., 6., f32::NAN),
        (2., 6., f32::INFINITY),
        (2., 6., f32::MIN_POSITIVE),
        (0.001, 100000., 50000.),
    ] {
        assert!(DepthMatte::new(near, far, feather, false).is_err());
    }
    assert!(matches!(
        DepthMatte::new(2., 1., 0., false),
        Err(DepthMatteError::Limits)
    ));
    assert!(matches!(
        DepthMatte::new(2., 6., -1., false),
        Err(DepthMatteError::Feather)
    ));
    assert!(DepthMatte::new(0.001, 100000., 0., false).is_ok());
    assert!(DepthMatte::new(2., 6., 2., true).is_ok());
}

#[test]
fn rejects_unusable_inputs_without_graph_mutation() {
    let desc = depth().texture;
    for input in [
        TextureDesc {
            format: PixelFormat::Rgba8,
            ..desc
        },
        TextureDesc {
            format: PixelFormat::R16Float,
            ..desc
        },
        TextureDesc {
            usage: TextureUsage::COPY_DST,
            ..desc
        },
        TextureDesc {
            mip_levels: 2,
            ..desc
        },
        TextureDesc {
            array_layers: 2,
            ..desc
        },
    ] {
        let mut graph = RenderGraph::new();
        let source = graph
            .import_image(ImageDesc {
                texture: input,
                ..depth()
            })
            .unwrap();
        let matte = DepthMatte::new(2., 6., 1., false).unwrap();
        assert!(matte.add_to_graph(&mut graph, source).is_err());
        let plan = graph.finish().unwrap();
        assert_eq!(plan.textures().len(), 1);
        assert!(plan.passes().is_empty());
        assert_eq!(plan.shader_sources().count(), 0);
    }

    for metadata in [
        ImageDesc {
            kind: ImageKind::Generic,
            ..depth()
        },
        ImageDesc {
            channels: vec![ChannelRole::Luminance],
            ..depth()
        },
        ImageDesc {
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            ..depth()
        },
        ImageDesc {
            color: ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Straight,
            },
            ..depth()
        },
    ] {
        let mut graph = RenderGraph::new();
        let source = graph.import_image(metadata).unwrap();
        let matte = DepthMatte::new(2., 6., 1., false).unwrap();
        assert!(matte.add_to_graph(&mut graph, source).is_err());
        assert!(graph.finish().unwrap().passes().is_empty());
    }

    let mut graph = RenderGraph::new();
    let raw = graph.import_texture(desc).unwrap();
    let matte = DepthMatte::new(2., 6., 1., false).unwrap();
    assert!(matte.add_to_graph(&mut graph, raw).is_err());
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[test]
fn conflicting_shader_does_not_leave_a_partial_attachment() {
    let mut graph = RenderGraph::new();
    let source = graph.import_image(depth()).unwrap();
    let shader = ShaderId::new("fluxen.depth-matte.v1");
    graph
        .register_wgsl(shader, "@compute @workgroup_size(1) fn main() {}")
        .unwrap();
    let error = DepthMatte::new(2., 6., 1., true)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap_err();
    assert!(matches!(
        error,
        DepthMatteError::Graph(fluxen::algorithms::scene::SceneGraphError::Graph(
            GraphError::ShaderSourceConflict { .. }
        ))
    ));
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 1);
}

#[test]
fn typed_depth_drives_a_single_straight_alpha_pass() {
    let mut graph = RenderGraph::new();
    let source = graph.import_image(depth()).unwrap();
    let output = DepthMatte::new(2., 6., 1., true)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap();
    let image = graph.image_desc(output).unwrap();
    assert_eq!(image.texture.format, PixelFormat::Rgba8);
    assert_eq!(image.texture.extent, depth().texture.extent);
    assert_eq!(image.kind, ImageKind::Mask);
    assert_eq!(image.color.color_space, ColorSpace::Linear);
    assert_eq!(image.color.alpha_mode, AlphaMode::Straight);
    assert_eq!(
        image.channels,
        [
            ChannelRole::Red,
            ChannelRole::Green,
            ChannelRole::Blue,
            ChannelRole::Alpha
        ]
    );
    assert_eq!(
        image.texture.usage,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC
    );
    let plan = graph.finish().unwrap();
    let [Pass::Compute(pass)] = plan.passes() else {
        panic!("expected one matte pass");
    };
    assert_eq!(pass.shader.as_str(), "fluxen.depth-matte.v1");
    assert_eq!(pass.reads, [source]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    let expected: Vec<_> = [2., 6., 1., 1.]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    assert_eq!(pass.parameters, expected);
}

#[cfg(feature = "wgpu")]
#[test]
fn odd_raster_depth_readback_has_exact_misses_endpoints_and_smooth_edges() {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{FrameDesc, Timestamp};

    // Independent coverage bytes for hard, feathered and inverted feathered masks.
    let samples = [
        (0., [0, 0, 0]),
        (-0., [0, 0, 0]),
        (-2., [0, 0, 0]),
        #[cfg(target_os = "macos")]
        (f32::INFINITY, [0, 0, 0]),
        #[cfg(target_os = "macos")]
        (f32::NEG_INFINITY, [0, 0, 0]),
        #[cfg(target_os = "macos")]
        (f32::NAN, [0, 0, 0]),
        #[cfg(target_os = "macos")]
        (f32::from_bits(1), [0, 0, 255]),
        (f32::MAX, [0, 0, 255]),
        (1., [0, 0, 255]),
        (2., [255, 0, 255]),
        (2.25, [255, 40, 215]),
        (2.5, [255, 128, 128]),
        (2.75, [255, 215, 40]),
        (3., [255, 255, 0]),
        (4., [255, 255, 0]),
        (5., [255, 255, 0]),
        (5.25, [255, 215, 40]),
        (5.5, [255, 128, 128]),
        (5.75, [255, 40, 215]),
        (6., [255, 0, 255]),
        (7., [0, 0, 255]),
    ];
    let mut graph = RenderGraph::new();
    let input = depth();
    let source = graph.import_image(input.clone()).unwrap();
    let inputs =
        GraphInputs::try_new(vec![InputBinding::new("z", InputResource::Texture(source))]).unwrap();
    let mut bindings = Vec::new();
    for (name, feather, invert) in [
        ("hard", 0., false),
        ("soft", 1., false),
        ("inverse", 1., true),
    ] {
        let output = DepthMatte::new(2., 6., feather, invert)
            .unwrap()
            .add_to_graph(&mut graph, source)
            .unwrap();
        bindings.push(OutputBinding::new(name, OutputResource::Texture(output)));
    }
    let outputs = GraphOutputs::try_new(bindings).unwrap();
    let Some(mut session) = support::session_or_skip(GraphSession::new_with_inputs(
        graph, inputs, "z", outputs, 1,
    )) else {
        return;
    };
    let frame = FrameDesc {
        image: input.texture,
        color: input.color,
        timestamp: Timestamp(0.5),
        index: 12,
    };
    let count = (WIDTH * HEIGHT) as usize;
    let expected = |index: usize| {
        if index == count - 1 {
            (2.75, [255, 215, 40])
        } else {
            samples[index % samples.len()]
        }
    };
    let bytes: Vec<_> = (0..count)
        .flat_map(|index| expected(index).0.to_le_bytes())
        .collect();
    session
        .submit_inputs(
            frame,
            &[GraphSessionInput {
                name: "z",
                pixels: &bytes,
            }],
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "DepthMatte readback timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, frame);
    assert_eq!(batch.outputs.len(), 3);
    for (index, output) in batch.outputs.iter().enumerate() {
        assert_eq!(output.name, ["hard", "soft", "inverse"][index]);
        let GraphOutputValue::Texture { descriptor, pixels } = &output.value else {
            panic!("expected a mask texture");
        };
        assert_eq!(descriptor.format, PixelFormat::Rgba8);
        assert_eq!(descriptor.extent, input.texture.extent);
        assert_eq!(pixels.len(), bytes.len());
        for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let alpha = expected(i).1[index];
            assert_eq!(*pixel, [0, 0, 0, alpha], "{} at pixel {i}", output.name);
        }
    }
}

#[test]
fn repeated_modes_share_the_same_shader_registration() {
    let mut graph = RenderGraph::new();
    let source = graph.import_image(depth()).unwrap();
    let hard = DepthMatte::new(2., 6., 0., false)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap();
    let soft = DepthMatte::new(2., 6., 1., true)
        .unwrap()
        .add_to_graph(&mut graph, source)
        .unwrap();
    assert_ne!(hard, soft);
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 3);
    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.shader_sources().count(), 1);
}
