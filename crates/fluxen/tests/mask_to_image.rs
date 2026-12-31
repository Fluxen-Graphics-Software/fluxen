//! Alpha-coverage preview through the public graph facade.
use fluxen::ChannelRole;
use fluxen::algorithms::ChannelShuffle;
use fluxen::graph::{Pass, RenderGraph, ShuffleNode};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, ImageDesc, ImageKind, TextureDesc, TextureUsage,
};

#[cfg(feature = "wgpu")]
mod support;

const SIZE: [u32; 2] = [17, 9];

fn carrier() -> ImageDesc {
    ImageDesc::new(
        TextureDesc::rgba8_2d(
            SIZE[0],
            SIZE[1],
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        ImageKind::Mask,
        ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        vec![
            ChannelRole::Red,
            ChannelRole::Green,
            ChannelRole::Blue,
            ChannelRole::Alpha,
        ],
    )
    .unwrap()
}

#[test]
fn caster_declares_color_without_retagging_ordinary_shuffle_or_legacy_inputs() {
    let mask = carrier();
    let mut graph = RenderGraph::new();
    let typed = graph.import_image(mask.clone()).unwrap();
    let untyped = graph.import_texture(mask.texture).unwrap();
    let ordinary = graph
        .attach(ShuffleNode::new(typed, ChannelShuffle::identity()))
        .unwrap();
    let a = graph.attach(ShuffleNode::mask_to_image(typed)).unwrap();
    let b = graph.attach(ShuffleNode::mask_to_image(untyped)).unwrap();

    assert_eq!(graph.image_desc(typed).unwrap(), &mask);
    assert!(graph.image_desc(untyped).is_none());
    assert_eq!(graph.image_desc(ordinary).unwrap().kind, ImageKind::Mask);
    assert_eq!(graph.image_desc(ordinary).unwrap().color, mask.color);
    let expected = ImageDesc::rgba8_color(SIZE[0], SIZE[1]).unwrap();
    for output in [a, b] {
        let image = graph.image_desc(output).unwrap();
        assert_eq!(image.kind, expected.kind);
        assert_eq!(image.color, expected.color);
        assert_eq!(image.channels, expected.channels);
        assert_eq!(image.extent(), expected.extent());
        assert_eq!(image.texture.format, expected.texture.format);
        assert!(image.texture.usage.contains(TextureUsage::COPY_SRC));
    }

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 3);
    assert_eq!(plan.shader_sources().count(), 1);
    for (pass, source, output) in [
        (&plan.passes()[1], typed, a),
        (&plan.passes()[2], untyped, b),
    ] {
        let Pass::Compute(pass) = pass else {
            panic!("expected one shuffle pass per cast");
        };
        assert_eq!(pass.shader.as_str(), "motionforge.shuffle.single");
        assert_eq!(pass.reads, [source]);
        assert_eq!(pass.writes, [output]);
        assert_eq!(pass.workgroups, [2, 1, 1]);
        let selectors: Vec<_> = [3_u32, 3, 3, 9]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(pass.parameters, selectors);
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn typed_alpha_caster_renders_as_an_opaque_srgb_card() {
    use fluxen::algorithms::scene::{Camera, Card, RenderSettings, Sampling, add_scene_to_graph};
    use fluxen::graph::GraphSession;
    use fluxen::prelude::{FrameDesc, Timestamp};

    let mask = carrier();
    let [width, height] = SIZE;
    let mut graph = RenderGraph::new();
    let source = graph.import_image(mask.clone()).unwrap();
    let image = graph.attach(ShuffleNode::mask_to_image(source)).unwrap();
    let output = add_scene_to_graph(
        &mut graph,
        Camera {
            position_m: [0., 0., 17.],
            rotation_deg: [0.; 3],
            aperture_mm: 17.,
            focal_mm: 17.,
            near_m: 1.,
            far_m: 21.,
        },
        RenderSettings {
            width,
            height,
            sampling: Sampling::Center,
        },
        &[Card {
            size_m: [17., 9.],
            transforms: &[],
        }],
        &[image],
        true,
        false,
    )
    .unwrap()
    .color
    .unwrap();
    let Some(mut session) =
        support::session_or_skip(GraphSession::for_frames(graph, source, output, 1))
    else {
        return;
    };
    let pixels = (width * height) as usize;
    let coverage = |i| {
        if i == pixels - 1 {
            128
        } else {
            [0, 64, 128, 255][i % 4]
        }
    };
    let input = (0..pixels)
        .flat_map(|i| [11, 220, 4, coverage(i)])
        .collect();
    session
        .submit(
            FrameDesc {
                image: mask.texture,
                color: mask.color,
                timestamp: Timestamp(0.25),
                index: 4,
            },
            input,
        )
        .unwrap();
    let result = session.finish().unwrap().pop().unwrap();
    assert_eq!(
        (result.descriptor.timestamp, result.descriptor.index),
        (Timestamp(0.25), 4)
    );
    assert_eq!(result.descriptor.image.extent, mask.extent());
    assert_eq!(result.pixels.len(), pixels * 4);
    for (i, pixel) in result.pixels.as_chunks::<4>().0.iter().enumerate() {
        let shade = coverage(i);
        assert_eq!(*pixel, [shade, shade, shade, 255], "card pixel {i}");
    }
}
