//! Public ZMerge resource, color and optical-distance witnesses.
#[cfg(feature = "wgpu")]
mod support;

use fluxen::ChannelRole;
#[cfg(feature = "wgpu")]
use fluxen::algorithms::scene::ZMergeOutputs;
use fluxen::algorithms::scene::add_z_merge_to_graph;
use fluxen::graph::{Pass, RenderGraph, TextureId};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, ImageDesc, ImageKind, PixelFormat, TextureDesc,
    TextureUsage,
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 9;
#[cfg(feature = "wgpu")]
const COUNT: usize = (WIDTH * HEIGHT) as usize;

fn texture(format: PixelFormat) -> TextureDesc {
    TextureDesc {
        format,
        ..TextureDesc::rgba8_2d(
            WIDTH,
            HEIGHT,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        )
    }
}

fn color(format: PixelFormat) -> ImageDesc {
    let mut image = ImageDesc::rgba8_color(WIDTH, HEIGHT).unwrap();
    image.texture = texture(format);
    if format == PixelFormat::Rgba32Float {
        image.color.color_space = ColorSpace::Linear;
    }
    image
}

fn depth() -> ImageDesc {
    ImageDesc::new(
        texture(PixelFormat::R32Float),
        ImageKind::Depth,
        ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        vec![ChannelRole::Depth],
    )
    .unwrap()
}

fn pair(graph: &mut RenderGraph, format: PixelFormat) -> [TextureId; 2] {
    [
        graph.import_image(color(format)).unwrap(),
        graph.import_image(depth()).unwrap(),
    ]
}

#[test]
fn rejects_mismatched_color_or_depth_without_partial_allocation() {
    let mut graph = RenderGraph::new();
    let [a, za] = pair(&mut graph, PixelFormat::Rgba8);
    let [b, zb] = pair(&mut graph, PixelFormat::Rgba8);
    let float = graph.import_image(color(PixelFormat::Rgba32Float)).unwrap();
    let mut premult = color(PixelFormat::Rgba8);
    premult.color.alpha_mode = AlphaMode::Premultiplied;
    let premult = graph.import_image(premult).unwrap();
    let mut nonlinear = color(PixelFormat::Rgba32Float);
    nonlinear.color.color_space = ColorSpace::Srgb;
    let nonlinear = graph.import_image(nonlinear).unwrap();
    let untyped = graph.import_texture(depth().texture).unwrap();
    let mut wrong_depth = depth();
    wrong_depth.color.alpha_mode = AlphaMode::Straight;
    let wrong_depth = graph.import_image(wrong_depth).unwrap();
    let mut different = depth();
    different.texture.extent.width -= 1;
    let different = graph.import_image(different).unwrap();
    let mut unsampled = color(PixelFormat::Rgba8);
    unsampled.texture.usage = TextureUsage::COPY_DST;
    let unsampled = graph.import_image(unsampled).unwrap();
    for [a, za, b, zb] in [
        [a, za, float, zb],
        [a, za, premult, zb],
        [float, za, nonlinear, zb],
        [a, untyped, b, zb],
        [a, za, b, wrong_depth],
        [a, different, b, zb],
        [a, za, b, a],
        [za, a, b, zb],
        [a, za, unsampled, zb],
    ] {
        assert!(add_z_merge_to_graph(&mut graph, a, za, b, zb).is_err());
    }
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 11);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
}

#[test]
fn declares_reusable_typed_outputs_for_each_matching_color_format() {
    for format in [PixelFormat::Rgba8, PixelFormat::Rgba32Float] {
        let mut graph = RenderGraph::new();
        let [a, za] = pair(&mut graph, format);
        let [b, zb] = pair(&mut graph, format);
        let first = add_z_merge_to_graph(&mut graph, a, za, b, zb).unwrap();
        let second = add_z_merge_to_graph(&mut graph, first.color, first.depth, b, zb).unwrap();
        for output in [first, second] {
            let image = graph.image_desc(output.color).unwrap();
            assert_eq!(image.kind, ImageKind::Color);
            assert_eq!(image.channels, color(format).channels);
            assert_eq!(image.texture.format, format);
            assert_eq!(image.color, color(format).color);
            let distance = graph.image_desc(output.depth).unwrap();
            assert_eq!(distance.kind, ImageKind::Depth);
            assert_eq!(distance.channels, [ChannelRole::Depth]);
            assert_eq!(distance.texture.format, PixelFormat::R32Float);
            assert_eq!(distance.color, depth().color);
        }
        let plan = graph.finish().unwrap();
        assert_eq!(plan.passes().len(), 4);
        assert_eq!(plan.shader_sources().count(), 2);
        for (call, (result, reads)) in [
            (first, [a, za, b, zb]),
            (second, [first.color, first.depth, b, zb]),
        ]
        .into_iter()
        .enumerate()
        {
            for (offset, (output, mode)) in [
                (
                    result.color,
                    [0, u32::from(format == PixelFormat::Rgba8), 0, 0],
                ),
                (result.depth, [1, 0, 0, 0]),
            ]
            .into_iter()
            .enumerate()
            {
                let Pass::Compute(pass) = &plan.passes()[2 * call + offset] else {
                    panic!("expected compute pass");
                };
                assert_eq!(pass.reads, reads);
                assert_eq!(pass.writes, [output]);
                assert_eq!(pass.workgroups, [2, 1, 1]);
                assert_eq!(pass.parameters, mode.map(u32::to_ne_bytes).concat());
            }
        }
    }
}

#[cfg(feature = "wgpu")]
fn readback(
    format: PixelFormat,
    a: &[u8],
    za: Vec<u8>,
    b: Vec<u8>,
    zb: Vec<u8>,
) -> Option<(Vec<u8>, Vec<u8>)> {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{FrameDesc, Timestamp};

    let mut graph = RenderGraph::new();
    let [a_id, za_id] = pair(&mut graph, format);
    let [b_id, zb_id] = pair(&mut graph, format);
    // Mixed dynamic color/depth inputs are unsupported by GraphSession.
    graph.add_upload(za_id, za).unwrap();
    graph.add_upload(b_id, b).unwrap();
    graph.add_upload(zb_id, zb).unwrap();
    let ZMergeOutputs {
        color: result,
        depth: distance,
    } = add_z_merge_to_graph(&mut graph, a_id, za_id, b_id, zb_id).unwrap();
    let inputs =
        GraphInputs::try_new(vec![InputBinding::new("a", InputResource::Texture(a_id))]).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("color", OutputResource::Texture(result)),
        OutputBinding::new("depth", OutputResource::Texture(distance)),
    ])
    .unwrap();
    let mut session = support::session_or_skip(GraphSession::new_with_independent_inputs(
        graph, inputs, "a", outputs, 1,
    ))?;
    let input = FrameDesc {
        image: texture(format),
        color: color(format).color,
        timestamp: Timestamp(0.5),
        index: 12,
    };
    session
        .submit_inputs(
            input,
            &[GraphSessionInput {
                name: "a",
                pixels: a,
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
            "ZMerge readback timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, input);
    let [color, depth] = batch.outputs.try_into().expect("two named outputs");
    let take = |output: fluxen::graph::GraphOutput, name, resource, format| {
        assert_eq!(output.name, name);
        assert_eq!(output.resource, OutputResource::Texture(resource));
        let GraphOutputValue::Texture { descriptor, pixels } = output.value else {
            panic!("expected a texture");
        };
        assert_eq!(descriptor.format, format);
        assert_eq!(descriptor.extent, texture(format).extent);
        assert_eq!(pixels.len(), COUNT * format.bytes_per_pixel());
        pixels
    };
    Some((
        take(color, "color", result, format),
        take(depth, "depth", distance, PixelFormat::R32Float),
    ))
}

#[cfg(feature = "wgpu")]
#[test]
fn z_merge_rgba8_covers_ties_halves_and_nearest_depth_without_color_change() {
    let red = [255, 0, 0, 128];
    let blue = [0, 0, 255, 128];
    let hidden = [16, 117, 222, 0];
    let whole = [255, 0, 0, 255];
    let cases = [
        (red, 2., blue, 4., [170, 0, 85, 192], 2.),
        (red, 4., blue, 2., [85, 0, 170, 192], 2.),
        (red, 2., blue, 2., [170, 0, 85, 192], 2.),
        (hidden, 1., blue, 4., blue, 4.),
        (red, 3., hidden, 2., red, 3.),
        (red, 0., blue, 1., blue, 1.),
        (red, 1., blue, -1., red, 1.),
        (hidden, 2., blue, 0., [0; 4], 0.),
        ([255, 0, 0, 1], 0.125, whole, 9., whole, 0.125),
        // Front alpha 102/255 equals the back's effective alpha (1 - 102/255) * 170/255.
        // Equal weights between red 0 and 255 put the analytic result at byte 127.5.
        (
            [0, 0, 0, 102],
            2.,
            [255, 0, 0, 170],
            4.,
            [128, 0, 0, 204],
            2.,
        ),
    ];
    let selected = |index: usize| {
        if index == COUNT - 1 {
            cases[8]
        } else {
            cases[index % cases.len()]
        }
    };
    let a: Vec<_> = (0..COUNT).flat_map(|i| selected(i).0).collect();
    let za: Vec<_> = (0..COUNT)
        .flat_map(|i| f32::to_le_bytes(selected(i).1))
        .collect();
    let b: Vec<_> = (0..COUNT).flat_map(|i| selected(i).2).collect();
    let zb: Vec<_> = (0..COUNT)
        .flat_map(|i| f32::to_le_bytes(selected(i).3))
        .collect();
    let Some((actual, distance)) = readback(PixelFormat::Rgba8, &a, za, b, zb) else {
        return;
    };
    for i in 0..COUNT {
        let (_, _, _, _, expected, z) = selected(i);
        assert_eq!(&actual[4 * i..4 * i + 4], &expected, "pixel {i}");
        assert_eq!(
            &distance[4 * i..4 * i + 4],
            &f32::to_le_bytes(z),
            "depth {i}"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn z_merge_rgba32float_preserves_signed_hdr_and_independent_depth_words() {
    let a = [4., -2., 1.5, 0.5];
    let b = [0., 2., -1.5, 0.5];
    let hidden = [16., -117., 222., 0.];
    let smallest_subnormal = [16., -117., 222., f32::from_bits(1)];
    let largest_subnormal = [4., -2., 1.5, f32::from_bits(0x007f_ffff)];
    let smallest_normal = [4., -2., 1.5, f32::MIN_POSITIVE];
    let cases = [
        (a, 2., b, 4., [8. / 3., -2. / 3., 0.5, 0.75], 2., false),
        (a, 4., b, 2., [4. / 3., 2. / 3., -0.5, 0.75], 2., false),
        (a, 2., b, 2., [8. / 3., -2. / 3., 0.5, 0.75], 2., false),
        (hidden, 1., b, 4., b, 4., true),
        (a, 0., b, 4., b, 4., true),
        (a, 1., b, -4., a, 1., true),
        (a, -1., b, -0., [0.; 4], 0., true),
        ([4., -2., 1.5, 1.25], 1., b, 4., b, 4., true),
        (
            smallest_subnormal,
            2.,
            largest_subnormal,
            4.,
            [0.; 4],
            0.,
            true,
        ),
        (largest_subnormal, 2., b, 4., b, 4., true),
        (
            largest_subnormal,
            2.,
            smallest_normal,
            4.,
            smallest_normal,
            4.,
            true,
        ),
    ];
    let selected = |index: usize| {
        if index == COUNT - 1 {
            cases[2]
        } else {
            cases[index % cases.len()]
        }
    };
    let a_words: Vec<_> = (0..COUNT)
        .flat_map(|i| selected(i).0.into_iter().flat_map(f32::to_le_bytes))
        .collect();
    let b_words: Vec<_> = (0..COUNT)
        .flat_map(|i| selected(i).2.into_iter().flat_map(f32::to_le_bytes))
        .collect();
    let za = (0..COUNT)
        .flat_map(|i| f32::to_le_bytes(selected(i).1))
        .collect();
    let zb = (0..COUNT)
        .flat_map(|i| f32::to_le_bytes(selected(i).3))
        .collect();
    let Some((rgba, distance)) = readback(PixelFormat::Rgba32Float, &a_words, za, b_words, zb)
    else {
        return;
    };
    for i in 0..COUNT {
        let (_, _, _, _, expected, z, exact) = selected(i);
        for (channel, value) in expected.into_iter().enumerate() {
            let offset = 16 * i + 4 * channel;
            let actual = f32::from_le_bytes(rgba[offset..offset + 4].try_into().unwrap());
            if exact || channel == 3 {
                assert_eq!(
                    actual.to_bits(),
                    value.to_bits(),
                    "pixel {i} channel {channel}"
                );
            } else {
                let tolerance = 3. * f32::EPSILON * value.abs().max(1.);
                assert!(
                    (actual - value).abs() <= tolerance,
                    "pixel {i} channel {channel}: {actual}"
                );
            }
        }
        assert_eq!(
            &distance[4 * i..4 * i + 4],
            &f32::to_le_bytes(z),
            "depth {i}"
        );
    }
}
