//! Public graph contract and independent depth-of-field witnesses.
#[path = "scene_z_defocus/reference.rs"]
mod reference;
#[cfg(feature = "wgpu")]
mod support;

use fluxen::ChannelRole;
use fluxen::algorithms::scene::{ZDefocus, add_z_defocus_to_graph};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, ImageDesc, ImageKind, PixelFormat, TextureDesc,
    TextureUsage,
};

fn input(w: u32, h: u32, format: PixelFormat) -> TextureDesc {
    TextureDesc {
        format,
        ..TextureDesc::rgba8_2d(w, h, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
    }
}

fn metric_depth(w: u32, h: u32) -> ImageDesc {
    ImageDesc::new(
        input(w, h, PixelFormat::R32Float),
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
fn invalid_configuration_and_graph_inputs_are_atomic() {
    for focus in [
        0.,
        -1.,
        f32::from_bits(1),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(ZDefocus::new(focus, 1).is_err());
    }
    for radius in [17, u32::MAX] {
        assert!(ZDefocus::new(2., radius).is_err());
    }
    assert!(ZDefocus::new(2., 0).is_ok());
    let mut graph = RenderGraph::new();
    let rgba = input(17, 19, PixelFormat::Rgba8);
    let color = graph.import_texture(rgba).unwrap();
    let depth = graph.import_image(metric_depth(17, 19)).unwrap();
    let wrong_size = graph.import_image(metric_depth(17, 18)).unwrap();
    let untyped_depth = graph.import_texture(metric_depth(17, 19).texture).unwrap();
    let wrong_mask = graph
        .import_texture(input(16, 19, PixelFormat::Rgba8))
        .unwrap();
    let mut bad_color = fluxen::prelude::ImageDesc::rgba8_color(17, 19).unwrap();
    bad_color.color.alpha_mode = fluxen::prelude::AlphaMode::Premultiplied;
    let premult = graph.import_image(bad_color).unwrap();
    let unsampled = graph
        .import_texture(TextureDesc {
            usage: TextureUsage::COPY_DST,
            ..rgba
        })
        .unwrap();
    for (image, z, mask) in [
        (depth, depth, None),
        (color, color, None),
        (color, wrong_size, None),
        (color, untyped_depth, None),
        (color, depth, Some(wrong_mask)),
        (color, depth, Some(depth)),
        (unsampled, depth, None),
        (premult, depth, None),
    ] {
        assert!(
            add_z_defocus_to_graph(&mut graph, image, z, mask, ZDefocus::new(2., 16).unwrap())
                .is_err()
        );
    }
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 7);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
}

#[test]
fn typed_outputs_and_partial_groups_preserve_explicit_bindings() {
    for masked in [false, true] {
        let mut graph = RenderGraph::new();
        let image = graph
            .import_texture(input(17, 19, PixelFormat::Rgba8))
            .unwrap();
        let depth = graph.import_image(metric_depth(17, 19)).unwrap();
        let mask = masked.then(|| {
            graph
                .import_texture(input(17, 19, PixelFormat::Rgba8))
                .unwrap()
        });
        let output = add_z_defocus_to_graph(
            &mut graph,
            image,
            depth,
            mask,
            ZDefocus::new(2., 16).unwrap(),
        )
        .unwrap();
        let plan = graph.finish().unwrap();
        let mut inputs = vec![image, depth];
        inputs.extend(mask);
        assert_eq!(plan.textures().len(), inputs.len() + 1);
        let target = plan.textures().last().unwrap();
        assert_eq!(target.id, output);
        assert!(!target.external);
        assert_eq!(
            target.desc,
            TextureDesc::rgba8_2d(
                17,
                19,
                TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC
            )
        );
        let meta = target.image.as_ref().unwrap();
        assert_eq!(meta.kind, ImageKind::Color);
        assert_eq!(
            meta.color,
            fluxen::prelude::ImageDesc::rgba8_color(17, 19)
                .unwrap()
                .color
        );
        let [Pass::Compute(pass)] = plan.passes() else {
            panic!("Expected one bounded gather pass");
        };
        assert_eq!(pass.reads, inputs);
        assert_eq!(pass.writes, [output]);
        assert_eq!(pass.workgroups, [2, 2, 1]);
        let uniform: Vec<_> = [2_f32, 16., 0., 0.]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(pass.parameters, uniform);
        let name = if masked {
            "fluxen.z-defocus.mask.v1"
        } else {
            "fluxen.z-defocus.v1"
        };
        assert_eq!(pass.shader.as_str(), name);
        let shader = plan.shader_source(&pass.shader).unwrap();
        assert!(shader.contains("@workgroup_size(16, 16, 1)"));
        assert!(shader.contains("rgba8unorm"));
    }
}

#[cfg(feature = "wgpu")]
fn compare(
    width: usize,
    pixels: &[reference::Pixel],
    depths: &[f32],
    mask: Option<&[reference::Pixel]>,
    focus: f32,
    radius: u32,
) {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{FrameDesc, ImageDesc, Timestamp};

    let expected = reference::reference(width, pixels, depths, mask, focus, radius);
    let (w, h) = (width as u32, (pixels.len() / width) as u32);
    let mut graph = RenderGraph::new();
    let image_desc = input(w, h, PixelFormat::Rgba8);
    let image = graph.import_texture(image_desc).unwrap();
    let depth = graph.import_image(metric_depth(w, h)).unwrap();
    let bytes: Vec<_> = depths.iter().flat_map(|z| z.to_le_bytes()).collect();
    graph.add_upload(depth, bytes).unwrap();
    let mask_id = mask.map(|pixels| {
        let mut matte = ImageDesc::rgba8_color(w, h).unwrap();
        matte.kind = ImageKind::Mask;
        matte.texture = image_desc;
        matte.color.color_space = ColorSpace::Linear;
        let mask = graph.import_image(matte).unwrap();
        graph
            .add_upload(mask, pixels.as_flattened().to_vec())
            .unwrap();
        mask
    });
    let output = add_z_defocus_to_graph(
        &mut graph,
        image,
        depth,
        mask_id,
        ZDefocus::new(focus, radius).unwrap(),
    )
    .unwrap();
    // A graph-owned scalar upload permits the same color/depth format mix as Studio.
    let bindings = vec![InputBinding::new("image", InputResource::Texture(image))];
    let uploads = [GraphSessionInput {
        name: "image",
        pixels: pixels.as_flattened(),
    }];
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "result",
        OutputResource::Texture(output),
    )])
    .unwrap();
    let Some(mut session) = support::session_or_skip(GraphSession::new_with_independent_inputs(
        graph,
        GraphInputs::try_new(bindings).unwrap(),
        "image",
        outputs,
        1,
    )) else {
        return;
    };
    let frame = FrameDesc {
        image: image_desc,
        color: ImageDesc::rgba8_color(w, h).unwrap().color,
        timestamp: Timestamp(0.25),
        index: 3,
    };
    session.submit_inputs(frame, &uploads).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let batch = loop {
        if let Some(result) = session.poll_outputs_completed().unwrap() {
            break result;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "ZDefocus readback timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, frame);
    assert_eq!(batch.outputs.len(), 1);
    let out = &batch.outputs[0];
    assert_eq!(out.name, "result");
    assert_eq!(out.resource, OutputResource::Texture(output));
    let GraphOutputValue::Texture {
        descriptor,
        pixels: bytes,
    } = &out.value
    else {
        panic!("Expected RGBA8 output");
    };
    assert_eq!(descriptor.format, PixelFormat::Rgba8);
    assert_eq!((descriptor.extent.width, descriptor.extent.height), (w, h));
    assert_eq!(bytes.len(), pixels.len() * 4);
    for (i, (actual, want)) in bytes.as_chunks::<4>().0.iter().zip(expected).enumerate() {
        let exact = radius == 0
            || depths[i] == focus
            || !depths[i].is_finite()
            || depths[i] <= 0.
            || mask.is_some_and(|m| m[i][3] == 0);
        for c in 0..4 {
            assert!(
                actual[c].abs_diff(want[c]) <= if exact { 0 } else { 1 },
                "({},{}) channel {c} focus={focus} radius={radius} got {actual:?} want {want:?}",
                i % width,
                i / width
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn exchange_focus_across_a_thin_foreground_and_reject_misses() {
    let mut pixels = vec![[255; 4]; 17 * 19];
    let mut depths = vec![4.; 17 * 19];
    let mut mask = vec![[4, 60, 19, 255]; 17 * 19];
    for i in 0..pixels.len() {
        if i % 17 == 8 {
            pixels[i] = [220, 20, 30, if i % 2 == 0 { 255 } else { 128 }];
            depths[i] = 2.;
        } else if i % 3 == 0 {
            pixels[i] = [0, 255, 0, 0];
        }
        mask[i][3] = [0, 128, 255][i % 3];
    }
    depths[0] = 0.;
    depths[2] = -1.;
    depths[17 * 19 - 1] = 0.;
    for focus in [2., 4.] {
        compare(17, &pixels, &depths, None, focus, 16);
        compare(17, &pixels, &depths, Some(&mask), focus, 16);
    }
    compare(17, &pixels, &depths, None, 2., 0);
    compare(1, &[[9, 8, 7, 255]], &[1.], None, 4., 16);
    compare(
        1,
        &[[9, 8, 7, 255]],
        &[f32::MIN_POSITIVE],
        None,
        f32::MAX,
        16,
    );
    compare(
        1,
        &[[9, 8, 7, 0]],
        &[f32::from_bits(1)],
        Some(&[[0; 4]]),
        4.,
        16,
    );
    compare(
        3,
        &[[0, 0, 0, 255], [255, 0, 0, 255], [0, 0, 0, 255]],
        &[f32::MIN_POSITIVE; 3],
        None,
        f32::MIN_POSITIVE * 1.5,
        2,
    );
    compare(1, &[[9, 8, 7, 255]], &[0.], Some(&[[0; 4]]), 4., 0);
    compare(1, &[[9, 8, 7, 0]], &[0.], Some(&[[0; 4]]), 4., 16);
    compare(1, &[[9, 8, 7, 0]], &[0.], None, 4., 0);
    compare(1, &[[9, 8, 7, 0]], &[0.], Some(&[[255; 4]]), 4., 16);
    compare(
        3,
        &[[255, 0, 0, 255], [0, 255, 0, 0], [0, 0, 255, 128]],
        &[4.; 3],
        None,
        2.,
        2,
    );
}

#[test]
fn accepts_scene_color_and_metric_depth_without_a_display_conversion() {
    use fluxen::algorithms::scene::{
        Camera, Card, RenderSettings, Sampling, Transform3D, add_scene_to_graph,
    };

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(input(1, 1, PixelFormat::Rgba8))
        .unwrap();
    let pose = [Transform3D {
        translation_m: [0., 0., -2.],
        rotation_deg: [0.; 3],
        scale: [1.; 3],
    }];
    let scene = add_scene_to_graph(
        &mut graph,
        Camera {
            position_m: [0.; 3],
            rotation_deg: [0.; 3],
            aperture_mm: 36.,
            focal_mm: 36.,
            near_m: 0.1,
            far_m: 100.,
        },
        RenderSettings {
            width: 5,
            height: 3,
            sampling: Sampling::Center,
        },
        &[Card {
            size_m: [1., 1.],
            transforms: &pose,
        }],
        &[input],
        true,
        true,
    )
    .unwrap();
    let image = scene.color.unwrap();
    let z = scene.depth.unwrap();
    let mask = fluxen::algorithms::scene::DepthMatte::new(1., 3., 0., false)
        .unwrap()
        .add_to_graph(&mut graph, z)
        .unwrap();
    let output = add_z_defocus_to_graph(
        &mut graph,
        image,
        z,
        Some(mask),
        ZDefocus::new(2., 8).unwrap(),
    )
    .unwrap();
    let plan = graph.finish().unwrap();
    let Some(Pass::Compute(pass)) = plan.passes().last() else {
        panic!("Expected a final compute pass");
    };
    assert_eq!(pass.reads, [image, z, mask]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [1, 1, 1]);
}
