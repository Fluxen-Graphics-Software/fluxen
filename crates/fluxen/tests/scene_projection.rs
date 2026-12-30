//! Public graph and wgpu consumer for a two-layer perspective scene.

#[cfg(feature = "wgpu")]
mod support;

use fluxen::algorithms::scene::{
    Camera, Card, RenderSettings, Sampling, Transform3D, add_depth_display_to_graph,
    add_scene_to_graph,
};
use fluxen::graph::{Pass, RenderGraph, TextureId};
use fluxen::prelude::{PixelFormat, TextureDesc, TextureUsage};

fn input(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    )
}

fn output(format: PixelFormat) -> TextureDesc {
    TextureDesc {
        format,
        ..TextureDesc::rgba8_2d(
            5,
            3,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        )
    }
}

struct SceneGraph {
    graph: RenderGraph,
    back: TextureId,
    front: TextureId,
    depth: TextureId,
    color: TextureId,
    display: TextureId,
}

fn scene() -> SceneGraph {
    let mut graph = RenderGraph::new();
    let back = graph.import_texture(input(1, 1)).unwrap();
    let front = graph.import_texture(input(3, 2)).unwrap();
    let camera = Camera {
        position_m: [0.0; 3],
        rotation_deg: [0.0; 3],
        aperture_mm: 5.0,
        focal_mm: 4.0,
        near_m: 1.0,
        far_m: 6.0,
    };
    let settings = RenderSettings {
        width: 5,
        height: 3,
        sampling: Sampling::Center,
    };
    let back_pose = [Transform3D {
        translation_m: [0.0, -0.5, -4.0],
        rotation_deg: [0.0; 3],
        scale: [1.0; 3],
    }];
    let front_pose = [Transform3D {
        translation_m: [0.0, 0.25, -2.0],
        rotation_deg: [0.0; 3],
        scale: [1.0; 3],
    }];
    let cards = [
        Card {
            size_m: [3.0, 2.0],
            transforms: &back_pose,
        },
        Card {
            size_m: [1.5, 1.0],
            transforms: &front_pose,
        },
    ];
    let planes = add_scene_to_graph(
        &mut graph,
        camera,
        settings,
        &cards,
        &[back, front],
        true,
        true,
    )
    .unwrap();
    let depth = planes.depth.unwrap();
    let color = planes.color.unwrap();
    let display = add_depth_display_to_graph(&mut graph, depth, 1.0, 6.0).unwrap();
    SceneGraph {
        graph,
        back,
        front,
        depth,
        color,
        display,
    }
}

#[test]
fn scene_graph_preserves_typed_planes_and_camera_parameters() {
    let SceneGraph {
        graph,
        back,
        front,
        depth,
        color,
        display,
    } = scene();
    let plan = graph.finish().unwrap();
    let resources = [
        (back, input(1, 1), true),
        (front, input(3, 2), true),
        (depth, output(PixelFormat::R32Float), false),
        (color, output(PixelFormat::Rgba8), false),
        (display, output(PixelFormat::Rgba8), false),
    ];
    assert_eq!(plan.textures().len(), resources.len());
    for (actual, (id, desc, external)) in plan.textures().iter().zip(resources) {
        assert_eq!(actual.id, id);
        assert_eq!(actual.desc, desc);
        assert_eq!(actual.external, external);
    }

    let mut uniform = [0.0_f32; 68];
    uniform[..36].copy_from_slice(&[
        4.0, 1.0, 6.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 4.0, 3.0, 2.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.25, 0.0, 0.0, 1.0, 2.0, 1.5, 1.0, 1.0, 0.0,
    ]);
    let camera_bytes: Vec<_> = uniform.into_iter().flat_map(f32::to_ne_bytes).collect();
    let display_bytes: Vec<_> = [1.0_f32, 6.0, 0.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    assert_eq!(plan.passes().len(), 3);
    for (shader, reads, target, params, format) in [
        (
            "fluxen.cards.r32float.2.v2",
            &[back, front][..],
            depth,
            &camera_bytes,
            "r32float",
        ),
        (
            "fluxen.cards.rgba8unorm.2.v2",
            &[back, front][..],
            color,
            &camera_bytes,
            "rgba8unorm",
        ),
        (
            "fluxen.depth-display.v1",
            &[depth][..],
            display,
            &display_bytes,
            "rgba8unorm",
        ),
    ] {
        let pass = plan
            .passes()
            .iter()
            .find_map(|pass| match pass {
                Pass::Compute(p) if p.shader.as_str() == shader => Some(p),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing {shader}"));
        assert_eq!(pass.reads, reads);
        assert_eq!(pass.writes, [target]);
        assert_eq!(pass.workgroups, [1, 1, 1]);
        assert_eq!(&pass.parameters, params);
        let source = plan.shader_source(&pass.shader).unwrap();
        assert!(source.contains(format));
        assert!(source.contains("@workgroup_size(16, 16, 1)"));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn scene_readback_matches_independent_color_depth_and_coverage() {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let SceneGraph {
        graph,
        back,
        front,
        depth,
        color,
        display,
    } = scene();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("back", InputResource::Texture(back)),
        InputBinding::new("front", InputResource::Texture(front)),
    ])
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("color", OutputResource::Texture(color)),
        OutputBinding::new("depth", OutputResource::Texture(depth)),
        OutputBinding::new("display", OutputResource::Texture(display)),
    ])
    .unwrap();
    let Some(mut session) = support::session_or_skip(GraphSession::new_with_independent_inputs(
        graph, inputs, "back", outputs, 1,
    )) else {
        return;
    };
    let frame = FrameDesc {
        image: input(1, 1),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.25),
        index: 6,
    };
    let background = [20, 40, 80, 255];
    let foreground = [
        [10, 20, 30, 255],
        [40, 50, 60, 128],
        [99, 77, 55, 0],
        [149, 140, 85, 0],
        [220, 0, 40, 128],
        [0, 143, 233, 255],
    ];
    session
        .submit_inputs(
            frame,
            &[
                GraphSessionInput {
                    name: "back",
                    pixels: &background,
                },
                GraphSessionInput {
                    name: "front",
                    pixels: foreground.as_flattened(),
                },
            ],
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.descriptor, frame);
    assert_eq!(batch.outputs.len(), 3);
    let read = |index: usize, name: &str, id: TextureId, format: PixelFormat| {
        let actual = &batch.outputs[index];
        assert_eq!(actual.name, name);
        assert_eq!(actual.resource, OutputResource::Texture(id));
        let GraphOutputValue::Texture { descriptor, pixels } = &actual.value else {
            panic!("expected texture for {name}");
        };
        assert_eq!(*descriptor, output(format));
        assert_eq!(pixels.len(), 5 * 3 * 4);
        pixels.as_slice()
    };
    let rgba = read(0, "color", color, PixelFormat::Rgba8);
    let depths = read(1, "depth", depth, PixelFormat::R32Float);
    let grayscale = read(2, "display", display, PixelFormat::Rgba8);

    // At focal length 4 px the 2 m card covers columns 1..=3, rows 0..=1.
    // The 4 m card covers the same columns on rows 1..=2. Each front
    // texel maps to a sample center. Only (2,1) mixes two nonzero layers.
    let clear = [0; 4];
    let expected_color = [
        clear,
        [10, 20, 30, 255],
        [40, 50, 60, 128],
        clear,
        clear,
        clear,
        background,
        [120, 20, 60, 255],
        [0, 143, 233, 255],
        clear,
        clear,
        background,
        background,
        background,
        clear,
    ];
    let expected_depth = [
        0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 4.0, 2.0, 2.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0,
    ];
    let expected_display = [0, 204, 204, 0, 0, 0, 102, 204, 204, 0, 0, 102, 102, 102, 0];
    for index in 0..15 {
        let pixel = index * 4;
        let x = index % 5;
        let y = index / 5;
        assert_eq!(
            &rgba[pixel..pixel + 4],
            &expected_color[index],
            "RGBA ({x}, {y})"
        );
        let value = f32::from_le_bytes(depths[pixel..pixel + 4].try_into().unwrap());
        assert_eq!(value, expected_depth[index], "depth ({x}, {y})");
        let gray = expected_display[index];
        assert_eq!(
            &grayscale[pixel..pixel + 4],
            &[gray, gray, gray, 255],
            "display ({x}, {y})"
        );
    }
}

#[test]
fn scene_preflight_reports_the_first_nonfinite_transform_before_gpu_narrowing() {
    use fluxen::algorithms::scene::{SceneGraphError, validate_scene_projection};

    let camera = Camera {
        position_m: [0.; 3],
        rotation_deg: [0.; 3],
        aperture_mm: 36.,
        focal_mm: 36.,
        near_m: 0.1,
        far_m: 100.,
    };
    let settings = RenderSettings {
        width: 19,
        height: 15,
        sampling: Sampling::Center,
    };
    let scale = Transform3D {
        translation_m: [0.; 3],
        rotation_deg: [0.; 3],
        scale: [0.001; 3],
    };
    let transforms = [scale; 103];
    let check = |count| {
        let cards = [
            Card {
                size_m: [1.; 2],
                transforms: &[],
            },
            Card {
                size_m: [1.; 2],
                transforms: &transforms[..count],
            },
        ];
        validate_scene_projection(camera, settings, &cards)
    };
    assert_eq!(check(12), Ok(()));
    assert_eq!(check(13), Err(SceneGraphError::Precision(1)));
    assert_eq!(check(102), Err(SceneGraphError::Precision(1)));
    assert_eq!(
        check(103),
        Err(SceneGraphError::TransformOverflow {
            card: 1,
            transform: 102,
        })
    );
}
