//! Public contract for projected textures on the existing perspective card graph.
#[cfg(feature = "wgpu")]
mod support;

use fluxen::algorithms::scene::{
    Camera, Card, Error, RenderSettings, Sampling, SceneGraphError, Texture, Transform3D,
    add_projected_scene_to_graph, add_scene_to_graph, prepare_projected, shade,
    validate_projected_scene_projection,
};
use fluxen::graph::{Pass, RenderGraph};
use fluxen::prelude::{TextureDesc, TextureUsage};

fn view() -> Camera {
    Camera {
        position_m: [0.; 3],
        rotation_deg: [0.; 3],
        aperture_mm: 7.,
        focal_mm: 4.,
        near_m: 1.,
        far_m: 8.,
    }
}

fn projector() -> Camera {
    Camera {
        position_m: [-1., 1., 0.],
        aperture_mm: 9.,
        ..view()
    }
}

fn settings() -> RenderSettings {
    RenderSettings {
        width: 7,
        height: 5,
        sampling: Sampling::Center,
    }
}

fn pose(z: f32) -> Transform3D {
    Transform3D {
        translation_m: [0., 0., z],
        rotation_deg: [0.; 3],
        scale: [1.; 3],
    }
}

fn input() -> TextureDesc {
    TextureDesc::rgba8_2d(9, 7, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
}

#[test]
fn projected_preflight_matches_attachment_and_preserves_the_graph() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(input()).unwrap();
    let transforms = [pose(-4.)];
    let cards = [Card {
        size_m: [5., 3.],
        transforms: &transforms,
    }; 2];
    let check = |list: &[Option<Camera>]| {
        validate_projected_scene_projection(view(), settings(), &cards, list)
    };
    assert_eq!(check(&[None, None]), Ok(()));
    assert_eq!(check(&[None, Some(projector())]), Ok(()));
    let mut invalid = projector();
    invalid.position_m[1] = f32::NAN;
    let cases: [(&[Option<Camera>], Error); 4] = [
        (&[None], Error::ProjectorCount),
        (&[None, None, None], Error::ProjectorCount),
        (&[None, Some(invalid)], Error::Projector(1)),
        (&[Some(invalid), Some(invalid)], Error::Projector(0)),
    ];
    for (list, error) in cases {
        let expected = SceneGraphError::Scene(error);
        assert_eq!(check(list), Err(expected.clone()));
        assert_eq!(
            add_projected_scene_to_graph(
                &mut graph,
                view(),
                settings(),
                &cards,
                &[source, source],
                list,
                true,
                true,
            ),
            Err(expected)
        );
    }
    for invalid in [
        Camera {
            rotation_deg: [361., 0., 0.],
            ..projector()
        },
        Camera {
            aperture_mm: 0.,
            ..projector()
        },
        Camera {
            focal_mm: f32::INFINITY,
            ..projector()
        },
        Camera {
            near_m: 8.,
            ..projector()
        },
        Camera {
            far_m: 100001.,
            ..projector()
        },
    ] {
        assert_eq!(
            check(&[Some(projector()), Some(invalid)]),
            Err(SceneGraphError::Scene(Error::Projector(1)))
        );
    }
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
}

#[test]
fn projected_preflight_keeps_view_and_transform_diagnostics() {
    let mut invalid = view();
    invalid.near_m = 0.;
    let mut scale = pose(0.);
    scale.scale = [0.001; 3];
    let chain = [scale; 103];
    let cards = [Card {
        size_m: [1.; 2],
        transforms: &chain,
    }];
    let list = [Some(projector())];
    assert_eq!(
        validate_projected_scene_projection(invalid, settings(), &cards, &list),
        Err(SceneGraphError::Scene(Error::Camera))
    );
    assert_eq!(
        validate_projected_scene_projection(view(), settings(), &cards, &list),
        Err(SceneGraphError::TransformOverflow {
            card: 0,
            transform: 102
        })
    );
    let cards = [Card {
        size_m: [1.; 2],
        transforms: &chain[..13],
    }];
    assert_eq!(
        validate_projected_scene_projection(view(), settings(), &cards, &list),
        Err(SceneGraphError::Precision(0))
    );
}

#[test]
fn projector_blocks_follow_card_order_while_texture_reads_are_deduplicated() {
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(input()).unwrap();
    let transforms = [pose(-4.)];
    let cards = [
        Card {
            size_m: [5., 3.],
            transforms: &transforms,
        },
        Card {
            size_m: [4., 2.],
            transforms: &transforms,
        },
    ];
    let mut camera = projector();
    camera.rotation_deg[2] = 90.;
    let outputs = add_projected_scene_to_graph(
        &mut graph,
        view(),
        settings(),
        &cards,
        &[texture, texture],
        &[None, Some(camera)],
        true,
        true,
    )
    .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 3);
    assert_eq!(plan.passes().len(), 2);
    for (pass, format, output) in [
        (&plan.passes()[0], "r32float", outputs.depth.unwrap()),
        (&plan.passes()[1], "rgba8unorm", outputs.color.unwrap()),
    ] {
        let Pass::Compute(pass) = pass else {
            panic!("Expected a card pass")
        };
        assert_eq!(
            pass.shader.as_str(),
            format!("fluxen.projected-cards.{format}.1.v1")
        );
        assert_eq!(pass.reads, [texture]);
        assert_eq!(pass.writes, [output]);
        assert_eq!(pass.workgroups, [1, 1, 1]);
        assert_eq!(pass.parameters.len(), 528);
        let word = |index: usize| {
            f32::from_ne_bytes(
                pass.parameters[index * 4..index * 4 + 4]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!((word(18), word(34)), (0., 0.));
        assert!(pass.parameters[272..336].iter().all(|&byte| byte == 0));
        let rows: Vec<_> = (84..100).map(word).collect();
        // Inverse +90° Z roll about (-1, 1, 0): (y - 1, -x - 1, z).
        assert_eq!(
            rows,
            [
                0.,
                1.,
                0.,
                -1.,
                -1.,
                0.,
                0.,
                -1.,
                0.,
                0.,
                1.,
                0.,
                4. / 9.,
                1.,
                8.,
                1.
            ]
        );
        assert!(pass.parameters[400..].iter().all(|&byte| byte == 0));
    }
}

#[test]
fn all_none_preserves_legacy_passes_and_invalid_projectors_leave_no_resources() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(input()).unwrap();
    let transforms = [pose(-4.)];
    let cards = [Card {
        size_m: [5., 3.],
        transforms: &transforms,
    }];
    let legacy = add_scene_to_graph(
        &mut graph,
        view(),
        settings(),
        &cards,
        &[source],
        true,
        false,
    )
    .unwrap();
    let same = add_projected_scene_to_graph(
        &mut graph,
        view(),
        settings(),
        &cards,
        &[source],
        &[None],
        true,
        false,
    )
    .unwrap();
    let mut invalid = projector();
    invalid.focal_mm = f32::NAN;
    assert_eq!(
        add_projected_scene_to_graph(
            &mut graph,
            view(),
            settings(),
            &cards,
            &[source],
            &[],
            true,
            true,
        ),
        Err(SceneGraphError::Scene(Error::ProjectorCount))
    );
    assert_eq!(
        add_projected_scene_to_graph(
            &mut graph,
            view(),
            settings(),
            &cards,
            &[source],
            &[Some(invalid)],
            true,
            true,
        ),
        Err(SceneGraphError::Scene(Error::Projector(0)))
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.textures().len(), 3);
    assert_eq!(plan.shader_sources().count(), 1);
    let [Pass::Compute(a), Pass::Compute(b)] = plan.passes() else {
        panic!("Expected two color passes")
    };
    assert_eq!(a.shader, b.shader);
    assert_eq!(a.parameters.len(), 272);
    assert_eq!(a.parameters, b.parameters);
    assert_eq!(a.reads, b.reads);
    assert_eq!(a.writes, [legacy.color.unwrap()]);
    assert_eq!(b.writes, [same.color.unwrap()]);
}

#[cfg(feature = "wgpu")]
fn readback(
    view: Camera,
    cards: &[Card<'_>],
    projectors: &[Option<Camera>],
    sources: &[Texture<'_>],
) -> Option<([[u8; 4]; 35], [f32; 35])> {
    use fluxen::graph::{
        GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput, InputBinding,
        InputResource, OutputBinding, OutputResource,
    };
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    let mut graph = RenderGraph::new();
    assert!(sources.len() == 1 || sources.len() == cards.len());
    let mut bindings = Vec::new();
    let mut uploads = Vec::new();
    let mut textures = Vec::new();
    for (name, source) in ["plate", "front"].into_iter().zip(sources) {
        let desc = TextureDesc::rgba8_2d(source.width, source.height, input().usage);
        let id = graph.import_texture(desc).unwrap();
        textures.push(id);
        bindings.push(InputBinding::new(name, InputResource::Texture(id)));
        uploads.push(GraphSessionInput {
            name,
            pixels: source.rgba.as_flattened(),
        });
    }
    assert_eq!(textures.len(), sources.len());
    textures.resize(cards.len(), textures[0]);
    let planes = add_projected_scene_to_graph(
        &mut graph,
        view,
        settings(),
        cards,
        &textures,
        projectors,
        true,
        true,
    )
    .unwrap();
    let inputs = GraphInputs::try_new(bindings).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("color", OutputResource::Texture(planes.color.unwrap())),
        OutputBinding::new("depth", OutputResource::Texture(planes.depth.unwrap())),
    ])
    .unwrap();
    let mut session = support::session_or_skip(GraphSession::new_with_independent_inputs(
        graph, inputs, "plate", outputs, 1,
    ))?;
    let frame = FrameDesc {
        image: input(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.),
        index: 0,
    };
    session.submit_inputs(frame, &uploads).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.outputs.len(), 2);
    let read = |index: usize, name: &str| {
        let output = &batch.outputs[index];
        assert_eq!(output.name, name);
        let GraphOutputValue::Texture { pixels, .. } = &output.value else {
            panic!("Expected {name} texture");
        };
        assert_eq!(pixels.len(), 35 * 4);
        pixels.as_chunks::<4>().0
    };
    let color = read(0, "color").try_into().unwrap();
    let depth = read(1, "depth");
    Some((color, std::array::from_fn(|i| f32::from_ne_bytes(depth[i]))))
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_projector_matches_cpu_and_analytic_corners_for_independent_cameras() {
    let image: [[u8; 4]; 9 * 7] = std::array::from_fn(|i| {
        let x = (i % 9) as u8;
        let y = (i / 9) as u8;
        [10 * x, 20 * y, 100 + x + y, 255]
    });
    let texture = Texture {
        width: 9,
        height: 7,
        rgba: &image,
    };
    let front = [pose(-4.)];
    let rear = [pose(-6.)];
    let card = Card {
        size_m: [5., 3.],
        transforms: &front,
    };
    let mut moved = view();
    moved.position_m[0] = 1.;
    let mut rolled = view();
    rolled.rotation_deg[2] = 90.;
    let mut inverted = projector();
    inverted.position_m = [0.; 3];
    inverted.rotation_deg[2] = -90.;
    let mut clipped = projector();
    clipped.position_m[0] = -4.5;
    let mut behind = projector();
    behind.position_m[2] = -5.;
    let cases = [
        (view(), card, projector(), 8, [30, 60, 106, 255]),
        (moved, card, projector(), 7, [30, 60, 106, 255]),
        (
            rolled,
            Card {
                size_m: [5.; 2],
                ..card
            },
            inverted,
            8,
            [60, 80, 110, 255],
        ),
        (view(), card, clipped, 17, [0; 4]),
        (view(), card, behind, 17, [0; 4]),
    ];
    for (camera, card, projection, index, expected) in cases {
        let projectors = [Some(projection)];
        let Some((color, depth)) = readback(camera, &[card], &projectors, &[texture]) else {
            return;
        };
        let prepared = prepare_projected(camera, settings(), &[card], &projectors).unwrap();
        let mut reference = [[0; 4]; 35];
        let mut z = [0.; 35];
        shade(&prepared, &[texture], &mut reference, &mut z).unwrap();
        assert_eq!(color[index], expected, "analytical pixel {index}");
        assert_eq!(color, reference);
        assert_eq!(depth, z);
        if index == 8 && projection.rotation_deg == [0.; 3] {
            assert_eq!(color[12], [70, 60, 110, 255]);
            assert_eq!(color[22], [30, 100, 108, 255]);
            assert_eq!(color[26], [70, 100, 112, 255]);
        }
    }

    let mut tilted = pose(-4.);
    tilted.scale = [2., 1., 1.];
    tilted.rotation_deg[1] = 30.;
    let transforms = [tilted];
    let cards = [Card {
        size_m: [2.; 2],
        transforms: &transforms,
    }];
    let projectors = [Some(projector())];
    let Some((color, depth)) = readback(view(), &cards, &projectors, &[texture]) else {
        return;
    };
    let prepared = prepare_projected(view(), settings(), &cards, &projectors).unwrap();
    let mut reference = [[0; 4]; 35];
    let mut z = [0.; 35];
    shade(&prepared, &[texture], &mut reference, &mut z).unwrap();
    assert_eq!(color, reference);
    assert_eq!(
        color[16..19],
        [[41, 83, 108, 255], [50, 80, 109, 255], [59, 77, 110, 255],]
    );
    // The plane is z = -4 - x/sqrt(3). GPU normals and the ray-plane
    // quotient round to f32 before storage, unlike the CPU calculation.
    let q = 1. / (4. * 3_f64.sqrt());
    for (index, expected) in [(16, 4. / (1. + q)), (17, 4.), (18, 4. / (1. - q))] {
        assert_eq!(z[index], expected as f32);
    }
    for (index, (&actual, &expected)) in depth.iter().zip(&z).enumerate() {
        assert!(
            (actual - expected).abs() <= 4. * f32::EPSILON * expected,
            "depth[{index}] GPU {actual} CPU {expected}"
        );
    }

    let mut source = image;
    source[41] = [255, 0, 0, 0];
    let cards = [
        card,
        Card {
            size_m: [9., 7.],
            transforms: &rear,
        },
    ];
    let projectors = [Some(projector()), None];
    let texture = Texture {
        width: 9,
        height: 7,
        rgba: &source,
    };
    let Some((color, depth)) = readback(view(), &cards, &projectors, &[texture]) else {
        return;
    };
    let prepared = prepare_projected(view(), settings(), &cards, &projectors).unwrap();
    let mut reference = [[0; 4]; 35];
    let mut z = [0.; 35];
    shade(&prepared, &[texture, texture], &mut reference, &mut z).unwrap();
    assert_eq!(depth[17], 6.);
    assert_eq!(depth[18], 4.);
    assert_eq!(color, reference);
    assert_eq!(depth, z);
}

// A 9x7 opaque back plate fills the view. The independent 5x3 front plate
// has unit magnification at 4 m, a transparent center and a distinct ramp.
#[test]
fn independent_sources_follow_the_projector_slot_and_its_own_extent() {
    let back = [[9, 19, 29, 255]; 63];
    let mut front: [[u8; 4]; 15] =
        std::array::from_fn(|i| [20 * (i % 5) as u8, 40 * (i / 5) as u8, 130, 255]);
    front[7] = [255, 0, 0, 0];
    let sources = [
        Texture {
            width: 9,
            height: 7,
            rgba: &back,
        },
        Texture {
            width: 5,
            height: 3,
            rgba: &front,
        },
    ];
    let rear = [pose(-6.)];
    let near = [pose(-4.)];
    let cards = [
        Card {
            size_m: [12., 10.],
            transforms: &rear,
        },
        Card {
            size_m: [7., 5.],
            transforms: &near,
        },
    ];
    let camera = Camera {
        aperture_mm: 5.,
        near_m: 4.,
        ..view()
    };
    let render = |projection: Camera| {
        let projectors = [None, Some(projection)];
        let prepared = prepare_projected(view(), settings(), &cards, &projectors).unwrap();
        let mut color = [[0; 4]; 35];
        let mut depth = [0.; 35];
        shade(&prepared, &sources, &mut color, &mut depth).unwrap();
        #[cfg(feature = "wgpu")]
        if let Some((gpu_color, gpu_depth)) = readback(view(), &cards, &projectors, &sources) {
            assert_eq!(gpu_color, color);
            assert_eq!(gpu_depth, depth);
        }
        (color, depth)
    };
    for (projection, left, right, middle) in [
        (camera, 1, 5, 3),
        (
            Camera {
                position_m: [1., 0., 0.],
                ..camera
            },
            2,
            6,
            4,
        ),
    ] {
        let (color, depth) = render(projection);
        for index in 0..35 {
            let (x, y) = (index % 7, index / 7);
            let visible =
                (left..=right).contains(&x) && (1..=3).contains(&y) && (x, y) != (middle, 2);
            let expected = if visible {
                ([20 * (x - left) as u8, 40 * (y - 1) as u8, 130, 255], 4.)
            } else {
                (back[0], 6.)
            };
            assert_eq!((color[index], depth[index]), expected, "pixel {x},{y}");
        }
    }
    // At the top row, centered source X is exactly -2.5 and +2.5.
    let (color, depth) = render(Camera {
        position_m: [-0.5, 0., 0.],
        ..camera
    });
    assert_eq!((color[7], depth[7]), (front[0], 4.));
    assert_eq!((color[12], depth[12]), (back[0], 6.));
    let (color, depth) = render(Camera {
        near_m: 1.,
        far_m: 4.,
        ..camera
    });
    assert_eq!(color, [back[0]; 35]);
    assert_eq!(depth, [6.; 35]);
}
