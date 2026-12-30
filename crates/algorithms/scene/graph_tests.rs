use super::*;
use fluxen_core::{AlphaMode, ImageDesc, ImageKind, PixelFormat, TextureDesc, TextureUsage};
use fluxen_gpu::{Pass, RenderGraph, ShaderId};

fn camera() -> Camera {
    Camera {
        position_m: [1., 2., 0.],
        rotation_deg: [0.; 3],
        aperture_mm: 36.,
        focal_mm: 18.,
        near_m: 0.5,
        far_m: 32.,
    }
}

fn settings() -> RenderSettings {
    RenderSettings {
        width: 19,
        height: 15,
        sampling: Sampling::Center,
    }
}

fn card(transforms: &[Transform3D]) -> Card<'_> {
    Card {
        size_m: [4., 2.],
        transforms,
    }
}

fn input(graph: &mut RenderGraph, width: u32, height: u32) -> fluxen_gpu::TextureId {
    graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap()
}

#[test]
fn scene_graph_orders_planes_and_packs_shared_inputs_once() {
    let mut graph = RenderGraph::new();
    let a = input(&mut graph, 17, 13);
    let b = input(&mut graph, 1, 1);
    let transforms = [
        Transform3D {
            translation_m: [0., 0., -4.],
            rotation_deg: [0., 0., 90.],
            scale: [2., 1., 1.],
        },
        Transform3D {
            translation_m: [1., 0., 0.],
            rotation_deg: [0.; 3],
            scale: [1.; 3],
        },
    ];
    let cards = [card(&transforms), card(&[]), card(&[])];
    let outputs = add_scene_to_graph(
        &mut graph,
        camera(),
        settings(),
        &cards,
        &[b, a, b],
        true,
        true,
    )
    .unwrap();
    let depth = outputs.depth.unwrap();
    let color = outputs.color.unwrap();
    let display = add_depth_display_to_graph(&mut graph, depth, 1., 8.).unwrap();
    let plan = graph.finish().unwrap();
    let textures = plan.textures();
    assert_eq!(textures.len(), 5);
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC;
    for (resource, id, format, kind) in [
        (&textures[2], depth, PixelFormat::R32Float, ImageKind::Depth),
        (&textures[3], color, PixelFormat::Rgba8, ImageKind::Color),
        (&textures[4], display, PixelFormat::Rgba8, ImageKind::Color),
    ] {
        assert_eq!(resource.id, id);
        assert_eq!(resource.desc.format, format);
        assert_eq!(resource.desc.usage, usage);
        assert_eq!(
            (resource.desc.extent.width, resource.desc.extent.height),
            (19, 15)
        );
        assert!(!resource.external);
        assert_eq!(resource.image.as_ref().unwrap().kind, kind);
    }
    let mut expected = vec![9.5_f32, 0.5, 32., 3.];
    // Camera point (x, y, z) becomes (x, y + 2, z) after undoing the
    // parent translation. Undoing the child rotation and scale yields
    // ((y + 2) / 2, -x, z + 4).
    expected.extend([
        0., 0.5, 0., 1., -1., 0., 0., 0., 0., 0., 1., 4., 4., 2., 0., 0.,
    ]);
    for slot in [1., 0.] {
        expected.extend([
            1., 0., 0., 1., 0., 1., 0., 2., 0., 0., 1., 0., 4., 2., slot, 0.,
        ]);
    }
    expected.resize(68, 0.);
    let bytes: Vec<_> = expected.into_iter().flat_map(f32::to_ne_bytes).collect();
    assert_eq!(plan.passes().len(), 3);
    for (pass, id, format) in [
        (&plan.passes()[0], depth, "r32float"),
        (&plan.passes()[1], color, "rgba8unorm"),
    ] {
        let Pass::Compute(pass) = pass else {
            panic!("Expected a scene compute pass");
        };
        assert_eq!(pass.shader.as_str(), format!("fluxen.cards.{format}.2.v2"));
        assert_eq!(pass.reads, [b, a]);
        assert_eq!(pass.writes, [id]);
        assert_eq!(pass.workgroups, [2, 1, 1]);
        assert_eq!(pass.parameters, bytes);
    }
    let Pass::Compute(pass) = &plan.passes()[2] else {
        panic!("Expected a depth display pass");
    };
    assert_eq!(pass.shader.as_str(), "fluxen.depth-display.v1");
    assert_eq!(pass.reads, [depth]);
    assert_eq!(pass.writes, [display]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.parameters,
        [1_f32, 8., 0., 0.]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn scene_graph_validates_every_shader_variant_and_allocates_only_requested_planes() {
    for count in 1..=4 {
        for depth in [false, true] {
            let mut graph = RenderGraph::new();
            let textures: Vec<_> = (0..count).map(|_| input(&mut graph, 1, 1)).collect();
            let outputs = add_scene_to_graph(
                &mut graph,
                camera(),
                settings(),
                &vec![card(&[]); count],
                &textures,
                !depth,
                depth,
            )
            .unwrap();
            assert_eq!(outputs.color.is_some(), !depth);
            assert_eq!(outputs.depth.is_some(), depth);
            if let Some(plane) = outputs.depth {
                add_depth_display_to_graph(&mut graph, plane, 1., 8.).unwrap();
            }
            let plan = graph.finish().unwrap();
            let passes = if depth { 2 } else { 1 };
            assert_eq!(plan.passes().len(), passes);
            assert_eq!(plan.textures().len(), count + passes);
            for (id, source) in plan.shader_sources() {
                let module = naga::front::wgsl::parse_str(source)
                    .unwrap_or_else(|error| panic!("{id:?}: {error}"));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::empty(),
                )
                .validate(&module)
                .unwrap_or_else(|error| panic!("{id:?}: {error}"));
            }
        }
    }
}

#[test]
fn projected_variants_validate_all_slots_and_planes() {
    for count in 1..=4 {
        let mut graph = RenderGraph::new();
        let textures: Vec<_> = (0..count)
            .map(|slot| input(&mut graph, slot as u32 + 1, 3))
            .collect();
        let mut projectors = vec![None; count];
        projectors[count - 1] = Some(camera());
        let outputs = add_projected_scene_to_graph(
            &mut graph,
            camera(),
            settings(),
            &vec![card(&[]); count],
            &textures,
            &projectors,
            true,
            true,
        )
        .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(plan.shader_sources().count(), 2);
        assert_eq!(plan.passes().len(), 2);
        for (pass, format, output) in [
            (&plan.passes()[0], "r32float", outputs.depth.unwrap()),
            (&plan.passes()[1], "rgba8unorm", outputs.color.unwrap()),
        ] {
            let Pass::Compute(pass) = pass else {
                panic!("Expected compute pass")
            };
            assert_eq!(
                pass.shader.as_str(),
                format!("fluxen.projected-cards.{format}.{count}.v1")
            );
            assert_eq!(pass.reads, textures);
            assert_eq!(pass.writes, [output]);
            assert_eq!(pass.workgroups, [2, 1, 1]);
            assert_eq!(pass.parameters.len(), 528);
            let source = plan.shader_source(&pass.shader).unwrap();
            assert!(source.contains("let color = projected_sample(i, point, local);"));
            assert!(source.contains("projectors: array<Projector, 4>"));
            for slot in 0..count {
                assert!(source.contains(format!("textureDimensions(layer{slot})").as_str()));
                assert!(source.contains(format!("filtered(layer{slot}, local, extent)").as_str()));
            }
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{format} {count}: {error}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{format} {count}: {error}"));
        }
    }
}

#[test]
fn projected_color_conflict_rolls_back_the_earlier_depth_plane() {
    let mut graph = RenderGraph::new();
    let texture = input(&mut graph, 5, 3);
    let shader = ShaderId::new("fluxen.projected-cards.rgba8unorm.1.v1");
    graph.register_wgsl(shader.clone(), "reserved").unwrap();
    assert!(
        add_projected_scene_to_graph(
            &mut graph,
            camera(),
            settings(),
            &[card(&[])],
            &[texture],
            &[Some(camera())],
            true,
            true,
        )
        .is_err()
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 1);
    assert_eq!(plan.shader_source(&shader), Some("reserved"));
}

#[test]
fn scene_graph_rejects_invalid_inputs_and_rolls_back_a_late_shader_conflict() {
    let mut graph = RenderGraph::new();
    let texture = input(&mut graph, 1, 1);
    let mut image = ImageDesc::rgba8_color(1, 1).unwrap();
    image.color.alpha_mode = AlphaMode::Premultiplied;
    let incompatible = graph.import_image(image).unwrap();
    let cards = [card(&[])];
    assert!(
        add_scene_to_graph(&mut graph, camera(), settings(), &cards, &[], true, false).is_err()
    );
    assert!(
        add_scene_to_graph(
            &mut graph,
            camera(),
            settings(),
            &cards,
            &[incompatible],
            true,
            false
        )
        .is_err()
    );
    assert!(
        add_scene_to_graph(
            &mut graph,
            camera(),
            settings(),
            &cards,
            &[texture],
            false,
            false
        )
        .is_err()
    );
    assert!(add_depth_display_to_graph(&mut graph, texture, 1., 8.).is_err());
    let shader = ShaderId::new("fluxen.cards.rgba8unorm.1.v2");
    graph.register_wgsl(shader.clone(), "reserved").unwrap();
    assert!(
        add_scene_to_graph(
            &mut graph,
            camera(),
            settings(),
            &cards,
            &[texture],
            true,
            true
        )
        .is_err()
    );
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 2);
    assert!(plan.passes().is_empty());
    assert_eq!(plan.shader_sources().count(), 1);
    assert_eq!(plan.shader_source(&shader), Some("reserved"));
}
