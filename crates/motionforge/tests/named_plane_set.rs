use motionforge::graph::{
    NamedPlane, NamedPlaneSet, OutputResource, Pass, PlaneSetError, RenderGraph, TextureCopyNode,
};
use motionforge::{Extent, PixelFormat, ResourceDimension, TextureDesc, TextureUsage};

fn scalar_desc(width: u32, height: u32, format: PixelFormat) -> TextureDesc {
    TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(width, height),
        format,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        mip_levels: 1,
        array_layers: 1,
    }
}

fn named(name: &str, texture: motionforge::graph::TextureId) -> NamedPlane {
    NamedPlane::new(name, texture)
}

#[test]
fn named_plane_set_preserves_order_and_uses_exact_case_sensitive_selection() {
    let mut graph = RenderGraph::new();
    let depth = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R32Float))
        .unwrap();
    let confidence = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R16Float))
        .unwrap();
    let planes = NamedPlaneSet::try_new(
        &graph,
        vec![named("Depth", depth), named("Confidence", confidence)],
    )
    .unwrap();

    assert_eq!(planes.planes().len(), 2);
    assert_eq!(planes.planes()[0].name, "Depth");
    assert_eq!(planes.planes()[0].texture, depth);
    assert_eq!(planes.planes()[1].name, "Confidence");
    assert_eq!(planes.planes()[1].texture, confidence);
    assert_eq!(planes.extent(), Extent::new_2d(17, 9));
    assert_eq!(planes.select("Depth").unwrap().texture, depth);
    assert!(matches!(
        planes.select("depth"),
        Err(PlaneSetError::MissingName { name }) if name == "depth"
    ));
}

#[test]
fn named_plane_set_rejects_invalid_names_resources_formats_dimensions_and_extents() {
    let mut graph = RenderGraph::new();
    let scalar = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R16Float))
        .unwrap();
    let scalar_other_extent = graph
        .import_texture(scalar_desc(18, 9, PixelFormat::R32Float))
        .unwrap();
    let rgba = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let volume = graph
        .import_texture(TextureDesc {
            dimension: ResourceDimension::D3,
            extent: Extent::new_3d(17, 9, 2),
            format: PixelFormat::R32Float,
            usage: TextureUsage::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
        })
        .unwrap();
    let mip_chain = graph
        .import_texture(TextureDesc {
            mip_levels: 2,
            ..scalar_desc(17, 9, PixelFormat::R32Float)
        })
        .unwrap();
    let array = graph
        .import_texture(TextureDesc {
            array_layers: 2,
            ..scalar_desc(17, 9, PixelFormat::R32Float)
        })
        .unwrap();

    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![]),
        Err(PlaneSetError::EmptySet)
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("", scalar)]),
        Err(PlaneSetError::EmptyName)
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(
            &graph,
            vec![named("Depth", scalar), named("Depth", scalar_other_extent)]
        ),
        Err(PlaneSetError::DuplicateName { name }) if name == "Depth"
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("Color", rgba)]),
        Err(PlaneSetError::UnsupportedFormat {
            format: PixelFormat::Rgba8
        })
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("Volume", volume)]),
        Err(PlaneSetError::UnsupportedDimension {
            actual: ResourceDimension::D3
        })
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("MipChain", mip_chain)]),
        Err(PlaneSetError::UnsupportedTopology {
            mip_levels: 2,
            array_layers: 1
        })
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("Array", array)]),
        Err(PlaneSetError::UnsupportedTopology {
            mip_levels: 1,
            array_layers: 2
        })
    ));
    assert!(matches!(
        NamedPlaneSet::try_new(
            &graph,
            vec![
                named("Depth", scalar),
                named("Confidence", scalar_other_extent)
            ]
        ),
        Err(PlaneSetError::ExtentMismatch {
            expected: Extent {
                width: 17,
                height: 9,
                depth: 1
            },
            actual: Extent {
                width: 18,
                height: 9,
                depth: 1
            }
        })
    ));

    let mut foreign_graph = RenderGraph::new();
    let foreign_texture = foreign_graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R16Float))
        .unwrap();
    assert!(matches!(
        NamedPlaneSet::try_new(&graph, vec![named("Foreign", foreign_texture)]),
        Err(PlaneSetError::UnknownTexture { texture }) if texture == foreign_texture
    ));
}

#[test]
fn named_plane_set_merge_is_ordered_transactional_and_graph_local() {
    let mut graph = RenderGraph::new();
    let depth = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R32Float))
        .unwrap();
    let confidence = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R16Float))
        .unwrap();
    let labels = graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R32Float))
        .unwrap();
    let first = NamedPlaneSet::try_new(&graph, vec![named("Depth", depth)]).unwrap();
    let second = NamedPlaneSet::try_new(
        &graph,
        vec![named("Confidence", confidence), named("Labels", labels)],
    )
    .unwrap();
    let merged = NamedPlaneSet::merge([first, second]).unwrap();

    assert_eq!(
        merged
            .planes()
            .iter()
            .map(|plane| (plane.name.as_str(), plane.texture))
            .collect::<Vec<_>>(),
        [
            ("Depth", depth),
            ("Confidence", confidence),
            ("Labels", labels)
        ]
    );

    let left = NamedPlaneSet::try_new(&graph, vec![named("Depth", depth)]).unwrap();
    let right = NamedPlaneSet::try_new(&graph, vec![named("Depth", confidence)]).unwrap();
    assert!(matches!(
        NamedPlaneSet::merge([left, right]),
        Err(PlaneSetError::DuplicateName { name }) if name == "Depth"
    ));

    let mut another_graph = RenderGraph::new();
    let another_texture = another_graph
        .import_texture(scalar_desc(17, 9, PixelFormat::R32Float))
        .unwrap();
    let local = NamedPlaneSet::try_new(&graph, vec![named("Local", depth)]).unwrap();
    let foreign =
        NamedPlaneSet::try_new(&another_graph, vec![named("Foreign", another_texture)]).unwrap();
    assert!(matches!(
        NamedPlaneSet::merge([local, foreign]),
        Err(PlaneSetError::DifferentGraphs)
    ));
}

#[test]
fn named_plane_set_maps_outputs_without_changing_graph_resources_or_passes() {
    let mut graph = RenderGraph::new();
    let depth_desc = scalar_desc(17, 9, PixelFormat::R32Float);
    let confidence_desc = scalar_desc(17, 9, PixelFormat::R16Float);
    let depth = graph.import_texture(depth_desc).unwrap();
    let confidence = graph.import_texture(confidence_desc).unwrap();
    graph.add_upload(depth, vec![0; 17 * 9 * 4]).unwrap();
    graph.add_upload(confidence, vec![0; 17 * 9 * 2]).unwrap();
    let uploads_before = graph.upload_count(depth) + graph.upload_count(confidence);

    let planes = NamedPlaneSet::try_new(
        &graph,
        vec![named("Depth", depth), named("Confidence", confidence)],
    )
    .unwrap();
    let selected_texture = planes.select("Confidence").unwrap().texture;
    let merged = NamedPlaneSet::merge([planes]).unwrap();
    let outputs = merged.graph_outputs().unwrap();

    assert_eq!(graph.texture_desc(depth), Some(depth_desc));
    assert_eq!(graph.texture_desc(confidence), Some(confidence_desc));
    assert_eq!(
        graph.upload_count(depth) + graph.upload_count(confidence),
        uploads_before
    );
    assert_eq!(
        outputs
            .bindings()
            .iter()
            .map(|binding| (binding.name.as_str(), &binding.resource))
            .collect::<Vec<_>>(),
        [
            ("Depth", &OutputResource::Texture(depth)),
            ("Confidence", &OutputResource::Texture(confidence))
        ]
    );

    let copied = graph
        .attach(TextureCopyNode::new(selected_texture))
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 3);
    assert_eq!(plan.passes().len(), 3);
    assert!(matches!(
        plan.passes().last(),
        Some(Pass::CopyTexture { source, destination })
            if *source == selected_texture && *destination == copied
    ));
    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == copied)
            .map(|resource| resource.desc),
        Some(confidence_desc)
    );
}
