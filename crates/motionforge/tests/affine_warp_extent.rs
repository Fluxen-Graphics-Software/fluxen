use motionforge::advanced::EffectError;
use motionforge::{
    Extent, GraphError, Pass, TextureDesc, TextureUsage,
    algorithms::{AffineWarp, warp_rgba8_affine_to_extent},
    graph::{AffineWarpNode, RenderGraph},
};

#[test]
fn affine_warp_declares_non_aligned_source_and_output_extents() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba8_2d(
            37,
            29,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let warp = AffineWarp::new([1.0, 0.0, 3.0], [0.0, 1.0, 2.0]);
    let output = warp
        .add_to_graph_with_extent(&mut graph, source, Extent::new_2d(31, 23))
        .expect("different output extent is supported by the facade warp");
    let plan = graph.finish().unwrap();

    let output_desc = plan
        .textures()
        .iter()
        .find(|resource| resource.id == output)
        .expect("warp output resource is declared")
        .desc;
    assert_eq!(
        (output_desc.extent.width, output_desc.extent.height),
        (31, 23)
    );
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("affine warp must lower to one compute pass");
    };
    assert_eq!(pass.label, "affine warp");
    assert_eq!(pass.shader.as_str(), "motionforge.warp.affine");
    assert_eq!(pass.reads, [source]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 2, 1]);
    let mut expected_parameters = Vec::with_capacity(40);
    for value in [37_u32, 29, 31, 23] {
        expected_parameters.extend_from_slice(&value.to_ne_bytes());
    }
    for value in [1.0_f32, 0.0, 3.0, 0.0, 1.0, 2.0] {
        expected_parameters.extend_from_slice(&value.to_ne_bytes());
    }
    assert_eq!(pass.parameters, expected_parameters);
}

#[test]
fn affine_warp_node_accepts_an_explicit_output_extent() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba8_2d(
            37,
            29,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output_extent = Extent::new_2d(31, 23);
    let transform = AffineWarp::new([1.0, 0.0, 3.0], [0.0, 1.0, 2.0]);

    let output = graph
        .attach(AffineWarpNode::new(source, transform).with_output_extent(output_extent))
        .expect("the graph node should expose the existing cropped affine warp");
    let plan = graph.finish().unwrap();

    let output_resource = plan
        .textures()
        .iter()
        .find(|resource| resource.id == output)
        .expect("the affine output texture must be declared");
    assert_eq!(output_resource.desc.extent, output_extent);
    assert_eq!(output_resource.desc.format, motionforge::PixelFormat::Rgba8);
    assert_eq!(plan.textures().len(), 2);
    assert_eq!(plan.passes().len(), 1);
    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .expect("the affine node must declare a compute pass");
    assert_eq!(pass.shader.as_str(), "motionforge.warp.affine");
    assert_eq!(pass.reads, vec![source]);
    assert_eq!(pass.writes, vec![output]);
    assert_eq!(pass.workgroups, [2, 2, 1]);
    let mut expected_parameters = Vec::new();
    for value in [37_u32, 29, 31, 23] {
        expected_parameters.extend(value.to_ne_bytes());
    }
    for value in [1.0_f32, 0.0, 3.0, 0.0, 1.0, 2.0] {
        expected_parameters.extend(value.to_ne_bytes());
    }
    assert_eq!(pass.parameters, expected_parameters);
}

#[test]
fn affine_warp_node_derives_output_extent_from_input_by_default() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba8_2d(
            37,
            29,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();

    let output = graph
        .attach(AffineWarpNode::new(source, AffineWarp::identity()))
        .expect("default affine node should preserve its graph input extent");
    let plan = graph.finish().unwrap();
    let output_resource = plan
        .textures()
        .iter()
        .find(|resource| resource.id == output)
        .expect("the affine output texture must be declared");

    assert_eq!(output_resource.desc.extent, Extent::new_2d(37, 29));
}

#[test]
fn affine_warp_node_rejects_unsupported_input_without_mutating_the_graph() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba32_float_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();

    let error = graph
        .attach(
            AffineWarpNode::new(source, AffineWarp::identity())
                .with_output_extent(Extent::new_2d(11, 7)),
        )
        .expect_err("unsupported RGBA32F input must return a typed graph error");
    assert!(matches!(
        error,
        EffectError::Graph(GraphError::UnsupportedTextureFormat { texture }) if texture == source
    ));
    let plan = graph
        .finish()
        .expect("rejected warp must leave the graph valid");
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.passes().is_empty());
}

#[test]
fn affine_warp_cpu_reference_resamples_non_aligned_extent_and_zero_fills_borders() {
    let (source_width, source_height) = (37_u32, 29_u32);
    let mut source = vec![0_u8; (source_width * source_height * 4) as usize];
    for y in 0..source_height {
        for x in 0..source_width {
            let offset = ((y * source_width + x) * 4) as usize;
            source[offset..offset + 4].copy_from_slice(&[
                (x * 3) as u8,
                (y * 5) as u8,
                (x + y) as u8,
                255,
            ]);
        }
    }
    let warp = AffineWarp::new([1.0, 0.0, -4.0], [0.0, 1.0, -3.0]);
    let output = warp_rgba8_affine_to_extent(&source, 37, 29, 31, 23, warp)
        .expect("CPU reference accepts distinct source and output extents");

    assert_eq!(output.len(), 31 * 23 * 4);
    assert_eq!(
        &output[0..4],
        &[0, 0, 0, 0],
        "out-of-bounds samples are transparent"
    );
    let interior_offset = (5 * 31 + 8) * 4;
    let source_offset = (2 * 37 + 4) * 4;
    assert_eq!(
        &output[interior_offset..interior_offset + 4],
        &source[source_offset..source_offset + 4],
        "integer-coordinate interior samples preserve all RGBA channels"
    );
}
