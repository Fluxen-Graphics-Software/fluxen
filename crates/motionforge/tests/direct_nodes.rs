//! RED facade contracts for the first direct graph-node slice.
//!
//! These tests deliberately name the public node types that the direct-node architecture
//! promises. They must remain facade-only and should fail at compilation until the named node
//! surface is implemented. The tests for contracts that already exist are executable today.

use std::fmt;

use motionforge::advanced::EffectError;
use motionforge::graph::{
    BlendMaskFit, BlendNode, GraphNode, ImageToTensorNode, TemporalNode, TensorConversionKind,
    TensorConversionPlacement, TensorToImageNode,
};
use motionforge::{
    BinaryMorphologyConfig, Blend, BlendMode, ColorGrade, ComputePass, FrameInterpolation,
    GaussianBlur, GraphError, Levels, MorphologyConfig, MorphologyOperation, MorphologyRadius,
    MorphologyTransform, RenderGraph, ScalarType, ShaderEffect, ShaderId, Sharpen, TemporalDenoise,
    TensorDescriptor, TensorLayout, TensorMemory, TensorShape, TextureDesc, TextureId,
    TextureUsage, TranslationWarp,
};

const COPY_SHADER: &str = r#"
    @group(0) @binding(0) var input_texture: texture_2d<f32>;
    @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

    @compute @workgroup_size(8, 8, 1)
    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
    }
"#;

fn image_descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED | TextureUsage::STORAGE)
}

fn graph_with_input() -> (RenderGraph, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image_descriptor()).unwrap();
    (graph, input)
}

fn tensor_descriptor(width: u32, height: u32) -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 4, height as usize, width as usize]),
        layout: TensorLayout::NCHW,
        strides: vec![
            4 * height as usize * width as usize * 4,
            height as usize * width as usize * 4,
            width as usize * 4,
            4,
        ],
        alignment: 16,
        memory: TensorMemory::Host,
    }
}

/// A user-defined graph operation must be able to declare work without depending on an internal
/// workspace crate or submitting backend commands during attachment.
#[derive(Clone, Copy, Debug)]
struct CustomCopyNode {
    input: TextureId,
}

impl GraphNode for CustomCopyNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let input_desc = graph
            .texture_desc(self.input)
            .ok_or(GraphError::UnknownTexture {
                texture: self.input,
            })?;
        let output = graph.create_texture(TextureDesc {
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ..input_desc
        })?;
        let shader = ShaderId::new("motionforge.test.direct-node-copy");
        graph.register_wgsl(shader.clone(), COPY_SHADER)?;
        graph.add_compute_pass(ComputePass {
            label: "direct-node custom copy".into(),
            shader,
            reads: vec![self.input],
            writes: vec![output],
            workgroups: [3, 2, 1],
            parameters: Vec::new(),
        })?;
        Ok(output)
    }
}

#[test]
fn direct_named_unary_nodes_cover_representative_effect_families() {
    let (mut graph, input) = graph_with_input();

    // These names are the intended public graph-first contract. Their absence is the expected RED
    // failure until the generic unary node implementation and thin named wrappers are added.
    let blurred = graph
        .attach(motionforge::graph::BlurNode::new(
            input,
            GaussianBlur::new(1, 1.0).unwrap(),
        ))
        .unwrap();
    let sobel = graph
        .attach(motionforge::graph::SobelNode::new(input))
        .unwrap();
    let levels = graph
        .attach(motionforge::graph::LevelsNode::new(
            input,
            Levels::new(0.05, 0.95, 1.1, 0.0, 1.0).unwrap(),
        ))
        .unwrap();
    let color_grade = graph
        .attach(motionforge::graph::ColorGradeNode::new(
            input,
            ColorGrade::default(),
        ))
        .unwrap();
    let warp = graph
        .attach(motionforge::graph::WarpNode::new(
            input,
            TranslationWarp { dx: 1, dy: -1 },
        ))
        .unwrap();
    let sharpen = graph
        .attach(motionforge::graph::SharpenNode::new(
            input,
            Sharpen::new(0.75).unwrap(),
        ))
        .unwrap();
    let morphology = graph
        .attach(motionforge::graph::MorphologyNode::new(
            input,
            MorphologyConfig::from(motionforge::GrayscaleMorphologyConfig::new(
                MorphologyRadius::square(1).unwrap(),
            )),
            MorphologyOperation::Dilate,
        ))
        .unwrap();

    for output in [
        blurred,
        sobel,
        levels,
        color_grade,
        warp,
        sharpen,
        morphology,
    ] {
        assert_ne!(
            output, input,
            "a direct unary node must produce a new graph resource"
        );
    }

    let plan = graph.finish().unwrap();
    assert!(
        plan.passes().len() >= 7,
        "each named node must contribute its declared graph work"
    );
}

#[test]
fn direct_nodes_compose_with_blend_using_explicit_resource_edges() {
    let (mut graph, background) = graph_with_input();
    let foreground = graph.import_texture(image_descriptor()).unwrap();

    let processed_foreground = graph
        .attach(motionforge::graph::BlurNode::new(
            foreground,
            GaussianBlur::new(1, 1.0).unwrap(),
        ))
        .unwrap();
    let blended = graph
        .attach(BlendNode::new(
            background,
            processed_foreground,
            Blend::new(BlendMode::Screen, 0.5).unwrap(),
        ))
        .unwrap();
    let graded = graph
        .attach(motionforge::graph::LevelsNode::new(
            blended,
            Levels::default(),
        ))
        .unwrap();

    assert_ne!(processed_foreground, foreground);
    assert_ne!(blended, background);
    assert_ne!(graded, blended);

    let plan = graph.finish().unwrap();
    assert!(plan.passes().len() >= 4);
    assert!(plan.texture_lifetimes().iter().any(|(texture, lifetime)| {
        *texture == blended && lifetime.first_use.is_some() && lifetime.last_use.is_some()
    }));
}

#[test]
fn blend_node_rejects_formats_not_supported_by_its_rgba8_shader() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc {
        format: motionforge::PixelFormat::Rgba16,
        ..image_descriptor()
    };
    let background = graph.import_texture(descriptor).unwrap();
    let foreground = graph.import_texture(descriptor).unwrap();
    let error = graph.attach(BlendNode::new(
        background,
        foreground,
        Blend::new(BlendMode::Screen, 0.5).unwrap(),
    ));

    assert!(matches!(
        error,
        Err(motionforge::advanced::EffectError::Graph(
            GraphError::UnsupportedTextureFormat { texture }
        )) if texture == foreground
    ));
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[test]
fn masked_blend_validates_sources_before_declaring_the_blend_pass() {
    let mut graph = RenderGraph::new();
    let unsupported = TextureDesc {
        format: motionforge::PixelFormat::Rgba16,
        ..image_descriptor()
    };
    let background = graph.import_texture(unsupported).unwrap();
    let foreground = graph.import_texture(unsupported).unwrap();
    let mask = graph.import_texture(image_descriptor()).unwrap();

    let error = graph.attach(
        BlendNode::new(
            background,
            foreground,
            Blend::new(BlendMode::Screen, 0.5).unwrap(),
        )
        .with_mask(mask),
    );

    assert!(matches!(
        error,
        Err(motionforge::advanced::EffectError::Graph(
            GraphError::UnsupportedTextureFormat { texture }
        )) if texture == foreground
    ));
    assert!(graph.finish().unwrap().passes().is_empty());
}

#[test]
fn masked_blend_fuses_matte_sampling_into_one_blend_pass() {
    let (mut graph, background) = graph_with_input();
    let foreground = graph.import_texture(image_descriptor()).unwrap();
    let mask = graph.import_texture(image_descriptor()).unwrap();
    let output = graph
        .attach(
            BlendNode::new(
                background,
                foreground,
                Blend::new(BlendMode::Screen, 0.5).unwrap(),
            )
            .with_mask(mask),
        )
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    match &plan.passes()[0] {
        motionforge::Pass::Compute(pass) => {
            assert_eq!(pass.shader.as_str(), "motionforge.blend");
            assert_eq!(pass.reads, [background, foreground, mask]);
            assert_eq!(pass.writes, [output]);
            assert_eq!(pass.workgroups, [2, 1, 1]);
            assert_eq!(
                u32::from_ne_bytes(pass.parameters[8..12].try_into().unwrap()),
                1
            );
            assert_eq!(pass.parameters.len(), 32);
        }
        pass => panic!("expected fused mask and blend pass, got {pass:?}"),
    }
}

#[test]
fn blend_mask_fit_declares_mask_resource_fit_parameters_and_output_extent() {
    let mut graph = RenderGraph::new();
    let image = image_descriptor();
    let background = graph.import_texture(image).unwrap();
    let foreground = graph.import_texture(image).unwrap();
    let matte = graph
        .import_texture(TextureDesc {
            extent: motionforge::Extent::new_2d(7, 5),
            ..image
        })
        .unwrap();

    let output = graph
        .attach(
            BlendNode::new(
                background,
                foreground,
                Blend::new(BlendMode::Screen, 0.75).unwrap(),
            )
            .with_mask(matte)
            .with_mask_fit(BlendMaskFit::Contain)
            .with_mask_offset(3, -2),
        )
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == output)
            .unwrap()
            .desc
            .extent,
        image.extent
    );
    assert_eq!(plan.passes().len(), 1);
    match &plan.passes()[0] {
        motionforge::Pass::Compute(pass) => {
            assert_eq!(pass.shader.as_str(), "motionforge.blend");
            assert_eq!(pass.reads, [background, foreground, matte]);
            assert_eq!(pass.writes, [output]);
            assert_eq!(pass.workgroups, [2, 1, 1]);
            assert_eq!(
                pass.parameters,
                [
                    6_u32.to_ne_bytes(),
                    0.75_f32.to_ne_bytes(),
                    1_u32.to_ne_bytes(),
                    (BlendMaskFit::Contain as u32).to_ne_bytes(),
                    3_i32.to_ne_bytes(),
                    (-2_i32).to_ne_bytes(),
                    0_u32.to_ne_bytes(),
                    0_u32.to_ne_bytes(),
                ]
                .concat()
            );
            assert_eq!(pass.parameters.len(), 32);
        }
        pass => panic!("expected fused mask and blend compute pass, got {pass:?}"),
    }
}

#[test]
fn color_grade_node_attaches_an_optional_lut_without_effect_wrapping() {
    let (mut graph, input) = graph_with_input();
    let lut = motionforge::color::Lut3d::identity(2).unwrap();

    let output = graph
        .attach(motionforge::graph::ColorGradeNode::new(input, ColorGrade::default()).with_lut(lut))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 2);
    let lut_texture = match &plan.passes()[0] {
        motionforge::Pass::Upload { texture, data } => {
            assert_eq!(data.len(), 2 * 2 * 2 * 4);
            *texture
        }
        pass => panic!("expected the LUT upload before the fused compute, got {pass:?}"),
    };
    let lut_descriptor = plan
        .textures()
        .iter()
        .find(|resource| resource.id == lut_texture)
        .expect("the uploaded LUT texture must have a graph descriptor");
    assert_eq!(
        lut_descriptor.desc.dimension,
        motionforge::ResourceDimension::D3
    );
    assert_eq!(
        lut_descriptor.desc.extent,
        motionforge::Extent::new_3d(2, 2, 2)
    );

    let motionforge::Pass::Compute(pass) = &plan.passes()[1] else {
        panic!("the fused LUT grade must declare one compute pass");
    };
    assert_eq!(pass.shader.as_str(), "motionforge.color-grade-lut");
    assert_eq!(pass.reads, [input, lut_texture]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters.len(), 160);
}

#[test]
fn morphology_node_supports_binary_configuration_through_facade() {
    let (mut graph, input) = graph_with_input();
    let output = graph.attach(motionforge::graph::MorphologyNode::new(
        input,
        MorphologyConfig::from(BinaryMorphologyConfig::new(
            128,
            MorphologyRadius::square(1).unwrap(),
        )),
        MorphologyOperation::Dilate,
    ));

    assert!(output.is_ok());
    assert_eq!(graph.finish().unwrap().passes().len(), 1);
}

#[test]
fn morphology_node_supports_composite_configuration_through_facade() {
    let (mut graph, input) = graph_with_input();
    let output = graph
        .attach(motionforge::graph::MorphologyNode::with_transform(
            input,
            MorphologyConfig::from(motionforge::GrayscaleMorphologyConfig::new(
                MorphologyRadius::square(1).unwrap(),
            )),
            MorphologyTransform::TopHat,
        ))
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 3);
    assert!(plan.textures().iter().any(|resource| resource.id == output));
}

#[test]
fn custom_shader_has_a_direct_graph_node_path() {
    let (mut graph, input) = graph_with_input();
    let output = graph
        .attach(motionforge::graph::ShaderNode::new(
            input,
            ShaderEffect::new("motionforge.test.direct-shader", COPY_SHADER)
                .with_parameters(vec![0; 16])
                .with_workgroup_size([8, 8, 1]),
        ))
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_ne!(output, input);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.test.direct-shader")),
        Some(COPY_SHADER)
    );
}

#[test]
fn custom_graph_node_is_facade_only_and_declares_metadata() {
    let (mut graph, input) = graph_with_input();
    let output = graph.attach(CustomCopyNode { input }).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.test.direct-node-copy")),
        Some(COPY_SHADER)
    );
    assert_eq!(plan.texture_lifetimes().len(), 2);
}

#[test]
fn invalid_custom_node_input_is_transactional() {
    let (mut graph, _) = graph_with_input();
    let mut foreign_graph = RenderGraph::new();
    let foreign_input = foreign_graph.import_texture(image_descriptor()).unwrap();

    let error = graph.attach(CustomCopyNode {
        input: foreign_input,
    });
    assert!(matches!(error, Err(GraphError::UnknownTexture { .. })));

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 0);
    assert_eq!(
        plan.allocation_inspection().textures().len(),
        1,
        "failed attachment must not append resources"
    );
}

#[test]
fn facade_namespaces_expose_the_direct_node_contract_without_internal_crates() {
    let _ = motionforge::algorithms::GaussianBlur::new(1, 1.0).unwrap();
    let _ = motionforge::color::ColorGrade::default();
    let _ = motionforge::effects::ShaderEffect::new("motionforge.test.namespace", COPY_SHADER);
    let _ = motionforge::graph::RenderGraph::new();

    // Keep these references in the facade namespace so a future implementation cannot satisfy
    // the contract by exposing only an implementation-crate path.
    let _: fn(TextureId, GaussianBlur) -> motionforge::graph::BlurNode =
        motionforge::graph::BlurNode::new;
    let _: fn(TextureId) -> motionforge::graph::SobelNode = motionforge::graph::SobelNode::new;
}

#[test]
fn temporal_node_binds_history_and_exposes_requirements() {
    let (mut graph, input) = graph_with_input();
    let history = graph.import_history_texture(image_descriptor()).unwrap();
    let effect = motionforge::TemporalDenoiseEffect::new(TemporalDenoise::new(0.5, 0.1).unwrap());
    let node = TemporalNode::new(input, effect).with_history_texture(history);

    assert_eq!(node.temporal_requirements().history, 1);
    let output = graph.attach(node).unwrap();
    let plan = graph.finish().unwrap();

    assert!(plan.history_textures().contains(&history));
    assert!(matches!(
        &plan.passes()[0],
        motionforge::Pass::Compute(pass)
            if pass.reads == vec![input, history] && pass.writes == vec![output]
    ));
}

#[test]
fn temporal_node_rejects_missing_or_mismatched_history_transactionally() {
    let (mut graph, input) = graph_with_input();
    let effect = motionforge::TemporalDenoiseEffect::new(TemporalDenoise::new(0.5, 0.1).unwrap());
    assert_eq!(
        graph.attach(TemporalNode::new(input, effect)),
        Err(EffectError::MissingHistory)
    );

    let wrong_history = graph
        .import_history_texture(TextureDesc::rgba8_2d(8, 9, TextureUsage::SAMPLED))
        .unwrap();
    let error = graph.attach(
        TemporalNode::new(
            input,
            motionforge::TemporalDenoiseEffect::new(TemporalDenoise::new(0.5, 0.1).unwrap()),
        )
        .with_history_texture(wrong_history),
    );
    assert!(matches!(error, Err(EffectError::HistoryMismatch { .. })));
    assert_eq!(graph.finish().unwrap().passes().len(), 0);
}

#[test]
fn temporal_denoise_accepts_history_with_compatible_shape_and_format() {
    let (mut graph, input) = graph_with_input();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(
            TemporalNode::new(
                input,
                motionforge::TemporalDenoiseEffect::new(TemporalDenoise::new(0.5, 0.1).unwrap()),
            )
            .with_history_texture(history),
        )
        .unwrap();

    let plan = graph.finish().unwrap();
    assert!(plan.history_textures().contains(&history));
    assert!(matches!(
        &plan.passes()[0],
        motionforge::Pass::Compute(pass)
            if pass.reads == [input, history] && pass.writes == [output]
    ));
}

#[test]
fn frame_interpolation_node_declares_two_explicit_texture_inputs() {
    let (mut graph, first) = graph_with_input();
    let second = graph.import_texture(image_descriptor()).unwrap();
    let output = graph
        .attach(motionforge::graph::FrameInterpolationNode::new(
            first,
            second,
            FrameInterpolation::new(0.5).unwrap(),
        ))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert!(matches!(
        &plan.passes()[0],
        motionforge::Pass::Compute(pass)
            if pass.reads == vec![first, second] && pass.writes == vec![output]
    ));
}

#[test]
fn image_to_tensor_declares_static_f32_host_staging() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let descriptor = tensor_descriptor(17, 9);
    let tensor = graph
        .attach(ImageToTensorNode::new(input, descriptor.clone()))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.tensor(tensor).unwrap().descriptor, descriptor);
    let conversion = &plan.tensor_conversions()[0];
    assert_eq!(conversion.kind, TensorConversionKind::ImageToTensor);
    assert_eq!(conversion.texture, input);
    assert_eq!(conversion.tensor, tensor);
    assert_eq!(
        conversion.placement,
        TensorConversionPlacement::HostStaging {
            readback_copies: 1,
            upload_copies: 0,
        }
    );
}

#[test]
fn tensor_to_image_declares_upload_staging_and_preserves_extent() {
    let mut graph = RenderGraph::new();
    let descriptor = tensor_descriptor(17, 9);
    let tensor = graph
        .import_tensor(motionforge::TensorResource::new("input", descriptor))
        .unwrap();
    let output_desc = TextureDesc::rgba8_2d(
        17,
        9,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let output = graph
        .attach(TensorToImageNode::new(tensor, output_desc))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.textures()
            .iter()
            .find(|resource| resource.id == output)
            .map(|resource| resource.desc),
        Some(output_desc)
    );
    let conversion = &plan.tensor_conversions()[0];
    assert_eq!(conversion.kind, TensorConversionKind::TensorToImage);
    assert_eq!(
        conversion.placement,
        TensorConversionPlacement::HostStaging {
            readback_copies: 0,
            upload_copies: 1,
        }
    );
}

#[test]
fn conversion_tensor_remains_live_across_an_explicit_round_trip() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let descriptor = tensor_descriptor(17, 9);
    let tensor = graph
        .attach(ImageToTensorNode::new(input, descriptor.clone()))
        .unwrap();
    let output = graph
        .attach(TensorToImageNode::new(
            tensor,
            TextureDesc::rgba8_2d(
                17,
                9,
                TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
            ),
        ))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.tensor(tensor).unwrap().descriptor, descriptor);
    assert_eq!(plan.tensor_conversions().len(), 2);
    assert_eq!(plan.tensor_conversions()[0].tensor, tensor);
    assert_eq!(plan.tensor_conversions()[1].tensor, tensor);
    assert_eq!(plan.tensor_conversions()[1].texture, output);
}

#[test]
fn conversion_rejects_mismatched_extent_without_mutating_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let error = graph.attach(ImageToTensorNode::new(input, tensor_descriptor(16, 9)));

    assert!(matches!(
        error,
        Err(motionforge::TensorConversionError::ExtentMismatch { .. })
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.tensors().is_empty());
    assert!(plan.tensor_conversions().is_empty());
}

#[test]
fn temporal_and_conversion_nodes_compose_through_one_graph_api() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let temporal = graph
        .attach(
            TemporalNode::new(
                input,
                motionforge::TemporalBlendEffect::new(
                    motionforge::TemporalBlend::new(0.25).unwrap(),
                ),
            )
            .with_history_texture(history),
        )
        .unwrap();
    let tensor = graph
        .attach(ImageToTensorNode::new(temporal, tensor_descriptor(17, 9)))
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.tensor_conversions().len(), 1);
    assert_eq!(plan.tensor_conversions()[0].tensor, tensor);
}

#[allow(dead_code)]
fn _typed_error_must_remain_displayable(error: impl std::error::Error + Send + Sync + 'static) {
    let _ = fmt::format(format_args!("{error}"));
}
