use super::{GraphError, GraphNode, RenderGraph};
use crate::{
    Access, BufferBinding, BufferComputePass, BufferDesc, BufferUsage, ComputePass,
    ExternalInferencePass, ExternalOperationIdentity, ExternalTensorBinding, ImageDesc,
    InferencePlacement, MixedComputePass, PointwiseOperation, PointwiseSemantics, ProviderPolicy,
    RuntimeRepeatRegion, ScalarType, ShaderId, TensorConversionKind, TensorConversionPass,
    TensorConversionPlacement, TensorDescriptor, TensorLayout, TensorMemory, TensorResource,
    TensorShape, TextureDesc, TextureUsage,
};

struct FailingComprehensiveGraphNode;

impl GraphNode for FailingComprehensiveGraphNode {
    type Output = ();
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let texture_desc = TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED
                | TextureUsage::STORAGE
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
        );
        let transient_texture = graph.create_texture(texture_desc)?;
        let image = ImageDesc::rgba8_color(8, 8).map_err(GraphError::InvalidDescriptor)?;
        graph.create_image(image.clone())?;
        graph.import_image(image)?;
        graph.import_texture(texture_desc)?;
        graph.import_history_texture(texture_desc)?;

        let buffer_desc = BufferDesc::new(16, BufferUsage::STORAGE | BufferUsage::COPY_DST);
        let read_buffer = graph.create_buffer(buffer_desc)?;
        let write_buffer = graph.import_buffer(buffer_desc)?;
        graph.add_buffer_upload(write_buffer, vec![0; 16])?;

        let tensor_desc = TensorDescriptor {
            scalar: ScalarType::F32,
            shape: TensorShape::Static(vec![1, 8, 8, 4]),
            layout: TensorLayout::NHWC,
            strides: vec![1024, 128, 16, 4],
            alignment: 16,
            memory: TensorMemory::Host,
        };
        let conversion_tensor = graph.create_tensor(TensorResource::new(
            "rollback.conversion",
            tensor_desc.clone(),
        ))?;
        let input_tensor = graph.create_tensor(TensorResource::new(
            "rollback.external.input",
            tensor_desc.clone(),
        ))?;
        let output_tensor = graph.import_tensor(TensorResource::new(
            "rollback.external.output",
            tensor_desc.clone(),
        ))?;
        graph.add_tensor_conversion_pass(TensorConversionPass {
            label: "rollback.image-to-tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: transient_texture,
            tensor: conversion_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })?;

        let shader = ShaderId::new("motionforge.test.rollback.pointwise");
        let source = "@compute @workgroup_size(1) fn main() {}";
        graph.register_pointwise_wgsl(
            shader.clone(),
            source,
            PointwiseSemantics::for_operation(PointwiseOperation::Exposure),
        )?;
        graph.add_upload(transient_texture, vec![0; 8 * 8 * 4])?;
        let output_texture =
            graph.create_texture(TextureDesc::rgba8_2d(8, 8, TextureUsage::STORAGE))?;
        let initial = graph.add_compute_pass(ComputePass {
            label: "rollback.texture compute".into(),
            shader: shader.clone(),
            reads: vec![transient_texture],
            writes: vec![output_texture],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })?;
        graph
            .register_f32_parameter(initial, "gain", 0, -4.0, 4.0, "stops")
            .expect("register a parameter before the forced rollback");
        let repeat = graph.add_buffer_compute_pass(BufferComputePass {
            label: "rollback.buffer compute".into(),
            shader: ShaderId::new("motionforge.test.rollback.buffer"),
            reads: vec![read_buffer],
            writes: vec![write_buffer],
            bindings: vec![
                BufferBinding::storage(0, read_buffer, Access::Read),
                BufferBinding::storage(1, write_buffer, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        graph.register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![initial],
            passes: vec![repeat],
            condition_buffer: write_buffer,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 2,
        })?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "rollback.mixed compute".into(),
            shader: ShaderId::new("motionforge.test.rollback.mixed"),
            reads: vec![transient_texture],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, read_buffer, Access::Read)],
            buffer_reads: vec![read_buffer],
            buffer_writes: Vec::new(),
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        graph.add_external_inference_pass(ExternalInferencePass {
            label: "rollback.external".into(),
            operation: "test.operation".into(),
            identity: ExternalOperationIdentity {
                model_hash: [1; 32],
                signature_hash: [2; 32],
                runtime_abi: "test.abi".into(),
            },
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor_desc.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor_desc,
            }],
            provider: ProviderPolicy::Auto,
            placement: InferencePlacement::HostStaging,
        })?;

        Err(GraphError::EmptyTensorLabel)
    }
}

#[test]
fn graph_attach_rollback_restores_an_unassigned_graph_id() {
    let mut graph = RenderGraph::new();
    assert_eq!(
        graph.attach(FailingComprehensiveGraphNode),
        Err(GraphError::EmptyTensorLabel)
    );
    assert_eq!(graph.graph_id, 0);
}

#[test]
fn graph_attach_rollback_covers_every_owned_resource_and_step_collection() {
    let mut graph = RenderGraph::new();
    let existing_texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_upload(existing_texture, vec![0x5a; 8 * 8 * 4])
        .unwrap();
    let shared_shader = ShaderId::new("motionforge.test.rollback.pointwise");
    graph
        .register_wgsl(shared_shader, "@compute @workgroup_size(1) fn main() {}")
        .unwrap();
    let graph_id = graph.graph_id;

    let error = graph.attach(FailingComprehensiveGraphNode).unwrap_err();

    assert_eq!(error, GraphError::EmptyTensorLabel);
    assert_eq!(graph.graph_id, graph_id);
    assert_eq!(graph.textures.len(), 1);
    assert_eq!(graph.buffers.len(), 0);
    assert_eq!(graph.tensors.len(), 0);
    assert_eq!(graph.passes.len(), 1);
    assert_eq!(graph.steps.len(), 1);
    assert_eq!(graph.tensor_conversions.len(), 0);
    assert_eq!(graph.shader_sources.len(), 1);
    assert_eq!(graph.pointwise_semantics.len(), 0);
    assert_eq!(graph.history_textures.len(), 0);
    assert!(graph.parameter_slots.is_empty());
    assert!(graph.runtime_repeat_regions.is_empty());

    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.buffers().is_empty());
    assert!(plan.tensors().is_empty());
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.steps().len(), 1);
    assert!(plan.tensor_conversions().is_empty());
    assert_eq!(plan.shader_sources().count(), 1);
    assert!(plan.history_textures().is_empty());
    assert!(plan.parameter_slots().is_empty());
    assert!(plan.runtime_repeat_regions().is_empty());
}
