use super::*;
use fluxen_core::{BorderPolicy, TileShape};

#[test]
fn indirect_buffer_compute_pass_validates_dispatch_args_and_tracks_dependencies() {
    let mut first = RenderGraph::new();
    let args = first
        .import_buffer(BufferDesc::new(
            32,
            BufferUsage::STORAGE | BufferUsage::INDIRECT | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let output = first.create_buffer(BufferDesc::storage(64)).unwrap();
    first.add_buffer_upload(args, vec![0; 32]).unwrap();
    first
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "indirect transform".into(),
            shader: ShaderId::new("test.indirect_transform"),
            reads: vec![],
            writes: vec![output],
            bindings: vec![BufferBinding::storage(0, output, Access::Write)],
            dispatch: IndirectDispatch {
                buffer: args,
                offset: 4,
            },
            parameters: Vec::new(),
        })
        .unwrap();
    let first = first.finish().unwrap();

    assert!(matches!(first.passes()[0], Pass::BufferUpload { .. }));
    assert!(matches!(first.passes()[1], Pass::IndirectBufferCompute(_)));

    let mut second = first.clone();
    let Pass::IndirectBufferCompute(pass) = &mut second.passes[1] else {
        panic!("expected indirect buffer compute pass");
    };
    pass.dispatch.offset = 8;

    assert_ne!(
        first.cache_key(TraceBackend::new().capabilities()),
        second.cache_key(TraceBackend::new().capabilities()),
        "indirect dispatch buffer and byte offset must participate in plan identity"
    );
}

#[test]
fn indirect_buffer_compute_pass_accepts_explicit_readwrite_atomic_state() {
    let mut graph = RenderGraph::new();
    let args = graph
        .import_buffer(BufferDesc::new(
            12,
            BufferUsage::STORAGE | BufferUsage::INDIRECT | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let state = graph.create_buffer(BufferDesc::storage(16)).unwrap();
    graph.add_buffer_upload(args, vec![0; 12]).unwrap();
    graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "atomic readwrite state".into(),
            shader: ShaderId::new("test.indirect_atomic_state"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![BufferBinding::storage(0, state, Access::ReadWrite)],
            dispatch: IndirectDispatch {
                buffer: args,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .expect("an explicit readwrite binding must permit atomics on indirect state");

    let plan = graph.finish().unwrap();
    let Pass::IndirectBufferCompute(pass) = &plan.passes()[1] else {
        panic!("expected an indirect compute pass");
    };
    assert_eq!(pass.reads, [state]);
    assert_eq!(pass.writes, [state]);
    assert_eq!(pass.bindings[0].access, Access::ReadWrite);
}

#[test]
fn buffer_compute_pass_accepts_only_explicit_readwrite_state_aliases() {
    let mut graph = RenderGraph::new();
    let state = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(state, vec![0; 16]).unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "fixed dispatch readwrite state".into(),
            shader: ShaderId::new("test.fixed_readwrite_state"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![BufferBinding::storage(0, state, Access::ReadWrite)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .expect("an explicit ReadWrite binding must permit fixed-dispatch state updates");
    let plan = graph.finish().unwrap();
    let Pass::BufferCompute(pass) = plan.passes().last().unwrap() else {
        panic!("expected a fixed buffer compute pass");
    };
    assert_eq!(pass.reads, [state]);
    assert_eq!(pass.writes, [state]);
    assert_eq!(pass.bindings.len(), 1);
    assert_eq!(pass.bindings[0].access, Access::ReadWrite);

    for access in [Access::Read, Access::Write] {
        let mut graph = RenderGraph::new();
        let state = graph
            .create_buffer(BufferDesc::new(
                16,
                BufferUsage::STORAGE | BufferUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_buffer_upload(state, vec![0; 16]).unwrap();
        let error = graph
            .add_buffer_compute_pass(BufferComputePass {
                label: "fixed dispatch mismatched state".into(),
                shader: ShaderId::new("test.fixed_mismatched_state"),
                reads: vec![state],
                writes: vec![state],
                bindings: vec![BufferBinding::storage(0, state, access)],
                workgroups: [1, 1, 1],
                parameters: Vec::new(),
            })
            .expect_err("a read/write alias requires exactly one ReadWrite binding");
        assert!(
            matches!(error, GraphError::ReadWriteBufferAlias { .. }),
            "binding access {access:?} must reject a state alias, got {error:?}"
        );
    }

    let mut graph = RenderGraph::new();
    let state = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(state, vec![0; 16]).unwrap();
    let error = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "fixed dispatch duplicate state aliases".into(),
            shader: ShaderId::new("test.fixed_duplicate_state_aliases"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![
                BufferBinding::storage(0, state, Access::Read),
                BufferBinding::storage(1, state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .expect_err(
            "a state alias must use one ReadWrite binding, not separate Read and Write bindings",
        );
    assert!(
        matches!(error, GraphError::ReadWriteBufferAlias { .. }),
        "separate Read/Write bindings must reject one aliased resource, got {error:?}"
    );
}

#[test]
fn indirect_buffer_compute_pass_rejects_missing_indirect_usage() {
    let mut graph = RenderGraph::new();
    let args = graph.import_buffer(BufferDesc::storage(12)).unwrap();
    let output = graph.create_buffer(BufferDesc::storage(64)).unwrap();

    let error = graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "missing indirect usage".into(),
            shader: ShaderId::new("test.indirect_transform"),
            reads: vec![],
            writes: vec![output],
            bindings: vec![BufferBinding::storage(0, output, Access::Write)],
            dispatch: IndirectDispatch {
                buffer: args,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .unwrap_err();

    assert_eq!(
        error,
        GraphError::MissingBufferUsage {
            buffer: args,
            required: BufferUsage::INDIRECT,
        }
    );
}

#[test]
fn indirect_buffer_compute_pass_rejects_unaligned_and_out_of_range_arguments() {
    for (size, offset) in [(16, 2), (16, 8)] {
        let mut graph = RenderGraph::new();
        let args = graph
            .import_buffer(BufferDesc::new(size, BufferUsage::INDIRECT))
            .unwrap();
        let output = graph.create_buffer(BufferDesc::storage(64)).unwrap();
        let result = graph.add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "invalid indirect range".into(),
            shader: ShaderId::new("test.indirect_transform"),
            reads: vec![],
            writes: vec![output],
            bindings: vec![BufferBinding::storage(0, output, Access::Write)],
            dispatch: IndirectDispatch {
                buffer: args,
                offset,
            },
            parameters: Vec::new(),
        });

        assert!(result.is_err(), "accepted size={size}, offset={offset}");
    }
}

fn texture(usage: TextureUsage) -> TextureDesc {
    TextureDesc::rgba8_2d(8, 8, usage)
}

fn tensor_resource(label: &str) -> TensorResource {
    tensor_resource_for_extent(label, 1, 1)
}

fn tensor_resource_for_extent(label: &str, width: usize, height: usize) -> TensorResource {
    TensorResource::new(
        label,
        TensorDescriptor {
            scalar: ScalarType::F32,
            shape: TensorShape::Static(vec![1, height, width, 4]),
            layout: TensorLayout::NHWC,
            strides: vec![width * height * 16, width * 16, 16, 4],
            alignment: 16,
            memory: TensorMemory::Host,
        },
    )
}

#[test]
fn tensor_conversion_execution_contract_rejects_shape_mismatch() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(texture(TextureUsage::COPY_SRC))
        .unwrap();
    let tensor = graph
        .create_tensor(TensorResource::new(
            "mismatched",
            TensorDescriptor {
                scalar: ScalarType::F32,
                shape: TensorShape::Static(vec![1, 2, 8, 4]),
                layout: TensorLayout::NHWC,
                strides: vec![256, 128, 16, 4],
                alignment: 4,
                memory: TensorMemory::BackendStaging,
            },
        ))
        .unwrap();

    let error = graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "image-to-tensor.mismatch".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap_err();

    assert!(matches!(
        error,
        GraphError::InvalidTensorConversion(TensorConversionExecutionError::ExtentMismatch { .. })
    ));
    let plan = graph.finish().unwrap();
    assert!(
        plan.steps().is_empty(),
        "failed conversion must be transactional"
    );
}

#[test]
fn tensor_conversion_execution_contract_preserves_direction_and_descriptors() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(texture(TextureUsage::COPY_SRC))
        .unwrap();
    let tensor = graph
        .create_tensor(TensorResource::new(
            "image",
            TensorDescriptor {
                scalar: ScalarType::F32,
                shape: TensorShape::Static(vec![1, 8, 8, 4]),
                layout: TensorLayout::NHWC,
                strides: vec![1024, 128, 16, 4],
                alignment: 4,
                memory: TensorMemory::BackendStaging,
            },
        ))
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let PlanStep::TensorConversion { conversion, .. } = plan.steps().get(0).unwrap() else {
        panic!("expected an image-to-tensor step");
    };
    let execution = plan.tensor_conversion_execution(conversion).unwrap();
    assert_eq!(execution.kind, TensorConversionKind::ImageToTensor);
    assert_eq!(execution.texture, texture);
    assert_eq!(execution.tensor, tensor);
    assert_eq!(
        execution.texture_desc.extent,
        Extent {
            width: 8,
            height: 8,
            depth: 1
        }
    );
    assert_eq!(execution.tensor_desc.layout, TensorLayout::NHWC);
}

struct FailingGraphNode;

impl GraphNode for FailingGraphNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let output = graph.create_texture(texture(TextureUsage::STORAGE))?;
        let shader = ShaderId::new("test.failing-attach");
        graph.register_wgsl(shader.clone(), "@compute fn main() {}")?;
        graph.add_compute_pass(ComputePass {
            label: "failing attach".into(),
            shader,
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![1, 2, 3],
        })?;
        Err(GraphError::EmptyTensorLabel)
    }
}

struct SuccessfulGraphNode;

impl GraphNode for SuccessfulGraphNode {
    type Output = TextureId;
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let output = graph.create_texture(texture(TextureUsage::STORAGE))?;
        let shader = ShaderId::new("test.successful-attach");
        graph.register_wgsl(shader.clone(), "@compute fn main() {}")?;
        graph.add_compute_pass(ComputePass {
            label: "successful attach".into(),
            shader,
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![4, 5, 6],
        })?;
        Ok(output)
    }
}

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
        graph.add_compute_pass(ComputePass {
            label: "rollback.texture compute".into(),
            shader: shader.clone(),
            reads: vec![transient_texture],
            writes: vec![output_texture],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })?;
        graph.add_buffer_compute_pass(BufferComputePass {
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
fn graph_attach_rolls_back_resources_passes_and_shaders_on_failure() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();

    let error = graph.attach(FailingGraphNode).unwrap_err();

    assert_eq!(error, GraphError::EmptyTensorLabel);
    let plan = graph.finish().unwrap();
    assert_eq!(input.index(), 0);
    assert_eq!(plan.textures().len(), 1);
    assert_eq!(plan.passes().len(), 0);
    assert_eq!(plan.shader_sources().count(), 0);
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

    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.buffers().is_empty());
    assert!(plan.tensors().is_empty());
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.steps().len(), 1);
    assert!(plan.tensor_conversions().is_empty());
    assert_eq!(plan.shader_sources().count(), 1);
    assert!(plan.history_textures().is_empty());
}

#[test]
fn graph_attach_commits_all_changes_on_success() {
    let mut graph = RenderGraph::new();

    let output = graph.attach(SuccessfulGraphNode).unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(output.index(), 0);
    assert_eq!(plan.textures().len(), 1);
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.shader_sources().count(), 1);
}

#[test]
fn graph_handles_are_not_interchangeable_across_graphs() {
    let mut first = RenderGraph::new();
    let first_texture = first
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let first_buffer = first.import_buffer(BufferDesc::storage(64)).unwrap();
    let first_tensor = first.import_tensor(tensor_resource("first")).unwrap();

    let mut second = RenderGraph::new();
    let second_texture = second
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let second_buffer = second.import_buffer(BufferDesc::storage(64)).unwrap();
    let second_tensor = second.import_tensor(tensor_resource("second")).unwrap();

    assert_ne!(first_texture, second_texture);
    assert_ne!(first_buffer, second_buffer);
    assert_ne!(first_tensor, second_tensor);
    assert_eq!(second.texture_desc(first_texture), None);
    assert_eq!(second.buffer_desc(first_buffer), None);
    assert_eq!(second.tensor(first_tensor), None);
}

#[test]
fn output_bindings_validate_names_and_resource_provenance() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "output".into(),
            shader: ShaderId::new("test.output"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.validate_output_bindings(&[
            OutputBinding::new("result", OutputResource::Texture(output)),
            OutputBinding::new("result", OutputResource::Texture(output)),
        ]),
        Err(OutputBindingError::DuplicateName {
            name: "result".into(),
        })
    );
    assert_eq!(
        plan.validate_output_bindings(&[OutputBinding::new("", OutputResource::Texture(output),)]),
        Err(OutputBindingError::EmptyName)
    );

    let mut foreign_graph = RenderGraph::new();
    let foreign = foreign_graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    assert_eq!(
        plan.validate_output_bindings(&[OutputBinding::new(
            "foreign",
            OutputResource::Texture(foreign),
        )]),
        Err(OutputBindingError::UnknownTexture { texture: foreign })
    );
}

#[test]
fn render_plan_steps_preserve_conversion_order() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let before = graph
        .create_texture(texture(
            TextureUsage::STORAGE | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let tensor = graph
        .create_tensor(tensor_resource_for_extent("image-tensor", 8, 8))
        .unwrap();

    graph
        .add_compute_pass(ComputePass {
            label: "before conversion".into(),
            shader: ShaderId::new("test.before-conversion"),
            reads: vec![input],
            writes: vec![before],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "image to tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: before,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "after conversion".into(),
            shader: ShaderId::new("test.after-conversion"),
            reads: vec![before],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.steps().len(), 3);
    assert!(matches!(
        plan.steps().get(0).unwrap(),
        PlanStep::Pass {
            pass: Pass::Compute(pass),
            ..
        } if pass.label == "before conversion"
    ));
    assert!(matches!(
        plan.steps().get(1).unwrap(),
        PlanStep::TensorConversion { conversion, .. }
            if conversion.kind == TensorConversionKind::ImageToTensor
    ));
    assert!(matches!(
        plan.steps().get(2).unwrap(),
        PlanStep::Pass { pass: Pass::Compute(pass), .. } if pass.label == "after conversion"
    ));

    let segments = plan.segments();
    assert_eq!(segments.len(), 1);
    assert_eq!(
        segments[0],
        ExecutionSegment::Gpu {
            start: 0,
            end: 3,
            label: "before conversion".into(),
        }
    );
    let subplan = plan.gpu_subplan(0, 3);
    assert!(subplan.steps().eq(plan.steps()));
    assert_eq!(subplan.tensor_conversions(), plan.tensor_conversions());
}

#[test]
fn optimize_for_outputs_prunes_unused_tensor_conversions() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_SRC))
        .unwrap();
    let tensor = graph
        .create_tensor(tensor_resource_for_extent("unused-image-tensor", 8, 8))
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "unused image to tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: input,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "live output".into(),
            shader: ShaderId::new("test.live-output"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let (optimized, report) = plan
        .optimize_for_outputs(&[OutputResource::Texture(output)])
        .unwrap();

    assert_eq!(report.retained_passes, 1);
    assert_eq!(optimized.tensor_conversions(), &[]);
    assert!(
        optimized
            .steps()
            .all(|step| !matches!(step, PlanStep::TensorConversion { .. }))
    );
    assert_eq!(optimized.passes().len(), 1);
}

#[test]
fn graph_outputs_preserve_named_order_and_reject_duplicates() {
    let mut graph = RenderGraph::new();
    let texture_a = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    let buffer_b = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("image", OutputResource::Texture(texture_a)),
        OutputBinding::new("stats", OutputResource::Buffer(buffer_b)),
    ])
    .unwrap();

    assert_eq!(
        outputs
            .bindings()
            .iter()
            .map(|binding| binding.name.as_str())
            .collect::<Vec<_>>(),
        vec!["image", "stats"]
    );
    assert_eq!(
        GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(texture_a)),
            OutputBinding::new("image", OutputResource::Buffer(buffer_b)),
        ]),
        Err(GraphBindingError::DuplicateName {
            name: "image".into(),
        })
    );
}

#[test]
fn unavailable_execution_report_is_not_a_zero_value_claim() {
    let report = ExecutionReport::unavailable();

    assert_eq!(
        report.submissions,
        ReportValue::Unavailable(ReportUnavailable::NotExecuted)
    );
    assert_eq!(
        report.allocations.physical_memory_reuse,
        ReportValue::Unavailable(ReportUnavailable::NotExecuted)
    );
}

#[test]
fn graph_zero_copy_error_is_typed_and_keeps_source_chain() {
    let error = GraphError::ZeroCopy(ZeroCopyError::CapabilityMissing {
        provider: ProviderKind::Cpu,
        reason: "test".into(),
    });

    assert_eq!(
        error.to_string(),
        "zero-copy validation failed: provider Cpu lacks interop capability: test"
    );
    assert!(error.source().is_some());
}

#[test]
fn optimize_for_outputs_retains_texture_and_buffer_dependencies() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let buffer = graph
        .create_buffer(BufferDesc::new(
            64,
            BufferUsage::COPY_DST | BufferUsage::STORAGE,
        ))
        .unwrap();
    graph.add_buffer_upload(buffer, vec![0; 64]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    let dead = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "mixed output".into(),
            shader: ShaderId::new("test.mixed_output"),
            reads: vec![input],
            writes: vec![output],
            buffer_bindings: vec![BufferBinding::storage(2, buffer, Access::Read)],
            buffer_reads: vec![buffer],
            buffer_writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "dead".into(),
            shader: ShaderId::new("test.dead"),
            reads: vec![input],
            writes: vec![dead],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    plan.validate_output_bindings(&[
        OutputBinding::new("image", OutputResource::Texture(output)),
        OutputBinding::new("buffer", OutputResource::Buffer(buffer)),
    ])
    .unwrap();

    let (optimized, report) = plan
        .optimize_for_outputs(&[
            OutputResource::Texture(output),
            OutputResource::Buffer(buffer),
        ])
        .unwrap();

    assert_eq!(report.original_passes, 3);
    assert_eq!(report.retained_passes, 2);
    assert!(matches!(optimized.passes()[0], Pass::BufferUpload { .. }));
    assert!(matches!(optimized.passes()[1], Pass::MixedCompute(_)));
}

#[test]
fn optimize_for_outputs_preserves_indirect_runtime_repeat_dependencies() {
    let mut graph = RenderGraph::new();
    let storage = |size| BufferDesc::new(size, BufferUsage::STORAGE);
    let state_a = graph.create_buffer(storage(16)).unwrap();
    let state_b = graph.create_buffer(storage(16)).unwrap();
    let condition = graph.create_buffer(storage(4)).unwrap();
    let output = graph.create_buffer(storage(16)).unwrap();
    let dispatch_args = graph
        .create_buffer(BufferDesc::new(
            12,
            BufferUsage::STORAGE | BufferUsage::INDIRECT,
        ))
        .unwrap();

    let args_producer = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "write runtime indirect arguments".into(),
            shader: ShaderId::new("test.runtime-indirect-args"),
            reads: vec![],
            writes: vec![dispatch_args],
            bindings: vec![BufferBinding::storage(0, dispatch_args, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let initialize = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "initialize repeated state".into(),
            shader: ShaderId::new("test.runtime-state-init"),
            reads: vec![],
            writes: vec![state_a],
            bindings: vec![BufferBinding::storage(0, state_a, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let initial_condition = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "initialize runtime condition".into(),
            shader: ShaderId::new("test.runtime-condition-init"),
            reads: vec![state_a],
            writes: vec![condition],
            bindings: vec![
                BufferBinding::storage(0, state_a, Access::Read),
                BufferBinding::storage(1, condition, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let update_a_to_b = graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "repeated indirect state A to B".into(),
            shader: ShaderId::new("test.runtime-state-a-to-b"),
            reads: vec![state_a],
            writes: vec![state_b],
            bindings: vec![
                BufferBinding::storage(0, state_a, Access::Read),
                BufferBinding::storage(1, state_b, Access::Write),
            ],
            dispatch: IndirectDispatch {
                buffer: dispatch_args,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .unwrap();
    let update_b_to_a = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "repeated state B to A".into(),
            shader: ShaderId::new("test.runtime-state-b-to-a"),
            reads: vec![state_b],
            writes: vec![state_a],
            bindings: vec![
                BufferBinding::storage(0, state_b, Access::Read),
                BufferBinding::storage(1, state_a, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let update_condition = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "write repeated runtime condition".into(),
            shader: ShaderId::new("test.runtime-condition-update"),
            reads: vec![state_a],
            writes: vec![condition],
            bindings: vec![
                BufferBinding::storage(0, state_a, Access::Read),
                BufferBinding::storage(1, condition, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let output_pass = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "publish repeated state".into(),
            shader: ShaderId::new("test.runtime-output"),
            reads: vec![state_a],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, state_a, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![args_producer, initialize, initial_condition],
            passes: vec![update_a_to_b, update_b_to_a, update_condition],
            condition_buffer: condition,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 7,
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let (optimized, _) = plan
        .optimize_for_outputs(&[OutputResource::Buffer(output)])
        .unwrap();

    assert_eq!(
        optimized.runtime_repeat_regions().len(),
        1,
        "output pruning must retain the executor-controlled convergence region"
    );
    let region = &optimized.runtime_repeat_regions()[0];
    assert_eq!(region.condition_buffer, condition);
    assert_eq!(
        region.initial_passes,
        [args_producer, initialize, initial_condition]
    );
    assert_eq!(
        region.passes,
        [update_a_to_b, update_b_to_a, update_condition]
    );
    assert!(optimized.passes().iter().any(|pass| matches!(
        pass,
        Pass::BufferCompute(pass) if pass.label == "write runtime indirect arguments"
    )));
    assert!(optimized.passes().iter().any(|pass| matches!(
        pass,
        Pass::IndirectBufferCompute(pass)
            if pass.label == "repeated indirect state A to B"
                && pass.dispatch.buffer == dispatch_args
                && pass.dispatch.offset == 0
    )));
    assert!(optimized.passes().iter().any(|pass| matches!(
        pass,
        Pass::BufferCompute(pass) if pass.label == "write repeated runtime condition"
    )));
    assert!(optimized.passes().iter().any(|pass| matches!(
        pass,
        Pass::BufferCompute(pass) if pass.label == "publish repeated state"
    )));
    assert_eq!(
        optimized.pass_ids(),
        &[
            args_producer,
            initialize,
            initial_condition,
            update_a_to_b,
            update_b_to_a,
            update_condition,
            output_pass
        ]
    );
}

#[test]
fn optimize_for_outputs_accepts_external_tensor_outputs() {
    let mut graph = RenderGraph::new();
    let input = graph.import_tensor(tensor_resource("input")).unwrap();
    let output = graph.create_tensor(tensor_resource("output")).unwrap();
    let pass = graph
        .add_external_inference_pass(ExternalInferencePass {
            label: "inference".into(),
            operation: "test.identity".into(),
            identity: ExternalOperationIdentity {
                model_hash: [1; 32],
                signature_hash: [2; 32],
                runtime_abi: "test".into(),
            },
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input,
                descriptor: graph.tensor_descriptor(input).unwrap().clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output,
                descriptor: graph.tensor_descriptor(output).unwrap().clone(),
            }],
            provider: ProviderPolicy::Auto,
            placement: InferencePlacement::HostStaging,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let external = OutputResource::External(ExternalOutputId {
        pass,
        name: "output".into(),
        tensor: output,
    });
    plan.validate_output_bindings(&[
        OutputBinding::new("tensor", OutputResource::Tensor(output)),
        OutputBinding::new("named", external.clone()),
    ])
    .unwrap();

    let (optimized, report) = plan.optimize_for_outputs(&[external]).unwrap();

    assert_eq!(report.retained_passes, 1);
    assert!(matches!(optimized.passes()[0], Pass::ExternalInference(_)));
}

#[test]
fn foreign_texture_handle_is_rejected_by_pass_validation() {
    let mut source = RenderGraph::new();
    let foreign = source
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();

    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();

    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "foreign input".into(),
            shader: ShaderId::new("test.foreign_input"),
            reads: vec![foreign],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        }),
        Err(GraphError::UnknownTexture { texture: foreign })
    );
}

#[test]
fn freezes_a_valid_compute_plan() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "fill".into(),
            shader: ShaderId::new("fill"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn storage_buffer_plan_preserves_descriptor_and_binding_metadata() {
    let mut graph = RenderGraph::new();
    let input = graph.import_buffer(BufferDesc::storage(256)).unwrap();
    let output = graph.create_buffer(BufferDesc::storage(256)).unwrap();

    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer transform".into(),
            shader: ShaderId::new("test.buffer_transform"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [3, 1, 1],
            parameters: vec![7, 9],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.buffers().len(), 2);
    assert_eq!(plan.buffers()[0].desc.size, 256);
    assert_eq!(plan.buffer_passes().len(), 1);
    assert_eq!(plan.buffer_passes()[0].bindings[1].slot, 1);
    assert_eq!(plan.buffer_passes()[0].parameters, vec![7, 9]);
}

#[test]
fn plan_cache_key_includes_buffer_descriptors_and_binding_shape() {
    let mut first = RenderGraph::new();
    let input = first.import_buffer(BufferDesc::storage(64)).unwrap();
    let output = first.create_buffer(BufferDesc::storage(64)).unwrap();
    first
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer".into(),
            shader: ShaderId::new("test.buffer"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let first = first.finish().unwrap();

    let mut second = RenderGraph::new();
    let input = second.import_buffer(BufferDesc::storage(128)).unwrap();
    let output = second.create_buffer(BufferDesc::storage(64)).unwrap();
    second
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer".into(),
            shader: ShaderId::new("test.buffer"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let second = second.finish().unwrap();

    let capabilities = TraceBackend::new().capabilities();
    assert_ne!(
        first.cache_key(capabilities),
        second.cache_key(capabilities)
    );
}

#[test]
fn storage_buffer_pass_rejects_missing_usage_and_duplicate_slots() {
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::COPY_SRC))
        .unwrap();
    let result = graph.add_buffer_compute_pass(BufferComputePass {
        label: "invalid usage".into(),
        shader: ShaderId::new("test.invalid"),
        reads: vec![buffer],
        writes: vec![],
        bindings: vec![BufferBinding::storage(0, buffer, Access::Read)],
        workgroups: [1, 1, 1],
        parameters: Vec::new(),
    });
    assert_eq!(
        result,
        Err(GraphError::MissingBufferUsage {
            buffer,
            required: BufferUsage::STORAGE,
        })
    );

    let mut graph = RenderGraph::new();
    let first = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    let second = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    assert_eq!(
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "duplicate slot".into(),
            shader: ShaderId::new("test.duplicate"),
            reads: vec![first, second],
            writes: vec![],
            bindings: vec![
                BufferBinding::storage(0, first, Access::Read),
                BufferBinding::storage(0, second, Access::Read),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        }),
        Err(GraphError::DuplicateBindingSlot {
            label: "duplicate slot".into(),
            slot: 0,
        })
    );
}

#[test]
fn buffer_upload_and_compute_dependencies_are_validated() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let output = graph.create_buffer(BufferDesc::storage(16)).unwrap();
    graph.add_buffer_upload(input, vec![1; 16]).unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert!(matches!(plan.passes()[0], Pass::BufferUpload { .. }));
    assert!(matches!(plan.passes()[1], Pass::BufferCompute(_)));
}

#[test]
fn optimizer_removes_passes_unrelated_to_selected_output() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let intermediate = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let dead = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "dead".into(),
            shader: ShaderId::new("dead"),
            reads: vec![],
            writes: vec![dead],
            workgroups: [1, 1, 1],
            parameters: vec![2],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![3],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let (optimized, report) = plan.optimize_for(output).unwrap();
    assert_eq!(
        report,
        OptimizationReport {
            original_passes: 3,
            retained_passes: 2,
        }
    );
    assert_eq!(optimized.passes().len(), 2);
    match &optimized.passes()[0] {
        Pass::Compute(pass) => assert_eq!(pass.label, "first"),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_)
        | Pass::CopyTexture { .. } => {
            panic!("expected compute pass")
        }
    }
    match &optimized.passes()[1] {
        Pass::Compute(pass) => assert_eq!(pass.label, "second"),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_)
        | Pass::CopyTexture { .. } => {
            panic!("expected compute pass")
        }
    }
}

#[test]
fn optimizer_retains_mixed_texture_output_and_buffer_dependencies() {
    let mut graph = RenderGraph::new();
    let stats = graph
        .create_buffer(BufferDesc::new(
            64,
            BufferUsage::COPY_DST | BufferUsage::STORAGE,
        ))
        .unwrap();
    graph.add_buffer_upload(stats, vec![0; 64]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "mixed output".into(),
            shader: ShaderId::new("test.mixed_output"),
            reads: vec![],
            writes: vec![output],
            buffer_bindings: vec![BufferBinding::storage(1, stats, Access::Read)],
            buffer_reads: vec![stats],
            buffer_writes: vec![],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let (optimized, report) = plan.optimize_for(output).unwrap();

    assert_eq!(report.retained_passes, 2);
    assert!(matches!(optimized.passes()[0], Pass::BufferUpload { .. }));
    assert!(matches!(optimized.passes()[1], Pass::MixedCompute(_)));
}

#[test]
fn texture_lifetimes_cover_upload_reads_and_writes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    graph.add_upload(input, vec![0; 8 * 8 * 4]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE | TextureUsage::SAMPLED))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "lifetime".into(),
            shader: ShaderId::new("test.lifetime"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let lifetimes = plan.texture_lifetimes();

    assert_eq!(
        lifetimes,
        vec![
            (
                input,
                TextureLifetime {
                    first_use: Some(0),
                    last_use: Some(1),
                },
            ),
            (
                output,
                TextureLifetime {
                    first_use: Some(1),
                    last_use: Some(1),
                },
            ),
        ]
    );
}

#[test]
fn plan_cache_key_changes_with_parameters_and_capabilities() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "fill".into(),
            shader: ShaderId::new("fill"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let capabilities = TraceBackend::new().capabilities();
    let changed_capabilities = BackendCapabilities {
        max_additional_sampled_resources: capabilities.max_additional_sampled_resources - 1,
        ..capabilities
    };
    assert_ne!(
        plan.cache_key(capabilities),
        plan.cache_key(changed_capabilities)
    );
}

#[test]
fn optimizer_reports_only_known_pointwise_fusion_candidates() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "levels".into(),
            shader: ShaderId::new("motionforge.levels"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![0; 32],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let candidates = plan.pointwise_fusion_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].first.index(), 0);
    assert_eq!(candidates[0].second.index(), 1);
}

#[test]
fn fusion_explanation_reports_candidates_and_barriers() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "custom barrier".into(),
            shader: ShaderId::new("custom.unknown"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let explanation = plan.explain_pointwise_fusion();

    assert_eq!(explanation.adjacent_pairs(), 1);
    assert!(explanation.candidates().is_empty());
    assert_eq!(explanation.barriers().len(), 1);
    assert!(matches!(
        explanation.barriers()[0].reason,
        PointwiseFusionError::MissingSemantics { .. }
    ));
}

#[test]
fn automatic_tile_policy_selects_full_frame_or_tiled_schedule() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tileable copy".into(),
            shader: ShaderId::new("motionforge.tileable.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let roi = Roi::new(0, 0, 8, 8).unwrap();
    let shape = TileShape::new(4, 4, 0).unwrap();
    assert_eq!(
        AutoTilePolicy::new(0, shape, roi, BorderPolicy::Clamp),
        Err(AutoTilePolicyError::ZeroOutputLimit)
    );

    let output_limit = AutoTilePolicy::new(8 * 8 * 4, shape, roi, BorderPolicy::Clamp).unwrap();
    assert_eq!(output_limit.max_output_bytes, 8 * 8 * 4);
    let full_frame = plan.select_execution(output, output_limit).unwrap();
    assert!(matches!(full_frame, ExecutionSelection::FullFrame));

    let tiled = plan
        .select_execution(
            output,
            AutoTilePolicy::new(1, shape, roi, BorderPolicy::Clamp).unwrap(),
        )
        .unwrap();
    let ExecutionSelection::Tiled(tile_plan) = tiled else {
        panic!("the budget must select tiled execution")
    };
    assert_eq!(tile_plan.windows().len(), 4);
    assert_eq!(tile_plan.dispatches().len(), 4);
}

#[test]
fn selected_intermediate_stays_observable_until_a_new_output_selection() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let mut stage = |source, name: &str, value: f32| {
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: name.into(),
                shader: ShaderId::new(name),
                reads: vec![source],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: [value, 0.0, 0.0, 0.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            })
            .unwrap();
        output
    };
    let intermediate = stage(input, "motionforge.exposure", 1.0);
    let output = stage(intermediate, "motionforge.gamma", 1.0);
    let (mut dual, _) = graph
        .finish()
        .unwrap()
        .optimize_for_outputs(&[
            OutputResource::Texture(intermediate),
            OutputResource::Texture(output),
        ])
        .unwrap();
    let before = dual.clone();
    assert!(dual.pointwise_fusion_candidates().is_empty());
    assert_eq!(dual.fuse_pointwise().fused_passes, 0);
    assert_eq!(
        dual, before,
        "both requested textures need their original producers"
    );
    let (mut single, _) = dual.optimize_for(output).unwrap();
    assert_eq!(single.fuse_pointwise().fused_passes, 1);
    let [Pass::Compute(pass)] = single.passes() else {
        panic!("one terminal compute dispatch expected")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.shader.as_str(), "motionforge.fused.exposure-gamma");
    assert_eq!(pass.workgroups, [1, 1, 1]);
    assert_eq!(pass.parameters.len(), 32);
    assert_eq!(pass.parameters[..4], 1.0_f32.to_le_bytes());
    assert_eq!(pass.parameters[16..20], 1.0_f32.to_le_bytes());
}

#[test]
fn growing_a_fusion_group_must_not_alias_the_original_input() {
    let mut graph = RenderGraph::new();
    let desc = texture(TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST);
    let a = graph.import_texture(desc).unwrap();
    let b = graph.create_texture(desc).unwrap();
    let c = graph.create_texture(desc).unwrap();
    graph
        .add_upload(a, vec![88; desc.byte_size().unwrap()])
        .unwrap();
    for (from, to) in [(a, b), (b, c), (c, a)] {
        graph
            .add_compute_pass(ComputePass {
                label: "exposure".into(),
                shader: ShaderId::new("motionforge.exposure"),
                reads: vec![from],
                writes: vec![to],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
    }
    let mut plan = graph.finish().unwrap();
    assert_eq!(plan.fuse_pointwise().fused_operations, 2);
    let [
        Pass::Upload { texture, .. },
        Pass::Compute(first),
        Pass::Compute(last),
    ] = plan.passes()
    else {
        panic!("the final write must stay separate")
    };
    assert_eq!(*texture, a);
    assert_eq!(first.reads, [a]);
    assert_eq!(first.writes, [c]);
    assert_eq!(first.shader.as_str(), "motionforge.fused.exposure-exposure");
    assert_eq!(first.parameters.len(), 32);
    assert_eq!(first.workgroups, [1, 1, 1]);
    assert_eq!(last.reads, [c]);
    assert_eq!(last.writes, [a]);
    assert_eq!(last.shader.as_str(), "motionforge.exposure");
}

#[test]
fn matching_pass_declarations_must_also_fit_the_generated_pointwise_kernel() {
    let standard = PointwiseSemantics::for_operation(PointwiseOperation::Exposure);
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let rgba = TextureDesc::rgba8_2d(17, 9, usage);
    for (desc, groups, semantics) in [
        (
            TextureDesc::rgba32_float_2d(17, 9, usage),
            [2, 1, 1],
            standard,
        ),
        (rgba, [1, 1, 1], standard),
        (rgba, [2, 1, 2], standard),
        (
            rgba,
            [2, 1, 1],
            PointwiseSemantics {
                parameter_size: 32,
                ..standard
            },
        ),
        (
            rgba,
            [2, 1, 1],
            PointwiseSemantics {
                source_channels: 1,
                destination_channels: 1,
                ..standard
            },
        ),
    ] {
        let mut graph = RenderGraph::new();
        let mut previous = graph.import_texture(desc).unwrap();
        let shader = ShaderId::new("test.typed.exposure");
        graph
            .register_pointwise_wgsl(shader.clone(), "@compute fn main() {}", semantics)
            .unwrap();
        for label in ["first", "second"] {
            let output = graph.create_texture(desc).unwrap();
            graph
                .add_compute_pass(ComputePass {
                    label: label.to_owned(),
                    shader: shader.clone(),
                    reads: vec![previous],
                    writes: vec![output],
                    workgroups: groups,
                    parameters: vec![0; semantics.parameter_size],
                })
                .unwrap();
            previous = output;
        }
        let mut plan = graph.finish().unwrap();
        let before = plan.clone();
        assert!(
            plan.pointwise_fusion_candidates().is_empty(),
            "{desc:?}, {groups:?}, {semantics:?}"
        );
        assert_eq!(plan.fuse_pointwise().fused_passes, 0);
        assert_eq!(plan, before);
    }
}

#[test]
fn pointwise_levels_reference_reads_gamma_and_output_limits_from_two_vectors() {
    let block = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let levels = block(&[0.0, 1.0, 2.0, 0.0, 0.25, 0.75, 0.0, 0.0]);
    assert_eq!(
        PointwiseOperation::Levels
            .evaluate([0.0, 0.25, 1.0, 0.75], &levels)
            .unwrap(),
        [0.25, 0.5, 0.75, 0.75]
    );
}

fn exposure_gamma_graph() -> RenderGraph {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![1; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gamma".into(),
            shader: ShaderId::new("motionforge.gamma"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![2; 16],
        })
        .unwrap();
    graph
}

#[test]
fn generated_shader_id_does_not_replace_or_reuse_an_unrelated_program() {
    let mut graph = exposure_gamma_graph();
    let occupied = ShaderId::new("motionforge.fused.exposure-gamma");
    let original = "@compute @workgroup_size(1) fn main() {}";
    graph.register_wgsl(occupied.clone(), original).unwrap();
    let backend_shader = ShaderId::new("motionforge.fused.exposure-gamma.1");
    let buffer = graph.create_buffer(BufferDesc::storage(4)).unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "backend-supplied program".into(),
            shader: backend_shader.clone(),
            reads: vec![],
            writes: vec![buffer],
            bindings: vec![BufferBinding::storage(0, buffer, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let mut plan = graph.finish().unwrap();
    assert_eq!(plan.fuse_pointwise().fused_passes, 1);
    let [Pass::Compute(pass), Pass::BufferCompute(buffer_pass)] = plan.passes() else {
        panic!("a generated pass followed by the backend program expected");
    };
    assert_eq!(buffer_pass.shader, backend_shader);
    assert_eq!(plan.shader_source(&backend_shader), None);
    assert_ne!(pass.shader, occupied);
    assert_eq!(plan.shader_source(&occupied), Some(original));
    assert_eq!(
        plan.shader_source(&pass.shader),
        Some(FUSED_EXPOSURE_GAMMA_WGSL)
    );
    assert_eq!(pass.parameters, [vec![1; 16], vec![2; 16]].concat());
    assert_eq!(pass.workgroups, [1, 1, 1]);
    assert_eq!(pass.reads[0].index(), 0);
    assert_eq!(pass.writes[0].index(), 2);
}

#[test]
fn optimizer_replaces_exposure_gamma_with_executable_shader() {
    let mut plan = exposure_gamma_graph().finish().unwrap();
    let report = plan.fuse_pointwise();
    assert_eq!(report.adjacent_pairs, 1);
    assert_eq!(report.candidate_pairs, 1);
    assert_eq!(report.barrier_pairs, 0);
    assert_eq!(report.fused_passes, 1);
    assert_eq!(report.passes_before, 2);
    assert_eq!(report.passes_after, 1);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("fusion must retain a compute pass")
    };
    assert_eq!(pass.shader.as_str(), "motionforge.fused.exposure-gamma");
    assert_eq!(pass.parameters, [vec![1; 16], vec![2; 16]].concat());
    assert!(plan.shader_source(&pass.shader).is_some_and(|source| {
        source.contains("params.exposure") && source.contains("params.gamma")
    }));
}

#[test]
fn separate_fusion_groups_keep_conversion_and_parameter_positions() {
    let mut graph = RenderGraph::new();
    let desc = texture(TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    let mut input = graph.import_texture(desc).unwrap();
    let shader = ShaderId::new("test.fusion.exposure");
    graph
        .register_pointwise_wgsl(
            shader.clone(),
            "@compute fn main() {}",
            PointwiseSemantics::for_operation(PointwiseOperation::Exposure),
        )
        .unwrap();
    let mut ids = Vec::new();
    for index in 0..4 {
        let output = graph.create_texture(desc).unwrap();
        let pass = graph
            .add_compute_pass(ComputePass {
                label: format!("exposure {index}"),
                shader: shader.clone(),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
        ids.push(pass);
        graph
            .register_f32_parameter(pass, format!("gain_{index}"), 0, -4.0, 4.0, "stops")
            .unwrap();
        if index == 1 {
            let tensor = graph
                .create_tensor(tensor_resource_for_extent("intermediate", 8, 8))
                .unwrap();
            graph
                .add_tensor_conversion_pass(TensorConversionPass {
                    label: "intermediate".into(),
                    kind: TensorConversionKind::ImageToTensor,
                    texture: output,
                    tensor,
                    placement: TensorConversionPlacement::HostStaging {
                        readback_copies: 1,
                        upload_copies: 0,
                    },
                })
                .unwrap();
        }
        input = output;
    }
    let mut plan = graph.finish().unwrap();
    assert_eq!(plan.fuse_pointwise().fused_passes, 2);
    assert_eq!(plan.pass_ids(), &[ids[0], ids[2]]);
    assert_eq!(
        plan.steps().map(|s| s.id().index()).collect::<Vec<_>>(),
        [0, 2, 3]
    );
    assert_eq!(
        plan.parameter_slots()
            .iter()
            .map(|slot| (slot.pass, slot.byte_offset))
            .collect::<Vec<_>>(),
        [(ids[0], 0), (ids[0], 16), (ids[2], 0), (ids[2], 16)]
    );
    let steps = plan.steps().collect::<Vec<_>>();
    for start in 0..=steps.len() {
        for end in start..=steps.len() {
            let range = &steps[start..end];
            let gpu = plan.gpu_subplan(start, end);
            assert_subplan_owners(&plan, &gpu, range, start, end);

            let ordinary = plan.gpu_subplan_without_conversions(start, end);
            let passes = range
                .iter()
                .copied()
                .filter(|step| step.pass_id().is_some())
                .collect::<Vec<_>>();
            assert_subplan_owners(&plan, &ordinary, &passes, start, end);
        }
    }
}

#[track_caller]
fn assert_subplan_owners(
    source: &RenderPlan,
    subplan: &RenderPlan,
    expected: &[PlanStep<'_>],
    start: usize,
    end: usize,
) {
    let ids = expected
        .iter()
        .filter_map(PlanStep::pass_id)
        .collect::<Vec<_>>();
    assert!(
        subplan.steps().eq(expected.iter().copied()),
        "{start}..{end}"
    );
    assert_eq!(subplan.pass_ids(), ids, "{start}..{end}");
    assert_eq!(subplan.passes().len(), ids.len(), "{start}..{end}");
    assert_eq!(
        subplan.tensor_conversions().len(),
        expected.len() - ids.len()
    );
    let slots = source
        .parameter_slots()
        .iter()
        .filter(|slot| ids.contains(&slot.pass));
    assert!(subplan.parameter_slots().iter().eq(slots), "{start}..{end}");

    let mut owners = subplan.passes().iter();
    for step in subplan.steps() {
        match step {
            PlanStep::Pass { pass, .. } => assert!(std::ptr::eq(pass, owners.next().unwrap())),
            PlanStep::TensorConversion { conversion, .. } => {
                assert!(std::ptr::eq(conversion, &subplan.tensor_conversions()[0]));
            }
        }
    }
}

#[test]
fn semantic_fusion_accepts_three_pure_pointwise_operations_in_order() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle_a = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let middle_b = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();

    for (shader, operation) in [
        ("motionforge.exposure", PointwiseOperation::Exposure),
        ("motionforge.gamma", PointwiseOperation::Gamma),
        ("motionforge.exposure.2", PointwiseOperation::Exposure),
    ] {
        graph
            .register_pointwise_wgsl(
                ShaderId::new(shader),
                "@compute fn main() {}",
                PointwiseSemantics::for_operation(operation),
            )
            .unwrap();
    }
    graph
        .add_compute_pass(ComputePass {
            label: "exposure-1".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![input],
            writes: vec![middle_a],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gamma".into(),
            shader: ShaderId::new("motionforge.gamma"),
            reads: vec![middle_a],
            writes: vec![middle_b],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure-2".into(),
            shader: ShaderId::new("motionforge.exposure.2"),
            reads: vec![middle_b],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();

    let mut plan = graph.finish().unwrap();
    assert_eq!(plan.pointwise_fusion_candidates().len(), 2);
    let report = plan.fuse_pointwise();
    assert_eq!(report.fused_passes, 1);
    assert_eq!(report.fused_operations, 3);
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(
        plan.fused_operations(&plan.pass_ids()[0]),
        Some(
            &[
                PointwiseOperation::Exposure,
                PointwiseOperation::Gamma,
                PointwiseOperation::Exposure,
            ][..]
        )
    );
}

#[test]
fn semantic_fusion_rejects_barrier_alpha_and_format_mismatches() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let exposure = ShaderId::new("test.exposure");
    let gamma = ShaderId::new("test.gamma");
    graph
        .register_pointwise_wgsl(
            exposure.clone(),
            "@compute fn main() {}",
            PointwiseSemantics::for_operation(PointwiseOperation::Exposure),
        )
        .unwrap();
    graph
        .register_pointwise_wgsl(
            gamma.clone(),
            "@compute fn main() {}",
            PointwiseSemantics::for_operation(PointwiseOperation::Gamma)
                .with_alpha_behavior(PointwiseAlphaBehavior::Transform),
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: exposure,
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: gamma,
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let ids = plan.pass_ids();
    assert!(matches!(
        plan.validate_pointwise_fusion(ids[0], ids[1]),
        Err(PointwiseFusionError::AlphaBehaviorMismatch { .. })
    ));

    let mut barrier_graph = RenderGraph::new();
    let input = barrier_graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = barrier_graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = barrier_graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    barrier_graph
        .register_pointwise_wgsl(
            ShaderId::new("test.barrier"),
            "@compute fn main() {}",
            PointwiseSemantics::for_operation(PointwiseOperation::Exposure).with_barrier(true),
        )
        .unwrap();
    barrier_graph
        .register_pointwise_wgsl(
            ShaderId::new("test.gamma"),
            "@compute fn main() {}",
            PointwiseSemantics::for_operation(PointwiseOperation::Gamma),
        )
        .unwrap();
    for (shader, read, write) in [
        (ShaderId::new("test.barrier"), input, middle),
        (ShaderId::new("test.gamma"), middle, output),
    ] {
        barrier_graph
            .add_compute_pass(ComputePass {
                label: "barrier-chain".into(),
                shader,
                reads: vec![read],
                writes: vec![write],
                workgroups: [1, 1, 1],
                parameters: vec![0; 16],
            })
            .unwrap();
    }
    let barrier_plan = barrier_graph.finish().unwrap();
    let ids = barrier_plan.pass_ids();
    assert!(matches!(
        barrier_plan.validate_pointwise_fusion(ids[0], ids[1]),
        Err(PointwiseFusionError::Barrier { .. })
    ));
}

#[test]
fn trace_reports_executable_fused_semantic_dispatch() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gamma".into(),
            shader: ShaderId::new("motionforge.gamma"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(TraceBackend::new());
    let (_submission, report) = executor.execute_optimized(&frame, &plan).unwrap();
    assert_eq!(report.fused_passes, 1);
    assert!(executor.backend().events().iter().any(|event| matches!(
        event,
        TraceEvent::EncodeFusedPointwise { operations, .. }
            if operations == &vec![PointwiseOperation::Exposure, PointwiseOperation::Gamma]
    )));
}

#[test]
fn tile_lowering_preserves_halo_and_roi_selection() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(
        Extent::new_2d(8, 8),
        fluxen_core::TileShape::new(4, 4, 1).unwrap(),
    )
    .unwrap();
    let lowered = plan
        .lower_tiles(output, grid, Roi::new(4, 4, 1, 1).unwrap())
        .unwrap();
    assert_eq!(lowered.windows().len(), 1);
    assert_eq!(lowered.windows()[0].core.x, 4);
    assert_eq!(lowered.windows()[0].source.x, 3);
}

#[test]
fn tile_lowering_rejects_global_and_barrier_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "global reduction".into(),
            shader: ShaderId::new("motionforge.global.histogram"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(
        Extent::new_2d(8, 8),
        fluxen_core::TileShape::new(4, 4, 1).unwrap(),
    )
    .unwrap();

    assert_eq!(
        plan.lower_tiles(output, grid, Roi::new(0, 0, 4, 4).unwrap()),
        Err(TileLoweringError::NonTileablePass {
            index: 0,
            reason: TilePassRejection::Global,
        })
    );
}

#[test]
fn tile_lowering_rejects_barrier_and_unknown_compute_shaders() {
    for (shader, reason) in [
        ("motionforge.barrier.temporal", TilePassRejection::Barrier),
        ("application.custom", TilePassRejection::Unsupported),
    ] {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(texture(TextureUsage::SAMPLED))
            .unwrap();
        let output = graph
            .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: shader.into(),
                shader: ShaderId::new(shader),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: Vec::new(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let grid = TileGrid::new(
            Extent::new_2d(8, 8),
            fluxen_core::TileShape::new(4, 4, 1).unwrap(),
        )
        .unwrap();

        assert_eq!(
            plan.lower_tiles(output, grid, Roi::new(0, 0, 4, 4).unwrap()),
            Err(TileLoweringError::NonTileablePass { index: 0, reason })
        );
    }
}

#[test]
fn tile_lowering_preserves_setup_and_explicitly_tileable_scheduling() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    graph.add_upload(input, vec![0; 8 * 8 * 4]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tileable pointwise".into(),
            shader: ShaderId::new("motionforge.tileable.pointwise"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(
        Extent::new_2d(8, 8),
        fluxen_core::TileShape::new(4, 4, 1).unwrap(),
    )
    .unwrap();

    let lowered = plan
        .lower_tiles(output, grid, Roi::new(0, 0, 4, 4).unwrap())
        .unwrap();
    assert_eq!(lowered.pass_count(), 2);
}

#[test]
fn tile_lowering_builds_executable_window_abi_in_deterministic_order() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    graph.add_upload(input, vec![0; 8 * 8 * 4]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tile pointwise".into(),
            shader: ShaderId::new("motionforge.tileable.pointwise"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(Extent::new_2d(8, 8), TileShape::new(4, 4, 1).unwrap()).unwrap();

    let lowered = plan
        .lower_tiles_with_border(
            output,
            grid,
            Roi::new(0, 0, 8, 8).unwrap(),
            BorderPolicy::Mirror,
        )
        .unwrap();

    assert_eq!(lowered.tile_passes().len(), 1);
    assert_eq!(lowered.dispatches().len(), 4);
    assert_eq!(lowered.border_policy(), BorderPolicy::Mirror);
    assert_eq!(lowered.dispatches()[0].pass_index(), 1);
    assert_eq!(lowered.dispatches()[0].tile_index(), 0);
    assert_eq!(lowered.dispatches()[1].tile_index(), 1);
    assert_eq!(lowered.dispatches()[2].tile_index(), 2);
    assert_eq!(lowered.dispatches()[3].tile_index(), 3);
    assert_eq!(
        lowered.dispatches()[0].window().core,
        Roi::new(0, 0, 4, 4).unwrap()
    );
    assert_eq!(
        lowered.dispatches()[0].window().source,
        Roi::new(0, 0, 5, 5).unwrap()
    );
    assert_eq!(
        lowered.dispatches()[0].compatibility(),
        TilePassCompatibility::Pointwise {
            workgroup_size: [16, 16, 1]
        }
    );
}

#[test]
fn tile_lowering_declares_halo_aware_compatibility_and_requires_halo() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    graph.add_upload(input, vec![0; 8 * 8 * 4]).unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tileable halo blur".into(),
            shader: ShaderId::new("motionforge.tileable.halo1.box3"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    let grid = TileGrid::new(Extent::new_2d(8, 8), TileShape::new(4, 4, 1).unwrap()).unwrap();
    let lowered = plan
        .lower_tiles_with_border(
            output,
            grid,
            Roi::new(0, 0, 8, 8).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
    assert_eq!(
        lowered.tile_passes()[0].compatibility,
        TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: 1,
        }
    );

    let insufficient_grid =
        TileGrid::new(Extent::new_2d(8, 8), TileShape::new(4, 4, 0).unwrap()).unwrap();
    let insufficient = plan
        .lower_tiles_with_border(
            output,
            insufficient_grid,
            Roi::new(0, 0, 8, 8).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
    assert!(matches!(
        insufficient.validate(&plan),
        Err(TilePlanError::InsufficientHalo {
            pass_index: 1,
            required: 1,
            actual: 0,
        })
    ));
}

#[test]
fn trace_backend_executes_tile_dispatches_and_reports_coverage() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tile pointwise".into(),
            shader: ShaderId::new("motionforge.tileable.pointwise"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(Extent::new_2d(8, 8), TileShape::new(4, 4, 0).unwrap()).unwrap();
    let tiles = plan
        .lower_tiles(output, grid, Roi::new(0, 0, 8, 8).unwrap())
        .unwrap();
    let frame = FrameDesc {
        image: texture(TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(TraceBackend::new());
    let (_submission, report) = executor.execute_tiles(&frame, &plan, &tiles).unwrap();

    assert_eq!(report.submissions, ReportValue::Available(1));
    assert_eq!(report.tiling.dispatched_tiles, ReportValue::Available(4));
    assert_eq!(
        executor
            .backend()
            .events()
            .iter()
            .filter(|event| matches!(event, TraceEvent::EncodeTileDispatch { .. }))
            .count(),
        4
    );
}

#[test]
fn allocation_inspection_reports_logical_lifetimes_without_aliasing() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let transient = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE | TextureUsage::SAMPLED))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("motionforge.tileable.first"),
            reads: vec![input],
            writes: vec![transient],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("motionforge.tileable.second"),
            reads: vec![transient],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    let inspection = plan.allocation_inspection();
    assert_eq!(inspection.peak_live_textures(), 2);
    assert!(inspection.texture(input).unwrap().external);
    assert!(!inspection.texture(transient).unwrap().external);
    assert!(!inspection.texture(transient).unwrap().history);
    assert_eq!(
        inspection.texture(transient).unwrap().lifetime,
        TextureLifetime {
            first_use: Some(0),
            last_use: Some(1),
        }
    );
    assert!(inspection.aliasing_decisions().is_empty());
}

#[test]
fn allocation_inspection_reports_non_overlapping_transient_alias_candidates() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let first = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let second = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("motionforge.tileable.first"),
            reads: vec![input],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("motionforge.tileable.second"),
            reads: vec![first],
            writes: vec![second],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "output".into(),
            shader: ShaderId::new("motionforge.tileable.output"),
            reads: vec![second],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let inspection = graph.finish().unwrap().allocation_inspection();
    assert_eq!(inspection.aliasing_candidates(), &[(first, output)]);
    assert!(inspection.aliasing_decisions().is_empty());
}

#[test]
fn render_plan_known_payload_counts_texture_slots_and_each_declared_buffer() {
    for (width, height) in [(1_u32, 1_u32), (17, 19)] {
        let imported_desc = TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED);
        let transient_desc =
            TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
        let texture_bytes = imported_desc.byte_size().unwrap() as u64;
        let mut graph = RenderGraph::new();
        let imported = graph.import_texture(imported_desc).unwrap();
        let first = graph.create_texture(transient_desc).unwrap();
        let second = graph.create_texture(transient_desc).unwrap();
        let third = graph.create_texture(transient_desc).unwrap();
        let _unused = graph.create_texture(transient_desc).unwrap();
        let first_buffer = graph
            .create_buffer(BufferDesc::new(13, BufferUsage::STORAGE))
            .unwrap();
        let second_buffer = graph
            .create_buffer(BufferDesc::new(13, BufferUsage::STORAGE))
            .unwrap();

        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "write first texture and buffer".into(),
                shader: ShaderId::new("test.known_payload.first"),
                reads: vec![imported],
                writes: vec![first],
                buffer_bindings: vec![BufferBinding::storage(2, first_buffer, Access::Write)],
                buffer_reads: vec![],
                buffer_writes: vec![first_buffer],
                workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
                parameters: Vec::new(),
            })
            .unwrap();
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "consume first resources and write second texture".into(),
                shader: ShaderId::new("test.known_payload.second"),
                reads: vec![first],
                writes: vec![second],
                buffer_bindings: vec![BufferBinding::storage(2, first_buffer, Access::Read)],
                buffer_reads: vec![first_buffer],
                buffer_writes: vec![],
                workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
                parameters: Vec::new(),
            })
            .unwrap();
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "write final texture and second buffer".into(),
                shader: ShaderId::new("test.known_payload.third"),
                reads: vec![second],
                writes: vec![third],
                buffer_bindings: vec![BufferBinding::storage(2, second_buffer, Access::Write)],
                buffer_reads: vec![],
                buffer_writes: vec![second_buffer],
                workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
                parameters: Vec::new(),
            })
            .unwrap();

        let plan = graph.finish().unwrap();
        let allocation = plan.allocation_plan();
        assert_eq!(
            allocation.resource(first).unwrap().slot,
            allocation.resource(third).unwrap().slot,
            "non-overlapping exact-compatible transient textures share one logical slot"
        );
        assert_eq!(
            allocation.resource(first_buffer).unwrap().slot,
            allocation.resource(second_buffer).unwrap().slot,
            "sequential identical buffers can share a planner slot even though the backend allocates each descriptor"
        );

        let estimate = plan
            .known_payload_estimate()
            .expect("small known-payload sums fit u64");
        assert_eq!(estimate.transient_texture_slot_bytes, texture_bytes * 2);
        assert_eq!(
            estimate.non_slotted_texture_bytes,
            texture_bytes * 2,
            "count both imported and unused/non-slotted texture descriptors"
        );
        assert_eq!(
            estimate.buffer_bytes, 26,
            "count both buffer descriptors independently"
        );
        assert_eq!(estimate.total_bytes, texture_bytes * 4 + 26);
        let pinned_estimate = plan
            .known_execution_payload_estimate(&[third])
            .expect("pinning a plan texture adds one physical handle");
        assert_eq!(
            pinned_estimate.total_bytes,
            estimate.total_bytes + texture_bytes,
            "pinning one output that shares a transient slot requires an additional handle"
        );
        assert_eq!(
            pinned_estimate.transient_texture_slot_bytes,
            estimate.transient_texture_slot_bytes + texture_bytes
        );
        assert_eq!(
            pinned_estimate.non_slotted_texture_bytes,
            estimate.non_slotted_texture_bytes
        );
        assert_eq!(pinned_estimate.buffer_bytes, estimate.buffer_bytes);
        let both_slot_members_pinned = plan
            .known_execution_payload_estimate(&[first, third])
            .expect("each pinned alias gets one separate handle");
        assert_eq!(
            both_slot_members_pinned.total_bytes,
            estimate.total_bytes + texture_bytes,
            "pinning every member of a shared slot replaces one shared handle with two handles"
        );
        let duplicate_pin = plan
            .known_execution_payload_estimate(&[third, third])
            .expect("duplicate output selection does not allocate twice");
        assert_eq!(duplicate_pin.total_bytes, pinned_estimate.total_bytes);
        match (width, height) {
            (1, 1) => assert_eq!(estimate.total_bytes, 42),
            (17, 19) => assert_eq!(estimate.total_bytes, 5194),
            _ => unreachable!("fixture extents are fixed above"),
        }
    }
}

#[test]
fn render_plan_execution_payload_counts_aligned_uniform_parameters() {
    fn plan_with_parameter_lengths(lengths: &[usize]) -> RenderPlan {
        let input_desc =
            TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let output_desc =
            TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE);
        let mut graph = RenderGraph::new();
        let mut current = graph.import_texture(input_desc).unwrap();
        graph.add_upload(current, vec![0; 4]).unwrap();
        for (index, parameter_len) in lengths.iter().copied().enumerate() {
            let output = graph.create_texture(output_desc).unwrap();
            graph
                .add_compute_pass(ComputePass {
                    label: format!("uniform estimate pass {index}"),
                    shader: ShaderId::new(format!("test.uniform-estimate.{index}")),
                    reads: vec![current],
                    writes: vec![output],
                    workgroups: [1, 1, 1],
                    parameters: vec![0; parameter_len],
                })
                .unwrap();
            current = output;
        }
        graph.finish().unwrap()
    }

    let plan = plan_with_parameter_lengths(&[0, 1, 17]);
    let estimate = plan
        .known_execution_payload_estimate(&[])
        .expect("aligned uniform payload estimate fits u64");

    assert_eq!(
        estimate.uniform_buffer_bytes, 64,
        "zero, one-byte, and seventeen-byte Compute parameters occupy 16, 16, and 32 bytes"
    );
}

#[test]
fn render_plan_execution_payload_counts_runtime_replay_and_rejects_foreign_pins() {
    let descriptor = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let first_output = graph.create_texture(descriptor).unwrap();
    let initial_pass = graph
        .add_compute_pass(ComputePass {
            label: "runtime uniform initialization".into(),
            shader: ShaderId::new("test.runtime-uniform.initial"),
            reads: vec![input],
            writes: vec![first_output],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    let repeated_output = graph.create_texture(descriptor).unwrap();
    let repeated_pass = graph
        .add_compute_pass(ComputePass {
            label: "runtime uniform replay".into(),
            shader: ShaderId::new("test.runtime-uniform.replay"),
            reads: vec![first_output],
            writes: vec![repeated_output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 17],
        })
        .unwrap();
    let status = graph
        .create_buffer(BufferDesc::new(4, BufferUsage::STORAGE))
        .unwrap();
    graph
        .register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![initial_pass],
            passes: vec![repeated_pass],
            condition_buffer: status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 3,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let estimate = plan
        .known_execution_payload_estimate(&[repeated_output])
        .expect("registered runtime passes belong to the plan");
    assert_eq!(estimate.uniform_buffer_bytes, 16 + 32 + 3 * 32);

    let mut foreign_graph = RenderGraph::new();
    let foreign_texture = foreign_graph.import_texture(descriptor).unwrap();
    assert_eq!(
        plan.known_execution_payload_estimate(&[foreign_texture]),
        Err(KnownPayloadEstimateError::UnknownPinnedTexture {
            texture: foreign_texture,
        })
    );
}

#[test]
fn render_plan_known_payload_separates_persistent_history_from_frame_textures() {
    let descriptor = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let history = graph.import_history_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "consume temporal history".into(),
            shader: ShaderId::new("test.payload.history"),
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let estimate = graph
        .finish()
        .unwrap()
        .known_payload_estimate()
        .expect("small history payload estimate fits u64");

    assert_eq!(estimate.non_slotted_texture_bytes, 4);
    assert_eq!(estimate.history_texture_bytes, 4);
    assert_eq!(estimate.transient_texture_slot_bytes, 4);
    assert_eq!(estimate.total_bytes, 12);
}

#[test]
fn render_plan_known_payload_rejects_checked_total_overflow() {
    if usize::BITS < 64 {
        eprintln!("skipping aggregate payload overflow fixture: requires a 64-bit usize");
        return;
    }
    let desc = TextureDesc::rgba8_2d(1 << 31, (1 << 31) - 1, TextureUsage::SAMPLED);
    let one_texture_bytes = desc.byte_size().expect("one large descriptor fits usize") as u64;
    assert!(one_texture_bytes > u64::MAX / 2);
    let mut graph = RenderGraph::new();
    graph.import_texture(desc).unwrap();
    graph.import_texture(desc).unwrap();
    let plan = graph.finish().unwrap();

    assert!(
        plan.known_payload_estimate().is_err(),
        "summing individually representable imported texture payloads must use checked arithmetic"
    );
}

#[test]
fn render_plan_known_payload_counts_mip_levels_and_array_layers() {
    let mut desc = TextureDesc::rgba32_float_2d(4, 2, TextureUsage::SAMPLED);
    desc.mip_levels = 3;
    desc.array_layers = 2;
    let mut graph = RenderGraph::new();
    graph.import_texture(desc).unwrap();

    let estimate = graph
        .finish()
        .unwrap()
        .known_payload_estimate()
        .expect("small mip texture payload fits u64");

    assert_eq!(estimate.transient_texture_slot_bytes, 0);
    assert_eq!(estimate.non_slotted_texture_bytes, 352);
    assert_eq!(estimate.buffer_bytes, 0);
    assert_eq!(estimate.total_bytes, 352);
}

#[test]
fn plan_cache_key_ignores_upload_payload_but_keeps_upload_shape() {
    let mut first = RenderGraph::new();
    let output = first
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    first.add_upload(output, vec![1; 256]).unwrap();
    let first = first.finish().unwrap();

    let mut second = RenderGraph::new();
    let output = second
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    second.add_upload(output, vec![9; 256]).unwrap();
    let second = second.finish().unwrap();

    let capabilities = TraceBackend::new().capabilities();
    assert_eq!(
        first.cache_key(capabilities),
        second.cache_key(capabilities)
    );

    let mut different_length = RenderGraph::new();
    let mut smaller_texture = texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    smaller_texture.extent = Extent::new_2d(4, 8);
    let output = different_length.import_texture(smaller_texture).unwrap();
    different_length.add_upload(output, vec![1; 128]).unwrap();
    let different_length = different_length.finish().unwrap();
    assert_ne!(
        first.cache_key(capabilities),
        different_length.cache_key(capabilities)
    );
}

#[test]
fn optimizer_rejects_unproduced_transient_output() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(
        plan.optimize_for(output),
        Err(GraphError::OutputNotProduced { texture: output })
    );
}

#[test]
fn propagates_semantic_image_metadata_through_render_plans() {
    let mut graph = RenderGraph::new();
    let image = ImageDesc::rgba8_color(8, 8).unwrap();
    let texture = graph.import_image(image.clone()).unwrap();

    assert_eq!(graph.image_desc(texture), Some(&image));
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures()[0].image, Some(image));
    assert!(plan.textures()[0].external);
}

#[test]
fn history_resources_are_read_only_graph_inputs() {
    let mut graph = RenderGraph::new();
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history copy".into(),
            shader: ShaderId::new("history.copy"),
            reads: vec![history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.history_textures(), &[history]);
    assert!(plan.is_history_texture(history));
}

#[test]
fn history_resources_reject_graph_writes() {
    let mut graph = RenderGraph::new();
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid history write".into(),
            shader: ShaderId::new("history.write"),
            reads: vec![],
            writes: vec![history],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        }),
        Err(GraphError::HistoryWrite { texture: history })
    );
}

#[test]
fn trace_capabilities_cover_the_neutral_resource_model() {
    let capabilities = crate::TraceBackend::new().capabilities();
    assert!(capabilities.supports_dimension(ResourceDimension::D2));
    assert!(capabilities.supports_dimension(ResourceDimension::D3));
    assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
    assert_eq!(capabilities.max_additional_sampled_resources, usize::MAX);
    assert!(capabilities.supports_native_shaders);
}

#[test]
fn rejects_read_before_write() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "read".into(),
            shader: ShaderId::new("read"),
            reads: vec![texture],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    assert_eq!(graph.finish(), Err(GraphError::ReadBeforeWrite { texture }));
}

#[test]
fn schedules_a_reader_after_a_writer_added_later() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let intermediate = graph
        .create_texture(texture(TextureUsage::STORAGE | TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "reader declared first".into(),
            shader: ShaderId::new("reader"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "writer declared second".into(),
            shader: ShaderId::new("writer"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let labels = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(compute) => compute.label.as_str(),
            Pass::Upload { .. } | Pass::BufferUpload { .. } => "upload",
            Pass::BufferCompute(compute) => compute.label.as_str(),
            Pass::IndirectBufferCompute(compute) => compute.label.as_str(),
            Pass::MixedCompute(compute) => compute.label.as_str(),
            Pass::ExternalInference(inference) => inference.label.as_str(),
            Pass::CopyTexture { .. } => "copy",
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, ["writer declared second", "reader declared first"]);
}

#[test]
fn rejects_cycle_created_by_conversion_order() {
    let mut graph = RenderGraph::new();
    let desc = texture(TextureUsage::COPY_SRC | TextureUsage::COPY_DST);
    let source = graph.create_texture(desc).unwrap();
    let destination = graph.create_texture(desc).unwrap();
    let tensor = graph
        .create_tensor(tensor_resource_for_extent("output", 8, 8))
        .unwrap();

    // The copy needs the upload first, but the conversion orders the two in reverse.
    graph.add_texture_copy(source, destination).unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "read destination".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: destination,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph.add_upload(source, vec![0; 8 * 8 * 4]).unwrap();

    assert_eq!(graph.finish(), Err(GraphError::DependencyCycle));
}

#[test]
fn rejects_dependency_cycles() {
    let mut graph = RenderGraph::new();
    let first = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let second = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![second],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![first],
            writes: vec![second],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();

    assert_eq!(graph.finish(), Err(GraphError::DependencyCycle));
}

#[test]
fn permits_reads_from_imported_resources() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    assert!(graph.finish().is_ok());
}

#[test]
fn rejects_compute_usage_contract_mismatches() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(texture(TextureUsage::COPY_DST))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();

    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid read".into(),
            shader: ShaderId::new("invalid"),
            reads: vec![input],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        }),
        Err(GraphError::MissingTextureUsage {
            texture: input,
            required: TextureUsage::SAMPLED,
        })
    );

    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid write".into(),
            shader: ShaderId::new("invalid"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        }),
        Err(GraphError::MissingTextureUsage {
            texture: output,
            required: TextureUsage::STORAGE,
        })
    );
}

#[test]
fn rejects_upload_without_copy_destination_usage() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    assert_eq!(
        graph.add_upload(texture, vec![0; 8 * 8 * 4]),
        Err(GraphError::MissingTextureUsage {
            texture,
            required: TextureUsage::COPY_DST,
        })
    );
}

#[test]
fn texture_copy_rejects_missing_usage_and_incompatible_descriptors_without_adding_passes() {
    let texture_desc = |width, height, format, usage| TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(width, height),
        format,
        usage,
        mip_levels: 1,
        array_layers: 1,
    };

    let mut graph = RenderGraph::new();
    let missing_source_usage = graph
        .create_texture(texture_desc(
            2,
            2,
            PixelFormat::R32Float,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let valid_destination = graph
        .create_texture(texture_desc(
            2,
            2,
            PixelFormat::R32Float,
            TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert_eq!(
        graph.add_texture_copy(missing_source_usage, valid_destination),
        Err(GraphError::MissingTextureUsage {
            texture: missing_source_usage,
            required: TextureUsage::COPY_SRC,
        })
    );

    let valid_source = graph
        .create_texture(texture_desc(
            2,
            2,
            PixelFormat::R32Float,
            TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let missing_destination_usage = graph
        .create_texture(texture_desc(
            2,
            2,
            PixelFormat::R32Float,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    assert_eq!(
        graph.add_texture_copy(valid_source, missing_destination_usage),
        Err(GraphError::MissingTextureUsage {
            texture: missing_destination_usage,
            required: TextureUsage::COPY_DST,
        })
    );

    let wrong_format = graph
        .create_texture(texture_desc(
            2,
            2,
            PixelFormat::R16Float,
            TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert!(matches!(
        graph.add_texture_copy(valid_source, wrong_format),
        Err(GraphError::TextureCopyDescriptorMismatch { .. })
    ));

    let wrong_extent = graph
        .create_texture(texture_desc(
            3,
            2,
            PixelFormat::R32Float,
            TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert!(matches!(
        graph.add_texture_copy(valid_source, wrong_extent),
        Err(GraphError::TextureCopyDescriptorMismatch { .. })
    ));
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "failed copies must leave no partial graph pass"
    );
}

struct RecordingBackend {
    begin_count: usize,
    encode_count: usize,
    submit_count: usize,
}

impl Backend for RecordingBackend {
    type Error = std::convert::Infallible;
    type Encoder = usize;
    type Submission = usize;

    fn begin_frame(&mut self, _frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        self.begin_count += 1;
        Ok(0)
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        self.encode_count += plan.passes().len();
        *encoder += plan.passes().len();
        Ok(())
    }

    fn execute_tensor_conversion(
        &mut self,
        _conversion: &TensorConversionExecution,
        _encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn execute_tile_plan(
        &mut self,
        _plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        self.encode_count += tile_plan.dispatches().len();
        *encoder += tile_plan.dispatches().len();
        Ok(())
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        self.submit_count += 1;
        Ok(encoder)
    }

    fn poll_submission(
        &mut self,
        _submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error> {
        Ok(SubmissionStatus::Ready)
    }
}

#[test]
fn executor_submits_a_complete_plan_once() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![output],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: texture(TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(RecordingBackend {
        begin_count: 0,
        encode_count: 0,
        submit_count: 0,
    });

    assert_eq!(executor.execute(&frame, &plan), Ok(2));
    assert_eq!(executor.backend().begin_count, 1);
    assert_eq!(executor.backend().encode_count, 2);
    assert_eq!(executor.backend().submit_count, 1);
}

#[test]
fn render_plan_recycles_upload_capacity_after_encoding() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph.add_upload(input, vec![1, 2, 3, 4]).unwrap();
    let mut plan = graph.finish().unwrap();

    let buffers = plan.take_upload_buffers();
    assert_eq!(buffers, vec![vec![1, 2, 3, 4]]);
    assert!(plan.take_upload_buffers().is_empty());
}

#[test]
fn render_plan_replaces_upload_without_rebuilding_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph.add_upload(input, vec![1, 2, 3, 4]).unwrap();
    let mut plan = graph.finish().unwrap();
    let pass_count = plan.passes().len();

    let previous = plan.replace_upload(input, vec![5, 6, 7, 8]).unwrap();

    assert_eq!(previous, vec![1, 2, 3, 4]);
    assert_eq!(plan.passes().len(), pass_count);
    assert!(matches!(
        &plan.passes()[0],
        Pass::Upload { data, .. } if data == &[5, 6, 7, 8]
    ));
}

#[test]
fn trace_backend_preserves_plan_order_and_submission_boundaries() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4 * 4 * 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "trace-copy".into(),
            shader: ShaderId::new("trace.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(TraceBackend::new());
    let mut submission = executor.execute(&frame, &plan).unwrap();
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(
        executor.backend().events(),
        &[
            trace::TraceEvent::BeginFrame { index: 0 },
            trace::TraceEvent::EncodePass {
                kind: "upload",
                label: "texture-0".into(),
            },
            trace::TraceEvent::EncodePass {
                kind: "compute",
                label: "trace-copy".into(),
            },
            trace::TraceEvent::Submit { index: 0 },
        ]
    );
}
