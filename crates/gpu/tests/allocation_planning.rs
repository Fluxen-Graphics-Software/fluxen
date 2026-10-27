use motionforge_gpu::{
    Access, AllocationAliasError, AllocationCapability, AllocationResource, AllocationReuseLevel,
    BufferBinding, BufferComputePass, BufferDesc, BufferUsage, ComputePass, RenderGraph,
    ResourceLifetime, ShaderId, TextureDesc, TextureUsage,
};

fn texture(usage: TextureUsage) -> TextureDesc {
    TextureDesc::rgba8_2d(8, 8, usage)
}

#[test]
fn allocation_plan_assigns_texture_and_buffer_slots_deterministically() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let first_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let second_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let first_buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .unwrap();
    let second_buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .unwrap();

    graph
        .add_compute_pass(ComputePass {
            label: "first texture and buffer producer".into(),
            shader: ShaderId::new("test.allocation.first"),
            reads: vec![input],
            writes: vec![first_texture],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_mixed_compute_pass(motionforge_gpu::MixedComputePass {
            label: "second texture and buffer producer".into(),
            shader: ShaderId::new("test.allocation.second"),
            reads: vec![first_texture],
            writes: vec![second_texture],
            buffer_bindings: vec![BufferBinding::storage(2, first_buffer, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![first_buffer],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "second buffer producer".into(),
            shader: ShaderId::new("test.allocation.buffer"),
            reads: vec![first_buffer],
            writes: vec![second_buffer],
            bindings: vec![
                BufferBinding::storage(0, first_buffer, Access::Read),
                BufferBinding::storage(1, second_buffer, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "final texture consumer".into(),
            shader: ShaderId::new("test.allocation.final"),
            reads: vec![second_texture],
            writes: vec![output_texture],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let allocations = plan.allocation_plan();

    assert_eq!(
        allocations.resource(first_texture).unwrap().lifetime,
        ResourceLifetime {
            first_use: Some(0),
            last_use: Some(1),
        }
    );
    assert_eq!(
        allocations.resource(first_buffer).unwrap().lifetime,
        ResourceLifetime {
            first_use: Some(1),
            last_use: Some(2),
        }
    );
    assert_eq!(
        allocations.resource(output_texture).unwrap().resource,
        AllocationResource::Texture(output_texture)
    );
    assert_eq!(
        allocations.resource(first_texture).unwrap().slot,
        allocations.resource(output_texture).unwrap().slot
    );
    assert_ne!(
        allocations.resource(first_buffer).unwrap().slot,
        allocations.resource(second_buffer).unwrap().slot
    );
    assert_eq!(allocations.slot_count(), 4);
    assert_eq!(allocations.peak_live_resources(), 3);
}

#[test]
fn allocation_plan_excludes_external_and_history_resources() {
    let mut graph = RenderGraph::new();
    let external = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let intermediate = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let external_buffer = graph
        .import_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .unwrap();
    let output_buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .unwrap();

    graph
        .add_compute_pass(ComputePass {
            label: "external input".into(),
            shader: ShaderId::new("test.allocation.history"),
            reads: vec![external],
            writes: vec![intermediate],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history input".into(),
            shader: ShaderId::new("test.allocation.history.output"),
            reads: vec![intermediate, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "external buffer".into(),
            shader: ShaderId::new("test.allocation.history.buffer"),
            reads: vec![external_buffer],
            writes: vec![output_buffer],
            bindings: vec![
                BufferBinding::storage(0, external_buffer, Access::Read),
                BufferBinding::storage(1, output_buffer, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let allocations = plan.allocation_plan();

    assert_eq!(allocations.resource(external).unwrap().slot, None);
    assert_eq!(allocations.resource(history).unwrap().slot, None);
    assert_eq!(allocations.resource(external_buffer).unwrap().slot, None);
    assert!(allocations.resource(history).unwrap().history);
    assert!(allocations.resource(external).unwrap().external);
    assert!(allocations.resource(external_buffer).unwrap().external);
    assert!(allocations.resource(output).unwrap().slot.is_some());
    assert!(allocations.resource(output_buffer).unwrap().slot.is_some());
    assert_eq!(allocations.slot_count(), 3);
}

#[test]
fn allocation_plan_is_repeatable_for_the_same_immutable_plan() {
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
            shader: ShaderId::new("test.allocation.repeat.first"),
            reads: vec![],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("test.allocation.repeat.second"),
            reads: vec![first],
            writes: vec![second],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.allocation_plan(), plan.allocation_plan());
}

#[test]
fn allocation_resource_preserves_typed_identity() {
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(buffer, vec![0; 16]).unwrap();
    let plan = graph.finish().unwrap();
    let allocations = plan.allocation_plan();
    let resource = allocations.resource(buffer).unwrap();
    assert_eq!(resource.resource, AllocationResource::Buffer(buffer));
    assert!(resource.resource.is_buffer());
    assert_eq!(
        resource.lifetime,
        ResourceLifetime {
            first_use: Some(0),
            last_use: Some(0)
        }
    );
}

#[test]
fn logical_alias_decisions_are_typed_and_deterministic() {
    let mut graph = RenderGraph::new();
    let first = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let second = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first producer".into(),
            shader: ShaderId::new("test.alias.first"),
            reads: vec![],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first consumer".into(),
            shader: ShaderId::new("test.alias.consume"),
            reads: vec![first],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second producer".into(),
            shader: ShaderId::new("test.alias.second"),
            reads: vec![],
            writes: vec![second],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let decision = plan
        .allocation_plan()
        .logical_alias_decision(first.into(), second.into())
        .unwrap();
    assert_eq!(decision.first, AllocationResource::Texture(first));
    assert_eq!(decision.second, AllocationResource::Texture(second));
    assert_eq!(decision.level, AllocationReuseLevel::LogicalSlot);
    assert_eq!(plan.allocation_plan().logical_reuse_count(), 1);
}

#[test]
fn logical_alias_validation_rejects_overlap_and_incompatible_descriptors() {
    let mut graph = RenderGraph::new();
    let first = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let overlapping = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let incompatible = graph
        .create_texture(TextureDesc::rgba8_2d(
            16,
            8,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("test.alias.validation.first"),
            reads: vec![],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "overlap".into(),
            shader: ShaderId::new("test.alias.validation.overlap"),
            reads: vec![first],
            writes: vec![overlapping],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "incompatible".into(),
            shader: ShaderId::new("test.alias.validation.incompatible"),
            reads: vec![overlapping],
            writes: vec![incompatible],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let allocations = plan.allocation_plan();
    assert!(matches!(
        allocations.logical_alias_decision(first.into(), overlapping.into()),
        Err(AllocationAliasError::OverlappingLifetimes { .. })
    ));
    assert!(matches!(
        allocations.logical_alias_decision(first.into(), incompatible.into()),
        Err(AllocationAliasError::IncompatibleDescriptors { .. })
    ));
}

#[test]
fn allocation_capability_status_never_uses_zero_for_unavailable_memory_aliasing() {
    let unavailable = AllocationCapability::Unavailable(
        motionforge_gpu::AllocationCapabilityUnavailable::Unsupported,
    );
    assert_eq!(
        motionforge_gpu::AllocationCapabilities::unavailable().physical_memory_aliasing,
        unavailable
    );
}
