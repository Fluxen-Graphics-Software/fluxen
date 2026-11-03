use motionforge::graph::{GraphNode, RenderGraph, UnaryNode};
use motionforge::{
    AllocationClass, AllocationPlan, AllocationResource, AllocationSlot, AllocationSlotId,
    GaussianBlur, GaussianBlurEffect, ResourceAllocation, ResourceLifetime, TextureDesc,
    TextureUsage,
};

#[test]
fn facade_exposes_neutral_allocation_planning_contract() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = UnaryNode::new(
        input,
        GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()),
    )
    .attach(&mut graph)
    .unwrap();
    let plan = graph.finish().unwrap();

    let allocation_plan: AllocationPlan = plan.allocation_plan();
    let graph_allocation_plan: motionforge::graph::AllocationPlan = plan.allocation_plan();
    assert_eq!(allocation_plan, graph_allocation_plan);
    let execution_estimate: motionforge::graph::KnownPayloadEstimate = plan
        .known_execution_payload_estimate(&[output])
        .expect("selected facade output is a valid graph texture");
    assert!(execution_estimate.total_bytes >= execution_estimate.uniform_buffer_bytes);
    assert_eq!(
        execution_estimate.total_bytes,
        execution_estimate.transient_texture_slot_bytes
            + execution_estimate.non_slotted_texture_bytes
            + execution_estimate.buffer_bytes
            + execution_estimate.uniform_buffer_bytes
    );
    let input_allocation: &ResourceAllocation = allocation_plan.resource(input).unwrap();
    assert_eq!(
        input_allocation.resource,
        AllocationResource::Texture(input)
    );
    assert!(input_allocation.external);

    let output_allocation = allocation_plan.resource(output).unwrap();
    let slot_id: Option<AllocationSlotId> = output_allocation.slot;
    let slot: Option<AllocationSlot> = slot_id.and_then(|slot_id| {
        allocation_plan
            .slots()
            .iter()
            .copied()
            .find(|slot| slot.id == slot_id)
    });
    assert_eq!(slot_id, slot.map(|slot| slot.id));
    assert!(matches!(
        slot.map(|slot| slot.class),
        Some(AllocationClass::Texture(_))
    ));

    let lifetime = ResourceLifetime {
        first_use: Some(0),
        last_use: Some(1),
    };
    assert!(lifetime.overlaps(lifetime));
}
