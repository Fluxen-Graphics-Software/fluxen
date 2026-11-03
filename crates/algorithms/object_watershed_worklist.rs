//! Experimental GPU-resident active-pixel watershed candidate.

use std::num::NonZeroU32;

use crate::ObjectThresholdError;
use motionforge_core::{BufferDesc, BufferUsage, PixelFormat, ResourceDimension};
use motionforge_gpu::{
    Access, BufferBinding, BufferComputePass, BufferId, IndirectBufferComputePass,
    IndirectDispatch, MixedComputePass, RenderGraph, RuntimeRepeatRegion, ShaderId, TextureId,
};

const WORKGROUP_SIZE: u32 = 64;
const DEFAULT_CHUNKS_PER_SUBMISSION: u32 = 4;
const MAX_CHUNKS_PER_SUBMISSION: u32 = 64;

/// Adds a GPU-resident active-pixel worklist watershed candidate to `graph`.
///
/// This experimental candidate preserves the packed-label Jacobi recurrence while scheduling
/// only newly activated basin pixels between synchronous generations. It requires approximately
/// 12 additional GPU bytes per pixel for two bounded queues and one atomic proposal slot. The
/// caller must retain the bounded paged solver as a fallback when those resources exceed its
/// budget. The returned buffer contains one label per pixel followed by the established status
/// word: zero means converged; nonzero values retain the Object Marker status contract.
#[doc(hidden)]
pub fn add_object_watershed_worklist_to_graph_until_converged(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: BufferId,
    components: BufferId,
) -> Result<BufferId, ObjectThresholdError> {
    add_object_watershed_worklist_to_graph_until_converged_with_submission_group(
        graph,
        foreground,
        markers,
        components,
        NonZeroU32::new(DEFAULT_CHUNKS_PER_SUBMISSION)
            .expect("the candidate default repeat group is nonzero"),
    )
}

/// Adds the active-pixel watershed candidate with a bounded runtime repeat group size.
///
/// This hidden candidate control is intended for exactness and submission-overhead experiments;
/// the normal candidate builder uses a group size of four. Values above 64 are rejected.
#[doc(hidden)]
pub fn add_object_watershed_worklist_to_graph_until_converged_with_submission_group(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: BufferId,
    components: BufferId,
    chunks_per_submission: NonZeroU32,
) -> Result<BufferId, ObjectThresholdError> {
    if chunks_per_submission.get() > MAX_CHUNKS_PER_SUBMISSION {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let image =
        graph
            .texture_desc(foreground)
            .ok_or(motionforge_gpu::GraphError::UnknownTexture {
                texture: foreground,
            })?;
    if image.dimension != ResourceDimension::D2 || image.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }

    let width = image.extent.width;
    let height = image.extent.height;
    let pixel_count = width
        .checked_mul(height)
        .filter(|count| *count < u32::MAX)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let pixel_bytes = u64::from(pixel_count)
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let label_bytes = u64::from(pixel_count)
        .checked_add(1)
        .and_then(|count| count.checked_mul(4))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let marker_desc = graph
        .buffer_desc(markers)
        .ok_or(motionforge_gpu::GraphError::UnknownBuffer { buffer: markers })?;
    let component_desc = graph
        .buffer_desc(components)
        .ok_or(motionforge_gpu::GraphError::UnknownBuffer { buffer: components })?;
    if marker_desc.size != label_bytes
        || !marker_desc.usage.contains(BufferUsage::STORAGE)
        || component_desc.size != label_bytes
        || !component_desc.usage.contains(BufferUsage::STORAGE)
    {
        return Err(ObjectThresholdError::InvalidRange);
    }

    let group_count = pixel_count.div_ceil(WORKGROUP_SIZE);
    let groups_x = group_count.min(65_535);
    let groups_y = group_count.div_ceil(65_535);
    let queue_groups = [groups_x, groups_y, 1];
    let init_groups = [width.div_ceil(16), height.div_ceil(16), 1];
    let dimensions = graph.create_buffer(BufferDesc::new(
        8,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(
        dimensions,
        [width, height]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    )?;

    let current = graph.create_buffer(BufferDesc::new(pixel_bytes, BufferUsage::STORAGE))?;
    let init = ShaderId::new("motionforge.object_watershed_init");
    graph.register_wgsl(
        init.clone(),
        include_str!("shaders/object_watershed_init.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "initialize active-pixel object watershed".into(),
        shader: init,
        reads: vec![foreground],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, markers, Access::Read),
            BufferBinding::storage(2, current, Access::Write),
        ],
        buffer_reads: vec![markers],
        buffer_writes: vec![current],
        workgroups: init_groups,
        parameters: vec![],
    })?;

    let active_queue = graph.create_buffer(BufferDesc::storage(pixel_bytes))?;
    let candidate_queue = graph.create_buffer(BufferDesc::storage(pixel_bytes))?;
    let proposal_owners = graph.create_buffer(BufferDesc::storage(pixel_bytes))?;
    let counters = graph.create_buffer(BufferDesc::storage(16))?;
    let active_args = graph.create_buffer(BufferDesc::new(
        12,
        BufferUsage::STORAGE | BufferUsage::INDIRECT,
    ))?;
    let candidate_args = graph.create_buffer(BufferDesc::new(
        12,
        BufferUsage::STORAGE | BufferUsage::INDIRECT,
    ))?;
    let repeat_status = graph.create_buffer(BufferDesc::new(
        4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;

    let clear_state_shader = ShaderId::new("motionforge.object_watershed_worklist.clear_state");
    graph.register_wgsl(
        clear_state_shader.clone(),
        include_str!("shaders/object_watershed_worklist_clear_state.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "clear active-pixel watershed queue counters and dispatch arguments".into(),
        shader: clear_state_shader,
        reads: vec![],
        writes: vec![counters, active_args, candidate_args, repeat_status],
        bindings: vec![
            BufferBinding::storage(0, counters, Access::Write),
            BufferBinding::storage(1, active_args, Access::Write),
            BufferBinding::storage(2, candidate_args, Access::Write),
            BufferBinding::storage(3, repeat_status, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;

    let clear_proposals_shader =
        ShaderId::new("motionforge.object_watershed_worklist.clear_proposals");
    graph.register_wgsl(
        clear_proposals_shader.clone(),
        include_str!("shaders/object_watershed_worklist_clear_proposals.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "initialize active-pixel watershed proposal owners".into(),
        shader: clear_proposals_shader,
        reads: vec![],
        writes: vec![proposal_owners],
        bindings: vec![BufferBinding::storage(0, proposal_owners, Access::Write)],
        workgroups: queue_groups,
        parameters: vec![],
    })?;

    let seed_shader = ShaderId::new("motionforge.object_watershed_worklist.seed");
    graph.register_wgsl(
        seed_shader.clone(),
        include_str!("shaders/object_watershed_worklist_seed.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "seed active-pixel watershed queue".into(),
        shader: seed_shader,
        reads: vec![current, counters],
        writes: vec![active_queue, counters],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, active_queue, Access::Write),
            BufferBinding::storage(2, counters, Access::ReadWrite),
        ],
        workgroups: queue_groups,
        parameters: vec![],
    })?;

    let initial_args_shader =
        ShaderId::new("motionforge.object_watershed_worklist.build_initial_args");
    graph.register_wgsl(
        initial_args_shader.clone(),
        include_str!("shaders/object_watershed_worklist_build_initial_args.wgsl"),
    )?;
    let initial_args_pass = graph.add_buffer_compute_pass(BufferComputePass {
        label: "build initial active-pixel indirect dispatch arguments".into(),
        shader: initial_args_shader,
        reads: vec![counters],
        writes: vec![active_args, repeat_status],
        bindings: vec![
            BufferBinding::storage(0, counters, Access::Read),
            BufferBinding::storage(1, active_args, Access::Write),
            BufferBinding::storage(2, repeat_status, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;

    let propagate_shader = ShaderId::new("motionforge.object_watershed_worklist.propagate");
    graph.register_wgsl(
        propagate_shader.clone(),
        include_str!("shaders/object_watershed_worklist_propagate.wgsl"),
    )?;
    let propagate_pass = graph.add_indirect_buffer_compute_pass(IndirectBufferComputePass {
        label: "propagate active watershed pixels".into(),
        shader: propagate_shader,
        reads: vec![active_queue, current, proposal_owners, counters, dimensions],
        writes: vec![proposal_owners, candidate_queue, counters],
        bindings: vec![
            BufferBinding::storage(0, active_queue, Access::Read),
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, proposal_owners, Access::ReadWrite),
            BufferBinding::storage(3, candidate_queue, Access::Write),
            BufferBinding::storage(4, counters, Access::ReadWrite),
            BufferBinding::storage(5, dimensions, Access::Read),
        ],
        dispatch: IndirectDispatch {
            buffer: active_args,
            offset: 0,
        },
        parameters: vec![],
    })?;

    let candidate_args_shader =
        ShaderId::new("motionforge.object_watershed_worklist.build_candidate_args");
    graph.register_wgsl(
        candidate_args_shader.clone(),
        include_str!("shaders/object_watershed_worklist_build_candidate_args.wgsl"),
    )?;
    let build_candidates_pass = graph.add_buffer_compute_pass(BufferComputePass {
        label: "build candidate-frontier indirect dispatch arguments".into(),
        shader: candidate_args_shader,
        reads: vec![counters],
        writes: vec![candidate_args],
        bindings: vec![
            BufferBinding::storage(0, counters, Access::Read),
            BufferBinding::storage(1, candidate_args, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;

    let commit_shader = ShaderId::new("motionforge.object_watershed_worklist.commit");
    graph.register_wgsl(
        commit_shader.clone(),
        include_str!("shaders/object_watershed_worklist_commit.wgsl"),
    )?;
    let commit_pass = graph.add_indirect_buffer_compute_pass(IndirectBufferComputePass {
        label: "commit generation and clear active-pixel watershed proposals".into(),
        shader: commit_shader,
        reads: vec![candidate_queue, proposal_owners, counters],
        writes: vec![current, active_queue, counters, proposal_owners],
        bindings: vec![
            BufferBinding::storage(0, candidate_queue, Access::Read),
            BufferBinding::storage(1, proposal_owners, Access::ReadWrite),
            BufferBinding::storage(2, current, Access::Write),
            BufferBinding::storage(3, active_queue, Access::Write),
            BufferBinding::storage(4, counters, Access::ReadWrite),
        ],
        dispatch: IndirectDispatch {
            buffer: candidate_args,
            offset: 0,
        },
        parameters: vec![],
    })?;

    let next_args_shader = ShaderId::new("motionforge.object_watershed_worklist.build_next_args");
    graph.register_wgsl(
        next_args_shader.clone(),
        include_str!("shaders/object_watershed_worklist_build_next_args.wgsl"),
    )?;
    let next_args_pass = graph.add_buffer_compute_pass(BufferComputePass {
        label: "promote next frontier, reset counters, and build active dispatch arguments".into(),
        shader: next_args_shader,
        reads: vec![counters],
        writes: vec![counters, active_args, repeat_status],
        bindings: vec![
            BufferBinding::storage(0, counters, Access::ReadWrite),
            BufferBinding::storage(1, active_args, Access::Write),
            BufferBinding::storage(2, repeat_status, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;

    graph.register_runtime_repeat_region(RuntimeRepeatRegion {
        initial_passes: vec![initial_args_pass],
        passes: vec![
            propagate_pass,
            build_candidates_pass,
            commit_pass,
            next_args_pass,
        ],
        condition_buffer: repeat_status,
        condition_offset: 0,
        rounds_per_chunk: 1,
        chunks_per_submission: chunks_per_submission.get(),
        maximum_repeats: u64::from(pixel_count).max(1),
    })?;

    let output = graph.create_buffer(BufferDesc::new(
        label_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let workgroups_2d = [width.div_ceil(16), height.div_ceil(16), 1];
    let group_count = u64::from(workgroups_2d[0])
        .checked_mul(u64::from(workgroups_2d[1]))
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let group_flags = graph.create_buffer(BufferDesc::storage(group_count * 4))?;
    let check_shader = ShaderId::new("motionforge.object_watershed_check");
    graph.register_wgsl(
        check_shader.clone(),
        include_str!("shaders/object_watershed_check.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "apply canonical watershed boundaries and collect status".into(),
        shader: check_shader,
        reads: vec![current, markers, dimensions, components],
        writes: vec![output, group_flags],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, current, Access::Read),
            BufferBinding::storage(2, markers, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
            BufferBinding::storage(4, dimensions, Access::Read),
            BufferBinding::storage(5, components, Access::Read),
            BufferBinding::storage(6, group_flags, Access::Write),
        ],
        workgroups: workgroups_2d,
        parameters: vec![],
    })?;
    let reduce_shader = ShaderId::new("motionforge.object_watershed_check_reduce");
    graph.register_wgsl(
        reduce_shader.clone(),
        include_str!("shaders/object_watershed_check_reduce.wgsl"),
    )?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: "reduce active-pixel watershed status".into(),
        shader: reduce_shader,
        reads: vec![group_flags, markers, components],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, group_flags, Access::Read),
            BufferBinding::storage(1, markers, Access::Read),
            BufferBinding::storage(2, components, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
        ],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;

    Ok(output)
}
