#![cfg(feature = "wgpu")]

mod support;
use support::session_or_skip;

use fluxen::graph::{
    GraphAdapterIdentity, KnownPayloadBudget, KnownPayloadBudgetCategory, KnownPayloadEstimate,
    KnownSessionPayloadEstimate,
};
use fluxen::{
    Access, BufferBinding, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace,
    ComputePass, Extent, FrameDesc, GraphError, GraphOutputValue, GraphOutputs, GraphSession,
    GraphSessionOutput, MixedComputePass, OutputBinding, OutputResource, PixelFormat,
    ProcessingSessionError, RenderGraph, ShaderId, TemporalRequirements, TextureDesc, TextureUsage,
};
use std::error::Error;
use std::fmt;

#[test]
fn facade_known_payload_estimate_counts_slots_and_declared_buffers() {
    for (width, height, expected_bytes) in [(1_u32, 1_u32, 42_u64), (17, 19, 5194)] {
        let imported_desc = TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED);
        let transient_desc =
            TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
        let texture_bytes = imported_desc.byte_size().unwrap() as u64;
        let mut graph = RenderGraph::new();
        let imported = graph.import_texture(imported_desc).unwrap();
        let first = graph.create_texture(transient_desc).unwrap();
        let second = graph.create_texture(transient_desc).unwrap();
        let third = graph.create_texture(transient_desc).unwrap();
        let unused = graph.create_texture(transient_desc).unwrap();
        let first_buffer = graph
            .create_buffer(BufferDesc::new(13, BufferUsage::STORAGE))
            .unwrap();
        let second_buffer = graph
            .create_buffer(BufferDesc::new(13, BufferUsage::STORAGE))
            .unwrap();

        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "write first texture and buffer".into(),
                shader: ShaderId::new("test.facade-known-payload.first"),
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
                shader: ShaderId::new("test.facade-known-payload.second"),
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
                shader: ShaderId::new("test.facade-known-payload.third"),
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
        let allocations = plan.allocation_plan();
        assert_eq!(
            allocations.resource(first).unwrap().slot,
            allocations.resource(third).unwrap().slot,
            "transient texture handles that share one plan slot count once"
        );
        assert_ne!(
            allocations.resource(first).unwrap().slot,
            allocations.resource(second).unwrap().slot,
            "overlapping texture lifetimes occupy distinct planned slots"
        );
        assert_eq!(
            allocations.resource(first_buffer).unwrap().slot,
            allocations.resource(second_buffer).unwrap().slot,
            "the fixture's sequential buffer descriptors reuse a logical planner slot"
        );

        let estimate: KnownPayloadEstimate = plan
            .known_payload_estimate()
            .expect("small known-payload total fits u64");
        assert_eq!(estimate.transient_texture_slot_bytes, texture_bytes * 2);
        assert_eq!(estimate.non_slotted_texture_bytes, texture_bytes * 2);
        assert_eq!(estimate.buffer_bytes, 26);
        assert_eq!(estimate.total_bytes, expected_bytes);
        assert_eq!(estimate.total_bytes, texture_bytes * 4 + 26);
        let _ = unused;
    }
}

#[test]
fn known_payload_preflight_counts_both_texture_and_static_buffer_uploads() {
    let preflight = |include_buffer, limit| {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor()).unwrap();
        graph.add_upload(input, vec![1, 2, 3, 255]).unwrap();
        let mut outputs = vec![OutputBinding::new("image", OutputResource::Texture(input))];
        if include_buffer {
            let buffer = graph
                .create_buffer(BufferDesc::new(
                    8,
                    BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                ))
                .unwrap();
            graph.add_buffer_upload(buffer, vec![42; 8]).unwrap();
            outputs.push(OutputBinding::new("static", OutputResource::Buffer(buffer)));
        }
        GraphSession::preflight_outputs_with_known_payload_budget(
            graph,
            input,
            GraphOutputs::try_new(outputs).unwrap(),
            1,
            KnownPayloadBudget {
                max_active_gpu_payload_bytes: u64::MAX,
                max_transfer_staging_bytes: u64::MAX,
                max_host_owned_payload_bytes: limit,
                max_idle_backend_pool_payload_bytes: 0,
            },
        )
    };

    // The ordered step borrows the pass payload. Each selected output needs its own reservation.
    for (include_buffer, retained, outputs) in [(false, 4, 4), (true, 4 + 8, 4 + 8)] {
        let exact = retained + outputs;
        preflight(include_buffer, exact).expect("exact host reservation must fit");
        let error = preflight(include_buffer, exact - 1).unwrap_err();
        assert!(
            matches!(
                error,
                ProcessingSessionError::KnownPayloadBudgetExceeded {
                    category: KnownPayloadBudgetCategory::HostOwned,
                    current_bytes,
                    requested_bytes,
                    maximum_bytes,
                } if current_bytes == retained && requested_bytes == outputs && maximum_bytes == exact - 1
            ),
            "static buffer {include_buffer}, expected {retained} + {outputs} bytes, got {error:?}"
        );
    }
}

#[test]
fn known_payload_replacement_counts_spare_capacity_once_and_reuses_the_pool() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    let mut replacement = Vec::with_capacity(13);
    replacement.extend_from_slice(&[11, 22, 33, 255]);
    let recycled_input = 4;
    let retained = replacement.capacity() as u64 + recycled_input;
    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_active_gpu_payload_bytes: 4,
            max_transfer_staging_bytes: 256,
            max_host_owned_payload_bytes: retained + 4,
            max_idle_backend_pool_payload_bytes: 0,
        })
        .unwrap();
    let first = session
        .process(frame(1, descriptor()), replacement)
        .unwrap();
    assert_eq!(first.pixels, [11, 22, 33, 255]);
    let before = session.known_payload_estimate().unwrap();
    assert_eq!(before.retained_upload_capacity_bytes, retained);

    let next = [44, 55, 66, 255];
    session
        .submit_borrowed(frame(2, descriptor()), &next)
        .unwrap();
    let completed = session.finish().unwrap();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].pixels, next);
    assert_eq!(session.known_payload_estimate().unwrap(), before);
}

#[test]
fn borrowed_frames_reuse_the_only_pooled_input_with_two_slots() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 2)) else {
        return;
    };
    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_active_gpu_payload_bytes: 8,
            max_transfer_staging_bytes: 512,
            max_host_owned_payload_bytes: 4 + 4 + 8,
            max_idle_backend_pool_payload_bytes: 0,
        })
        .unwrap();
    let frames = [[1, 2, 3, 255], [4, 5, 6, 255]];
    for (index, pixels) in frames.iter().enumerate() {
        session
            .submit_borrowed(frame(index as u64, descriptor()), pixels)
            .expect("one pooled input suffices while both outputs are pending");
        let estimate = session.known_payload_estimate().unwrap();
        assert_eq!(estimate.retained_upload_capacity_bytes, 8);
        assert_eq!(session.pending_len(), index + 1);
    }
    let completed = session.finish().unwrap();
    assert_eq!(completed.len(), 2);
    assert_eq!(completed[0].pixels, frames[0]);
    assert_eq!(completed[1].pixels, frames[1]);
}

#[test]
fn graph_session_known_payload_report_separates_plan_upload_and_idle_pool() {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1, 2, 3, 255]).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    let adapter: GraphAdapterIdentity = session
        .adapter_identity()
        .expect("a standard GPU session owns a selected adapter");
    assert!(!adapter.backend.is_empty());
    assert!(!adapter.device.trim().is_empty());
    if cfg!(target_os = "macos")
        && std::env::var("WGPU_BACKEND").is_ok_and(|value| value.eq_ignore_ascii_case("metal"))
    {
        assert!(adapter.backend.eq_ignore_ascii_case("metal"), "{adapter:?}");
    }

    let estimate: KnownSessionPayloadEstimate = session
        .known_payload_estimate()
        .expect("small plan and host payloads fit the known estimate");
    assert_eq!(estimate.in_flight_plan_bytes, 4);
    assert_eq!(estimate.retained_upload_capacity_bytes, 4);
    assert_eq!(estimate.active_readback_staging_bytes, 0);
    assert_eq!(estimate.retained_host_output_capacity_bytes, 0);
    assert_eq!(estimate.idle_pool_bytes, 0);
    assert_eq!(estimate.total_bytes, 8);

    session
        .submit_outputs(frame(1, image), vec![5, 6, 7, 255])
        .expect("submit the frame without changing the plan descriptor");
    let pending_estimate = session
        .known_payload_estimate()
        .expect("pending readback ticket has a known staging size");
    assert_eq!(pending_estimate.active_readback_staging_bytes, 256);
    assert_eq!(pending_estimate.retained_host_output_capacity_bytes, 0);
    let completed = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert!(matches!(
        &completed.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[5, 6, 7, 255]
    ));
    drop(completed);
    assert_eq!(session.adapter_identity(), Some(adapter));

    let estimate = session
        .known_payload_estimate()
        .expect("completed resources remain reportable");
    assert_eq!(estimate.in_flight_plan_bytes, 4);
    assert_eq!(estimate.retained_upload_capacity_bytes, 8);
    assert_eq!(estimate.active_readback_staging_bytes, 0);
    assert_eq!(estimate.retained_host_output_capacity_bytes, 0);
    assert!(
        estimate.idle_pool_bytes > 0,
        "readback staging is pooled after completion"
    );
    assert_eq!(
        estimate.total_bytes,
        estimate.in_flight_plan_bytes
            + estimate.temporal_history_bytes
            + estimate.retained_upload_capacity_bytes
            + estimate.active_readback_staging_bytes
            + estimate.retained_host_output_capacity_bytes
            + estimate.idle_pool_bytes
    );
}

#[test]
fn capacity_two_budget_tracks_both_pending_readbacks_and_releases_caller_output() {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 2)) else {
        return;
    };
    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_active_gpu_payload_bytes: 8,
            max_transfer_staging_bytes: 512,
            max_host_owned_payload_bytes: 64,
            max_idle_backend_pool_payload_bytes: 0,
        })
        .expect("the budget reserves two plan, staging, and output slots");

    let baseline = session.known_payload_estimate().unwrap();
    assert_eq!(baseline.in_flight_plan_bytes, 8);
    assert_eq!(baseline.active_readback_staging_bytes, 0);
    assert_eq!(baseline.retained_host_output_capacity_bytes, 0);

    let mut oversized = Vec::with_capacity(1024);
    oversized.extend_from_slice(&[9, 8, 7, 255]);
    let error = session
        .submit_outputs(frame(1, image), oversized)
        .expect_err("the candidate input capacity must be rejected by the host budget");
    assert!(
        matches!(
            &error,
            ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::HostOwned,
                maximum_bytes: 64,
                ..
            }
        ),
        "unexpected oversized-input rejection: {error:?}"
    );
    assert_eq!(session.pending_len(), 0);
    assert_eq!(session.known_payload_estimate().unwrap(), baseline);

    session
        .submit_outputs(frame(1, image), vec![1, 2, 3, 255])
        .unwrap();
    let one_submitted = session.known_payload_estimate().unwrap();
    let mut oversized_second = Vec::with_capacity(1024);
    oversized_second.extend_from_slice(&[9, 8, 7, 255]);
    let error = session
        .submit_outputs(frame(2, image), oversized_second)
        .expect_err("the second input must be rejected before changing the occupied slot");
    assert!(matches!(
        &error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 64,
            ..
        }
    ));
    assert_eq!(session.pending_len(), 1);
    assert_eq!(session.known_payload_estimate().unwrap(), one_submitted);

    session
        .submit_outputs(frame(2, image), vec![5, 6, 7, 255])
        .unwrap();
    assert_eq!(session.pending_len(), 2);
    let both_pending = session.known_payload_estimate().unwrap();
    assert_eq!(both_pending.active_readback_staging_bytes, 512);
    assert_eq!(both_pending.retained_host_output_capacity_bytes, 0);

    let first = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert!(matches!(
        &first.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[1, 2, 3, 255]
    ));
    assert_eq!(session.pending_len(), 1);
    let one_pending = session.known_payload_estimate().unwrap();
    assert_eq!(one_pending.active_readback_staging_bytes, 256);
    assert_eq!(
        one_pending.retained_host_output_capacity_bytes, 0,
        "materialized output belongs to the caller after poll and is outside session accounting"
    );
    drop(first);

    let second = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert!(matches!(
        &second.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[5, 6, 7, 255]
    ));
    assert_eq!(session.pending_len(), 0);
    assert_eq!(
        session
            .known_payload_estimate()
            .unwrap()
            .active_readback_staging_bytes,
        0
    );
}

#[test]
fn known_payload_budget_rejects_before_plan_upload_mutation() {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1, 2, 3, 255]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    let budget = KnownPayloadBudget {
        max_active_gpu_payload_bytes: 4,
        max_transfer_staging_bytes: 256,
        max_host_owned_payload_bytes: 12,
        max_idle_backend_pool_payload_bytes: 0,
    };
    let mut session = session
        .with_known_payload_budget(budget)
        .expect("known category reserves fit before the first frame");

    let borrowed_error = session
        .submit_borrowed(frame(1, image), &[9; 64])
        .expect_err("borrowed input is rejected before acquiring or copying into a buffer");
    assert!(matches!(
        borrowed_error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 12,
            ..
        }
    ));
    assert_eq!(session.pending_len(), 0);
    assert_eq!(session.known_payload_estimate().unwrap().total_bytes, 8);

    let mut oversized_input = Vec::with_capacity(64);
    oversized_input.extend_from_slice(&[9, 8, 7, 255]);
    let error = session
        .submit_outputs(frame(1, image), oversized_input)
        .expect_err("the upload capacity plus reserved output exceeds the host-owned cap");
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            current_bytes: 8,
            requested_bytes: 64,
            maximum_bytes: 12,
        }
    ));
    assert_eq!(session.pending_len(), 0);
    let after_rejection = session.known_payload_estimate().unwrap();
    assert_eq!(after_rejection.retained_upload_capacity_bytes, 4);
    assert_eq!(after_rejection.total_bytes, 8);

    session.set_idle_pool_budget_bytes(None).unwrap();
    session
        .submit_outputs(frame(2, image), vec![5, 6, 7, 255])
        .expect("a within-budget sentinel frame is still accepted");
    let completed = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert!(matches!(
        &completed.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[5, 6, 7, 255]
    ));
    assert_eq!(
        session.known_idle_pool_payload_bytes(),
        0,
        "the explicit budget cannot be relaxed through the legacy pool setter"
    );
}

#[test]
fn known_payload_budget_rejects_unaligned_texture_staging_reservation() {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1, 2, 3, 255]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };

    let result = session.with_known_payload_budget(KnownPayloadBudget {
        max_active_gpu_payload_bytes: 4,
        max_transfer_staging_bytes: 255,
        max_host_owned_payload_bytes: 8,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("1x1 RGBA readback reserves one 256-byte padded row"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::TransferStaging,
            current_bytes: 0,
            requested_bytes: 256,
            maximum_bytes: 255,
        }
    ));
}

#[test]
fn known_payload_budget_rejects_plan_reservation_over_limit() {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1, 2, 3, 255]).unwrap();
    let Some(session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };

    let result = session.with_known_payload_budget(KnownPayloadBudget {
        max_active_gpu_payload_bytes: 3,
        max_transfer_staging_bytes: 256,
        max_host_owned_payload_bytes: 8,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("the 4-byte plan reservation must exceed the 3-byte limit"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::ActiveGpu,
            current_bytes: 0,
            requested_bytes: 4,
            maximum_bytes: 3,
        }
    ));
}

#[test]
fn graph_session_budget_rejection_precedes_backend_creation() {
    let desc = TextureDesc::rgba8_2d(
        17,
        19,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    let output = graph.create_texture(desc).unwrap();
    graph.add_upload(input, vec![0; 17 * 19 * 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "write budgeted output".into(),
            shader: ShaderId::new("test.session-budget.output"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [2, 2, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let error = match GraphSession::new_with_plan_payload_budget(graph, input, output, 1, 100) {
        Ok(_) => panic!("the graph's known packed allocations exceed the explicit budget"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::PlanPayloadBudgetExceeded {
            limit_bytes: 100,
            estimated_bytes: 2600,
        }
    ));

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    let output = graph.create_texture(desc).unwrap();
    graph.add_upload(input, vec![0; 17 * 19 * 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "write exact-budget output".into(),
            shader: ShaderId::new("test.session-budget.exact"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [2, 2, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    GraphSession::preflight_with_plan_payload_budget(graph, input, output, 2600)
        .expect("an exact execution-payload budget is accepted");
}

// This budget covers only known plan GPU payload per in-flight frame. Host vectors,
// uniforms/staging/readback, other sessions, and driver overhead need separate accounting.
fn in_flight_budget_graph() -> (RenderGraph, fluxen::TextureId, fluxen::TextureId) {
    let descriptor = TextureDesc::rgba8_2d(
        17,
        19,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    graph.add_upload(input, vec![0; 17 * 19 * 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "in-flight budget output".into(),
            shader: ShaderId::new("test.session-in-flight-budget.output"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [2, 2, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    (graph, input, output)
}

fn budget_copy_graph() -> (
    RenderGraph,
    fluxen::graph::TextureId,
    fluxen::graph::TextureId,
) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let output = graph
        .attach(fluxen::graph::TextureCopyNode::new(input))
        .unwrap();
    (graph, input, output)
}

#[test]
fn plan_payload_limits_preserve_ordered_frames_at_exact_capacity_two_budgets() {
    fn check(
        result: Result<GraphSession, ProcessingSessionError>,
        output: fluxen::graph::TextureId,
    ) {
        let Some(mut session) = session_or_skip(result) else {
            return;
        };
        assert_eq!(session.capacity(), 2);
        assert_eq!(session.output_texture(), output);
        assert_eq!(session.output_descriptor(), descriptor());
        let frames = [(3, [0, 7, 9, 255]), (4, [19, 89, 11, 255])];
        for (index, pixels) in frames {
            session
                .submit(frame(index, descriptor()), pixels.to_vec())
                .unwrap();
        }
        assert_eq!(session.pending_len(), 2);
        let completed = session.finish().unwrap();
        assert_eq!(completed.len(), 2);
        for (actual, (index, pixels)) in completed.iter().zip(frames) {
            assert_eq!(actual.descriptor, frame(index, descriptor()));
            assert_eq!(actual.pixels, pixels);
        }
        assert_eq!(session.pending_len(), 0);
    }

    let (graph, input, output) = budget_copy_graph();
    check(
        GraphSession::new_with_plan_payload_budget(graph, input, output, 2, 8),
        output,
    );
    let (graph, input, output) = budget_copy_graph();
    check(
        GraphSession::new_with_in_flight_plan_payload_budget(graph, input, output, 2, 16),
        output,
    );
}

#[test]
fn plan_payload_admission_preserves_distinct_limits_and_error_priority() {
    let (graph, input, output) = budget_copy_graph();
    let selected =
        GraphSession::preflight_with_plan_payload_budget(graph, input, output, 8).unwrap();
    assert_eq!(selected.texture, output);
    assert_eq!(selected.descriptor, descriptor());
    let (graph, input, output) = budget_copy_graph();
    let selected =
        GraphSession::preflight_with_in_flight_plan_payload_budget(graph, input, output, 2, 16)
            .unwrap();
    assert_eq!(selected.texture, output);
    assert_eq!(selected.descriptor, descriptor());

    let (graph, input, output) = budget_copy_graph();
    assert!(matches!(
        GraphSession::new_with_plan_payload_budget(graph, input, output, 2, 7),
        Err(ProcessingSessionError::PlanPayloadBudgetExceeded {
            limit_bytes: 7,
            estimated_bytes: 8
        })
    ));
    let (graph, input, output) = budget_copy_graph();
    assert!(matches!(
        GraphSession::new_with_in_flight_plan_payload_budget(graph, input, output, 2, 15),
        Err(ProcessingSessionError::InFlightPlanPayloadBudgetExceeded {
            limit_bytes: 15,
            estimated_bytes: 16,
            capacity: 2
        })
    ));

    let mut invalid = RenderGraph::new();
    let input = invalid.import_texture(descriptor()).unwrap();
    assert!(matches!(
        GraphSession::new_with_plan_payload_budget(invalid, input, input, 0, 0),
        Err(ProcessingSessionError::QueueFull { capacity: 0 })
    ));
    let mut invalid = RenderGraph::new();
    let input = invalid.import_texture(descriptor()).unwrap();
    assert!(matches!(
        GraphSession::new_with_in_flight_plan_payload_budget(invalid, input, input, 0, 0),
        Err(ProcessingSessionError::QueueFull { capacity: 0 })
    ));
}

#[test]
fn in_flight_plan_payload_preflight_accepts_capacity_one_at_exact_limit() {
    let (graph, input, output) = in_flight_budget_graph();
    GraphSession::preflight_with_in_flight_plan_payload_budget(graph, input, output, 1, 2600)
        .expect("capacity one at the exact execution payload is accepted without backend creation");
}

#[test]
fn in_flight_plan_payload_preflight_rejects_one_byte_below_exact_limit() {
    let (graph, input, output) = in_flight_budget_graph();
    assert!(matches!(
        GraphSession::preflight_with_in_flight_plan_payload_budget(graph, input, output, 1, 2599),
        Err(ProcessingSessionError::InFlightPlanPayloadBudgetExceeded {
            limit_bytes: 2599,
            estimated_bytes: 2600,
            capacity: 1,
        })
    ));
}

#[test]
fn in_flight_plan_payload_preflight_multiplies_known_plan_bytes_by_capacity() {
    let (graph, input, output) = in_flight_budget_graph();
    let error = match GraphSession::preflight_with_in_flight_plan_payload_budget(
        graph, input, output, 2, 5199,
    ) {
        Ok(_) => panic!("two in-flight execution payloads need 5,200 bytes"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::InFlightPlanPayloadBudgetExceeded {
            limit_bytes: 5199,
            estimated_bytes: 5200,
            capacity: 2,
        }
    ));
}

#[test]
fn in_flight_plan_payload_constructor_rejects_before_backend_creation() {
    let (graph, input, output) = in_flight_budget_graph();
    let error =
        match GraphSession::new_with_in_flight_plan_payload_budget(graph, input, output, 2, 5199) {
            Ok(_) => panic!("budget rejection must happen before constructing the GPU backend"),
            Err(error) => error,
        };

    assert!(matches!(
        error,
        ProcessingSessionError::InFlightPlanPayloadBudgetExceeded {
            limit_bytes: 5199,
            estimated_bytes: 5200,
            capacity: 2,
        }
    ));
}

#[test]
fn in_flight_plan_payload_preflight_reports_capacity_multiplication_overflow() {
    let (graph, input, output) = in_flight_budget_graph();
    let error = match GraphSession::preflight_with_in_flight_plan_payload_budget(
        graph,
        input,
        output,
        usize::MAX,
        u64::MAX,
    ) {
        Ok(_) => panic!("capacity multiplication must be checked instead of wrapping"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::InFlightPlanPayloadOverflow {
            estimated_bytes_per_frame: 2600,
            capacity,
        } if capacity == usize::MAX
    ));
}

#[test]
fn graph_session_preflight_accepts_bounded_host_staged_external_graphs() {
    let image = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC,
    );
    let tensor = fluxen::TensorDescriptor {
        scalar: fluxen::ScalarType::F32,
        shape: fluxen::TensorShape::Static(vec![1, 1, 1, 4]),
        layout: fluxen::TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: fluxen::TensorMemory::Host,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = graph.create_texture(image).unwrap();
    let input_tensor = graph
        .import_tensor(fluxen::TensorResource::new("input", tensor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(fluxen::TensorResource::new("output", tensor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(fluxen::TensorResource::new("final", tensor.clone()))
        .unwrap();
    graph.add_upload(input, vec![0; 16]).unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: fluxen::TensorConversionKind::ImageToTensor,
            texture: input,
            tensor: input_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(fluxen::ExternalInferencePass {
            label: "external".into(),
            operation: "test.identity".into(),
            identity: fluxen::ExternalOperationIdentity {
                model_hash: [1; 32],
                signature_hash: [2; 32],
                runtime_abi: "test".into(),
            },
            inputs: vec![fluxen::ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor.clone(),
            }],
            outputs: vec![fluxen::ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor.clone(),
            }],
            provider: fluxen::ProviderPolicy::required(fluxen::ProviderKind::Cpu),
            placement: fluxen::InferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "tensor-to-image".into(),
            kind: fluxen::TensorConversionKind::TensorToImage,
            texture: output,
            tensor: output_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "final-readback".into(),
            kind: fluxen::TensorConversionKind::ImageToTensor,
            texture: output,
            tensor: final_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();

    let selected = GraphSession::preflight_host_staged(graph, input, output).unwrap();

    assert_eq!(selected.texture, output);
    assert_eq!(selected.descriptor, image);
}

#[derive(Debug)]
struct IdentityProviderError;

impl fmt::Display for IdentityProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("identity provider failed")
    }
}

impl Error for IdentityProviderError {}

struct IdentityProvider;

impl fluxen::graph::ExternalPassExecutor for IdentityProvider {
    type Error = IdentityProviderError;

    fn execute(
        &mut self,
        _pass: &fluxen::graph::ExternalInferencePass,
        _lease: &fluxen::graph::ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn execute_host_staged(
        &mut self,
        pass: &fluxen::graph::ExternalInferencePass,
        _lease: &fluxen::graph::ExternalResourceLease,
        inputs: &[fluxen::graph::HostTensorPayload],
    ) -> Result<Vec<fluxen::graph::HostTensorPayload>, Self::Error> {
        let input = inputs.first().ok_or(IdentityProviderError)?;
        let output = pass.outputs.first().ok_or(IdentityProviderError)?;
        fluxen::graph::HostTensorPayload::from_binding(output, input.bytes().to_vec())
            .map(|payload| vec![payload])
            .map_err(|_| IdentityProviderError)
    }
}

#[test]
fn graph_session_executes_host_staged_external_graph_through_facade() {
    let image = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC,
    );
    let tensor = fluxen::TensorDescriptor {
        scalar: fluxen::ScalarType::F32,
        shape: fluxen::TensorShape::Static(vec![1, 1, 1, 4]),
        layout: fluxen::TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: fluxen::TensorMemory::Host,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = graph.create_texture(image).unwrap();
    let input_tensor = graph
        .import_tensor(fluxen::TensorResource::new("input", tensor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(fluxen::TensorResource::new("output", tensor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(fluxen::TensorResource::new("final", tensor.clone()))
        .unwrap();
    graph.add_upload(input, vec![0; 16]).unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: fluxen::TensorConversionKind::ImageToTensor,
            texture: input,
            tensor: input_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(fluxen::ExternalInferencePass {
            label: "identity".into(),
            operation: "test.identity".into(),
            identity: fluxen::ExternalOperationIdentity {
                model_hash: [3; 32],
                signature_hash: [4; 32],
                runtime_abi: "test".into(),
            },
            inputs: vec![fluxen::ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor.clone(),
            }],
            outputs: vec![fluxen::ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor.clone(),
            }],
            provider: fluxen::ProviderPolicy::required(fluxen::ProviderKind::Cpu),
            placement: fluxen::InferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "tensor-to-image".into(),
            kind: fluxen::TensorConversionKind::TensorToImage,
            texture: output,
            tensor: output_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(fluxen::TensorConversionPass {
            label: "final-readback".into(),
            kind: fluxen::TensorConversionKind::ImageToTensor,
            texture: output,
            tensor: final_tensor,
            placement: fluxen::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new_host_staged(graph, input, output, 1))
    else {
        return;
    };
    let descriptor = frame(0, image);
    let input_pixels = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let (processed, report) = session
        .process_host_staged(descriptor, input_pixels.clone(), &mut IdentityProvider)
        .unwrap();

    assert_eq!(processed.pixels, input_pixels);
    assert_eq!(processed.descriptor.index, 0);
    assert_eq!(processed.descriptor.timestamp, fluxen::Timestamp(0.0));
    assert_eq!(report.external_invocations(), 1);
    assert_eq!(report.gpu_submissions(), 2);
    assert_eq!(report.host_copy_count(), 3);
}

fn descriptor() -> TextureDesc {
    TextureDesc {
        dimension: fluxen::ResourceDimension::D2,
        extent: Extent {
            width: 1,
            height: 1,
            depth: 1,
        },
        format: PixelFormat::Rgba8,
        usage: TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC
            | TextureUsage::SAMPLED
            | TextureUsage::STORAGE,
        mip_levels: 1,
        array_layers: 1,
    }
}

fn frame(index: u64, image: TextureDesc) -> FrameDesc {
    FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: fluxen::AlphaMode::Opaque,
        },
        timestamp: fluxen::Timestamp(index as f64),
        index,
    }
}

fn tensor_descriptor() -> fluxen::TensorDescriptor {
    fluxen::TensorDescriptor {
        scalar: fluxen::ScalarType::F32,
        shape: fluxen::TensorShape::Static(vec![1, 1, 4]),
        layout: fluxen::TensorLayout::HWC,
        strides: vec![16, 16, 4],
        alignment: 4,
        memory: fluxen::TensorMemory::Host,
    }
}

#[test]
fn graph_session_rejects_zero_capacity_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let descriptor = descriptor();
    let input = graph.import_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let error = match GraphSession::new(graph, input, output, 0) {
        Ok(_) => panic!("zero capacity must be rejected before GPU setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::QueueFull { capacity: 0 }
    ));
}

#[test]
fn graph_session_rejects_missing_input_upload_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let error = match GraphSession::new(graph, input, output, 1) {
        Ok(_) => panic!("missing upload must be rejected before backend setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::Graph(GraphError::MissingUpload { texture }) if texture == input
    ));
}

#[test]
fn graph_session_rejects_output_that_is_not_produced_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let error = match GraphSession::new(graph, input, output, 1) {
        Ok(_) => panic!("unproduced output must be rejected before backend setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::Graph(GraphError::OutputNotProduced { texture }) if texture == output
    ));
}

#[test]
fn graph_session_validates_descriptor_and_payload_without_backend() {
    let expected = descriptor();
    let actual = TextureDesc::rgba8_2d(2, 1, TextureUsage::COPY_DST);
    let error = GraphSession::validate_frame(&frame(0, actual), 8, expected).unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::InputDescriptorMismatch { expected: actual_expected, actual: actual_descriptor }
            if actual_expected == expected && actual_descriptor == actual
    ));
}

#[test]
fn graph_session_preflight_reports_the_selected_output_descriptor() {
    let input_desc = descriptor();
    let output_desc = TextureDesc::rgba8_2d(
        2,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let selected = GraphSession::preflight(graph, input, output).unwrap();

    assert_eq!(
        selected,
        GraphSessionOutput {
            texture: output,
            descriptor: output_desc,
        }
    );
}

#[test]
fn graph_session_preflight_accepts_hdr_float_texture_formats() {
    for format in [PixelFormat::Rgba16Float, PixelFormat::Rgba32Float] {
        let descriptor = TextureDesc {
            dimension: fluxen::ResourceDimension::D2,
            extent: Extent {
                width: 1,
                height: 1,
                depth: 1,
            },
            format,
            usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED | TextureUsage::STORAGE,
            mip_levels: 1,
            array_layers: 1,
        };
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        let output = graph.create_texture(descriptor).unwrap();
        graph
            .add_upload(input, vec![0; format.bytes_per_texel()])
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "copy.hdr".into(),
                shader: ShaderId::new("test.copy"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        let selected = GraphSession::preflight(graph, input, output).unwrap();
        assert_eq!(selected.descriptor.format, format);
    }
}

fn graph_with_unused_buffer() -> (RenderGraph, fluxen::TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let buffer = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::COPY_DST | BufferUsage::STORAGE,
        ))
        .unwrap();
    graph.add_buffer_upload(buffer, vec![0; 4]).unwrap();

    (graph, input)
}

#[test]
fn graph_session_rejects_buffer_requirements_during_budget_preflight() {
    let (graph, input) = graph_with_unused_buffer();
    let error = GraphSession::preflight_with_plan_payload_budget(graph, input, input, u64::MAX)
        .unwrap_err();
    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: fluxen::SessionCapability::Buffers
        }
    ));
}

#[test]
fn single_texture_preflight_matches_readback_after_discarding_an_unused_buffer() {
    let (graph, input) = graph_with_unused_buffer();
    let selected = GraphSession::preflight(graph, input, input).unwrap();
    assert_eq!(selected.texture, input);
    assert_eq!(selected.descriptor, descriptor());

    let (graph, input) = graph_with_unused_buffer();
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    assert_eq!(session.output_texture(), input);
    assert_eq!(session.output_descriptor(), selected.descriptor);
    let submitted = frame(5, descriptor());
    let result = session.process(submitted, vec![17, 22, 44, 255]).unwrap();
    assert_eq!(result.pixels, [17, 22, 44, 255]);
    assert_eq!(result.descriptor, submitted);
}

#[test]
fn single_texture_preflight_keeps_graph_identity_and_explicit_upload_errors() {
    let mut foreign_graph = RenderGraph::new();
    let foreign = foreign_graph.import_texture(descriptor()).unwrap();
    for construct in [false, true] {
        let check = |graph, input, output| {
            if construct {
                GraphSession::new(graph, input, output, 1)
                    .err()
                    .expect("invalid session")
            } else {
                GraphSession::preflight(graph, input, output).unwrap_err()
            }
        };
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor()).unwrap();
        assert!(matches!(check(graph, input, input),
            ProcessingSessionError::Graph(GraphError::MissingUpload { texture }) if texture == input));

        let (mut graph, input) = graph_with_unused_buffer();
        let output = graph.create_texture(descriptor()).unwrap();
        assert!(matches!(check(graph, input, output),
            ProcessingSessionError::Graph(GraphError::OutputNotProduced { texture }) if texture == output));

        let (graph, input) = graph_with_unused_buffer();
        assert!(matches!(check(graph, input, foreign),
            ProcessingSessionError::Graph(GraphError::UnknownTexture { texture }) if texture == foreign));

        let (graph, input) = graph_with_unused_buffer();
        assert!(matches!(check(graph, foreign, input),
            ProcessingSessionError::Graph(GraphError::UnknownTexture { texture }) if texture == foreign));
    }
}

fn buffer_admission_graph(desc: BufferDesc) -> (RenderGraph, fluxen::TextureId, fluxen::BufferId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph.create_buffer(desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader: ShaderId::new("test.buffer-output"),
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    (graph, input, output)
}

#[test]
fn graph_session_preflight_validates_a_typed_buffer_output_range() {
    let (graph, input, output) = buffer_admission_graph(BufferDesc::new(
        16,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ));
    let selected =
        GraphSession::preflight_buffer_output(graph, input, output, BufferRange::new(4, 8))
            .unwrap();

    assert_eq!(selected, BufferRange::new(4, 8));
}

#[test]
fn graph_session_rejects_unreadable_or_misaligned_buffer_output() {
    let (graph, input, output) = buffer_admission_graph(BufferDesc::storage(16));
    let error = GraphSession::preflight_buffer_output(graph, input, output, BufferRange::new(1, 4))
        .unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: fluxen::SessionCapability::BufferReadback
        }
    ));
}

fn buffer_admission_errors(size: u64, range: BufferRange) -> [ProcessingSessionError; 4] {
    let graph_for_range = || {
        buffer_admission_graph(BufferDesc::new(
            size,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
    };
    let (graph, input, output) = graph_for_range();
    let preflight = GraphSession::preflight_buffer_output(graph, input, output, range).unwrap_err();
    let (graph, input, output) = graph_for_range();
    let ordinary = GraphSession::new_buffer_output(graph, input, output, range, 1)
        .err()
        .expect("invalid range accepted for ordinary readback");
    let (graph, input, output) = graph_for_range();
    let paged = GraphSession::new_buffer_output_stream(graph, input, output, range, 8, 1)
        .err()
        .expect("invalid range accepted for paged readback");
    let (graph, input, output) = graph_for_range();
    let budgeted = GraphSession::new_buffer_output_stream_with_known_payload_budget(
        graph,
        input,
        output,
        range,
        8,
        1,
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: 0,
            max_transfer_staging_bytes: 0,
            max_host_owned_payload_bytes: 0,
            max_idle_backend_pool_payload_bytes: 0,
        },
    )
    .err()
    .expect("invalid range accepted for budgeted readback");
    [preflight, ordinary, paged, budgeted]
}

#[test]
fn buffer_admission_distinguishes_alignment_from_descriptor_support() {
    for range in [
        BufferRange::new(4, 0),
        BufferRange::new(1, 4),
        BufferRange::new(4, 6),
    ] {
        for error in buffer_admission_errors(16, range) {
            assert!(
                matches!(error, ProcessingSessionError::BufferReadbackAlignment { offset, size }
                if (offset,size) == (range.offset,range.size)),
                "{range:?}: {error:?}"
            );
        }
    }
}

#[test]
fn buffer_admission_checks_descriptor_then_bounds_before_alignment() {
    use fluxen::BufferRangeError;
    for (range, expected) in [
        (
            BufferRange::new(13, 4),
            BufferRangeError::OutOfBounds {
                offset: 13,
                size: 4,
                buffer_size: 16,
            },
        ),
        (
            BufferRange::new(u64::MAX, 4),
            BufferRangeError::Overflow {
                offset: u64::MAX,
                size: 4,
            },
        ),
    ] {
        for error in buffer_admission_errors(16, range) {
            assert!(
                matches!(error, ProcessingSessionError::BufferRange(actual) if actual == expected),
                "{range:?}: {error:?}"
            );
        }
    }
}

#[test]
fn buffer_admission_rejects_unaligned_storage_even_for_a_valid_subrange() {
    for error in buffer_admission_errors(13, BufferRange::new(0, 4)) {
        assert!(
            matches!(
                error,
                ProcessingSessionError::UnsupportedCapability {
                    capability: fluxen::SessionCapability::BufferReadback
                }
            ),
            "{error:?}"
        );
    }
}

#[test]
fn buffer_admission_rejects_page_size_before_capacity_and_range() {
    for page_bytes in [0, 6] {
        let (graph, input, output) = paged_buffer_output_graph();
        let error = GraphSession::new_buffer_output_stream(
            graph,
            input,
            output,
            BufferRange::new(1, 4),
            page_bytes,
            0,
        )
        .err()
        .expect("invalid page accepted");
        assert!(
            matches!(error, ProcessingSessionError::BufferReadbackAlignment { offset: 0, size }
            if size == page_bytes),
            "{error:?}"
        );
    }
}

#[test]
fn buffer_admission_preserves_nonzero_offset_and_short_final_page() {
    use fluxen::BufferOutputStreamEvent;
    let range = BufferRange::new(4, 12);
    let descriptor = frame(17, descriptor());
    let (graph, input, output) = paged_buffer_output_graph();
    let Some(mut ordinary) = session_or_skip(GraphSession::new_buffer_output(
        graph, input, output, range, 1,
    )) else {
        return;
    };
    assert_eq!(ordinary.buffer_output().unwrap().2, range);
    let (completed, bytes) = ordinary
        .process_buffer(descriptor, vec![0, 0, 0, 255])
        .unwrap();
    assert_eq!(completed, descriptor);
    assert_eq!(bytes.into_u32s().unwrap(), [20, 37, 54]);

    let (graph, input, output) = paged_buffer_output_graph();
    let mut paged =
        GraphSession::new_buffer_output_stream(graph, input, output, range, 8, 1).unwrap();
    paged.submit_buffer(descriptor, vec![0, 0, 0, 255]).unwrap();
    let mut ranges = Vec::new();
    let mut bytes = Vec::new();
    loop {
        match paged.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                assert_eq!(page.descriptor, descriptor);
                ranges.push(page.range);
                bytes.extend_from_slice(&page.bytes);
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor: completed,
                total_bytes,
                page_count,
                graph_submissions,
                ..
            }) => {
                assert_eq!(completed, descriptor);
                assert_eq!((total_bytes, page_count, graph_submissions), (12, 2, 1));
                break;
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => panic!("unexpected cancellation"),
            None => std::thread::yield_now(),
        }
    }
    assert_eq!(ranges, [BufferRange::new(4, 8), BufferRange::new(12, 4)]);
    assert_eq!(bytes, [20_u32, 37, 54].map(u32::to_le_bytes).concat());
}

#[test]
fn graph_session_processes_buffer_outputs_in_submission_order() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let shader = ShaderId::new("test.buffer-output");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
                    output_values[0] = u32(round(pixel.r * 255.0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, 4),
        2,
    )) else {
        return;
    };

    session
        .submit_buffer(frame(1, descriptor()), vec![42, 0, 0, 255])
        .unwrap();
    session
        .submit_buffer(frame(2, descriptor()), vec![7, 0, 0, 255])
        .unwrap();

    let first = loop {
        if let Some((descriptor, readback)) = session.poll_buffer_completed().unwrap() {
            break (descriptor, readback.into_u32s().unwrap());
        }
        std::thread::yield_now();
    };
    let second = loop {
        if let Some((descriptor, readback)) = session.poll_buffer_completed().unwrap() {
            break (descriptor, readback.into_u32s().unwrap());
        }
        std::thread::yield_now();
    };

    assert_eq!(first.0.index, 1);
    assert_eq!(first.1, vec![42]);
    assert_eq!(second.0.index, 2);
    assert_eq!(second.1, vec![7]);
}

fn paged_buffer_output_graph() -> (RenderGraph, fluxen::TextureId, fluxen::BufferId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            35 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let shader = ShaderId::new("test.buffer-output-paged-pattern");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(16)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x < 35u) {
                        let pixel = textureLoad(input_texture, vec2<i32>(0, 0), 0);
                        output_values[id.x] = id.x * 17u + 3u + u32(pixel.r * 255.0);
                    }
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "write deterministic paged output".into(),
            shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [3, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    (graph, input, output)
}

#[test]
fn graph_session_streams_buffer_pages_with_exact_ranges_and_capacity_one_backpressure() {
    use fluxen::BufferOutputStreamEvent;

    let (metadata_graph, _, metadata_output) = paged_buffer_output_graph();
    let metadata_plan = metadata_graph.finish().unwrap();
    let output_resource = metadata_plan
        .buffers()
        .iter()
        .find(|resource| resource.id == metadata_output)
        .expect("paged output resource exists in the graph");
    assert_eq!(output_resource.desc.size, 35 * 4);
    let dispatch = metadata_plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            fluxen::Pass::MixedCompute(dispatch) => Some(dispatch),
            _ => None,
        })
        .expect("the graph has one buffer-writing dispatch");
    assert_eq!(
        dispatch.shader,
        ShaderId::new("test.buffer-output-paged-pattern")
    );
    assert_eq!(dispatch.buffer_writes, [metadata_output]);
    assert_eq!(dispatch.workgroups, [3, 1, 1]);
    assert!(dispatch.parameters.is_empty());

    let (graph, input, output) = paged_buffer_output_graph();
    let Some(mut session) = session_or_skip(
        GraphSession::new_buffer_output_stream_with_known_payload_budget(
            graph,
            input,
            output,
            BufferRange::new(0, 35 * 4),
            2 * 7 * 4,
            1,
            KnownPayloadBudget {
                max_active_gpu_payload_bytes: u64::MAX,
                max_transfer_staging_bytes: 56,
                max_host_owned_payload_bytes: 64,
                max_idle_backend_pool_payload_bytes: 0,
            },
        ),
    ) else {
        return;
    };
    let frame_descriptor = frame(23, descriptor());
    session
        .submit_buffer(frame_descriptor, vec![0, 0, 0, 255])
        .expect("submit graph exactly once for page reads");

    let mut actual = Vec::with_capacity(35 * 4);
    let mut observed_ranges = Vec::new();
    let mut page_count = 0;
    let mut terminal_capacity_was_checked = false;
    loop {
        let event = loop {
            if let Some(event) = session.poll_buffer_page().unwrap() {
                break event;
            }
            std::thread::yield_now();
        };
        match event {
            BufferOutputStreamEvent::Page(page) => {
                assert_eq!(page.descriptor, frame_descriptor);
                let range = page.range;
                observed_ranges.push((range.offset, range.size));
                actual.extend_from_slice(&page.bytes);
                assert!(
                    session.poll_buffer_page().unwrap().is_none(),
                    "a second range must not be scheduled while the capacity-one page lease is held"
                );
                drop(page);
                page_count += 1;
                if range.offset + range.size == 35 * 4 {
                    assert!(
                        matches!(
                            session.submit_buffer(frame(24, descriptor()), vec![1, 0, 0, 255]),
                            Err(ProcessingSessionError::QueueFull { capacity: 1 })
                        ),
                        "an unread terminal event must consume the capacity-one stream slot"
                    );
                    terminal_capacity_was_checked = true;
                }
            }
            BufferOutputStreamEvent::Complete {
                descriptor: completed,
                total_bytes,
                page_count: completed_pages,
                graph_submissions,
                continuation_submissions,
                readback_submissions,
            } => {
                assert_eq!(completed, frame_descriptor);
                assert_eq!(total_bytes, 35 * 4);
                assert_eq!(completed_pages, 3);
                assert_eq!(
                    graph_submissions, 1,
                    "graph compute must execute once for all range reads"
                );
                assert_eq!(continuation_submissions, 0);
                assert_eq!(
                    readback_submissions, 3,
                    "each page requires one bounded range readback"
                );
                break;
            }
            BufferOutputStreamEvent::Cancelled { .. } => {
                panic!("successful buffer stream must not be cancelled")
            }
        }
    }

    assert_eq!(page_count, 3, "exactly three pages cover a 7x5 u32 output");
    assert!(terminal_capacity_was_checked);
    assert_eq!(observed_ranges, [(0, 56), (56, 56), (112, 28)]);
    assert_eq!(actual.len(), 35 * 4);
    let expected = (0_u32..35)
        .map(|index| index * 17 + 3)
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        actual, expected,
        "paged bytes differ from independent CPU output"
    );

    let (graph, input, output) = paged_buffer_output_graph();
    let mut full_session =
        GraphSession::new_buffer_output(graph, input, output, BufferRange::new(0, 35 * 4), 1)
            .expect("create whole-buffer comparison session");
    let (_, whole_readback) = full_session
        .process_buffer(frame_descriptor, vec![0, 0, 0, 255])
        .expect("read back complete output buffer");
    assert_eq!(
        actual,
        whole_readback.as_bytes(),
        "concatenated pages must equal the existing whole-range GraphSession output"
    );

    session
        .submit_buffer(frame(24, descriptor()), vec![1, 0, 0, 255])
        .expect("consuming Complete releases the stream capacity slot");
    let mut post_terminal_pages = 0;
    loop {
        match session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                assert_eq!(page.descriptor.index, 24);
                post_terminal_pages += 1;
                drop(page);
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor,
                page_count,
                ..
            }) => {
                assert_eq!(descriptor.index, 24);
                assert_eq!(page_count, 3);
                break;
            }
            None => std::thread::yield_now(),
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("completed first stream must not cancel the next frame")
            }
        }
    }
    assert_eq!(post_terminal_pages, 3);
}

#[test]
fn buffer_stream_known_payload_budget_reserves_one_page_per_slot() {
    let make_result = |budget| {
        let (graph, input, output) = paged_buffer_output_graph();
        GraphSession::new_buffer_output_stream_with_known_payload_budget(
            graph,
            input,
            output,
            BufferRange::new(0, 35 * 4),
            2 * 7 * 4,
            1,
            budget,
        )
    };

    let result = make_result(KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: 55,
        max_host_owned_payload_bytes: 60,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("a 56-byte page requires a 56-byte staging reservation"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::TransferStaging,
            current_bytes: 0,
            requested_bytes: 56,
            maximum_bytes: 55,
        }
    ));

    let result = make_result(KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: 56,
        max_host_owned_payload_bytes: 59,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("one 56-byte page plus one 4-byte upload require 60 host bytes"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            current_bytes: 4,
            requested_bytes: 56,
            maximum_bytes: 59,
        }
    ));
}

#[test]
fn graph_session_streams_only_after_runtime_repeat_and_suffix_converge() {
    use fluxen::BufferOutputStreamEvent;

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let state = graph
        .create_buffer(BufferDesc::new(
            8,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let spare = graph
        .create_buffer(BufferDesc::new(8, BufferUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            24,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();

    let initialize = ShaderId::new("test.runtime-stream.initialize");
    graph
        .register_wgsl(
            initialize.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> state: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    let input_pixel = textureLoad(input_texture, vec2<i32>(0, 0), 0);
                    state[0] = select(0u, 1u, input_pixel.a > 0.0);
                    state[1] = 0u;
                }
            "#,
        )
        .unwrap();
    let initialize_pass = graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "initialize runtime stream state".into(),
            shader: initialize,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, state, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![state],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let repeat = ShaderId::new("test.runtime-stream.repeat");
    graph
        .register_wgsl(
            repeat.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[1] = source[1] + 1u;
                    destination[0] = select(0u, 1u, destination[1] < 3u);
                }
            "#,
        )
        .unwrap();
    let repeat_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "advance runtime stream state".into(),
            shader: repeat,
            reads: vec![state],
            writes: vec![spare],
            bindings: vec![
                BufferBinding::storage(0, state, Access::Read),
                BufferBinding::storage(1, spare, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let finalize = ShaderId::new("test.runtime-stream.finalize");
    graph
        .register_wgsl(
            finalize.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[0] = source[0];
                    destination[1] = source[1];
                }
            "#,
        )
        .unwrap();
    let finalize_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "finalize runtime stream state".into(),
            shader: finalize,
            reads: vec![spare],
            writes: vec![state],
            bindings: vec![
                BufferBinding::storage(0, spare, Access::Read),
                BufferBinding::storage(1, state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![initialize_pass],
            passes: vec![repeat_pass, finalize_pass],
            condition_buffer: state,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 8,
        })
        .unwrap();

    let suffix = ShaderId::new("test.runtime-stream.publish-suffix");
    graph
        .register_wgsl(
            suffix.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> state: array<u32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    output_values[0] = state[1];
                    output_values[1] = 0x000a11ceu;
                    output_values[2] = state[0];
                    output_values[3] = 0x00c0ffeeu;
                    output_values[4] = state[1] * 10u;
                    output_values[5] = 0x0000d00du;
                }
            "#,
        )
        .unwrap();
    graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "publish converged runtime suffix".into(),
            shader: suffix,
            reads: vec![state],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, state, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new_buffer_output_stream(
        graph,
        input,
        output,
        BufferRange::new(0, 24),
        4,
        1,
    )) else {
        return;
    };
    let descriptor = frame(31, descriptor());
    session
        .submit_buffer(descriptor, vec![0, 0, 0, 255])
        .expect("submit runtime graph once");

    let mut actual = Vec::new();
    let mut ranges = Vec::new();
    let completion_metrics = loop {
        let event = loop {
            if let Some(event) = session.poll_buffer_page().unwrap() {
                break event;
            }
            std::thread::yield_now();
        };
        match event {
            BufferOutputStreamEvent::Page(page) => {
                assert_eq!(page.descriptor, descriptor);
                ranges.push((page.range.offset, page.range.size));
                actual.extend_from_slice(&page.bytes);
                assert!(
                    session.poll_buffer_page().unwrap().is_none(),
                    "the next range cannot be scheduled while its predecessor lease is held"
                );
                drop(page);
            }
            BufferOutputStreamEvent::Complete {
                descriptor: completed,
                total_bytes,
                page_count,
                graph_submissions,
                continuation_submissions,
                readback_submissions,
            } => {
                assert_eq!(completed, descriptor);
                assert_eq!(total_bytes, 24);
                assert_eq!(page_count, 6);
                break (
                    graph_submissions,
                    continuation_submissions,
                    readback_submissions,
                );
            }
            BufferOutputStreamEvent::Cancelled { .. } => {
                panic!("successful runtime stream must not be cancelled")
            }
        }
    };

    assert_eq!(ranges, [(0, 4), (4, 4), (8, 4), (12, 4), (16, 4), (20, 4)]);
    let expected = [3_u32, 0x000a_11ce, 0, 0x00c0_ffee, 30, 0x0000_d00d]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        actual, expected,
        "stream must contain finalized state and suffix marker"
    );
    assert_eq!(
        completion_metrics,
        (5, 3, 6),
        "one-round submissions must continue until status zero, independently of six page readbacks"
    );
}

#[test]
fn stream_lease_orders_cancellation_and_unread_completion_at_capacity_two() {
    use fluxen::graph::BufferOutputStreamEvent;

    fn next_event(session: &mut GraphSession) -> BufferOutputStreamEvent {
        loop {
            if let Some(event) = session.poll_buffer_page().unwrap() {
                return event;
            }
            std::thread::yield_now();
        }
    }

    for size in [4, 8] {
        let (graph, input, output) = paged_buffer_output_graph();
        let Some(mut session) = session_or_skip(GraphSession::new_buffer_output_stream(
            graph,
            input,
            output,
            BufferRange::new(4, size),
            4,
            2,
        )) else {
            return;
        };
        let first = frame(40, descriptor());
        let second = frame(41, descriptor());
        let retry = frame(42, descriptor());
        session.submit_buffer(first, vec![7, 0, 0, 255]).unwrap();
        session.submit_buffer(second, vec![20, 0, 0, 255]).unwrap();
        let BufferOutputStreamEvent::Page(held) = next_event(&mut session) else {
            panic!("expected first page of {size} bytes of selected data");
        };
        assert_eq!(held.descriptor, first);
        assert_eq!(held.range, BufferRange::new(4, 4));
        session.cancel_buffer_output_stream().unwrap();
        assert_eq!(session.pending_len(), 2);
        assert!(session.poll_buffer_page().unwrap().is_none());
        assert!(matches!(
            session.submit_buffer(retry, vec![90, 0, 0, 255]),
            Err(ProcessingSessionError::QueueFull { capacity: 2 })
        ));
        assert_eq!(held.bytes, 27_u32.to_ne_bytes());
        drop(held);

        let terminal = next_event(&mut session);
        if size == 4 {
            assert!(matches!(terminal, BufferOutputStreamEvent::Complete {
                descriptor, total_bytes: 4, page_count: 1, ..
            } if descriptor == first));
        } else {
            assert_eq!(
                terminal,
                BufferOutputStreamEvent::Cancelled {
                    descriptor: first,
                    pages_emitted: 1,
                    bytes_emitted: 4,
                }
            );
        }
        assert_eq!(session.pending_len(), 1);
        session.submit_buffer(retry, vec![90, 0, 0, 255]).unwrap();
        assert_eq!(
            next_event(&mut session),
            BufferOutputStreamEvent::Cancelled {
                descriptor: second,
                pages_emitted: 0,
                bytes_emitted: 0,
            }
        );
        assert_eq!(session.pending_len(), 1);
        for (offset, expected) in [(4, 110_u32), (8, 127)] {
            if offset > size {
                break;
            }
            let BufferOutputStreamEvent::Page(page) = next_event(&mut session) else {
                panic!("expected retry page at byte {offset}");
            };
            assert_eq!(page.descriptor, retry);
            assert_eq!(page.range, BufferRange::new(offset, 4));
            assert_eq!(page.bytes, expected.to_ne_bytes());
        }
        assert!(
            matches!(next_event(&mut session), BufferOutputStreamEvent::Complete {
            descriptor, total_bytes, page_count, ..
        } if descriptor == retry && total_bytes == size && page_count == size / 4)
        );
        assert_eq!(session.pending_len(), 0);
        assert!(session.poll_buffer_page().unwrap().is_none());
    }
}
#[test]
fn graph_session_cancels_in_flight_buffer_page_and_reuses_retired_capacity_one_slot() {
    use fluxen::BufferOutputStreamEvent;

    let (graph, input, output) = paged_buffer_output_graph();
    let Some(mut session) = session_or_skip(GraphSession::new_buffer_output_stream(
        graph,
        input,
        output,
        BufferRange::new(0, 35 * 4),
        14 * 4,
        1,
    )) else {
        return;
    };

    let cancelled_frame = frame(40, descriptor());
    session
        .submit_buffer(cancelled_frame, vec![7, 0, 0, 255])
        .expect("submit frame that will be cancelled");
    let first_page = loop {
        match session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => break page,
            Some(BufferOutputStreamEvent::Complete { .. }) => {
                panic!("stream cannot complete before all ranges are emitted")
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("stream was cancelled before cancellation was requested")
            }
            None => std::thread::yield_now(),
        }
    };
    assert_eq!(first_page.descriptor, cancelled_frame);
    assert_eq!(first_page.range, BufferRange::new(0, 14 * 4));
    assert_eq!(
        u32::from_ne_bytes(first_page.bytes[..4].try_into().unwrap()),
        10,
        "the first page must belong to the cancelled frame"
    );
    drop(first_page);

    assert!(
        session.poll_buffer_page().unwrap().is_none(),
        "after the first page is released, this poll starts the next asynchronous range readback"
    );
    session
        .cancel_buffer_output_stream()
        .expect("request cancellation of pending stream ranges");

    let cancelled = loop {
        match session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Cancelled {
                descriptor,
                pages_emitted,
                bytes_emitted,
            }) => break (descriptor, pages_emitted, bytes_emitted),
            Some(BufferOutputStreamEvent::Page(page)) => {
                panic!("in-flight range must be discarded after cancellation: {page:?}")
            }
            Some(BufferOutputStreamEvent::Complete { .. }) => {
                panic!("cancelled stream must not publish successful completion")
            }
            None => std::thread::yield_now(),
        }
    };
    assert_eq!(cancelled, (cancelled_frame, 1, 14 * 4));
    assert!(
        session.poll_buffer_page().unwrap().is_none(),
        "the cancelled stream emits exactly one terminal event"
    );

    let next_frame = frame(41, descriptor());
    session
        .submit_buffer(next_frame, vec![90, 0, 0, 255])
        .expect("retired capacity-one slot accepts a fresh frame");
    let mut actual = Vec::with_capacity(35 * 4);
    let completion = loop {
        match session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                assert_eq!(page.descriptor, next_frame);
                actual.extend_from_slice(&page.bytes);
                drop(page);
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor,
                total_bytes,
                page_count,
                ..
            }) => break (descriptor, total_bytes, page_count),
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("cancellation must not leak into the next frame")
            }
            None => std::thread::yield_now(),
        }
    };
    assert_eq!(completion, (next_frame, 35 * 4, 3));
    let expected = (0_u32..35)
        .map(|index| index * 17 + 3 + 90)
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        actual, expected,
        "reused session must not return stale cancelled-frame bytes"
    );
}

#[test]
fn graph_session_runs_ordered_runtime_repeat_regions_before_final_outputs() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let first_state = graph
        .create_buffer(BufferDesc::new(
            8,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let first_spare = graph
        .create_buffer(BufferDesc::new(8, BufferUsage::STORAGE))
        .unwrap();
    let second_state = graph
        .create_buffer(BufferDesc::new(
            8,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let second_spare = graph
        .create_buffer(BufferDesc::new(8, BufferUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            8,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let initialize_first = ShaderId::new("test.runtime-repeat.initialize-first");
    graph
        .register_wgsl(
            initialize_first.clone(),
            r#"
                @group(0) @binding(0) var<storage, read_write> state: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    state[0] = 1;
                    state[1] = 0;
                }
            "#,
        )
        .unwrap();
    let initialize_first_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "initialize first repeat region".into(),
            shader: initialize_first,
            reads: vec![],
            writes: vec![first_state],
            bindings: vec![BufferBinding::storage(0, first_state, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let repeat_first = ShaderId::new("test.runtime-repeat.repeat-first");
    graph
        .register_wgsl(
            repeat_first.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[1] = source[1] + 1u;
                    destination[0] = select(0u, 1u, destination[1] < 2u);
                }
            "#,
        )
        .unwrap();
    let repeat_first_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "advance first repeat region".into(),
            shader: repeat_first,
            reads: vec![first_state],
            writes: vec![first_spare],
            bindings: vec![
                BufferBinding::storage(0, first_state, Access::Read),
                BufferBinding::storage(1, first_spare, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let finish_first = ShaderId::new("test.runtime-repeat.finish-first");
    graph
        .register_wgsl(
            finish_first.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[0] = source[0];
                    destination[1] = source[1];
                }
            "#,
        )
        .unwrap();
    let finish_first_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "finish first repeat region ping-pong".into(),
            shader: finish_first,
            reads: vec![first_spare],
            writes: vec![first_state],
            bindings: vec![
                BufferBinding::storage(0, first_spare, Access::Read),
                BufferBinding::storage(1, first_state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![initialize_first_pass],
            passes: vec![repeat_first_pass, finish_first_pass],
            condition_buffer: first_state,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 2,
        })
        .unwrap();

    let initialize_second = ShaderId::new("test.runtime-repeat.initialize-second");
    graph
        .register_wgsl(
            initialize_second.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> first: array<u32>;
                @group(0) @binding(1) var<storage, read_write> second: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    second[0] = 1;
                    second[1] = first[1] * 10;
                }
            "#,
        )
        .unwrap();
    let initialize_second_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "initialize second repeat region from first result".into(),
            shader: initialize_second,
            reads: vec![first_state],
            writes: vec![second_state],
            bindings: vec![
                BufferBinding::storage(0, first_state, Access::Read),
                BufferBinding::storage(1, second_state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let repeat_second = ShaderId::new("test.runtime-repeat.repeat-second");
    graph
        .register_wgsl(
            repeat_second.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[1] = source[1] + 1u;
                    destination[0] = select(0u, 1u, destination[1] < 22u);
                }
            "#,
        )
        .unwrap();
    let repeat_second_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "advance second repeat region".into(),
            shader: repeat_second,
            reads: vec![second_state],
            writes: vec![second_spare],
            bindings: vec![
                BufferBinding::storage(0, second_state, Access::Read),
                BufferBinding::storage(1, second_spare, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let finish_second = ShaderId::new("test.runtime-repeat.finish-second");
    graph
        .register_wgsl(
            finish_second.clone(),
            r#"
                @group(0) @binding(0) var<storage, read> source: array<u32>;
                @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    destination[0] = source[0];
                    destination[1] = source[1];
                }
            "#,
        )
        .unwrap();
    let finish_second_pass = graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: "finish second repeat region ping-pong".into(),
            shader: finish_second,
            reads: vec![second_spare],
            writes: vec![second_state],
            bindings: vec![
                BufferBinding::storage(0, second_spare, Access::Read),
                BufferBinding::storage(1, second_state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![initialize_second_pass],
            passes: vec![repeat_second_pass, finish_second_pass],
            condition_buffer: second_state,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 2,
        })
        .unwrap();

    let publish = ShaderId::new("test.runtime-repeat.publish");
    graph
        .register_wgsl(
            publish.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read> first: array<u32>;
                @group(0) @binding(2) var<storage, read> second: array<u32>;
                @group(0) @binding(3) var<storage, read_write> output: array<u32>;

                @compute @workgroup_size(1)
                fn main() {
                    let input_pixel = textureLoad(input_texture, vec2<i32>(0, 0), 0);
                    output[0] = first[1] + select(0u, 1u, input_pixel.r > 1.0);
                    output[1] = second[1];
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "publish after both repeat regions".into(),
            shader: publish,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(1, first_state, Access::Read),
                BufferBinding::storage(2, second_state, Access::Read),
                BufferBinding::storage(3, output, Access::Write),
            ],
            buffer_reads: vec![first_state, second_state],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "result",
        OutputResource::Buffer(output),
    )])
    .unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new_outputs(graph, input, outputs, 1))
    else {
        return;
    };

    session
        .submit_outputs(frame(41, descriptor()), vec![0; 4])
        .unwrap_or_else(|error| {
            panic!("GraphSession must execute two ordered runtime repeat regions: {error}")
        });

    for poll in 0..6 {
        assert!(
            session.poll_outputs_completed().unwrap().is_none(),
            "final output must remain unpublished while repeat region {poll} is pending"
        );
    }
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };

    assert_eq!(batch.descriptor.index, 41);
    assert_eq!(batch.outputs.len(), 1);
    let GraphOutputValue::Buffer(values) = batch.outputs.into_iter().next().unwrap().value else {
        panic!("runtime repeat result must be a buffer");
    };
    assert_eq!(
        values.into_u32s().unwrap(),
        [2, 22],
        "the second region must initialize from the converged first-region result"
    );
}

#[test]
fn graph_session_runtime_status_distinguishes_success_continue_and_algorithm_failure() {
    let run_case = |initial_status: u32| {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor()).unwrap();
        graph.add_upload(input, vec![0; 4]).unwrap();
        let state = graph
            .create_buffer(BufferDesc::new(
                8,
                BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            ))
            .unwrap();
        let spare = graph
            .create_buffer(BufferDesc::new(8, BufferUsage::STORAGE))
            .unwrap();
        let output = graph
            .create_buffer(BufferDesc::new(
                8,
                BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            ))
            .unwrap();

        let initialize = ShaderId::new("test.runtime-status.initialize");
        let initialize_source = format!(
            r#"
                @group(0) @binding(0) var<storage, read_write> state: array<u32>;

                @compute @workgroup_size(1)
                fn main() {{
                    state[0] = {initial_status}u;
                    state[1] = 0u;
                }}
            "#
        );
        graph
            .register_wgsl(initialize.clone(), initialize_source)
            .unwrap();
        let initialize_pass = graph
            .add_buffer_compute_pass(fluxen::BufferComputePass {
                label: "initialize runtime status".into(),
                shader: initialize,
                reads: vec![],
                writes: vec![state],
                bindings: vec![BufferBinding::storage(0, state, Access::Write)],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        let repeat = ShaderId::new("test.runtime-status.repeat");
        graph
            .register_wgsl(
                repeat.clone(),
                r#"
                    @group(0) @binding(0) var<storage, read> source: array<u32>;
                    @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                    @compute @workgroup_size(1)
                    fn main() {
                        destination[0] = 0u;
                        destination[1] = source[1] + 1u;
                    }
                "#,
            )
            .unwrap();
        let repeat_pass = graph
            .add_buffer_compute_pass(fluxen::BufferComputePass {
                label: "continue runtime status".into(),
                shader: repeat,
                reads: vec![state],
                writes: vec![spare],
                bindings: vec![
                    BufferBinding::storage(0, state, Access::Read),
                    BufferBinding::storage(1, spare, Access::Write),
                ],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let copy = ShaderId::new("test.runtime-status.copy");
        graph
            .register_wgsl(
                copy.clone(),
                r#"
                    @group(0) @binding(0) var<storage, read> source: array<u32>;
                    @group(0) @binding(1) var<storage, read_write> destination: array<u32>;

                    @compute @workgroup_size(1)
                    fn main() {
                        destination[0] = source[0];
                        destination[1] = source[1];
                    }
                "#,
            )
            .unwrap();
        let copy_pass = graph
            .add_buffer_compute_pass(fluxen::BufferComputePass {
                label: "commit runtime status".into(),
                shader: copy,
                reads: vec![spare],
                writes: vec![state],
                bindings: vec![
                    BufferBinding::storage(0, spare, Access::Read),
                    BufferBinding::storage(1, state, Access::Write),
                ],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        graph
            .register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
                initial_passes: vec![initialize_pass],
                passes: vec![repeat_pass, copy_pass],
                condition_buffer: state,
                condition_offset: 0,
                rounds_per_chunk: 1,
                chunks_per_submission: 1,
                maximum_repeats: 1,
            })
            .unwrap();

        let publish = ShaderId::new("test.runtime-status.publish");
        graph
            .register_wgsl(
                publish.clone(),
                r#"
                    @group(0) @binding(0) var input_texture: texture_2d<f32>;
                    @group(0) @binding(1) var<storage, read> state: array<u32>;
                    @group(0) @binding(2) var<storage, read_write> output: array<u32>;

                    @compute @workgroup_size(1)
                    fn main() {
                        let pixel = textureLoad(input_texture, vec2<i32>(0, 0), 0);
                        output[0] = state[0] + select(0u, 1u, pixel.r > 1.0);
                        output[1] = state[1];
                    }
                "#,
            )
            .unwrap();
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "publish runtime status result".into(),
                shader: publish,
                reads: vec![input],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(1, state, Access::Read),
                    BufferBinding::storage(2, output, Access::Write),
                ],
                buffer_reads: vec![state],
                buffer_writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "result",
            OutputResource::Buffer(output),
        )])
        .unwrap();
        let mut session = session_or_skip(GraphSession::new_outputs(graph, input, outputs, 1))?;
        session
            .submit_outputs(frame(43, descriptor()), vec![0; 4])
            .unwrap();
        let started = std::time::Instant::now();
        loop {
            match session.poll_outputs_completed() {
                Ok(Some(batch)) => {
                    let GraphOutputValue::Buffer(readback) =
                        batch.outputs.into_iter().next().unwrap().value
                    else {
                        panic!("runtime status output must be a buffer");
                    };
                    return Some(Ok(readback.into_u32s().unwrap()));
                }
                Ok(None) => {
                    assert!(
                        started.elapsed() < std::time::Duration::from_secs(30),
                        "runtime status operation exceeded 30 seconds"
                    );
                    std::thread::yield_now();
                }
                Err(error) => return Some(Err(error)),
            }
        }
    };

    let Some(success) = run_case(0) else {
        return;
    };
    assert_eq!(
        success.unwrap(),
        [0, 0],
        "status zero publishes immediately"
    );

    let Some(continued) = run_case(1) else {
        return;
    };
    assert_eq!(
        continued.unwrap(),
        [0, 1],
        "status one repeats once, then publishes the converged result"
    );

    let Some(failed) = run_case(2) else {
        return;
    };
    assert!(
        matches!(
            failed,
            Err(ProcessingSessionError::RuntimeAlgorithmStatus { status: 2 })
        ),
        "status two must return its typed algorithm error without publishing the output"
    );
}

#[test]
fn graph_session_reports_texture_device_limit_as_typed_error() {
    let input_desc = descriptor();
    let oversized_output = TextureDesc::rgba8_2d(
        u32::MAX,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(oversized_output).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let shader = ShaderId::new("test.graph-session.texture-limit");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

                @compute @workgroup_size(1)
                fn main() {
                    textureStore(output_texture, vec2<i32>(0, 0), textureLoad(input_texture, vec2<i32>(0, 0), 0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "write oversized output".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let mut session = match GraphSession::new(graph, input, output, 1) {
        Ok(session) => session,
        Err(error) => panic!("session preflight rejected the logical test graph: {error}"),
    };
    let error = session
        .submit(frame(44, input_desc), vec![0; 4])
        .unwrap_err();
    assert!(
        matches!(
            error,
            ProcessingSessionError::Backend(fluxen::wgpu::WgpuBackendError::TextureTooLarge {
                dimension: fluxen::ResourceDimension::D2,
                ..
            })
        ),
        "oversized texture must fail with the selected device limit, got {error}"
    );
}

fn add_runtime_order_pass(
    graph: &mut RenderGraph,
    label: &str,
    buffer: fluxen::BufferId,
) -> fluxen::PassId {
    graph
        .add_buffer_compute_pass(fluxen::BufferComputePass {
            label: label.into(),
            shader: ShaderId::new(format!("test.runtime-order.{label}")),
            reads: vec![],
            writes: vec![buffer],
            bindings: vec![BufferBinding::storage(0, buffer, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap()
}

fn runtime_order_buffer(graph: &mut RenderGraph) -> fluxen::BufferId {
    graph
        .create_buffer(BufferDesc::new(4, BufferUsage::STORAGE))
        .unwrap()
}

#[test]
fn runtime_repeat_region_rejects_initial_status_pass_after_its_repeat_body() {
    let mut graph = RenderGraph::new();
    let status = runtime_order_buffer(&mut graph);
    let repeat_scratch = runtime_order_buffer(&mut graph);
    let repeat = add_runtime_order_pass(&mut graph, "repeat", repeat_scratch);
    let initial = add_runtime_order_pass(&mut graph, "initial", status);

    assert_eq!(
        graph.register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![initial],
            passes: vec![repeat],
            condition_buffer: status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 1,
        }),
        Err(fluxen::GraphError::InvalidRuntimeRepeatRegion),
        "the region's initial status check must execute before any repeat body"
    );
}

#[test]
fn runtime_repeat_regions_reject_interleaved_later_initial_status_pass() {
    let mut graph = RenderGraph::new();
    let first_status = runtime_order_buffer(&mut graph);
    let second_status = runtime_order_buffer(&mut graph);
    let first_scratch = runtime_order_buffer(&mut graph);
    let second_scratch = runtime_order_buffer(&mut graph);

    let first_initial = add_runtime_order_pass(&mut graph, "first-initial", first_status);
    let second_initial = add_runtime_order_pass(&mut graph, "second-initial", second_status);
    let first_repeat = add_runtime_order_pass(&mut graph, "first-repeat", first_scratch);
    let second_repeat = add_runtime_order_pass(&mut graph, "second-repeat", second_scratch);

    assert_eq!(
        graph.register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![first_initial],
            passes: vec![first_repeat],
            condition_buffer: first_status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 1,
        }),
        Err(fluxen::GraphError::InvalidRuntimeRepeatRegion),
        "a later stage's status pass cannot be interleaved before the first repeat body"
    );
    let _ = (second_initial, second_repeat, second_status);
}

#[test]
fn runtime_repeat_region_registration_rejects_plan_order_reversal() {
    let mut graph = RenderGraph::new();
    let first_status = runtime_order_buffer(&mut graph);
    let first_scratch = runtime_order_buffer(&mut graph);
    let second_status = runtime_order_buffer(&mut graph);
    let second_scratch = runtime_order_buffer(&mut graph);

    let first_initial = add_runtime_order_pass(&mut graph, "ordered-first-initial", first_status);
    let first_repeat = add_runtime_order_pass(&mut graph, "ordered-first-repeat", first_scratch);
    let second_initial =
        add_runtime_order_pass(&mut graph, "ordered-second-initial", second_status);
    let second_repeat = add_runtime_order_pass(&mut graph, "ordered-second-repeat", second_scratch);

    graph
        .register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![second_initial],
            passes: vec![second_repeat],
            condition_buffer: second_status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 1,
        })
        .unwrap();

    assert_eq!(
        graph.register_runtime_repeat_region(fluxen::graph::RuntimeRepeatRegion {
            initial_passes: vec![first_initial],
            passes: vec![first_repeat],
            condition_buffer: first_status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 1,
        }),
        Err(fluxen::GraphError::InvalidRuntimeRepeatRegion),
        "runtime regions must be registered in render-plan order"
    );
}

#[test]
fn graph_session_reads_texture_and_buffer_outputs_in_one_ordered_batch() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let texture_output = graph.create_texture(descriptor()).unwrap();
    let buffer_output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let texture_shader = ShaderId::new("test.multi-output.texture");
    graph
        .register_wgsl(
            texture_shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
                @group(0) @binding(2) var<uniform> parameters: vec4<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "texture output".into(),
            shader: texture_shader,
            reads: vec![input],
            writes: vec![texture_output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let buffer_shader = ShaderId::new("test.multi-output.buffer");
    graph
        .register_wgsl(
            buffer_shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
                    output_values[0] = u32(round(pixel.r * 255.0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader: buffer_shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, buffer_output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![buffer_output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("image", OutputResource::Texture(texture_output)),
        OutputBinding::new("stats", OutputResource::Buffer(buffer_output)),
    ])
    .unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new_outputs_with_known_payload_budget(
        graph,
        input,
        outputs,
        1,
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: u64::MAX,
            max_transfer_staging_bytes: 260,
            max_host_owned_payload_bytes: 16,
            max_idle_backend_pool_payload_bytes: 0,
        },
    )) else {
        return;
    };

    session
        .submit_outputs(frame(7, descriptor()), vec![42, 0, 0, 255])
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };

    assert_eq!(batch.descriptor.index, 7);
    assert_eq!(
        batch
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["image", "stats"]
    );
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &vec![42, 0, 0, 255]
    ));
    assert!(matches!(
        &batch.outputs[1].value,
        GraphOutputValue::Buffer(readback) if readback.as_bytes() == [42, 0, 0, 0]
    ));
    assert_eq!(batch.report.submissions, fluxen::ReportValue::Available(1));
}

fn multi_output_budget_graph() -> (RenderGraph, fluxen::TextureId, GraphOutputs) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let texture_output = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let buffer_output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "write budgeted texture and buffer outputs".into(),
            shader: ShaderId::new("test.multi-output-budget.outputs"),
            reads: vec![input],
            writes: vec![texture_output],
            buffer_bindings: vec![BufferBinding::storage(2, buffer_output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![buffer_output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("image", OutputResource::Texture(texture_output)),
        OutputBinding::new("stats", OutputResource::Buffer(buffer_output)),
    ])
    .unwrap();
    (graph, input, outputs)
}

#[test]
fn multi_output_known_payload_budget_sums_texture_and_buffer_ranges() {
    let (graph, input, outputs) = multi_output_budget_graph();
    let Some(session) = session_or_skip(GraphSession::new_outputs(graph, input, outputs, 1)) else {
        return;
    };
    let result = session.with_known_payload_budget(KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: 259,
        max_host_owned_payload_bytes: 12,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("the padded texture and 4-byte buffer range need 260 staging bytes"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::TransferStaging,
            current_bytes: 0,
            requested_bytes: 260,
            maximum_bytes: 259,
        }
    ));

    let (graph, input, outputs) = multi_output_budget_graph();
    let session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => panic!("second multi-output budget setup failed: {error}"),
    };
    let result = session.with_known_payload_budget(KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: 260,
        max_host_owned_payload_bytes: 11,
        max_idle_backend_pool_payload_bytes: 0,
    });
    let error = match result {
        Ok(_) => panic!("one 4-byte upload plus both 4-byte outputs need 12 host bytes"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            current_bytes: 4,
            requested_bytes: 8,
            maximum_bytes: 11,
        }
    ));
}

#[test]
fn multi_output_budget_preflight_rejects_before_session_creation() {
    let (graph, input, outputs) = multi_output_budget_graph();
    let result = GraphSession::preflight_outputs_with_known_payload_budget(
        graph,
        input,
        outputs,
        1,
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: u64::MAX,
            max_transfer_staging_bytes: 259,
            max_host_owned_payload_bytes: 12,
            max_idle_backend_pool_payload_bytes: 0,
        },
    );
    let error = match result {
        Ok(()) => panic!("the selected texture and buffer outputs need 260 staging bytes"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::TransferStaging,
            current_bytes: 0,
            requested_bytes: 260,
            maximum_bytes: 259,
        }
    ));
}

#[test]
fn graph_session_rejects_temporal_history_during_preflight() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history.read".into(),
            shader: ShaderId::new("test.history"),
            reads: vec![history],
            writes: vec![input],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let error = GraphSession::preflight(graph, input, input).unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: fluxen::SessionCapability::TemporalHistory
        }
    ));
}

fn temporal_graph() -> (RenderGraph, fluxen::TextureId, fluxen::TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph.import_history_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "temporal.copy".into(),
            shader: ShaderId::new("test.temporal.copy"),
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    (graph, input, output)
}

#[test]
fn graph_session_temporal_preflight_accepts_the_bounded_contract() {
    let (graph, input, output) = temporal_graph();

    let selected = GraphSession::preflight_temporal(
        graph,
        input,
        output,
        1,
        TemporalRequirements::new(1, 0, 0, fluxen::DiscontinuityPolicy::ResetHistory),
    )
    .unwrap();

    assert_eq!(selected.texture, output);
}

#[test]
fn graph_session_temporal_preflight_rejects_unsafe_requirements() {
    let (graph, input, output) = temporal_graph();
    let error = GraphSession::preflight_temporal(
        graph,
        input,
        output,
        2,
        TemporalRequirements::new(2, 0, 0, fluxen::DiscontinuityPolicy::ResetHistory),
    )
    .unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::TemporalConfiguration {
            reason: fluxen::TemporalConfigurationError::CapacityMustBeOne
        }
    ));
}

#[test]
fn temporal_known_payload_budget_rejects_before_backend_creation() {
    let (graph, input, output) = temporal_graph();
    let requirements =
        TemporalRequirements::new(1, 0, 0, fluxen::DiscontinuityPolicy::ResetHistory);
    let result = GraphSession::new_temporal_with_known_payload_budget(
        graph,
        input,
        output,
        fluxen::graph::TemporalSessionOptions {
            capacity: 1,
            frame_duration: Some(1.0),
            timestamp_tolerance: 0.001,
            requirements,
        },
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: 27,
            max_transfer_staging_bytes: 256,
            max_host_owned_payload_bytes: 8,
            max_idle_backend_pool_payload_bytes: 0,
        },
    );
    let error = match result {
        Ok(_) => panic!("the 28-byte temporal GPU reservation exceeds the configured limit"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::ActiveGpu,
            current_bytes: 0,
            requested_bytes: 28,
            maximum_bytes: 27,
        }
    ));
}

#[test]
fn temporal_known_payload_budget_checks_staging_and_host_categories() {
    let requirements =
        TemporalRequirements::new(1, 0, 0, fluxen::DiscontinuityPolicy::ResetHistory);
    let cases = [
        (
            KnownPayloadBudget {
                max_active_gpu_payload_bytes: 28,
                max_transfer_staging_bytes: 255,
                max_host_owned_payload_bytes: 8,
                max_idle_backend_pool_payload_bytes: 0,
            },
            KnownPayloadBudgetCategory::TransferStaging,
            0,
            256,
            255,
        ),
        (
            KnownPayloadBudget {
                max_active_gpu_payload_bytes: 28,
                max_transfer_staging_bytes: 256,
                max_host_owned_payload_bytes: 7,
                max_idle_backend_pool_payload_bytes: 0,
            },
            KnownPayloadBudgetCategory::HostOwned,
            4,
            4,
            7,
        ),
    ];

    for (budget, category, current_bytes, requested_bytes, maximum_bytes) in cases {
        let (graph, input, output) = temporal_graph();
        let result = GraphSession::new_temporal_with_known_payload_budget(
            graph,
            input,
            output,
            fluxen::graph::TemporalSessionOptions {
                capacity: 1,
                frame_duration: Some(1.0),
                timestamp_tolerance: 0.001,
                requirements,
            },
            budget,
        );
        let error = match result {
            Ok(_) => panic!("the temporal {category:?} reservation must exceed its limit"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: actual_category,
                current_bytes: actual_current,
                requested_bytes: actual_requested,
                maximum_bytes: actual_maximum,
            } if actual_category == category
                && actual_current == current_bytes
                && actual_requested == requested_bytes
                && actual_maximum == maximum_bytes
        ));
    }
}

#[test]
fn graph_session_temporal_runtime_seeds_blends_and_resets_history() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph.import_history_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let shader = ShaderId::new("test.temporal.blend");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<f32>;
@group(0) @binding(3) var history_image: texture_2d<f32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = textureLoad(input_image, vec2<i32>(id.xy), 0);
    let previous = textureLoad(history_image, vec2<i32>(id.xy), 0);
    textureStore(output_image, vec2<i32>(id.xy), (current + previous) * 0.5);
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "temporal.blend".into(),
            shader,
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();

    let requirements =
        TemporalRequirements::new(1, 0, 0, fluxen::DiscontinuityPolicy::ResetHistory);
    let Some(mut session) = session_or_skip(GraphSession::new_temporal_with_known_payload_budget(
        graph,
        input,
        output,
        fluxen::graph::TemporalSessionOptions {
            capacity: 1,
            frame_duration: Some(1.0),
            timestamp_tolerance: 0.001,
            requirements,
        },
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: 76,
            max_transfer_staging_bytes: 256,
            max_host_owned_payload_bytes: 12,
            max_idle_backend_pool_payload_bytes: 0,
        },
    )) else {
        return;
    };
    let estimate = session
        .known_payload_estimate()
        .expect("the bounded temporal session has a known graph and one history slot");
    assert_eq!(estimate.in_flight_plan_bytes, 24);
    assert_eq!(estimate.temporal_history_bytes, 4);
    assert_eq!(estimate.retained_upload_capacity_bytes, 4);
    assert_eq!(estimate.total_bytes, 32);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let first = session
        .process(frame(0, descriptor()), red.to_vec())
        .unwrap();
    assert_eq!(first.pixels, red);
    assert_eq!(
        first.temporal,
        Some(fluxen::TemporalFrameReport {
            action: fluxen::TemporalFrameAction::Start,
            generation: 0,
        })
    );

    let second = session
        .process(frame(1, descriptor()), blue.to_vec())
        .unwrap();
    assert_eq!(second.pixels, [128, 0, 128, 255]);
    assert_eq!(
        second.temporal.map(|report| report.action),
        Some(fluxen::TemporalFrameAction::Continue)
    );

    let reset = session
        .process(frame(3, descriptor()), blue.to_vec())
        .unwrap();
    assert_eq!(reset.pixels, blue);
    assert_eq!(
        reset.temporal,
        Some(fluxen::TemporalFrameReport {
            action: fluxen::TemporalFrameAction::ResetHistory,
            generation: 1,
        })
    );
}

fn graph_with_detached_tensor(label: &str) -> (RenderGraph, fluxen::TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let tensor_descriptor = tensor_descriptor();
    let tensor = graph
        .import_tensor(fluxen::TensorResource::new(
            "tensor",
            tensor_descriptor.clone(),
        ))
        .unwrap();

    match label {
        "tensor" => {}
        "conversion" => graph
            .add_tensor_conversion_pass(fluxen::TensorConversionPass {
                label: "image-to-tensor".into(),
                kind: fluxen::TensorConversionKind::ImageToTensor,
                texture: input,
                tensor,
                placement: fluxen::TensorConversionPlacement::HostStaging {
                    readback_copies: 1,
                    upload_copies: 0,
                },
            })
            .unwrap(),
        "external" => {
            let output_tensor = graph
                .import_tensor(fluxen::TensorResource::new(
                    "output",
                    tensor_descriptor.clone(),
                ))
                .unwrap();
            graph
                .add_external_inference_pass(fluxen::ExternalInferencePass {
                    label: "external".into(),
                    operation: "test".into(),
                    identity: fluxen::ExternalOperationIdentity {
                        model_hash: [1; 32],
                        signature_hash: [2; 32],
                        runtime_abi: "test".into(),
                    },
                    inputs: vec![fluxen::ExternalTensorBinding {
                        name: "input".into(),
                        tensor,
                        descriptor: tensor_descriptor.clone(),
                    }],
                    outputs: vec![fluxen::ExternalTensorBinding {
                        name: "output".into(),
                        tensor: output_tensor,
                        descriptor: tensor_descriptor,
                    }],
                    provider: fluxen::ProviderPolicy::Auto,
                    placement: fluxen::InferencePlacement::HostStaging,
                })
                .unwrap();
        }
        _ => unreachable!(),
    }

    (graph, input)
}

#[test]
fn graph_session_reports_each_unsupported_execution_boundary() {
    let cases = [
        ("tensor", fluxen::SessionCapability::Tensors),
        ("conversion", fluxen::SessionCapability::TensorConversions),
        ("external", fluxen::SessionCapability::ExternalExecution),
    ];

    for (label, expected) in cases {
        let (graph, input) = graph_with_detached_tensor(label);
        let error = GraphSession::preflight_with_plan_payload_budget(graph, input, input, u64::MAX)
            .unwrap_err();
        assert!(
            matches!(
                error,
                ProcessingSessionError::UnsupportedCapability { capability } if capability == expected
            ),
            "{label} capability was not reported: {error}"
        );
    }
}

#[test]
fn single_texture_preflight_reports_only_retained_tensor_capabilities() {
    for label in ["tensor", "conversion", "external"] {
        let (graph, input) = graph_with_detached_tensor(label);
        let preflight = GraphSession::preflight(graph, input, input).unwrap_err();
        let (graph, input) = graph_with_detached_tensor(label);
        let construction = GraphSession::new(graph, input, input, 1)
            .err()
            .expect("retained tensor must prevent construction");
        for error in [preflight, construction] {
            assert!(
                matches!(
                    error,
                    ProcessingSessionError::UnsupportedCapability {
                        capability: fluxen::SessionCapability::Tensors,
                    }
                ),
                "{label}: {error:?}"
            );
        }
    }
}

#[test]
fn graph_session_rejects_tensor_to_image_conversion_during_preflight() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let tensor_descriptor = tensor_descriptor();
    let tensor = graph
        .import_tensor(fluxen::TensorResource::new("tensor", tensor_descriptor))
        .unwrap();
    let output = graph
        .attach(fluxen::TensorToImageNode::new(tensor, descriptor()))
        .unwrap();

    let error = GraphSession::preflight(graph, input, output).unwrap_err();
    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: fluxen::SessionCapability::TensorConversions
        }
    ));
}

#[test]
fn graph_rejects_multi_output_pass_with_typed_arity_error() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let first = graph.create_texture(descriptor()).unwrap();
    let second = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let error = graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "multi-output".into(),
            shader: ShaderId::new("test.multi-output"),
            reads: vec![input],
            writes: vec![first, second],
            buffer_bindings: vec![],
            buffer_reads: vec![],
            buffer_writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .expect_err("the current single-output texture ABI must reject this plan");
    assert!(matches!(
        error,
        GraphError::MixedTextureArity { label } if label == "multi-output"
    ));
}

#[test]
fn graph_session_publishes_selected_output_descriptor_and_readback_bytes() {
    let input_desc = descriptor();
    let output_desc = TextureDesc {
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ..input_desc
    };
    let shader = r#"
        @group(0) @binding(0) var input_texture: texture_2d<f32>;
        @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
        }
    "#;
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .register_wgsl(ShaderId::new("test.selected-output"), shader)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "selected-output".into(),
            shader: ShaderId::new("test.selected-output"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    let input_frame = frame(7, input_desc);
    let pixels = vec![17, 29, 43, 255];
    let result = session.process(input_frame, pixels.clone()).unwrap();

    assert_eq!(result.descriptor.image, output_desc);
    assert_eq!(result.pixels, pixels);
}

#[test]
fn graph_session_unified_output_readback_preserves_output_descriptor_usage() {
    let input_desc = descriptor();
    let output_desc = TextureDesc {
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ..input_desc
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .register_wgsl(
            ShaderId::new("test.unified-output-descriptor"),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "unified output descriptor".into(),
            shader: ShaderId::new("test.unified-output-descriptor"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "output",
        OutputResource::Texture(output),
    )])
    .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new_outputs(graph, input, outputs, 1))
    else {
        return;
    };
    assert_eq!(session.output_descriptor(), output_desc);

    session
        .submit_outputs(frame(11, input_desc), vec![17, 29, 43, 255])
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };

    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { descriptor, .. } if *descriptor == output_desc
    ));
}

#[test]
fn graph_session_preserves_submit_poll_order() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 2)) else {
        return;
    };
    let image = descriptor();
    session.submit(frame(1, image), vec![1, 2, 3, 4]).unwrap();
    session.submit(frame(2, image), vec![5, 6, 7, 8]).unwrap();

    let first = loop {
        if let Some(frame) = session.poll_completed().unwrap() {
            break frame;
        }
        std::thread::yield_now();
    };
    let second = loop {
        if let Some(frame) = session.poll_completed().unwrap() {
            break frame;
        }
        std::thread::yield_now();
    };

    assert_eq!(first.descriptor.index, 1);
    assert_eq!(second.descriptor.index, 2);
    assert_eq!(first.pixels, vec![1, 2, 3, 4]);
    assert_eq!(second.pixels, vec![5, 6, 7, 8]);
}

#[test]
fn graph_session_enforces_idle_pool_budget_on_completed_frames() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    session.set_idle_pool_budget_bytes(Some(0)).unwrap();
    session
        .submit(frame(1, descriptor()), vec![8, 16, 24, 255])
        .unwrap();
    let completed = loop {
        if let Some(completed) = session.poll_completed().unwrap() {
            break completed;
        }
        std::thread::yield_now();
    };

    assert_eq!(completed.pixels, vec![8, 16, 24, 255]);
    assert_eq!(session.known_idle_pool_payload_bytes(), 0);
}

#[test]
fn graph_session_stream_forwards_results_incrementally_in_order() {
    let mut graph = RenderGraph::new();
    let stream_descriptor =
        TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::SAMPLED);
    let input = graph.import_texture(stream_descriptor).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 2)) else {
        return;
    };
    let frames = (1..=3).map(|index| {
        fluxen::Frame::new(
            fluxen::ImageBuffer::rgba8(
                1,
                1,
                vec![index as u8; 4],
                frame(index, stream_descriptor).color,
            )
            .unwrap(),
            index,
            fluxen::Timestamp(index as f64),
        )
        .unwrap()
    });
    let mut indices = Vec::new();
    session
        .process_stream(frames, |frame| {
            indices.push(frame.index);
            Ok(())
        })
        .unwrap();

    assert_eq!(indices, vec![1, 2, 3]);
}
