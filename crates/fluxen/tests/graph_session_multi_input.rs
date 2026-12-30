#![cfg(feature = "wgpu")]

use fluxen::algorithms::{ChannelShuffle, Exposure, RgbaChannel, ShuffleSource, exposure_rgba8};
use fluxen::graph::{
    ExposureNode, GraphInputs, GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue,
    GraphSessionInput, InputBinding, InputResource, KnownPayloadBudget, KnownPayloadBudgetCategory,
    OutputBinding, OutputResource, ReportValue, ShuffleNode,
};
use fluxen::{
    ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, ProcessingSessionError,
    RenderGraph, SessionCapability, TextureDesc, TextureUsage, Timestamp,
};

fn desc(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn frame(width: u32, height: u32, color: ColorMetadata, index: u64) -> FrameDesc {
    FrameDesc {
        image: desc(width, height),
        color,
        timestamp: Timestamp(index as f64 / 24.0),
        index,
    }
}

fn color(color_space: ColorSpace) -> ColorMetadata {
    ColorMetadata {
        color_space,
        alpha_mode: fluxen::AlphaMode::Straight,
    }
}

fn graph_with_two_dynamic_inputs(
    width: u32,
    height: u32,
) -> (RenderGraph, GraphInputs, fluxen::TextureId) {
    let mut graph = RenderGraph::new();
    let primary = graph.import_texture(desc(width, height)).unwrap();
    let secondary = graph.import_texture(desc(width, height)).unwrap();
    let output = graph
        .attach(
            fluxen::graph::ShuffleNode::new(
                primary,
                ChannelShuffle::identity()
                    .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
                    .with_green(ShuffleSource::Primary(RgbaChannel::Green))
                    .with_blue(ShuffleSource::Primary(RgbaChannel::Red))
                    .with_alpha(ShuffleSource::Primary(RgbaChannel::Alpha)),
            )
            .with_secondary(secondary),
        )
        .unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary)),
        InputBinding::new("secondary", InputResource::Texture(secondary)),
    ])
    .unwrap();
    (graph, inputs, output)
}

fn pixels(width: u32, height: u32, seed: u8) -> Vec<u8> {
    (0..width * height)
        .flat_map(|pixel| {
            let value = seed.wrapping_add(pixel as u8);
            [value, value.wrapping_add(17), value.wrapping_add(59), 255]
        })
        .collect()
}

fn binding<'a>(name: &'a str, pixels: &'a [u8]) -> GraphSessionInput<'a> {
    GraphSessionInput { name, pixels }
}

fn expected(primary: &[u8], secondary: &[u8]) -> Vec<u8> {
    primary
        .as_chunks::<4>()
        .0
        .iter()
        .zip(secondary.as_chunks::<4>().0.iter())
        .flat_map(|(p, s)| [s[2], p[1], p[0], p[3]])
        .collect()
}

fn create_session(
    graph: RenderGraph,
    inputs: GraphInputs,
    output: fluxen::TextureId,
    capacity: usize,
) -> Result<GraphSession, ProcessingSessionError> {
    let outputs = fluxen::GraphOutputs::try_new(vec![OutputBinding::new(
        "shuffled",
        OutputResource::Texture(output),
    )])
    .unwrap();
    GraphSession::new_with_inputs(graph, inputs, "primary", outputs, capacity)
}

fn submit(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    primary: Vec<u8>,
    secondary: Vec<u8>,
) -> Result<(), ProcessingSessionError> {
    session.submit_inputs(
        descriptor,
        &[
            binding("primary", &primary),
            binding("secondary", &secondary),
        ],
    )
}

fn submit_primary(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    primary: Vec<u8>,
) -> Result<(), ProcessingSessionError> {
    session.submit_inputs(descriptor, &[binding("primary", &primary)])
}

fn next_batch(session: &mut GraphSession) -> fluxen::GraphOutputBatch {
    loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            return batch;
        }
        std::thread::yield_now();
    }
}

fn session_or_skip<T>(result: Result<T, ProcessingSessionError>, test: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(ProcessingSessionError::Backend(
            error @ fluxen::wgpu::WgpuBackendError::Context(_),
        )) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP {test}: no wgpu adapter: {error}");
            None
        }
        Err(error) => panic!("{test} setup failed: {error}"),
    }
}

#[test]
fn known_payload_budget_rejection_keeps_named_uploads_and_pool_unchanged() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(1, 1);
    let Some(session) = session_or_skip(
        create_session(graph, inputs, output, 1),
        "named upload admission",
    ) else {
        return;
    };
    let budget = KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: u64::MAX,
        max_host_owned_payload_bytes: 15,
        max_idle_backend_pool_payload_bytes: 0,
    };
    let mut session = session.with_known_payload_budget(budget).unwrap();
    let before = session.known_payload_estimate().unwrap();
    let descriptor = frame(1, 1, color(ColorSpace::Linear), 1);
    let primary = [1, 2, 3, 4];
    let secondary = [5, 6, 7, 8];
    let inputs = [
        binding("primary", &primary),
        binding("secondary", &secondary),
    ];
    let error = session.submit_inputs(descriptor, &inputs).unwrap_err();
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 15,
            ..
        }
    ));
    assert_eq!(session.pending_len(), 0);
    assert_eq!(session.known_payload_estimate().unwrap(), before);
    assert_eq!(
        before.retained_upload_capacity_bytes, 8,
        "one upload per input"
    );

    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_host_owned_payload_bytes: 16,
            ..budget
        })
        .unwrap();
    session.submit_inputs(descriptor, &inputs).unwrap();
    let batch = next_batch(&mut session);
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &expected(&primary, &secondary)
    ));
    assert_eq!(
        session
            .known_payload_estimate()
            .unwrap()
            .retained_upload_capacity_bytes,
        12,
        "two uploads and one pooled input"
    );
}

#[test]
fn rejected_named_batch_restores_only_the_previously_pooled_input() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(1, 1);
    let Some(mut session) = session_or_skip(
        create_session(graph, inputs, output, 2),
        "partially pooled named uploads",
    ) else {
        return;
    };
    let descriptor = frame(1, 1, color(ColorSpace::Linear), 1);
    let inputs = [
        binding("primary", &[1, 2, 3, 4]),
        binding("secondary", &[5, 6, 7, 8]),
    ];
    session.submit_inputs(descriptor, &inputs).unwrap();
    drop(next_batch(&mut session));
    drop(session.acquire_input_buffer(4));
    let budget = KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: u64::MAX,
        max_host_owned_payload_bytes: 23,
        max_idle_backend_pool_payload_bytes: 0,
    };
    let mut session = session.with_known_payload_budget(budget).unwrap();
    let before = session.known_payload_estimate().unwrap();
    assert_eq!(before.retained_upload_capacity_bytes, 12);
    let next = frame(1, 1, color(ColorSpace::Linear), 2);
    assert!(matches!(
        session.submit_inputs(next, &inputs),
        Err(ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 23,
            ..
        })
    ));
    assert_eq!(session.known_payload_estimate().unwrap(), before);
    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_host_owned_payload_bytes: 24,
            ..budget
        })
        .unwrap();
    session.submit_inputs(next, &inputs).unwrap();
    let batch = next_batch(&mut session);
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[7, 2, 1, 4]
    ));
}

#[test]
fn named_two_input_shuffle_matches_cpu_oracle_and_preserves_primary_metadata() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(17, 9);
    let Some(mut session) = session_or_skip(
        create_session(graph, inputs, output, 1),
        "two-input Shuffle",
    ) else {
        return;
    };
    let primary = pixels(17, 9, 3);
    let secondary = pixels(17, 9, 101);
    let primary_color = color(ColorSpace::Linear);
    submit(
        &mut session,
        frame(17, 9, primary_color, 7),
        primary.clone(),
        secondary.clone(),
    )
    .unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor.index, 7);
    assert_eq!(batch.descriptor.timestamp, Timestamp(7.0 / 24.0));
    assert_eq!(batch.descriptor.color, primary_color);
    assert_eq!(batch.outputs.len(), 1);
    assert_eq!(batch.outputs[0].name, "shuffled");
    assert!(
        matches!(&batch.outputs[0].value, GraphOutputValue::Texture { pixels, .. }
        if pixels == &expected(&primary, &secondary))
    );
}

#[test]
fn synchronized_multi_input_submission_applies_its_own_parameter_snapshot() {
    let descriptor = desc(1, 1);
    let mut graph = RenderGraph::new();
    let primary = graph.import_texture(descriptor).unwrap();
    let secondary = graph.import_texture(descriptor).unwrap();
    let exposed = graph
        .attach(ExposureNode::with_animatable_stops(
            primary,
            Exposure::new(0.0).unwrap(),
        ))
        .unwrap();
    let output = graph
        .attach(
            fluxen::graph::ShuffleNode::new(
                exposed,
                ChannelShuffle::identity()
                    .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
                    .with_green(ShuffleSource::Primary(RgbaChannel::Green))
                    .with_blue(ShuffleSource::Primary(RgbaChannel::Red))
                    .with_alpha(ShuffleSource::Primary(RgbaChannel::Alpha)),
            )
            .with_secondary(secondary),
        )
        .unwrap();
    let parameter = graph
        .parameters_for_output(output)
        .into_iter()
        .find(|slot| slot.name == "exposure.stops")
        .expect("Exposure declares a stops slot")
        .id;
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary)),
        InputBinding::new("secondary", InputResource::Texture(secondary)),
    ])
    .unwrap();
    let mut session = create_session(graph, inputs, output, 1).unwrap();
    let primary_pixels = vec![20, 40, 60, 77];
    let secondary_pixels = vec![10, 50, 90, 101];
    let snapshot = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
        parameter,
        GraphParameterValue::F32(1.0),
    )])
    .unwrap();
    let named_inputs = [
        binding("primary", &primary_pixels),
        binding("secondary", &secondary_pixels),
    ];
    session
        .submit_inputs_with_parameters(
            frame(1, 1, color(ColorSpace::Linear), 12),
            &named_inputs,
            snapshot,
        )
        .unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor.index, 12);
    assert_eq!(batch.descriptor.timestamp, Timestamp(12.0 / 24.0));
    let exposed_primary =
        exposure_rgba8(&primary_pixels, 1, 1, Exposure::new(1.0).unwrap()).unwrap();
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. }
            if pixels == &expected(&exposed_primary, &secondary_pixels)
    ));
}

#[test]
fn named_two_input_shuffle_handles_one_pixel_exactly() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(1, 1);
    let Some(mut session) =
        session_or_skip(create_session(graph, inputs, output, 1), "1x1 Shuffle")
    else {
        return;
    };
    let primary = [31, 47, 83, 19];
    let secondary = [101, 137, 173, 211];
    submit(
        &mut session,
        frame(1, 1, color(ColorSpace::Linear), 0),
        primary.to_vec(),
        secondary.to_vec(),
    )
    .unwrap();
    let batch = next_batch(&mut session);
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &[173, 47, 31, 19]
    ));
}

#[test]
fn named_inputs_reject_incomplete_duplicate_extra_and_out_of_order_batches_without_mutation() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(1, 1);
    let Some(mut session) =
        session_or_skip(create_session(graph, inputs, output, 2), "input validation")
    else {
        return;
    };
    let descriptor = frame(1, 1, color(ColorSpace::Linear), 1);
    let wrong_descriptor = frame(2, 1, color(ColorSpace::Linear), 1);
    let p = vec![1, 2, 3, 4];
    let s = vec![5, 6, 7, 8];

    let short = [5, 6, 7];
    let cases = [
        vec![binding("primary", &p)],
        vec![binding("primary", &p), binding("primary", &s)],
        vec![
            binding("primary", &p),
            binding("secondary", &s),
            binding("extra", &p),
        ],
        vec![binding("secondary", &s), binding("primary", &p)],
        vec![binding("primary", &p), binding("secondary", &short)],
    ];
    for (index, inputs) in cases.into_iter().enumerate() {
        assert!(
            session.submit_inputs(descriptor, &inputs).is_err(),
            "invalid case {index} must fail"
        );
        assert_eq!(
            session.pending_len(),
            0,
            "invalid case {index} must not mutate queue state"
        );
    }
    assert!(
        session
            .submit_inputs(
                wrong_descriptor,
                &[binding("primary", &p), binding("secondary", &s)],
            )
            .is_err(),
        "frame extent must match every bound graph input"
    );
    assert_eq!(session.pending_len(), 0);

    submit(&mut session, descriptor, p.clone(), s.clone())
        .expect("valid retry after rejected batches");
    assert!(
        matches!(&next_batch(&mut session).outputs[0].value, GraphOutputValue::Texture { pixels, .. }
        if pixels == &expected(&p, &s))
    );
}

#[test]
fn named_inputs_validate_pruned_auxiliary_without_uploading_it() {
    let (width, height) = (17, 9);
    let texture_desc = desc(width, height);
    let mut graph = RenderGraph::new();
    let primary = graph.import_texture(texture_desc).unwrap();
    let auxiliary = graph.import_texture(texture_desc).unwrap();
    let selected = graph
        .attach(ShuffleNode::new(
            primary,
            ChannelShuffle::identity()
                .with_red(ShuffleSource::Primary(RgbaChannel::Blue))
                .with_blue(ShuffleSource::Primary(RgbaChannel::Red)),
        ))
        .unwrap();
    graph
        .attach(ExposureNode::new(auxiliary, Exposure::new(1.0).unwrap()))
        .expect("attach a separate unselected auxiliary branch");
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary)),
        InputBinding::new("auxiliary", InputResource::Texture(auxiliary)),
    ])
    .unwrap();
    let Some(session) = session_or_skip(
        create_session(graph, inputs, selected, 2),
        "selected branch with a declared unused input",
    ) else {
        return;
    };
    let mut session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_active_gpu_payload_bytes: 1 << 20,
            max_transfer_staging_bytes: 1 << 20,
            max_host_owned_payload_bytes: 1 << 20,
            max_idle_backend_pool_payload_bytes: 1 << 20,
        })
        .expect("enable named-input budget checks with two recycle slots");

    let descriptor = frame(width, height, color(ColorSpace::Linear), 7);
    let primary_pixels = pixels(width, height, 9);
    let auxiliary_pixels = pixels(width, height, 111);
    let primary = binding("primary", &primary_pixels);
    let wrong_name = binding("other", &auxiliary_pixels);
    assert!(matches!(
        session.submit_inputs(descriptor, &[primary, wrong_name]),
        Err(ProcessingSessionError::NamedInputMismatch {
            index: 1,
            expected: Some(expected),
            actual: Some(actual),
        }) if expected == "auxiliary" && actual == "other"
    ));
    assert!(matches!(
        session.submit_inputs(descriptor, &[primary]),
        Err(ProcessingSessionError::NamedInputMismatch {
            index: 1,
            expected: Some(expected),
            actual: None,
        }) if expected == "auxiliary"
    ));
    let short_payload = &auxiliary_pixels[..auxiliary_pixels.len() - 1];
    let short = binding("auxiliary", short_payload);
    assert!(matches!(
        session.submit_inputs(descriptor, &[primary, short]),
        Err(ProcessingSessionError::InputLength { expected, actual })
            if expected == auxiliary_pixels.len() && actual == short_payload.len()
    ));
    assert_eq!(
        session.pending_len(),
        0,
        "invalid batches must not queue work"
    );

    session
        .submit_inputs(
            descriptor,
            &[primary, binding("auxiliary", &auxiliary_pixels)],
        )
        .expect("a valid declared auxiliary payload need not have a live upload");
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor, descriptor);
    let [output] = batch.outputs.as_slice() else {
        panic!("there must be exactly one selected output");
    };
    assert_eq!(output.resource, OutputResource::Texture(selected));
    let expected: Vec<u8> = primary_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|[red, green, blue, alpha]| [*blue, *green, *red, *alpha])
        .collect();
    assert!(matches!(
        &output.value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &expected
    ));
    assert_eq!(
        batch.report.host_input_bytes,
        ReportValue::Available(primary_pixels.len() as u64),
        "host upload must account only for the live primary input"
    );
}

#[test]
fn capacity_two_submissions_complete_fifo_with_per_submission_frame_metadata() {
    let (graph, inputs, output) = graph_with_two_dynamic_inputs(1, 1);
    let Some(mut session) =
        session_or_skip(create_session(graph, inputs, output, 2), "FIFO multi-input")
    else {
        return;
    };
    let p1 = vec![1, 2, 3, 4];
    let s1 = vec![5, 6, 7, 8];
    let p2 = vec![11, 12, 13, 14];
    let s2 = vec![15, 16, 17, 18];
    submit(
        &mut session,
        frame(1, 1, color(ColorSpace::Linear), 10),
        p1.clone(),
        s1.clone(),
    )
    .unwrap();
    submit(
        &mut session,
        frame(1, 1, color(ColorSpace::Linear), 11),
        p2.clone(),
        s2.clone(),
    )
    .unwrap();
    assert_eq!(session.pending_len(), 2);
    let first = next_batch(&mut session);
    let second = next_batch(&mut session);
    assert_eq!(first.descriptor.index, 10);
    assert_eq!(second.descriptor.index, 11);
    assert_eq!(
        first.report.host_input_bytes,
        ReportValue::Available(8),
        "the first queued frame reports both live four-byte inputs"
    );
    assert_eq!(
        second.report.host_input_bytes,
        ReportValue::Available(8),
        "the second queued frame reports both live four-byte inputs"
    );
    assert!(
        matches!(&first.outputs[0].value, GraphOutputValue::Texture { pixels, .. } if pixels == &expected(&p1, &s1))
    );
    assert!(
        matches!(&second.outputs[0].value, GraphOutputValue::Texture { pixels, .. } if pixels == &expected(&p2, &s2))
    );
}

#[test]
fn dynamic_input_replaces_existing_graph_upload_before_submit() {
    let mut graph = RenderGraph::new();
    let primary = graph.import_texture(desc(1, 1)).unwrap();
    let secondary = graph.import_texture(desc(1, 1)).unwrap();
    graph.add_upload(primary, vec![240, 241, 242, 243]).unwrap();
    let output = graph
        .attach(
            fluxen::graph::ShuffleNode::new(
                primary,
                ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Blue)),
            )
            .with_secondary(secondary),
        )
        .unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary)),
        InputBinding::new("secondary", InputResource::Texture(secondary)),
    ])
    .unwrap();
    let Some(mut session) = session_or_skip(
        create_session(graph, inputs, output, 1),
        "dynamic input with an existing graph upload",
    ) else {
        return;
    };
    let primary_pixels = vec![17, 29, 43, 61];
    let secondary_pixels = vec![71, 83, 97, 109];
    submit(
        &mut session,
        frame(1, 1, color(ColorSpace::Linear), 4),
        primary_pixels.clone(),
        secondary_pixels.clone(),
    )
    .unwrap();
    let batch = next_batch(&mut session);
    let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
        panic!("dynamic input graph returned a non-texture output");
    };
    assert_eq!(
        pixels,
        &[
            secondary_pixels[2],
            primary_pixels[1],
            primary_pixels[2],
            primary_pixels[3],
        ],
        "GraphSession must replace an existing graph upload for a named dynamic input"
    );
}

#[test]
fn multi_input_session_rejects_two_names_for_the_same_dynamic_texture() {
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(desc(1, 1)).unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("first", InputResource::Texture(texture)),
        InputBinding::new("second", InputResource::Texture(texture)),
    ])
    .unwrap();
    let result = create_session(graph, inputs, texture, 1);
    assert!(matches!(
        result,
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::AliasedDynamicInputs
        })
    ));
}

#[test]
fn multi_input_session_rejects_multiple_static_uploads_for_one_dynamic_texture() {
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(desc(1, 1)).unwrap();
    graph.add_upload(texture, vec![1, 2, 3, 4]).unwrap();
    graph.add_upload(texture, vec![5, 6, 7, 8]).unwrap();
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "primary",
        InputResource::Texture(texture),
    )])
    .unwrap();
    let result = create_session(graph, inputs, texture, 1);
    assert!(matches!(
        result,
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::MultipleDynamicInputUploads
        })
    ));
}

#[test]
fn static_secondary_upload_is_not_a_session_binding() {
    let mut graph = RenderGraph::new();
    let primary_desc = desc(1, 1);
    let primary = graph.import_texture(primary_desc).unwrap();
    let secondary = graph.import_texture(desc(1, 1)).unwrap();
    let static_secondary = vec![9, 18, 77, 255];
    graph
        .add_upload(secondary, static_secondary.clone())
        .unwrap();
    let output = graph
        .attach(
            fluxen::graph::ShuffleNode::new(
                primary,
                ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Blue)),
            )
            .with_secondary(secondary),
        )
        .unwrap();
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "primary",
        InputResource::Texture(primary),
    )])
    .unwrap();
    let Some(mut session) = session_or_skip(
        create_session(graph, inputs, output, 1),
        "static secondary upload",
    ) else {
        return;
    };
    let p = vec![1, 2, 3, 4];
    submit_primary(&mut session, frame(1, 1, color(ColorSpace::Linear), 3), p).unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(
        batch.report.host_input_bytes,
        ReportValue::Available(4),
        "the graph-owned static upload does not count as submitted frame input"
    );
    assert!(
        matches!(&batch.outputs[0].value, GraphOutputValue::Texture { pixels, .. } if pixels == &[77, 2, 3, 4])
    );
}

#[test]
fn legacy_single_input_submit_wrapper_uses_stable_internal_input_name() {
    let desc = desc(1, 1);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    let output = graph.attach(fluxen::graph::SobelNode::new(input)).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let mut session = match GraphSession::new(graph, input, output, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(
            error @ fluxen::wgpu::WgpuBackendError::Context(_),
        )) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP legacy single-input session: no wgpu adapter: {error}");
            return;
        }
        Err(error) => panic!("legacy single-input session setup failed: {error}"),
    };
    session
        .submit_outputs(
            frame(1, 1, color(ColorSpace::Linear), 22),
            vec![0, 0, 0, 255],
        )
        .unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor.index, 22);
}

fn independent_graph() -> (RenderGraph, GraphInputs, fluxen::graph::GraphOutputs) {
    use fluxen::graph::{ComputePass, GraphOutputs, ShaderId};
    use fluxen::prelude::PixelFormat;

    let mut graph = RenderGraph::new();
    let [base, card, matte, depth] = [(1, 1), (2, 1), (1, 2), (3, 1)]
        .map(|(width, height)| graph.import_texture(desc(width, height)).unwrap());
    let inputs = GraphInputs::try_new(
        [
            ("base", base),
            ("card", card),
            ("matte", matte),
            ("depth", depth),
        ]
        .map(|(name, id)| InputBinding::new(name, InputResource::Texture(id)))
        .into(),
    )
    .unwrap();
    let mut pass = |name: &str, reads, format, source: &str| {
        let target = graph
            .create_texture(TextureDesc {
                format,
                ..TextureDesc::rgba8_2d(
                    1,
                    1,
                    TextureUsage::STORAGE | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
                )
            })
            .unwrap();
        let shader = ShaderId::new(name);
        graph.register_wgsl(shader.clone(), source).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: name.into(),
                shader,
                reads,
                writes: vec![target],
                workgroups: [1, 1, 1],
                parameters: Vec::new(),
            })
            .unwrap();
        target
    };
    let composite = pass(
        "test.card",
        vec![base, card],
        PixelFormat::Rgba8,
        r#"
        @group(0) @binding(0) var base: texture_2d<f32>;
        @group(0) @binding(3) var card: texture_2d<f32>;
        @group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
        @compute @workgroup_size(16, 16, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if any(id.xy >= textureDimensions(result)) { return; }
            let front = textureLoad(card, vec2<i32>(1, 0), 0);
            let back = textureLoad(base, vec2<i32>(0), 0);
            textureStore(result, vec2<i32>(id.xy), vec4<f32>(front.rg, back.b, front.a));
        }
    "#,
    );
    let scalar = pass(
        "test.depth",
        vec![base, card, matte, depth],
        PixelFormat::R32Float,
        r#"
        @group(0) @binding(0) var base: texture_2d<f32>;
        @group(0) @binding(3) var card: texture_2d<f32>;
        @group(0) @binding(4) var matte: texture_2d<f32>;
        @group(0) @binding(5) var depth: texture_2d<f32>;
        @group(0) @binding(1) var result: texture_storage_2d<r32float, write>;
        @compute @workgroup_size(16, 16, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if any(id.xy >= textureDimensions(result)) { return; }
            let visible = textureLoad(base, vec2<i32>(0), 0).b * textureLoad(card, vec2<i32>(1, 0), 0).r;
            let mask = textureLoad(matte, vec2<i32>(0, 1), 0).a;
            let z = textureLoad(depth, vec2<i32>(2, 0), 0).g;
            textureStore(result, vec2<i32>(id.xy), vec4<f32>(visible * mask * z));
        }
    "#,
    );
    let display = pass(
        "test.display",
        vec![scalar],
        PixelFormat::Rgba8,
        r#"
        @group(0) @binding(0) var depth: texture_2d<f32>;
        @group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
        @compute @workgroup_size(16, 16, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if any(id.xy >= textureDimensions(result)) { return; }
            let z = textureLoad(depth, vec2<i32>(id.xy), 0).r;
            textureStore(result, vec2<i32>(id.xy), vec4<f32>(z, z, z, 1.0));
        }
    "#,
    );
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("card", OutputResource::Texture(composite)),
        OutputBinding::new("depth", OutputResource::Texture(display)),
    ])
    .unwrap();
    (graph, inputs, outputs)
}

#[test]
fn independent_inputs_preserve_default_alignment_and_format_checks() {
    let (graph, inputs, outputs) = independent_graph();
    assert!(matches!(
        GraphSession::new_with_inputs(graph, inputs, "base", outputs, 1),
        Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual })
            if expected == desc(1, 1) && actual == desc(2, 1)
    ));
    let mut graph = RenderGraph::new();
    let base = graph.import_texture(desc(1, 1)).unwrap();
    let scalar = graph
        .import_texture(TextureDesc {
            format: fluxen::prelude::PixelFormat::R32Float,
            ..desc(1, 1)
        })
        .unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("base", InputResource::Texture(base)),
        InputBinding::new("scalar", InputResource::Texture(scalar)),
    ])
    .unwrap();
    let outputs = fluxen::graph::GraphOutputs::try_new(vec![OutputBinding::new(
        "base",
        OutputResource::Texture(base),
    )])
    .unwrap();
    assert!(matches!(
        GraphSession::new_with_independent_inputs(graph, inputs, "base", outputs, 1),
        Err(ProcessingSessionError::InputDescriptorMismatch { .. })
    ));
}

#[test]
fn independent_inputs_validate_before_upload_and_preserve_shader_coordinates() {
    let (graph, inputs, outputs) = independent_graph();
    let Some(mut session) = session_or_skip(
        GraphSession::new_with_independent_inputs(graph, inputs, "base", outputs, 1),
        "independent input extents",
    ) else {
        return;
    };
    eprintln!(
        "Independent input adapter: {:?}",
        session.adapter_identity()
    );
    let descriptor = frame(1, 1, color(ColorSpace::Linear), 9);
    let inputs = [
        binding("base", &[0, 0, 255, 255]),
        binding("card", &[0, 255, 0, 0, 255, 0, 0, 127]),
        binding("matte", &[0, 0, 0, 0, 0, 0, 0, 255]),
        binding("depth", &[0, 0, 0, 0, 0, 0, 0, 0, 0, 85, 0, 255]),
    ];
    let mut wrong = inputs;
    wrong.swap(1, 2);
    assert!(matches!(
        session.submit_inputs(descriptor, &wrong),
        Err(ProcessingSessionError::NamedInputMismatch { index: 1, .. })
    ));
    let mut short = inputs;
    short[3].pixels = &[0; 4];
    assert!(matches!(
        session.submit_inputs(descriptor, &short),
        Err(ProcessingSessionError::InputLength {
            expected: 12,
            actual: 4
        })
    ));
    let mut wider = inputs;
    wider[0].pixels = &[0; 8];
    assert!(matches!(
        session.submit_inputs(
            FrameDesc {
                image: desc(2, 1),
                ..descriptor
            },
            &wider
        ),
        Err(ProcessingSessionError::InputDescriptorMismatch { .. })
    ));
    assert_eq!(session.pending_len(), 0);
    session.submit_inputs(descriptor, &inputs).unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor, descriptor);
    assert_eq!(batch.report.host_input_bytes, ReportValue::Available(32));
    assert_eq!(batch.outputs.len(), 2);
    for (output, (name, expected)) in batch
        .outputs
        .iter()
        .zip([("card", [255, 0, 255, 127]), ("depth", [85, 85, 85, 255])])
    {
        assert_eq!(output.name, name);
        let GraphOutputValue::Texture { descriptor, pixels } = &output.value else {
            panic!("expected texture for {name}");
        };
        assert_eq!(descriptor.extent, desc(1, 1).extent);
        assert_eq!(descriptor.format, fluxen::prelude::PixelFormat::Rgba8);
        assert_eq!(
            pixels, &expected,
            "{name} sampled the wrong input coordinates"
        );
    }
}
