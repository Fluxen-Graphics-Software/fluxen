#![cfg(feature = "wgpu")]

mod support;
use support::session_or_skip;

use fluxen::graph::{
    BlurNode, GraphError, GraphOutputs, KnownPayloadBudget, KnownPayloadBudgetCategory,
    OutputBinding, OutputResource, SobelNode, TextureId,
};
use fluxen::{
    ColorMetadata, ColorSpace, FrameDesc, GaussianBlur, GraphOutputValue, GraphSession,
    ProcessingSessionError, RenderGraph, TextureDesc, TextureUsage, Timestamp, blur_rgba8,
    sobel_rgba8,
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const EDGE_OUTPUT: &str = "edge";
const EDGE_BLUR_OUTPUT: &str = "edge_blur";

fn descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn frame(index: u64) -> FrameDesc {
    FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: fluxen::AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64 / 24.0),
        index,
    }
}

fn pixels(seed: u8) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|pixel| {
            let value = seed.wrapping_add((pixel * 37 % 251) as u8);
            [value, value.wrapping_add(53), value.wrapping_add(109), 255]
        })
        .collect()
}

fn outputs(name: &str, texture: TextureId) -> GraphOutputs {
    GraphOutputs::try_new(vec![OutputBinding::new(
        name,
        OutputResource::Texture(texture),
    )])
    .unwrap()
}

fn next_batch(session: &mut GraphSession) -> fluxen::GraphOutputBatch {
    loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            return batch;
        }
        std::thread::yield_now();
    }
}

fn assert_pixels(actual: &[u8], expected: &[u8], tolerance: u8, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} byte length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.abs_diff(*expected) <= tolerance,
            "{label} byte {index}: GPU={actual}, CPU={expected}, tolerance={tolerance}"
        );
    }
}

fn unallocatable_upload(usage: TextureUsage) -> TextureDesc {
    #[cfg(target_pointer_width = "64")]
    let image = TextureDesc::rgba8_2d(1 << 31, 1 << 30, usage);
    #[cfg(target_pointer_width = "32")]
    let image = TextureDesc::rgba8_2d(1 << 14, 1 << 15, usage);
    assert_eq!(image.byte_size(), Some(isize::MAX as usize + 1));
    image
}

fn selectable_upload_error(
    image: TextureDesc,
    capacity: usize,
) -> (TextureId, ProcessingSessionError) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let result =
        GraphSession::new_with_selectable_outputs(graph, input, outputs("input", input), capacity);
    let Err(error) = result else {
        panic!("unexpected session for {image:?} with capacity {capacity}");
    };
    (input, error)
}

#[test]
fn selectable_upload_rejects_unallocatable_capacity() {
    let image = unallocatable_upload(TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let (input, error) = selectable_upload_error(image, 1);
    assert!(
        matches!(
            error,
            ProcessingSessionError::Graph(GraphError::UploadTooLarge { texture }) if texture == input
        ),
        "{error:?}"
    );
}

#[test]
fn selectable_upload_checks_copy_dst_before_reserving() {
    let image = unallocatable_upload(TextureUsage::SAMPLED);
    let (input, error) = selectable_upload_error(image, 1);
    assert!(
        matches!(
            error,
            ProcessingSessionError::Graph(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            }) if texture == input
        ),
        "{error:?}"
    );
}

#[test]
fn selectable_upload_preserves_queue_and_byte_overflow_errors() {
    let image = TextureDesc::rgba8_2d(u32::MAX, u32::MAX, descriptor().usage);
    assert_eq!(image.byte_size(), None);
    let (_, error) = selectable_upload_error(image, 0);
    assert!(
        matches!(error, ProcessingSessionError::QueueFull { capacity: 0 }),
        "{error:?}"
    );
    let (input, error) = selectable_upload_error(image, 1);
    assert!(
        matches!(
            error,
            ProcessingSessionError::Graph(GraphError::UploadTooLarge { texture }) if texture == input
        ),
        "{error:?}"
    );
}

#[test]
fn known_payload_budget_counts_selectable_source_and_preserves_selection_on_rejection() {
    let image = TextureDesc::rgba8_2d(1, 1, descriptor().usage);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let fixed = graph.import_texture(image).unwrap();
    graph.add_upload(fixed, vec![1, 2, 3, 255]).unwrap();
    let both = || {
        GraphOutputs::try_new(vec![
            OutputBinding::new("fixed", OutputResource::Texture(fixed)),
            OutputBinding::new("input", OutputResource::Texture(input)),
        ])
        .unwrap()
    };
    let Some(mut session) = session_or_skip(GraphSession::new_with_selectable_outputs(
        graph,
        input,
        outputs("input", input),
        1,
    )) else {
        return;
    };
    let retained = |session: &GraphSession| {
        session
            .known_payload_estimate()
            .unwrap()
            .retained_upload_capacity_bytes
    };
    assert_eq!(retained(&session), 8, "one active and one source upload");
    let descriptor = FrameDesc { image, ..frame(1) };
    session
        .submit_outputs(descriptor, vec![10, 20, 30, 255])
        .unwrap();
    drop(next_batch(&mut session));
    assert_eq!(retained(&session), 12, "one recycled input");

    let budget = KnownPayloadBudget {
        max_active_gpu_payload_bytes: u64::MAX,
        max_transfer_staging_bytes: u64::MAX,
        max_host_owned_payload_bytes: 23,
        max_idle_backend_pool_payload_bytes: 0,
    };
    session = session.with_known_payload_budget(budget).unwrap();
    let error = session.select_outputs(both()).unwrap_err();
    assert!(matches!(
        error,
        ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 23,
            ..
        }
    ));
    assert_eq!(session.output_texture(), input);
    assert_eq!(retained(&session), 12);
    session
        .submit_outputs(FrameDesc { image, ..frame(2) }, vec![40, 50, 60, 255])
        .unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.outputs.len(), 1);
    assert_eq!(batch.outputs[0].resource, OutputResource::Texture(input));

    session = session
        .with_known_payload_budget(KnownPayloadBudget {
            max_host_owned_payload_bytes: 24,
            ..budget
        })
        .unwrap();
    session.select_outputs(both()).unwrap();
    assert_eq!(session.output_texture(), fixed);
    assert_eq!(
        retained(&session),
        16,
        "two active uploads, one source upload and one pooled input"
    );
}

#[test]
fn graph_session_switches_output_variants_transactionally_after_pending_work_retires() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let edge = graph.attach(SobelNode::new(input)).unwrap();
    let edge_blur = graph
        .attach(BlurNode::new(edge, GaussianBlur::new(2, 1.0).unwrap()))
        .unwrap();
    let unrelated_blur = graph
        .attach(BlurNode::new(input, GaussianBlur::new(1, 0.75).unwrap()))
        .unwrap();

    let Some(mut session) = session_or_skip(GraphSession::new_with_selectable_outputs(
        graph,
        input,
        outputs(EDGE_OUTPUT, edge),
        1,
    )) else {
        return;
    };

    assert_eq!(session.output_texture(), edge);
    assert_eq!(session.output_descriptor().extent.width, WIDTH);
    assert_eq!(session.output_descriptor().extent.height, HEIGHT);

    let first_pixels = pixels(7);
    session
        .submit_outputs(frame(4), first_pixels.clone())
        .unwrap();
    assert!(
        session.pending_len() > 0,
        "submitted readback must be pending"
    );
    let pending_switch = session.select_outputs(outputs(EDGE_BLUR_OUTPUT, edge_blur));
    assert!(
        matches!(
            pending_switch,
            Err(ProcessingSessionError::SessionBusy { pending: 1 })
        ),
        "selection with pending frame must return typed busy error: {pending_switch:?}"
    );
    assert_eq!(session.output_texture(), edge, "busy selection is atomic");

    let first_batch = next_batch(&mut session);
    assert_eq!(first_batch.descriptor, frame(4));
    assert_eq!(first_batch.outputs.len(), 1);
    assert_eq!(first_batch.outputs[0].name, EDGE_OUTPUT);
    assert_eq!(
        first_batch.outputs[0].resource,
        OutputResource::Texture(edge)
    );
    let GraphOutputValue::Texture {
        descriptor: first_descriptor,
        pixels: first_actual,
    } = &first_batch.outputs[0].value
    else {
        panic!("selected intermediate must be returned as a texture");
    };
    assert_eq!(first_descriptor.extent.width, WIDTH);
    assert_eq!(first_descriptor.extent.height, HEIGHT);
    assert_pixels(
        first_actual,
        &sobel_rgba8(&first_pixels, WIDTH, HEIGHT).unwrap(),
        2,
        "Sobel intermediate",
    );
    assert_eq!(
        session.pending_len(),
        0,
        "selection is permitted after the output batch retires"
    );

    let foreign_input = RenderGraph::new().import_texture(descriptor()).unwrap();
    let invalid_selection = session.select_outputs(outputs("foreign", foreign_input));
    assert!(
        invalid_selection.is_err(),
        "a resource from another graph must be rejected"
    );
    assert_eq!(
        session.output_texture(),
        edge,
        "invalid selection must leave active output unchanged"
    );

    session
        .select_outputs(outputs(EDGE_BLUR_OUTPUT, edge_blur))
        .expect("a valid intermediate output may be selected after drain");
    assert_eq!(session.output_texture(), edge_blur);
    assert_eq!(session.output_descriptor().extent.width, WIDTH);
    assert_eq!(session.output_descriptor().extent.height, HEIGHT);

    let second_pixels = pixels(29);
    session
        .submit_outputs(frame(9), second_pixels.clone())
        .unwrap();
    let second_batch = next_batch(&mut session);
    assert_eq!(second_batch.descriptor, frame(9));
    assert_eq!(second_batch.outputs.len(), 1);
    assert_eq!(second_batch.outputs[0].name, EDGE_BLUR_OUTPUT);
    assert_eq!(
        second_batch.outputs[0].resource,
        OutputResource::Texture(edge_blur)
    );
    let GraphOutputValue::Texture {
        descriptor: second_descriptor,
        pixels: second_actual,
    } = &second_batch.outputs[0].value
    else {
        panic!("selected terminal texture must be returned as a texture");
    };
    assert_eq!(second_descriptor.extent.width, WIDTH);
    assert_eq!(second_descriptor.extent.height, HEIGHT);
    let cpu_edges = sobel_rgba8(&second_pixels, WIDTH, HEIGHT).unwrap();
    let cpu_edge_blur = blur_rgba8(
        &cpu_edges,
        WIDTH,
        HEIGHT,
        GaussianBlur::new(2, 1.0).unwrap(),
    )
    .unwrap();
    assert_pixels(
        second_actual,
        &cpu_edge_blur,
        4,
        "Blur(Sobel(input)); Sobel and blur each have an independent per-channel error bound of 2",
    );

    assert_ne!(unrelated_blur, edge_blur);
}
