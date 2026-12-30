#![cfg(feature = "wgpu")]

mod support;
use support::session_or_skip;

use fluxen::{
    DiscontinuityPolicy, GraphOutputBatch, GraphOutputValue, SessionCapability,
    TemporalFrameAction, TemporalRequirements,
    algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource, TemporalBlend, TemporalDenoise},
    color::{ColorConversion, Exposure, TransferFunction},
    graph::{
        ColorConversionNode, ExposureNode, GraphInputs, GraphOutputs, GraphParameterSnapshot,
        GraphParameterUpdate, GraphParameterValue, GraphSession, GraphSessionInput, HistogramNode,
        InputBinding, InputResource, OutputBinding, OutputResource, ProcessingSessionError,
        RenderGraph, ShuffleNode, TemporalBlendNode, TemporalDenoiseNode, TextureId,
    },
    prelude::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, Frame, ImageBuffer, ImageDesc,
        TextureDesc, TextureUsage, Timestamp,
    },
};

fn frame(index: u64, pixel: [u8; 4]) -> Frame {
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    };
    let image = ImageBuffer::rgba8(1, 1, pixel.to_vec(), color).unwrap();
    Frame::new(image, index, Timestamp(index as f64 / 25.0)).unwrap()
}

fn source(frame: &Frame) -> (RenderGraph, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(frame.descriptor().image).unwrap();
    graph.add_upload(input, frame.image.pixels.clone()).unwrap();
    (graph, input)
}

fn next_batch(session: &mut GraphSession) -> GraphOutputBatch {
    loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            return batch;
        }
        std::thread::yield_now();
    }
}

fn assert_busy<T>(result: Result<T, ProcessingSessionError>) {
    match result {
        Err(ProcessingSessionError::SessionBusy { pending: 1 }) => {}
        Err(error) => panic!("expected one pending frame, got {error}"),
        Ok(_) => panic!("synchronous processing claimed an earlier submission"),
    }
}

#[test]
fn session_owner_rejects_worker_operations_without_losing_a_submitted_frame() {
    use fluxen::graph::ObjectMarkerOutOfCoreSessionError;

    let expected = frame(17, [17, 91, 203, 255]);
    let (graph, input) = source(&expected);
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 1)) else {
        return;
    };
    let adapter = session
        .adapter_identity()
        .expect("local executor owns an adapter");
    session.set_idle_pool_budget_bytes(Some(0)).unwrap();
    session
        .submit(expected.descriptor(), expected.image.pixels.clone())
        .unwrap();
    for result in [
        session.poll_object_marker_out_of_core().map(drop),
        session.cancel_object_marker_out_of_core(),
    ] {
        assert!(matches!(
            result,
            Err(ObjectMarkerOutOfCoreSessionError::UnsupportedSessionOperation)
        ));
    }
    assert_eq!(session.pending_len(), 1);
    let frames = session.finish().unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].descriptor, expected.descriptor());
    assert_eq!(frames[0].pixels, expected.image.pixels);
    assert_eq!(session.pending_len(), 0);
    assert_eq!(session.adapter_identity(), Some(adapter));
    assert_eq!(session.known_idle_pool_payload_bytes(), 0);
}

#[test]
fn synchronous_helpers_leave_async_frames_and_new_iterators_untouched() {
    let red = frame(10, [255, 0, 0, 255]);
    let mut blue = frame(11, [0, 0, 255, 255]);
    blue.image.color.color_space = ColorSpace::Rec709;
    let (graph, input) = source(&red);
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, input, 2)) else {
        return;
    };
    session
        .submit(red.descriptor(), red.image.pixels.clone())
        .unwrap();
    assert_busy(session.process_frame(blue.clone()));
    assert_busy(session.process(blue.descriptor(), blue.image.pixels.clone()));
    let mut frames = std::iter::once(blue.clone());
    assert_busy(session.process_frames(frames.by_ref()));
    assert_eq!(frames.len(), 1);
    assert_busy(session.process_stream(frames.by_ref(), |_| panic!("unexpected callback")));
    assert_eq!(frames.len(), 1);
    assert_eq!(session.pending_len(), 1);
    let drained = session.finish().unwrap();
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].descriptor, red.descriptor());
    assert_eq!(drained[0].pixels, red.image.pixels);
    assert_eq!(session.pending_len(), 0);
    // A plain texture has no declared color transform. Preserve this frame's Rec. 709 metadata.
    assert_eq!(session.process_frame(blue.clone()).unwrap(), blue);
}

fn expected_histogram(gray: usize) -> Vec<u32> {
    let mut bins = vec![0; 256];
    bins[gray] = 1;
    bins
}

#[test]
fn synchronous_buffer_processing_keeps_an_earlier_histogram_in_the_queue() {
    let first = frame(10, [64, 64, 64, 255]);
    let second = frame(11, [192, 192, 192, 255]);
    let (mut graph, input) = source(&first);
    let bins = graph.attach(HistogramNode::new(input)).unwrap().histogram;
    let Some(mut session) = session_or_skip(GraphSession::new_buffer_output(
        graph,
        input,
        bins,
        BufferRange::new(0, 256 * 4),
        2,
    )) else {
        return;
    };
    session
        .submit_buffer(first.descriptor(), first.image.pixels.clone())
        .unwrap();
    assert_busy(session.process_buffer(second.descriptor(), second.image.pixels.clone()));
    assert_eq!(session.pending_len(), 1);
    let mut drained = session.finish_buffer_output().unwrap();
    assert_eq!(drained.len(), 1);
    let (descriptor, readback) = drained.pop().unwrap();
    assert_eq!(descriptor, first.descriptor());
    assert_eq!(readback.into_u32s().unwrap(), expected_histogram(64));
    let (descriptor, readback) = session
        .process_buffer(second.descriptor(), second.image.pixels.clone())
        .unwrap();
    assert_eq!(descriptor, second.descriptor());
    assert_eq!(readback.into_u32s().unwrap(), expected_histogram(192));
}

#[test]
fn single_payload_entry_points_cannot_reuse_a_named_secondary_input() {
    let first = frame(0, [7, 11, 13, 255]);
    let second = frame(1, [10, 20, 30, 255]);
    for read_secondary in [true, false] {
        let mut graph = RenderGraph::new();
        let primary = graph.import_texture(first.descriptor().image).unwrap();
        let secondary = graph.import_texture(first.descriptor().image).unwrap();
        let shuffle =
            ChannelShuffle::identity().with_red(ShuffleSource::Secondary(RgbaChannel::Blue));
        let mixed = graph
            .attach(ShuffleNode::new(primary, shuffle).with_secondary(secondary))
            .unwrap();
        let output = graph
            .attach(ExposureNode::with_animatable_stops(
                if read_secondary { mixed } else { primary },
                Exposure::new(0.0).unwrap(),
            ))
            .unwrap();
        let id = graph.parameters_for_output(output)[0].id;
        let parameters = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            id,
            GraphParameterValue::F32(1.0),
        )])
        .unwrap();
        let inputs = GraphInputs::try_new(vec![
            InputBinding::new("a", InputResource::Texture(primary)),
            InputBinding::new("b", InputResource::Texture(secondary)),
        ])
        .unwrap();
        let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
            "out",
            OutputResource::Texture(output),
        )])
        .unwrap();
        let Some(mut session) = session_or_skip(GraphSession::new_with_inputs(
            graph, inputs, "a", outputs, 1,
        )) else {
            return;
        };
        let submit_pair = |session: &mut GraphSession, a: &Frame, blue: u8| {
            session
                .submit_inputs(
                    a.descriptor(),
                    &[
                        GraphSessionInput {
                            name: "a",
                            pixels: &a.image.pixels,
                        },
                        GraphSessionInput {
                            name: "b",
                            pixels: &[0, 0, blue, 255],
                        },
                    ],
                )
                .unwrap();
            let batch = next_batch(session);
            assert_eq!(batch.descriptor, a.descriptor());
            assert_eq!(batch.outputs.len(), 1);
            assert_eq!(batch.outputs[0].resource, OutputResource::Texture(output));
            let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
                panic!("expected the named texture output");
            };
            let mut expected = a.image.pixels.clone();
            if read_secondary {
                expected[0] = blue;
            }
            assert_eq!(pixels, &expected, "pair at frame {}", a.index);
        };
        submit_pair(&mut session, &first, 233);
        let descriptor = second.descriptor();
        let pixels = &second.image.pixels;
        let missing = |result: Result<(), ProcessingSessionError>, queued| {
            assert!(
                matches!(
                    result,
                    Err(ProcessingSessionError::NamedInputMismatch { .. })
                ),
                "missing b with read_secondary={read_secondary}: {result:?}"
            );
            assert_eq!(queued, 0, "missing b must leave the queue empty");
        };
        missing(
            session.submit(descriptor, pixels.clone()),
            session.pending_len(),
        );
        missing(
            session.submit_borrowed(descriptor, pixels),
            session.pending_len(),
        );
        missing(
            session.submit_outputs(descriptor, pixels.clone()),
            session.pending_len(),
        );
        missing(
            session.submit_with_parameters(descriptor, pixels.clone(), parameters.clone()),
            session.pending_len(),
        );
        missing(
            session.submit_outputs_with_parameters(descriptor, pixels.clone(), parameters),
            session.pending_len(),
        );
        submit_pair(&mut session, &second, 41);
    }
}

#[test]
fn texture_drains_reject_buffer_only_outputs_without_consuming_the_batch() {
    let gray = frame(7, [64, 64, 64, 255]);
    let (mut graph, input) = source(&gray);
    let histogram = graph.attach(HistogramNode::new(input)).unwrap().histogram;
    let resource = OutputResource::Buffer(histogram);
    let outputs =
        GraphOutputs::try_new(vec![OutputBinding::new("bins", resource.clone())]).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::new_outputs(graph, input, outputs, 1))
    else {
        return;
    };
    assert!(matches!(
        session.process_frame(gray.clone()),
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::BufferReadback
        })
    ));
    assert_eq!(session.pending_len(), 0);
    session
        .submit_outputs(gray.descriptor(), gray.image.pixels.clone())
        .unwrap();
    assert!(matches!(
        session.finish(),
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::BufferReadback
        })
    ));
    assert_eq!(session.pending_len(), 1);
    assert!(matches!(
        session.poll_completed(),
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::BufferReadback
        })
    ));
    assert_eq!(session.pending_len(), 1);
    let mut batch = next_batch(&mut session);
    assert_eq!(batch.descriptor, gray.descriptor());
    assert_eq!(batch.outputs.len(), 1);
    let output = batch.outputs.remove(0);
    assert_eq!(output.name, "bins");
    assert_eq!(output.resource, resource);
    let GraphOutputValue::Buffer(readback) = output.value else {
        panic!("expected histogram bins");
    };
    assert_eq!(readback.into_u32s().unwrap(), expected_histogram(64));
    assert!(session.process_frame(gray).is_err());
    assert_eq!(session.pending_len(), 0);
}

#[test]
fn owned_frames_describe_converted_pixels_while_raw_batches_keep_input_metadata() {
    let source = frame(13, [128, 64, 32, 128]);
    let mut image = ImageDesc::rgba8_color(1, 1).unwrap();
    image.texture.usage = TextureUsage::SAMPLED | TextureUsage::COPY_DST;
    let mut graph = RenderGraph::new();
    let input = graph.import_image(image).unwrap();
    graph
        .add_upload(input, source.image.pixels.clone())
        .unwrap();
    let conversion = ColorConversion::new(
        TransferFunction::Srgb,
        TransferFunction::Linear,
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
    );
    let output = graph
        .attach(ColorConversionNode::new(input, conversion))
        .unwrap();
    let mut expected = frame(13, [28, 7, 2, 128]);
    expected.image.color = ColorMetadata {
        color_space: ColorSpace::Linear,
        alpha_mode: AlphaMode::Premultiplied,
    };
    assert_eq!(
        graph.image_desc(output).unwrap().color,
        expected.image.color
    );
    let Some(mut session) = session_or_skip(GraphSession::new(graph, input, output, 1)) else {
        return;
    };
    assert_eq!(session.process_frame(source.clone()).unwrap(), expected);
    let frames = session.process_frames([source.clone()]).unwrap();
    assert_eq!(frames.as_slice(), std::slice::from_ref(&expected));
    let mut streamed = Vec::new();
    session
        .process_stream([source.clone()], |frame| {
            streamed.push(frame);
            Ok(())
        })
        .unwrap();
    assert_eq!(streamed.as_slice(), std::slice::from_ref(&expected));
    session
        .submit_outputs(source.descriptor(), source.image.pixels.clone())
        .unwrap();
    let batch = next_batch(&mut session);
    assert_eq!(batch.descriptor, source.descriptor());
    let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
        panic!("expected converted texture");
    };
    assert_eq!(pixels, &expected.image.pixels);
}

#[test]
fn named_temporal_blend_resets_published_history_at_repeated_maximum_index() {
    check_named_temporal_history(false);
}

#[test]
fn named_temporal_denoise_resets_published_history_at_repeated_maximum_index() {
    check_named_temporal_history(true);
}

fn check_named_temporal_history(denoise: bool) {
    use TemporalFrameAction::{Continue, ResetHistory, Start};
    let sample = |red| [red, 80, 120, 255].repeat(17 * 13);
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    };
    let owned = ImageBuffer::rgba8(17, 13, sample(0), color).unwrap();
    let mut explicit = owned.as_frame_desc().image;
    explicit.usage |= TextureUsage::COPY_SRC | TextureUsage::STORAGE;
    for image in [owned.as_frame_desc().image, explicit] {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).unwrap();
        let history = graph
            .import_history_texture(owned.as_frame_desc().image)
            .unwrap();
        graph.add_upload(input, sample(0)).unwrap();
        let output = if denoise {
            let filter = TemporalDenoise::new(0.5, 0.2).unwrap();
            graph
                .attach(TemporalDenoiseNode::new(input, filter).with_history(history))
                .unwrap()
        } else {
            let filter = TemporalBlend::new(0.5).unwrap();
            graph
                .attach(TemporalBlendNode::new(input, filter).with_history(history))
                .unwrap()
        };
        let output_image = graph.texture_desc(output).unwrap();
        assert_ne!(output_image.usage, image.usage);
        let Some(mut session) = session_or_skip(GraphSession::new_temporal(
            graph,
            input,
            output,
            1,
            Some(0.04),
            0.0001,
            TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory),
        )) else {
            return;
        };
        // A jump from published 40 to 136 exceeds the denoiser's 51-byte threshold.
        for (index, seconds, current, expected, action, generation) in [
            (0, 0.0, 24, 24, Start, 0),
            (1, 0.04, 56, 40, Continue, 0),
            (2, 0.08, 136, if denoise { 136 } else { 88 }, Continue, 0),
            (5, 0.2, 60, 60, ResetHistory, 1),
            (6, 0.24, 100, 80, Continue, 1),
            (u64::MAX - 1, 1.0, 24, 24, ResetHistory, 2),
            (u64::MAX, 1.04, 56, 40, Continue, 2),
            (u64::MAX, 1.08, 80, 80, ResetHistory, 3),
        ] {
            let mut descriptor = owned.as_frame_desc();
            descriptor.image = image;
            descriptor.index = index;
            descriptor.timestamp = Timestamp(seconds);
            let result = session.process(descriptor, sample(current)).unwrap();
            let report = result.temporal.unwrap();
            assert_eq!(result.descriptor.image, output_image);
            assert_eq!(result.descriptor.color, color);
            assert_eq!(result.descriptor.index, index);
            assert_eq!(result.descriptor.timestamp, descriptor.timestamp);
            assert_eq!(
                (report.action, report.generation),
                (action, generation),
                "temporal frame {index} at {seconds}s, usage={:?}",
                image.usage
            );
            assert_eq!(
                result.pixels,
                sample(expected),
                "temporal frame {index} at {seconds}s, usage={:?}",
                image.usage
            );
        }
    }
}

#[test]
fn incompatible_history_shapes_are_rejected_before_execution() {
    let image = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    for incompatible in [
        TextureDesc::rgba8_2d(2, 1, image.usage),
        TextureDesc {
            mip_levels: 2,
            ..image
        },
        TextureDesc {
            array_layers: 2,
            ..image
        },
    ] {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).unwrap();
        graph.add_upload(input, vec![0; 16]).unwrap();
        let history = graph.import_history_texture(incompatible).unwrap();
        let blend = TemporalBlendNode::new(input, TemporalBlend::new(0.5).unwrap());
        if let Ok(output) = graph.attach(blend.with_history(history)) {
            let requirements =
                TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory);
            assert!(
                GraphSession::preflight_temporal(graph, input, output, 1, requirements).is_err(),
                "temporal preflight accepted {incompatible:?}"
            );
        }
    }
}
