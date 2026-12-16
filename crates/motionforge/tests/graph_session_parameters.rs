#![cfg(feature = "wgpu")]

use motionforge::algorithms::{
    Exposure, FlareColor, FlareElement, FlareSource, Gamma, LensFlare, lens_flare_rgba8,
    sobel_rgba8,
};
use motionforge::graph::{
    ExposureNode, GammaNode, GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue,
    OpticalFlareNode, SobelNode,
};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphSession, ProcessingSessionError,
    RenderGraph, TextureDesc, TextureUsage, Timestamp,
};

fn descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn frame(index: u64, timestamp: f64) -> FrameDesc {
    FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(timestamp),
        index,
    }
}

fn graph_with_animated_exposure_chain() -> (
    RenderGraph,
    motionforge::TextureId,
    motionforge::TextureId,
    Vec<motionforge::graph::GraphParameterId>,
) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![20, 40, 60, 77]).unwrap();

    let first = graph
        .attach(ExposureNode::with_animatable_stops(
            input,
            Exposure::new(0.0).unwrap(),
        ))
        .unwrap();
    let gamma = graph
        .attach(GammaNode::new(first, Gamma::new(1.0).unwrap()))
        .unwrap();
    let output = graph
        .attach(ExposureNode::with_animatable_stops(
            gamma,
            Exposure::new(0.0).unwrap(),
        ))
        .unwrap();
    let parameter_ids = graph
        .parameters_for_output(output)
        .iter()
        .map(|parameter| parameter.id)
        .collect();

    (graph, input, output, parameter_ids)
}

fn expected_exposure_chain(input: [u8; 4], first_stops: f32, second_stops: f32) -> [u8; 4] {
    let first_scale = 2.0_f32.powf(first_stops);
    let second_scale = 2.0_f32.powf(second_stops);
    let channel = |value: u8| {
        let after_first = (f32::from(value) * first_scale).clamp(0.0, 255.0).round();
        (after_first * second_scale).clamp(0.0, 255.0).round() as u8
    };
    [
        channel(input[0]),
        channel(input[1]),
        channel(input[2]),
        input[3],
    ]
}

fn next_frame(session: &mut GraphSession) -> motionforge::ProcessedFrame {
    loop {
        if let Some(frame) = session.poll_completed().unwrap() {
            return frame;
        }
        std::thread::yield_now();
    }
}

fn session_or_skip(result: Result<GraphSession, ProcessingSessionError>) -> Option<GraphSession> {
    match result {
        Ok(session) => Some(session),
        Err(ProcessingSessionError::Backend(error))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("SKIP frame-scoped parameters: GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("GraphSession setup failed: {error}"),
    }
}

#[test]
fn parameter_snapshots_are_isolated_in_flight_and_preserve_graph_composition() {
    let (graph_for_plan, _, _, _) = graph_with_animated_exposure_chain();
    let mut plan = graph_for_plan.finish().unwrap();
    let original_passes = plan.passes().len();
    let fusion = plan.fuse_pointwise();
    assert!(fusion.fused_passes > 0, "the pointwise chain must fuse");
    assert!(fusion.passes_after < original_passes);
    assert_eq!(
        plan.parameter_slots().len(),
        2,
        "fusion must retain both slots"
    );

    let (graph, input, output, parameter_ids) = graph_with_animated_exposure_chain();
    assert_eq!(
        parameter_ids.len(),
        2,
        "both Exposure nodes declare one slot"
    );

    let mut session = match session_or_skip(GraphSession::new(graph, input, output, 2)) {
        Some(session) => session,
        None => return,
    };
    let input_pixels = vec![20, 40, 60, 77];
    let first = GraphParameterSnapshot::try_new(vec![
        GraphParameterUpdate::new(parameter_ids[0], GraphParameterValue::F32(1.0)),
        GraphParameterUpdate::new(parameter_ids[1], GraphParameterValue::F32(0.0)),
    ])
    .unwrap();
    let second = GraphParameterSnapshot::try_new(vec![
        GraphParameterUpdate::new(parameter_ids[0], GraphParameterValue::F32(0.0)),
        GraphParameterUpdate::new(parameter_ids[1], GraphParameterValue::F32(-1.0)),
    ])
    .unwrap();

    session
        .submit_with_parameters(frame(7, 0.25), input_pixels.clone(), first.clone())
        .unwrap();
    session
        .submit_with_parameters(frame(8, 0.5), input_pixels, second)
        .unwrap();
    assert_eq!(
        session.pending_len(),
        2,
        "both parameter snapshots are in flight"
    );

    let completed_first = next_frame(&mut session);
    assert_eq!(completed_first.descriptor.index, 7);
    assert_eq!(completed_first.descriptor.timestamp, Timestamp(0.25));
    assert_eq!(
        completed_first.pixels,
        expected_exposure_chain([20, 40, 60, 77], 1.0, 0.0),
        "the first output must use only its own frame snapshot"
    );

    session
        .submit_with_parameters(frame(9, 0.75), vec![20, 40, 60, 77], first)
        .unwrap();
    assert_eq!(session.pending_len(), 2, "recycled frame slot is reused");

    let completed_second = next_frame(&mut session);
    assert_eq!(completed_second.descriptor.index, 8);
    assert_eq!(completed_second.descriptor.timestamp, Timestamp(0.5));
    assert_eq!(
        completed_second.pixels,
        expected_exposure_chain([20, 40, 60, 77], 0.0, -1.0),
        "the second output must use only its own frame snapshot"
    );

    let completed_third = next_frame(&mut session);
    assert_eq!(completed_third.descriptor.index, 9);
    assert_eq!(completed_third.descriptor.timestamp, Timestamp(0.75));
    assert_eq!(
        completed_third.pixels,
        expected_exposure_chain([20, 40, 60, 77], 1.0, 0.0),
        "reused GPU frame resources must receive the repeated snapshot"
    );
}

#[test]
fn animated_lens_flare_snapshots_are_isolated_in_flight_through_sobel() {
    const WIDTH: u32 = 17;
    const HEIGHT: u32 = 13;
    let flare = LensFlare::new(
        FlareSource::new(0.625, 0.375).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let extent = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let input_desc = FrameDesc {
        image: extent,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(extent).unwrap();
    graph
        .add_upload(input, vec![0; (WIDTH * HEIGHT * 4) as usize])
        .unwrap();
    let flare_output = graph
        .attach(OpticalFlareNode::with_animatable_source(
            input,
            flare.clone(),
        ))
        .unwrap();
    let output = graph.attach(SobelNode::new(flare_output)).unwrap();
    let parameters = graph.parameters_for_output(output);
    let x = parameters
        .iter()
        .find(|parameter| parameter.name == "lens_flare.source.x")
        .unwrap()
        .id;
    let y = parameters
        .iter()
        .find(|parameter| parameter.name == "lens_flare.source.y")
        .unwrap()
        .id;
    let mut session = match session_or_skip(GraphSession::new(graph, input, output, 3)) {
        Some(session) => session,
        None => return,
    };
    let input_pixels = (0..(WIDTH * HEIGHT))
        .flat_map(|index| {
            [
                (index * 7 % 251) as u8,
                (index * 13 % 253) as u8,
                (index * 19 % 255) as u8,
                (64 + index % 192) as u8,
            ]
        })
        .collect::<Vec<_>>();
    let source_positions = [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)];
    let snapshots = source_positions.map(|(source_x, source_y)| {
        GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(x, GraphParameterValue::F32(source_x)),
            GraphParameterUpdate::new(y, GraphParameterValue::F32(source_y)),
        ])
        .unwrap()
    });
    for (index, snapshot) in snapshots.into_iter().enumerate() {
        session
            .submit_with_parameters(
                FrameDesc {
                    timestamp: Timestamp(index as f64 / 24.0),
                    index: index as u64,
                    ..input_desc
                },
                input_pixels.clone(),
                snapshot,
            )
            .unwrap();
    }
    assert_eq!(
        session.pending_len(),
        3,
        "all source snapshots are in flight"
    );

    for (index, (source_x, source_y)) in source_positions.into_iter().enumerate() {
        let completed = next_frame(&mut session);
        assert_eq!(completed.descriptor.index, index as u64);
        assert_eq!(
            completed.descriptor.timestamp,
            Timestamp(index as f64 / 24.0)
        );
        let positioned_flare = LensFlare::new(
            FlareSource::new(source_x, source_y).unwrap(),
            flare.elements().to_vec(),
        )
        .unwrap();
        let expected_flare =
            lens_flare_rgba8(&input_pixels, WIDTH, HEIGHT, &positioned_flare).unwrap();
        let expected = sobel_rgba8(&expected_flare, WIDTH, HEIGHT).unwrap();
        assert_eq!(completed.pixels.len(), expected.len());
        let max_error = completed
            .pixels
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| actual.abs_diff(*expected))
            .max()
            .unwrap_or(0);
        for (pixel, (actual, expected)) in completed
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
            .enumerate()
        {
            assert_eq!(
                actual[3], expected[3],
                "frame {index} alpha at pixel {pixel}"
            );
        }
        eprintln!("animated Lens Flare frame {index}: max byte error {max_error}");
        assert!(max_error <= 2, "frame {index} max error {max_error}");
    }
}

#[test]
fn invalid_parameter_snapshots_fail_before_queueing_and_do_not_poison_the_next_frame() {
    let (graph, input, output, parameter_ids) = graph_with_animated_exposure_chain();
    let first_id = parameter_ids[0];
    let (other_graph, _, _, other_parameter_ids) = graph_with_animated_exposure_chain();
    drop(other_graph);
    assert_ne!(first_id, other_parameter_ids[0], "handles are graph-scoped");

    let mut session = match session_or_skip(GraphSession::new(graph, input, output, 2)) {
        Some(session) => session,
        None => return,
    };
    let invalid = [
        GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(first_id, GraphParameterValue::F32(1.0)),
            GraphParameterUpdate::new(first_id, GraphParameterValue::F32(2.0)),
        ]),
        GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            other_parameter_ids[0],
            GraphParameterValue::F32(1.0),
        )]),
        GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            first_id,
            GraphParameterValue::F32(f32::NAN),
        )]),
        GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            first_id,
            GraphParameterValue::F32(33.0),
        )]),
        GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            first_id,
            GraphParameterValue::F32x2([1.0, 2.0]),
        )]),
    ];

    for (index, snapshot) in invalid.into_iter().enumerate() {
        if let Ok(snapshot) = snapshot {
            let result = session.submit_with_parameters(
                frame(index as u64, 0.0),
                vec![20, 40, 60, 77],
                snapshot,
            );
            assert!(
                result.is_err(),
                "invalid parameter case {index} must be rejected"
            );
        }
        assert_eq!(
            session.pending_len(),
            0,
            "case {index} must not enqueue work"
        );
    }

    let valid = GraphParameterSnapshot::try_new(vec![
        GraphParameterUpdate::new(parameter_ids[0], GraphParameterValue::F32(1.0)),
        GraphParameterUpdate::new(parameter_ids[1], GraphParameterValue::F32(0.0)),
    ])
    .unwrap();
    session
        .submit_with_parameters(frame(99, 1.0), vec![20, 40, 60, 77], valid)
        .unwrap();
    let completed = next_frame(&mut session);
    assert_eq!(completed.descriptor.index, 99);
    assert_eq!(
        completed.pixels,
        expected_exposure_chain([20, 40, 60, 77], 1.0, 0.0),
        "rejected updates must not affect the next valid frame"
    );
}
