#![cfg(feature = "wgpu")]

use motionforge::graph::{BlurNode, GraphOutputs, OutputBinding, OutputResource, SobelNode};
use motionforge::{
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
            alpha_mode: motionforge::AlphaMode::Opaque,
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

fn outputs(name: &str, texture: motionforge::TextureId) -> GraphOutputs {
    GraphOutputs::try_new(vec![OutputBinding::new(
        name,
        OutputResource::Texture(texture),
    )])
    .unwrap()
}

fn next_batch(session: &mut GraphSession) -> motionforge::GraphOutputBatch {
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

    let mut session = match GraphSession::new_with_selectable_outputs(
        graph,
        input,
        outputs(EDGE_OUTPUT, edge),
        1,
    ) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(error))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("skipping selectable graph output test: {error}");
            return;
        }
        Err(error) => panic!("selectable output session construction failed: {error}"),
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
