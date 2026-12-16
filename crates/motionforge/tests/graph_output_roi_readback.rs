#![cfg(feature = "wgpu")]

use motionforge::graph::{BlurNode, GraphOutputs, OutputBinding, OutputResource, SobelNode};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GaussianBlur, GraphOutputValue, GraphSession,
    OutputReadbackRegion, OutputReadbackRegionError, ProcessingSessionError, RenderGraph, Roi,
    TextureDesc, TextureUsage, Timestamp, blur_rgba8, sobel_rgba8,
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const REGION: Roi = Roi {
    x: 5,
    y: 3,
    width: 7,
    height: 5,
};

fn descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn frame() -> FrameDesc {
    FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn inputs() -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            let value = (index * 37 % 251) as u8;
            [value, value.wrapping_add(31), value.wrapping_add(79), 255]
        })
        .collect()
}

fn crop_rgba8(pixels: &[u8], roi: Roi) -> Vec<u8> {
    let mut crop = Vec::with_capacity((roi.width * roi.height * 4) as usize);
    for y in roi.y..roi.y + roi.height {
        let start = ((y * WIDTH + roi.x) * 4) as usize;
        let end = start + (roi.width * 4) as usize;
        crop.extend_from_slice(&pixels[start..end]);
    }
    crop
}

fn next_batch(session: &mut GraphSession) -> motionforge::GraphOutputBatch {
    loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            return batch;
        }
        std::thread::yield_now();
    }
}

#[test]
fn selected_intermediate_roi_matches_cpu_crop_and_full_readback_stays_unchanged() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let edge = graph.attach(SobelNode::new(input)).unwrap();
    let edge_blur = graph
        .attach(BlurNode::new(edge, GaussianBlur::new(2, 1.0).unwrap()))
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "edge",
        OutputResource::Texture(edge),
    )])
    .unwrap();
    let mut session = match GraphSession::new_with_selectable_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(error))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("skipping regional graph output test: {error}");
            return;
        }
        Err(error) => panic!("regional graph session construction failed: {error}"),
    };

    session
        .set_output_readback_regions(&[OutputReadbackRegion::new("edge", REGION)])
        .unwrap();
    let source = inputs();
    session.submit_outputs(frame(), source.clone()).unwrap();
    let output = next_batch(&mut session).outputs.remove(0);
    assert_eq!(output.resource, OutputResource::Texture(edge));
    let GraphOutputValue::TextureRegion {
        descriptor,
        region,
        pixels,
    } = output.value
    else {
        panic!("regional image output must use the typed texture-region variant");
    };
    assert_eq!(region, REGION);
    assert_eq!(descriptor.extent.width, WIDTH);
    assert_eq!(descriptor.extent.height, HEIGHT);
    assert_eq!(pixels.len(), (REGION.width * REGION.height * 4) as usize);
    let cpu_edges = sobel_rgba8(&source, WIDTH, HEIGHT).unwrap();
    assert_pixels_close(&pixels, &crop_rgba8(&cpu_edges, REGION), 2, "Sobel ROI");

    session.set_output_readback_regions(&[]).unwrap();
    session
        .select_outputs(
            GraphOutputs::try_new(vec![OutputBinding::new(
                "edge_blur",
                OutputResource::Texture(edge_blur),
            )])
            .unwrap(),
        )
        .unwrap();
    session.submit_outputs(frame(), source.clone()).unwrap();
    let full_output = next_batch(&mut session).outputs.remove(0);
    let GraphOutputValue::Texture { pixels, .. } = full_output.value else {
        panic!("ordinary image output must remain a typed texture value");
    };
    let expected_edges = sobel_rgba8(&source, WIDTH, HEIGHT).unwrap();
    let expected = blur_rgba8(
        &expected_edges,
        WIDTH,
        HEIGHT,
        GaussianBlur::new(2, 1.0).unwrap(),
    )
    .unwrap();
    assert_pixels_close(&pixels, &expected, 4, "full Blur(Sobel(input))");
}

#[test]
fn invalid_or_pending_readback_regions_do_not_change_configuration() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let edge = graph.attach(SobelNode::new(input)).unwrap();
    let mut session = match GraphSession::new_with_selectable_outputs(
        graph,
        input,
        GraphOutputs::try_new(vec![OutputBinding::new(
            "edge",
            OutputResource::Texture(edge),
        )])
        .unwrap(),
        1,
    ) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(error))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("skipping regional validation test: {error}");
            return;
        }
        Err(error) => panic!("regional validation session construction failed: {error}"),
    };
    assert!(matches!(
        session.set_output_readback_regions(&[OutputReadbackRegion::new(
            "edge",
            Roi::new(16, 12, 2, 1).unwrap(),
        )]),
        Err(ProcessingSessionError::OutputReadbackRegion(
            OutputReadbackRegionError::OutOfBounds { .. }
        ))
    ));
    assert!(matches!(
        session.set_output_readback_regions(&[OutputReadbackRegion::new("missing", REGION)]),
        Err(ProcessingSessionError::OutputReadbackRegion(
            OutputReadbackRegionError::UnknownOutput { .. }
        ))
    ));
    assert!(matches!(
        session.set_output_readback_regions(&[
            OutputReadbackRegion::new("edge", REGION),
            OutputReadbackRegion::new("edge", REGION),
        ]),
        Err(ProcessingSessionError::OutputReadbackRegion(
            OutputReadbackRegionError::DuplicateOutput { .. }
        ))
    ));

    session.submit_outputs(frame(), inputs()).unwrap();
    assert!(matches!(
        session.set_output_readback_regions(&[]),
        Err(ProcessingSessionError::SessionBusy { .. })
    ));
}

fn assert_pixels_close(actual: &[u8], expected: &[u8], tolerance: u8, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} byte length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.abs_diff(*expected) <= tolerance,
            "{label} byte {index}: GPU={actual}, CPU={expected}, tolerance={tolerance}"
        );
    }
}
