#![cfg(feature = "wgpu")]

mod support;
use support::session_or_skip;

use fluxen::graph::{
    GraphInputs, GraphSessionInput, InputBinding, InputResource, OutputBinding, OutputResource,
    TextureCopyNode,
};
use fluxen::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, GraphOutputValue, GraphOutputs,
    GraphSession, PixelFormat, ProcessingSessionError, RenderGraph, ResourceDimension, TextureDesc,
    TextureUsage, Timestamp,
};

fn scalar_desc(width: u32, height: u32, format: PixelFormat) -> TextureDesc {
    TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(width, height),
        format,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        mip_levels: 1,
        array_layers: 1,
    }
}

fn frame(width: u32, height: u32, index: u64) -> FrameDesc {
    FrameDesc {
        image: scalar_desc(width, height, PixelFormat::R16Float),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64 / 24.0),
        index,
    }
}

fn half_payload(pixels: usize, variant: usize) -> Vec<u8> {
    (0..pixels)
        .flat_map(|index| {
            let values = [
                [0x0000_u16, 0x3c00, 0xc000, 0x4300, 0xbc00],
                [0x4000_u16, 0x3800, 0xc400, 0x4700, 0xb800],
            ];
            values[variant][index % values[variant].len()].to_le_bytes()
        })
        .collect()
}

fn float_payload(pixels: usize, seed: f32) -> Vec<u8> {
    (0..pixels)
        .flat_map(|index| {
            let values = [0.0_f32, 1.0, -2.0, 3.5, -1.0];
            (values[index % values.len()] + seed).to_le_bytes()
        })
        .collect()
}

fn create_session(
    width: u32,
    height: u32,
    capacity: usize,
) -> Result<GraphSession, ProcessingSessionError> {
    create_session_with_descriptors(
        scalar_desc(width, height, PixelFormat::R16Float),
        scalar_desc(width, height, PixelFormat::R32Float),
        capacity,
    )
}

fn create_session_with_descriptors(
    half_descriptor: TextureDesc,
    float_descriptor: TextureDesc,
    capacity: usize,
) -> Result<GraphSession, ProcessingSessionError> {
    let mut graph = RenderGraph::new();
    let half = graph.import_texture(half_descriptor).unwrap();
    let float = graph.import_texture(float_descriptor).unwrap();
    let half_copy = graph.attach(TextureCopyNode::new(half)).unwrap();
    let float_copy = graph.attach(TextureCopyNode::new(float)).unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("half", InputResource::Texture(half)),
        InputBinding::new("float", InputResource::Texture(float)),
    ])
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("half-copy", OutputResource::Texture(half_copy)),
        OutputBinding::new("float-copy", OutputResource::Texture(float_copy)),
    ])
    .unwrap();
    GraphSession::new_with_inputs(graph, inputs, "half", outputs, capacity)
}

fn create_session_without_copy_nodes(
    half_descriptor: TextureDesc,
    float_descriptor: TextureDesc,
) -> Result<GraphSession, ProcessingSessionError> {
    let mut graph = RenderGraph::new();
    let half = graph.import_texture(half_descriptor).unwrap();
    let float = graph.import_texture(float_descriptor).unwrap();
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("half", InputResource::Texture(half)),
        InputBinding::new("float", InputResource::Texture(float)),
    ])
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("half", OutputResource::Texture(half)),
        OutputBinding::new("float", OutputResource::Texture(float)),
    ])
    .unwrap();
    GraphSession::new_with_inputs(graph, inputs, "half", outputs, 1)
}

fn next_batch(session: &mut GraphSession) -> fluxen::GraphOutputBatch {
    loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            return batch;
        }
        std::thread::yield_now();
    }
}

fn assert_batch(
    batch: &fluxen::GraphOutputBatch,
    index: u64,
    half_expected: &[u8],
    float_expected: &[u8],
) {
    assert_eq!(batch.descriptor.image.format, PixelFormat::R16Float);
    assert_eq!(batch.descriptor.index, index);
    assert_eq!(batch.descriptor.timestamp, Timestamp(index as f64 / 24.0));
    assert_eq!(batch.outputs.len(), 2);
    assert_eq!(batch.outputs[0].name, "half-copy");
    assert_eq!(batch.outputs[1].name, "float-copy");
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { descriptor, pixels }
            if descriptor.format == PixelFormat::R16Float && pixels == half_expected
    ));
    assert!(matches!(
        &batch.outputs[1].value,
        GraphOutputValue::Texture { descriptor, pixels }
            if descriptor.format == PixelFormat::R32Float && pixels == float_expected
    ));
}

#[test]
fn mixed_scalar_uploads_copy_exact_bytes_at_tiny_and_partial_extents() {
    for (width, height) in [(1, 1), (17, 9)] {
        let Some(mut session) = session_or_skip(create_session(width, height, 1)) else {
            return;
        };
        let pixels = (width * height) as usize;
        let half = half_payload(pixels, 0);
        let float = float_payload(pixels, 10.0);
        session
            .submit_inputs(
                frame(width, height, 13),
                &[
                    GraphSessionInput {
                        name: "half",
                        pixels: &half,
                    },
                    GraphSessionInput {
                        name: "float",
                        pixels: &float,
                    },
                ],
            )
            .unwrap_or_else(|error| {
                panic!("mixed scalar inputs must validate against their own descriptors: {error}")
            });
        assert_batch(&next_batch(&mut session), 13, &half, &float);
    }
}

#[test]
fn mixed_scalar_submissions_are_fifo_and_bad_later_plane_does_not_poison_retry() {
    let width = 17;
    let height = 9;
    let Some(mut session) = session_or_skip(create_session(width, height, 2)) else {
        return;
    };
    let pixels = (width * height) as usize;
    let retained_half = half_payload(pixels, 0);
    let retained_float = float_payload(pixels, 1.0);
    let attempted_half = half_payload(pixels, 1);
    let attempted_float = float_payload(pixels, 4.0);

    session
        .submit_inputs(
            frame(width, height, 20),
            &[
                GraphSessionInput {
                    name: "half",
                    pixels: &retained_half,
                },
                GraphSessionInput {
                    name: "float",
                    pixels: &retained_float,
                },
            ],
        )
        .unwrap();
    let before = session.known_payload_estimate().unwrap();
    let malformed_float = &attempted_float[..attempted_float.len() - 1];
    let submit = |session: &mut GraphSession, float: &[u8]| {
        session.submit_inputs(
            frame(width, height, 21),
            &[
                GraphSessionInput {
                    name: "half",
                    pixels: &attempted_half,
                },
                GraphSessionInput {
                    name: "float",
                    pixels: float,
                },
            ],
        )
    };
    assert!(matches!(
        submit(&mut session, malformed_float),
        Err(ProcessingSessionError::InputLength { expected, actual })
            if expected == attempted_float.len() && actual == malformed_float.len()
    ));
    assert_eq!(session.pending_len(), 1);
    assert_eq!(session.known_payload_estimate().unwrap(), before);
    assert_batch(
        &next_batch(&mut session),
        20,
        &retained_half,
        &retained_float,
    );
    assert_eq!(session.pending_len(), 0);
    let before = session.known_payload_estimate().unwrap();
    assert!(matches!(
        session.submit(frame(width, height, 21), attempted_half.clone()),
        Err(ProcessingSessionError::NamedInputMismatch {
            index: 1,
            expected: Some(name),
            actual: None,
        }) if name == "float"
    ));
    assert_eq!(session.pending_len(), 0);
    assert_eq!(session.known_payload_estimate().unwrap(), before);

    submit(&mut session, &attempted_float).unwrap();
    assert_batch(
        &next_batch(&mut session),
        21,
        &attempted_half,
        &attempted_float,
    );

    let half_1 = half_payload(pixels, 0);
    let float_1 = float_payload(pixels, 1.0);
    let half_2 = half_payload(pixels, 1);
    let float_2 = float_payload(pixels, 4.0);
    for (index, half, float) in [(22, &half_1, &float_1), (23, &half_2, &float_2)] {
        session
            .submit_inputs(
                frame(width, height, index),
                &[
                    GraphSessionInput {
                        name: "half",
                        pixels: half,
                    },
                    GraphSessionInput {
                        name: "float",
                        pixels: float,
                    },
                ],
            )
            .unwrap();
    }
    assert_eq!(session.pending_len(), 2);
    assert_batch(&next_batch(&mut session), 22, &half_1, &float_1);
    assert_batch(&next_batch(&mut session), 23, &half_2, &float_2);
}

#[test]
fn mixed_scalar_session_rejects_mismatched_extents() {
    let half_descriptor = scalar_desc(17, 9, PixelFormat::R16Float);
    let float_descriptor = scalar_desc(16, 9, PixelFormat::R32Float);
    assert!(create_session_without_copy_nodes(half_descriptor, float_descriptor).is_err());
}

#[test]
fn mixed_scalar_session_rejects_texture_arrays() {
    let half_descriptor = scalar_desc(17, 9, PixelFormat::R16Float);
    let mut float_descriptor = scalar_desc(17, 9, PixelFormat::R32Float);
    float_descriptor.array_layers = 2;
    assert!(create_session_without_copy_nodes(half_descriptor, float_descriptor).is_err());
}
