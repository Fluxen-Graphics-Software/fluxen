#![cfg(feature = "wgpu")]

mod support;

use fluxen::graph::{
    GraphError, GraphSession, ProcessingSessionError, RenderGraph, SessionCapability, SobelNode,
};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, Frame, FrameDesc, ImageBuffer, ResourceDimension,
    TextureDesc, TextureUsage, Timestamp,
};
use support::session_or_skip;

#[test]
fn sobel_accepts_real_frames_without_an_initial_upload() {
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    };
    let edge = vec![0, 0, 0, 64, 255, 255, 255, 128, 255, 255, 255, 255];
    let first = Frame::new(
        ImageBuffer::rgba8(3, 1, edge, color).unwrap(),
        7,
        Timestamp(0.28),
    )
    .unwrap();
    let image = first.descriptor().image;
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = graph.attach(SobelNode::new(input)).unwrap();
    let output_image = graph.texture_desc(output).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::for_frames(graph, input, output, 1))
    else {
        return;
    };
    assert_eq!(session.output_descriptor(), output_image);
    assert_eq!(
        session
            .known_payload_estimate()
            .unwrap()
            .retained_upload_capacity_bytes,
        12
    );

    let mut wrong = first.descriptor();
    wrong.image.extent.width = 1;
    wrong.image.extent.height = 3;
    assert!(matches!(
        session.submit(wrong, vec![0; 12]),
        Err(ProcessingSessionError::InputDescriptorMismatch { expected, actual })
            if expected == image && actual == wrong.image
    ));
    assert_eq!(session.pending_len(), 0);

    let result = session.process_frame(first).unwrap();
    assert_eq!(result.index, 7);
    assert_eq!(result.timestamp, Timestamp(0.28));
    assert_eq!(result.image.color, color);
    assert_eq!(
        result.image.pixels,
        [255, 255, 255, 64, 255, 255, 255, 128, 0, 0, 0, 255]
    );

    let flat = vec![42, 42, 42, 17, 42, 42, 42, 33, 42, 42, 42, 99];
    let second = Frame::new(
        ImageBuffer::rgba8(3, 1, flat, color).unwrap(),
        8,
        Timestamp(0.32),
    )
    .unwrap();
    let descriptor = second.descriptor();
    session.submit(descriptor, second.image.pixels).unwrap();
    assert!(matches!(
        session.submit(descriptor, vec![0; 12]),
        Err(ProcessingSessionError::QueueFull { capacity: 1 })
    ));
    assert!(matches!(
        session.process(descriptor, vec![0; 12]),
        Err(ProcessingSessionError::SessionBusy { pending: 1 })
    ));
    let completed = session.finish().unwrap();
    assert_eq!(completed.len(), 1);
    let result = &completed[0];
    assert_eq!(
        result.descriptor,
        FrameDesc {
            image: output_image,
            ..descriptor
        }
    );
    assert_eq!(result.pixels, [0, 0, 0, 17, 0, 0, 0, 33, 0, 0, 0, 99]);
    assert_eq!(session.pending_len(), 0);
}

#[test]
fn existing_upload_is_replaced_by_submitted_pixels() {
    let mut graph = RenderGraph::new();
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::SAMPLED);
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1, 2, 3, 4]).unwrap();
    let Some(mut session) = session_or_skip(GraphSession::for_frames(graph, input, input, 1))
    else {
        return;
    };
    assert_eq!(
        session
            .known_payload_estimate()
            .unwrap()
            .retained_upload_capacity_bytes,
        4
    );
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        index: 0,
        timestamp: Timestamp(0.0),
    };
    let result = session.process(descriptor, vec![5, 6, 7, 8]).unwrap();
    assert_eq!(result.pixels, [5, 6, 7, 8]);
}

#[test]
fn invalid_bindings_fail_before_backend_setup() {
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::SAMPLED);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let foreign = RenderGraph::new().import_texture(image).unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, foreign, input, 1),
        Err(ProcessingSessionError::Graph(GraphError::UnknownTexture { texture }))
            if texture == foreign
    ));

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![1; 4]).unwrap();
    graph.add_upload(input, vec![2; 4]).unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, input, input, 1),
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::MultipleDynamicInputUploads
        })
    ));

    for (image, expected) in [
        (
            TextureDesc {
                dimension: ResourceDimension::D3,
                ..image
            },
            SessionCapability::InputDimension,
        ),
        (
            TextureDesc {
                mip_levels: 2,
                ..image
            },
            SessionCapability::InputTopology,
        ),
        (
            TextureDesc {
                array_layers: 2,
                ..image
            },
            SessionCapability::InputTopology,
        ),
    ] {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).unwrap();
        assert!(
            matches!(
                GraphSession::for_frames(graph, input, input, 1),
                Err(ProcessingSessionError::UnsupportedCapability { capability })
                    if capability == expected
            ),
            "expected {expected:?} for {image:?}"
        );
    }
}

#[test]
fn oversized_inputs_fail_before_allocation_or_backend_setup() {
    let usage = TextureUsage::COPY_DST | TextureUsage::SAMPLED;
    let overflow = TextureDesc::rgba8_2d(u32::MAX, u32::MAX, usage);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(overflow).unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, input, input, 0),
        Err(ProcessingSessionError::QueueFull { capacity: 0 })
    ));
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(overflow).unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, input, input, 1),
        Err(ProcessingSessionError::InputLength {
            expected: usize::MAX,
            actual: 0
        })
    ));

    let mut graph = RenderGraph::new();
    #[cfg(target_pointer_width = "64")]
    let image = TextureDesc::rgba8_2d(1 << 31, 1 << 30, TextureUsage::SAMPLED);
    #[cfg(target_pointer_width = "32")]
    let image = TextureDesc::rgba8_2d(1 << 14, 1 << 15, TextureUsage::SAMPLED);
    let input = graph.import_texture(image).unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, input, input, 1),
        Err(ProcessingSessionError::Graph(GraphError::MissingTextureUsage {
            texture,
            required: TextureUsage::COPY_DST
        })) if texture == input
    ));

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc { usage, ..image })
        .unwrap();
    assert!(matches!(
        GraphSession::for_frames(graph, input, input, 1),
        Err(ProcessingSessionError::Graph(GraphError::UploadTooLarge { texture }))
            if texture == input
    ));
}

#[test]
fn frame_session_finishes_with_exact_scalar_depth_bytes() {
    use fluxen::graph::{ComputePass, ShaderId};
    use fluxen::prelude::PixelFormat;

    let mut graph = RenderGraph::new();
    let image = TextureDesc::rgba8_2d(2, 1, TextureUsage::COPY_DST | TextureUsage::SAMPLED);
    let input = graph.import_texture(image).unwrap();
    let depth = TextureDesc {
        format: PixelFormat::R32Float,
        usage: TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ..image
    };
    let output = graph.create_texture(depth).unwrap();
    let shader = ShaderId::new("test.scalar.depth");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
        @group(0) @binding(0) var source: texture_2d<f32>;
        @group(0) @binding(1) var result: texture_storage_2d<r32float, write>;
        @compute @workgroup_size(16, 16, 1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if any(id.xy >= textureDimensions(result)) { return; }
            let xy = vec2<i32>(id.xy);
            let z = select(0.25, 0.75, textureLoad(source, xy, 0).a > 0.5);
            textureStore(result, xy, vec4<f32>(z));
        }
    "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "scalar depth".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let Some(mut session) = session_or_skip(GraphSession::for_frames(graph, input, output, 1))
    else {
        return;
    };
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.5),
        index: 12,
    };
    session
        .submit(descriptor, vec![255, 0, 0, 0, 0, 0, 255, 255])
        .unwrap();
    let completed = session.finish().unwrap();
    assert_eq!(completed.len(), 1);
    assert_eq!(
        completed[0].descriptor,
        FrameDesc {
            image: depth,
            ..descriptor
        }
    );
    assert_eq!(
        completed[0].pixels,
        [0.25_f32.to_le_bytes(), 0.75_f32.to_le_bytes()].concat()
    );
    assert_eq!(session.pending_len(), 0);
}
