#![cfg(feature = "wgpu")]

use std::time::{Duration, Instant};

use fluxen::{
    GraphOutputBatch, GraphOutputValue, GraphSession, ProcessingSessionError, Roi,
    algorithms::{AffineWarp, ChannelShuffle, RgbaChannel, ShuffleSource},
    graph::{
        AffineWarpNode, GraphInputs, GraphPreviewGeometry, GraphPreviewRequest, GraphSessionInput,
        InputBinding, InputResource, OutputResource, RenderGraph, ReportValue, ShuffleNode,
        TextureId,
    },
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, GraphError, TextureDesc,
        TextureUsage, Timestamp,
    },
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const SOURCE_EXTENT: Extent = Extent::new_2d(WIDTH, HEIGHT);
const RENDERED_ROI: Roi = Roi {
    x: 3,
    y: 2,
    width: 11,
    height: 9,
};
const SOURCE_ROI: Roi = Roi {
    x: 7,
    y: 4,
    width: 5,
    height: 4,
};

fn source_graph() -> (RenderGraph, GraphInputs, FrameDesc, TextureId) {
    let mut graph = RenderGraph::new();
    let image = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let source = graph.import_texture(image).unwrap();
    let inputs = GraphInputs::try_new(vec![InputBinding::new(
        "source",
        InputResource::Texture(source),
    )])
    .unwrap();
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(7.0 / 24.0),
        index: 7,
    };
    (graph, inputs, frame, source)
}

fn source_pixel(x: u32, y: u32) -> [u8; 4] {
    [
        (x * 13 + y * 7) as u8,
        (x * 5 + y * 19) as u8,
        (x * 23 + y * 3) as u8,
        (x * 7 + y * 5 + 41) as u8,
    ]
}

fn pixel_grid(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let mut output = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            output.extend_from_slice(&pixel(x, y));
        }
    }
    output
}

fn attach_affine(
    graph: &mut RenderGraph,
    source: TextureId,
    x: [f32; 3],
    y: [f32; 3],
    extent: Extent,
) -> TextureId {
    graph
        .attach(AffineWarpNode::new(source, AffineWarp::new(x, y)).with_output_extent(extent))
        .unwrap()
}

fn attach_roi(graph: &mut RenderGraph, source: TextureId) -> TextureId {
    attach_affine(
        graph,
        source,
        [1.0, 0.0, RENDERED_ROI.x as f32],
        [0.0, 1.0, RENDERED_ROI.y as f32],
        Extent::new_2d(RENDERED_ROI.width, RENDERED_ROI.height),
    )
}

fn session_or_skip(
    graph: RenderGraph,
    inputs: GraphInputs,
    request: GraphPreviewRequest,
) -> Option<GraphSession> {
    match GraphSession::new_for_preview(graph, inputs, "source", request, 1) {
        Ok(session) => Some(session),
        Err(ProcessingSessionError::Backend(
            error @ fluxen::wgpu::WgpuBackendError::Context(_),
        )) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP: selected preview requires a working wgpu backend: {error}");
            None
        }
        Err(error) => panic!("create host-neutral preview session: {error}"),
    }
}

fn render(session: &mut GraphSession, frame: FrameDesc, selected: TextureId) -> GraphOutputBatch {
    let source = pixel_grid(WIDTH, HEIGHT, source_pixel);
    session
        .submit_inputs(
            frame,
            &[GraphSessionInput {
                name: "source",
                pixels: &source,
            }],
        )
        .expect("submit original-sized source input");
    let start = Instant::now();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "preview did not complete"
        );
        std::thread::yield_now();
    };
    assert_eq!(
        batch.descriptor, frame,
        "the primary frame metadata is preserved verbatim"
    );
    let [output] = batch.outputs.as_slice() else {
        panic!("the preview must return exactly one selected output");
    };
    assert_eq!(output.name, "preview");
    assert_eq!(output.resource, OutputResource::Texture(selected));
    assert_eq!(
        batch.report.host_input_bytes,
        ReportValue::Available(source.len() as u64)
    );
    batch
}

#[test]
fn full_preview_executes_only_the_selected_branch() {
    let (mut graph, inputs, frame, source) = source_graph();
    let selected = graph
        .attach(ShuffleNode::new(
            source,
            ChannelShuffle::identity()
                .with_red(ShuffleSource::Primary(RgbaChannel::Blue))
                .with_blue(ShuffleSource::Primary(RgbaChannel::Red)),
        ))
        .unwrap();
    let unrelated_extent = Extent::new_2d(193, 127);
    let unrelated = attach_affine(
        &mut graph,
        source,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        unrelated_extent,
    );
    assert_ne!(selected, unrelated);

    let request = GraphPreviewRequest {
        texture: selected,
        original_extent: SOURCE_EXTENT,
        geometry: GraphPreviewGeometry::Full,
    };
    let Some(mut session) = session_or_skip(graph, inputs, request) else {
        return;
    };
    let plan_bytes = session
        .known_payload_estimate()
        .unwrap()
        .in_flight_plan_bytes;
    assert!(
        plan_bytes < u64::from(unrelated_extent.width * unrelated_extent.height * 4),
        "selected plan must not retain the large unrelated texture: {plan_bytes} bytes",
    );
    let batch = render(&mut session, frame, selected);
    let GraphOutputValue::Texture { descriptor, pixels } = &batch.outputs[0].value else {
        panic!("Full preview should return the complete selected texture");
    };
    assert_eq!(descriptor.extent, SOURCE_EXTENT);
    assert_eq!(
        *pixels,
        pixel_grid(WIDTH, HEIGHT, |x, y| {
            let [r, g, b, a] = source_pixel(x, y);
            [b, g, r, a]
        })
    );
    assert_eq!(
        batch.report.host_output_bytes,
        ReportValue::Available(u64::from(WIDTH * HEIGHT * 4))
    );
}

#[test]
fn half_preview_reads_the_host_prepared_odd_extent_once() {
    let (mut graph, inputs, frame, source) = source_graph();
    // The selected full branch covers a 15x11 interior of the 17x13 supplied primary.
    // This graph explicitly picks one source sample every two pixels as its half-quality policy.
    let original = Extent::new_2d(15, 11);
    let half = Extent::new_2d(8, 6);
    let selected = attach_affine(&mut graph, source, [2.0, 0.0, 1.0], [0.0, 2.0, 1.0], half);
    let request = GraphPreviewRequest {
        texture: selected,
        original_extent: original,
        geometry: GraphPreviewGeometry::Half,
    };
    let Some(mut session) = session_or_skip(graph, inputs, request) else {
        return;
    };
    let batch = render(&mut session, frame, selected);
    let GraphOutputValue::Texture { descriptor, pixels } = &batch.outputs[0].value else {
        panic!("Half preview should return its prepared texture without another resize");
    };
    assert_eq!(descriptor.extent, half);
    assert_eq!(
        *pixels,
        pixel_grid(half.width, half.height, |x, y| source_pixel(
            2 * x + 1,
            2 * y + 1
        ))
    );
    assert_eq!(
        batch.report.host_output_bytes,
        ReportValue::Available(u64::from(half.width * half.height * 4))
    );
}

#[test]
fn regional_preview_translates_original_pixels_to_the_host_prepared_texture() {
    let (mut graph, inputs, frame, source) = source_graph();
    let selected = attach_roi(&mut graph, source);
    let request = GraphPreviewRequest {
        texture: selected,
        original_extent: SOURCE_EXTENT,
        geometry: GraphPreviewGeometry::Region {
            source_roi: SOURCE_ROI,
            rendered_roi: RENDERED_ROI,
        },
    };
    let Some(mut session) = session_or_skip(graph, inputs, request) else {
        return;
    };
    let batch = render(&mut session, frame, selected);
    let GraphOutputValue::TextureRegion {
        descriptor,
        region,
        pixels,
    } = &batch.outputs[0].value
    else {
        panic!("regional preview should use the existing typed region readback");
    };
    assert_eq!(descriptor.extent, Extent::new_2d(11, 9));
    assert_eq!(*region, Roi::new(4, 2, 5, 4).unwrap());
    assert_eq!(
        *pixels,
        pixel_grid(SOURCE_ROI.width, SOURCE_ROI.height, |x, y| source_pixel(
            SOURCE_ROI.x + x,
            SOURCE_ROI.y + y
        ))
    );
    assert_eq!(
        batch.report.host_output_bytes,
        ReportValue::Available(5 * 4 * 4)
    );
}

#[test]
fn preview_session_rejects_invalid_geometry_and_foreign_textures() {
    for (original_extent, geometry, label) in [
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Full,
            "prepared crop cannot be Full",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Half,
            "prepared crop does not match half extent",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Region {
                source_roi: Roi::new(2, 2, 1, 1).unwrap(),
                rendered_roi: RENDERED_ROI,
            },
            "source ROI does not lie inside the rendered ROI",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Region {
                source_roi: SOURCE_ROI,
                rendered_roi: Roi::new(7, 2, 11, 9).unwrap(),
            },
            "rendered ROI extends past the original extent",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Region {
                source_roi: SOURCE_ROI,
                rendered_roi: Roi::new(3, 2, 10, 9).unwrap(),
            },
            "rendered ROI extent differs from the selected texture",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Region {
                source_roi: Roi {
                    width: 0,
                    ..SOURCE_ROI
                },
                rendered_roi: RENDERED_ROI,
            },
            "empty source ROI",
        ),
        (
            SOURCE_EXTENT,
            GraphPreviewGeometry::Region {
                source_roi: Roi {
                    x: u32::MAX,
                    ..SOURCE_ROI
                },
                rendered_roi: RENDERED_ROI,
            },
            "overflowing source ROI",
        ),
    ] {
        let (mut graph, inputs, _, source) = source_graph();
        let texture = attach_roi(&mut graph, source);
        let request = GraphPreviewRequest {
            texture,
            original_extent,
            geometry,
        };
        assert!(
            matches!(
                GraphSession::new_for_preview(graph, inputs, "source", request, 1),
                Err(ProcessingSessionError::PreviewGeometry(_))
            ),
            "expected a typed preview geometry rejection: {label}"
        );
    }

    let (graph, inputs, _, _) = source_graph();
    let (_, _, _, foreign) = source_graph();
    let request = GraphPreviewRequest {
        texture: foreign,
        original_extent: SOURCE_EXTENT,
        geometry: GraphPreviewGeometry::Full,
    };
    assert!(matches!(
        GraphSession::new_for_preview(graph, inputs, "source", request, 1),
        Err(ProcessingSessionError::Graph(GraphError::UnknownTexture { texture })) if texture == foreign
    ));
}
