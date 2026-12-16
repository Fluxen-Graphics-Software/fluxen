#![cfg(feature = "wgpu")]

use std::collections::BTreeMap;

use motionforge::algorithms::add_object_contour_edge_page_to_graph;
use motionforge::algorithms::add_object_label_contour_edges_from_labels_to_graph;
use motionforge::algorithms::add_object_label_contour_edges_sparse_slots_to_graph;
use motionforge::algorithms::{GpuContourPoint, GpuContourRing, add_object_contour_edges_to_graph};
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};
use motionforge::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, FrameDesc,
    GraphOutputValue, GraphOutputs, GraphSession, OutputBinding, OutputResource, Timestamp,
};

#[test]
fn contour_stream_node_accepts_runtime_convergent_pointer_jumping() {
    use motionforge::graph::{ObjectMarkerComponentSolver, ObjectMarkerConfig, ObjectMarkerNode};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let node = ObjectMarkerNode::for_contour_stream(
        input,
        ObjectMarkerConfig {
            component_solver: ObjectMarkerComponentSolver::PointerJumping,
            ..ObjectMarkerConfig::default()
        },
    );

    let output = graph
        .attach(node.expect("runtime-convergent pointer jumping is streamable"))
        .unwrap();
    assert!(output.contours.is_none());
    let plan = graph.finish().unwrap();
    assert_eq!(plan.runtime_repeat_regions().len(), 3);
    assert_ne!(
        plan.runtime_repeat_regions()[0].condition_buffer,
        plan.runtime_repeat_regions()[1].condition_buffer,
        "foreground and marker pointer-jump stages have distinct completion status"
    );
}

#[test]
fn contour_stream_node_forces_legacy_contours_off() {
    use motionforge::graph::{ObjectMarkerConfig, ObjectMarkerNode};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(
            ObjectMarkerNode::for_contour_stream(input, ObjectMarkerConfig::default())
                .expect("the synchronous solver is supported by contour streaming"),
        )
        .unwrap();
    assert!(output.contours.is_none());

    let plan = graph.finish().unwrap();
    assert!(
        plan.passes().iter().all(|pass| {
            let shader = match pass {
                motionforge::graph::Pass::Compute(pass) => pass.shader.as_str(),
                motionforge::graph::Pass::BufferCompute(pass) => pass.shader.as_str(),
                motionforge::graph::Pass::MixedCompute(pass) => pass.shader.as_str(),
                _ => "",
            };
            !shader.contains("object_cell_edges")
        }),
        "stream-specific node must not declare legacy full-frame contour passes"
    );
}

#[test]
fn facade_exposes_incremental_label_band_assembly() {
    use motionforge::algorithms::ObjectContourLabelBandAssembler;

    let (width, height, core_rows) = (7_u32, 5_u32, 2_u32);
    let labels = (0..height)
        .flat_map(|y| (0..width).map(move |x| 2 + 257 * x + 4099 * y))
        .collect::<Vec<u32>>();
    let bytes = labels
        .iter()
        .flat_map(|label| label.to_ne_bytes())
        .collect::<Vec<_>>();
    let row_bytes = (width * 4) as u64;
    let mut assembler = ObjectContourLabelBandAssembler::new(
        width,
        height,
        core_rows,
        row_bytes * u64::from(core_rows),
        284,
    )
    .expect("facade re-exports the bounded label-band assembler");

    assembler.push_range(0, bytes[0..28].to_vec()).unwrap();
    assert!(assembler.next_page().is_none());
    assembler.push_range(28, bytes[28..84].to_vec()).unwrap();
    let page = assembler.next_page().unwrap().unwrap();
    assert_eq!(page.origin, [0, 0]);
    assert_eq!(page.valid_extent, [7, 2]);
    assert_eq!(page.texture_extent, [9, 4]);
    let texel = |x: usize, y: usize| {
        let offset = (y * page.texture_extent[0] as usize + x) * 4;
        u32::from_le_bytes(page.pixels[offset..offset + 4].try_into().unwrap())
    };
    assert_eq!(
        texel(0, 0),
        0,
        "top-left exterior halo is global background"
    );
    assert_eq!(texel(1, 1), 2, "labels retain their full u32 values");
    assert_eq!(texel(7, 1), 1544, "the rightmost image column is preserved");
    assert_eq!(texel(8, 1), 0, "right exterior halo is global background");
    assert_eq!(
        texel(1, 3),
        8200,
        "bottom halo uses the following image row"
    );

    assembler.push_range(84, bytes[84..].to_vec()).unwrap();
    assert_eq!(assembler.next_page().unwrap().unwrap().origin, [0, 2]);
    assembler.finish().unwrap();
    let last = assembler.next_page().unwrap().unwrap();
    assert_eq!(last.origin, [0, 4]);
    assert_eq!(last.valid_extent, [7, 1]);
    assert_eq!(last.texture_extent, [9, 3]);
    assert!(assembler.next_page().is_none());
}

#[test]
fn streamed_label_bands_assemble_and_stitch_a_ring_across_row_seams() {
    use motionforge::algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelBandAssembler,
        add_object_contour_edge_page_to_graph,
    };
    use motionforge::{Access, BufferBinding, BufferOutputStreamEvent, MixedComputePass, ShaderId};

    let (width, height, core_rows) = (5_u32, 5_u32, 1_u32);
    let mask = (0..width * height)
        .map(|pixel| {
            let x = pixel % width;
            let y = pixel / width;
            (1..=3).contains(&x) && (1..=3).contains(&y) && !(x == 2 && y == 2)
        })
        .collect::<Vec<_>>();
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let image_pixels = mask
        .iter()
        .flat_map(|&foreground| [if foreground { 255 } else { 0 }, 0, 0, 255])
        .collect::<Vec<_>>();

    let mut label_graph = RenderGraph::new();
    let input = label_graph.import_texture(image).unwrap();
    label_graph.add_upload(input, image_pixels.clone()).unwrap();
    let labels = label_graph
        .create_buffer(BufferDesc::new(
            u64::from(width * height) * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let label_shader = ShaderId::new("test.streamed-contour-labels");
    label_graph
        .register_wgsl(
            label_shader.clone(),
            r#"
                @group(0) @binding(0) var input_image: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> labels: array<u32>;

                @compute @workgroup_size(16)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x < 25u) {
                        let x = id.x % 5u;
                        let y = id.x / 5u;
                        let sample = textureLoad(input_image, vec2<i32>(i32(x), i32(y)), 0);
                        labels[id.x] = select(0u, 2u, sample.r > 0.5);
                    }
                }
            "#,
        )
        .unwrap();
    label_graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "produce deterministic binary contour labels".into(),
            shader: label_shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, labels, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![labels],
            workgroups: [2, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let mut label_session = match GraphSession::new_buffer_output_stream(
        label_graph,
        input,
        labels,
        BufferRange::new(0, u64::from(width * height) * 4),
        u64::from(width * 4),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for streamed contour-label assembly: {error}");
            }
            eprintln!("skipping streamed contour-label assembly: {error}");
            return;
        }
    };

    let page_texture = TextureDesc::rgba8_2d(
        width + 2,
        core_rows + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut edge_graph = RenderGraph::new();
    let page_input = edge_graph.import_texture(page_texture).unwrap();
    edge_graph
        .add_upload(page_input, vec![0; page_texture.byte_size().unwrap()])
        .unwrap();
    let gpu_page =
        add_object_contour_edge_page_to_graph(&mut edge_graph, page_input, 1 << 20).unwrap();
    assert_eq!(
        (gpu_page.core_width, gpu_page.core_height),
        (width, core_rows)
    );
    let mut edge_session = match GraphSession::new_buffer_output(
        edge_graph,
        page_input,
        gpu_page.buffer,
        BufferRange::new(0, gpu_page.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for streamed contour edge extraction: {error}");
            }
            eprintln!("skipping streamed contour edge extraction: {error}");
            return;
        }
    };

    let input_page_bytes = u64::from(width * core_rows * 4);
    let maximum_host_bytes = input_page_bytes
        + u64::from(width * (core_rows + 1) * 4)
        + u64::from((width + 2) * (core_rows + 2) * 4);
    assert_eq!(maximum_host_bytes, 144);
    let mut assembler = ObjectContourLabelBandAssembler::new(
        width,
        height,
        core_rows,
        input_page_bytes,
        maximum_host_bytes,
    )
    .unwrap();
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        core_rows,
        ContourStitchBudget {
            scratch_bytes: 1 << 20,
            result_bytes: 1 << 20,
        },
    )
    .unwrap();
    let label_frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(77.0),
        index: 77,
    };
    let mut next_input_offset = 0_u64;
    let mut next_output_y = 0_u32;

    label_session
        .submit_buffer(label_frame, image_pixels)
        .unwrap();
    loop {
        match label_session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                assert_eq!(page.descriptor, label_frame);
                assert_eq!(page.range.offset, next_input_offset);
                assert_eq!(page.range.size, input_page_bytes);
                next_input_offset += page.range.size;
                push_owned_label_range(&mut assembler, page);
                drain_assembled_contour_pages(
                    &mut assembler,
                    &gpu_page,
                    &mut edge_session,
                    &mut stitcher,
                    ContourPageStreamConfig {
                        texture: page_texture,
                        image_extent: [width, height],
                        core_rows,
                    },
                    &mut next_output_y,
                );
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor,
                total_bytes,
                page_count,
                graph_submissions,
                continuation_submissions,
                readback_submissions,
            }) => {
                assert_eq!(descriptor, label_frame);
                assert_eq!(total_bytes, u64::from(width * height * 4));
                assert_eq!(page_count, u64::from(height));
                assert_eq!(graph_submissions, 1);
                assert_eq!(continuation_submissions, 0);
                assert_eq!(readback_submissions, u64::from(height));
                break;
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("label stream unexpectedly cancelled")
            }
            None => std::thread::yield_now(),
        }
    }
    assert_eq!(next_input_offset, u64::from(width * height * 4));
    assembler
        .finish()
        .expect("all row bands arrived exactly once");
    drain_assembled_contour_pages(
        &mut assembler,
        &gpu_page,
        &mut edge_session,
        &mut stitcher,
        ContourPageStreamConfig {
            texture: page_texture,
            image_extent: [width, height],
            core_rows,
        },
        &mut next_output_y,
    );
    assert_eq!(
        next_output_y, height,
        "assembled row bands cover the image once"
    );

    let actual = stitcher.finish().unwrap();
    let mut expected = cpu_edge_oracle(width as usize, height as usize, &mask).rings;
    for ring in &mut expected {
        ring.label = Some(2);
    }
    let expected = expected
        .into_iter()
        .map(|ring| {
            let pixel = ring.cycle_id / 4;
            motionforge::algorithms::StitchedContourRing {
                cycle_id: motionforge::algorithms::ContourEdgeIdentity {
                    x: pixel % width,
                    y: pixel / width,
                    direction: (ring.cycle_id % 4) as u8,
                },
                vertices: ring
                    .vertices
                    .into_iter()
                    .map(|point| motionforge::algorithms::StitchedContourPoint {
                        x: point.x,
                        y: point.y,
                    })
                    .collect(),
                signed_area2: i128::from(ring.signed_area2),
                label: ring.label,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual, expected,
        "streamed row-band seam preserves ring and hole topology"
    );
}

#[test]
fn object_marker_labels_stream_into_reused_contour_pages_and_match_whole_graph() {
    use motionforge::BufferOutputStreamEvent;
    use motionforge::algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelBandAssembler,
        add_object_contour_edge_page_to_graph,
    };
    use motionforge::graph::{ObjectMarkerComponentSolver, ObjectMarkerConfig, ObjectMarkerNode};
    use std::collections::BTreeSet;

    let (width, height, core_rows) = (23_u32, 13_u32, 3_u32);
    let pixel_count = u64::from(width) * u64::from(height);
    let label_bytes = pixel_count * 4;
    let total_bytes = (pixel_count + 1) * 4;
    let row_bytes = u64::from(width) * 4;
    let page_bytes = row_bytes * u64::from(core_rows);
    let expected_stream_pages = total_bytes.div_ceil(page_bytes);

    let mask = (0..pixel_count as usize)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            (2..=20).contains(&x)
                && (1..=11).contains(&y)
                && !((8..=14).contains(&x) && (4..=8).contains(&y))
        })
        .collect::<Vec<_>>();
    assert!(
        !mask[(6 * width + 11) as usize],
        "fixture contains a central hole"
    );
    for seam_y in [3_u32, 6, 9] {
        assert!(
            mask[(seam_y * width + 2) as usize],
            "foreground crosses row seam {seam_y}"
        );
    }
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let image_pixels = mask
        .iter()
        .flat_map(|&foreground| {
            let channel = if foreground { 255 } else { 0 };
            [channel, channel, channel, 255]
        })
        .collect::<Vec<_>>();
    let config = ObjectMarkerConfig {
        component_solver: ObjectMarkerComponentSolver::Synchronous,
        component_iteration_budget: 1,
        watershed_iteration_budget: 1,
        include_contours: true,
        ..ObjectMarkerConfig::default()
    };

    let build_graph = || {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(image).unwrap();
        graph.add_upload(input, image_pixels.clone()).unwrap();
        let output = graph
            .attach(
                ObjectMarkerNode::for_contour_stream(input, config)
                    .expect("synchronous component labeling is streamable"),
            )
            .unwrap();
        assert!(output.contours.is_none());
        (graph, input, output.labels_and_status)
    };

    let page_texture = TextureDesc::rgba8_2d(
        width + 2,
        core_rows + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut page_graph = RenderGraph::new();
    let page_input = page_graph.import_texture(page_texture).unwrap();
    page_graph
        .add_upload(page_input, vec![0; page_texture.byte_size().unwrap()])
        .unwrap();
    let gpu_page =
        add_object_contour_edge_page_to_graph(&mut page_graph, page_input, 1 << 20).unwrap();
    let mut page_session = match GraphSession::new_buffer_output(
        page_graph,
        page_input,
        gpu_page.buffer,
        BufferRange::new(0, gpu_page.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for Object Marker contour stream: {error}");
            }
            eprintln!("skipping Object Marker contour stream: {error}");
            return;
        }
    };

    let maximum_host_bytes = page_bytes
        + 4 * u64::from(width) * (u64::from(core_rows) + 1)
        + 4 * u64::from(width + 2) * (u64::from(core_rows) + 2);
    let mut assembler = ObjectContourLabelBandAssembler::new(
        width,
        height,
        core_rows,
        page_bytes,
        maximum_host_bytes,
    )
    .unwrap();
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        core_rows,
        ContourStitchBudget {
            scratch_bytes: 1 << 20,
            result_bytes: 1 << 20,
        },
    )
    .unwrap();

    let (stream_graph, stream_input, labels_buffer) = build_graph();
    let mut label_session = match GraphSession::new_buffer_output_stream(
        stream_graph,
        stream_input,
        labels_buffer,
        BufferRange::new(0, total_bytes),
        page_bytes,
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for Object Marker label stream: {error}");
            }
            eprintln!("skipping Object Marker label stream: {error}");
            return;
        }
    };
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(41.0),
        index: 41,
    };
    label_session
        .submit_buffer(descriptor, image_pixels.clone())
        .unwrap();

    let mut streamed_words = Vec::with_capacity(pixel_count as usize + 1);
    let mut next_range_offset = 0_u64;
    let mut next_label_offset = 0_u64;
    let mut final_status = None;
    let mut streamed_page_count = 0_u64;
    let mut next_output_y = 0_u32;
    loop {
        match label_session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                streamed_page_count += 1;
                assert_eq!(page.descriptor, descriptor);
                assert_eq!(page.range.offset, next_range_offset);
                assert_eq!(page.range.size, page.bytes.len() as u64);
                assert_eq!(
                    page.range.size,
                    page_bytes.min(total_bytes - page.range.offset),
                    "each label/status range has the exact expected final or full-page size"
                );
                let range_end = page.range.offset + page.range.size;
                let labels_end = range_end.min(label_bytes);

                let status_word = if range_end > label_bytes {
                    assert!(
                        final_status.is_none(),
                        "status word must appear exactly once"
                    );
                    assert!(page.range.offset <= label_bytes);
                    let status_start = if page.range.offset == label_bytes {
                        0
                    } else {
                        usize::try_from(label_bytes - page.range.offset).unwrap()
                    };
                    let status_end = status_start + 4;
                    assert!(status_end <= page.bytes.len());
                    Some(u32::from_ne_bytes(
                        page.bytes[status_start..status_end].try_into().unwrap(),
                    ))
                } else {
                    None
                };

                if page.range.offset < labels_end {
                    assert_eq!(page.range.offset, next_label_offset);
                    let label_chunk_bytes = (labels_end - page.range.offset) as usize;
                    assert_eq!(label_chunk_bytes as u64 % row_bytes, 0);
                    streamed_words.extend(
                        page.bytes[..label_chunk_bytes]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|word| u32::from_ne_bytes(*word)),
                    );
                    let mut label_bytes_owned = page.bytes;
                    label_bytes_owned.truncate(label_chunk_bytes);
                    assembler
                        .push_range(page.range.offset, label_bytes_owned)
                        .expect("label ranges are contiguous and row-aligned");
                    next_label_offset = labels_end;
                    drain_assembled_contour_pages(
                        &mut assembler,
                        &gpu_page,
                        &mut page_session,
                        &mut stitcher,
                        ContourPageStreamConfig {
                            texture: page_texture,
                            image_extent: [width, height],
                            core_rows,
                        },
                        &mut next_output_y,
                    );
                }
                if let Some(status) = status_word {
                    final_status = Some(status);
                    streamed_words.push(status);
                }
                next_range_offset = range_end;
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor: completed_descriptor,
                total_bytes: completed_total_bytes,
                page_count,
                graph_submissions,
                continuation_submissions,
                readback_submissions,
            }) => {
                assert_eq!(completed_descriptor, descriptor);
                assert_eq!(completed_total_bytes, total_bytes);
                assert_eq!(page_count, expected_stream_pages);
                assert_eq!(streamed_page_count, expected_stream_pages);
                assert!(graph_submissions > 0);
                assert!(continuation_submissions <= graph_submissions);
                assert_eq!(readback_submissions, expected_stream_pages);
                break;
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("Object Marker label stream unexpectedly cancelled")
            }
            None => std::thread::yield_now(),
        }
    }
    assert_eq!(next_range_offset, total_bytes);
    assert_eq!(next_label_offset, label_bytes);
    assert_eq!(
        final_status,
        Some(0),
        "watershed output status must be successful"
    );
    assembler
        .finish()
        .expect("all label bytes and the zero status word arrived");
    drain_assembled_contour_pages(
        &mut assembler,
        &gpu_page,
        &mut page_session,
        &mut stitcher,
        ContourPageStreamConfig {
            texture: page_texture,
            image_extent: [width, height],
            core_rows,
        },
        &mut next_output_y,
    );
    assert_eq!(next_output_y, height);
    assert!(assembler.next_page().is_none());

    let (whole_graph, whole_input, whole_labels) = build_graph();
    let mut whole_session = match GraphSession::new_buffer_output(
        whole_graph,
        whole_input,
        whole_labels,
        BufferRange::new(0, total_bytes),
        1,
    ) {
        Ok(session) => session,
        Err(error) => panic!("whole-buffer Object Marker readback must be available: {error}"),
    };
    whole_session
        .submit_buffer(descriptor, image_pixels)
        .unwrap();
    let whole_words = loop {
        if let Some((whole_descriptor, output)) = whole_session.poll_buffer_completed().unwrap() {
            assert_eq!(whole_descriptor, descriptor);
            break output.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(whole_words.len(), pixel_count as usize + 1);
    assert_eq!(whole_words.last(), Some(&0));
    assert_eq!(whole_words, streamed_words);
    assert_eq!(whole_words[(6 * width + 11) as usize], 1);

    let mut expected_rings = Vec::new();
    let labels = &whole_words[..pixel_count as usize];
    let unique_labels = labels
        .iter()
        .copied()
        .filter(|&label| label > 1 && label != u32::MAX)
        .collect::<BTreeSet<_>>();
    for label in unique_labels {
        let label_mask = labels
            .iter()
            .map(|&value| value == label)
            .collect::<Vec<_>>();
        for mut ring in cpu_edge_oracle(width as usize, height as usize, &label_mask).rings {
            ring.label = Some(label);
            let pixel = ring.cycle_id / 4;
            expected_rings.push(motionforge::algorithms::StitchedContourRing {
                cycle_id: motionforge::algorithms::ContourEdgeIdentity {
                    x: pixel % width,
                    y: pixel / width,
                    direction: (ring.cycle_id % 4) as u8,
                },
                vertices: ring
                    .vertices
                    .into_iter()
                    .map(|point| motionforge::algorithms::StitchedContourPoint {
                        x: point.x,
                        y: point.y,
                    })
                    .collect(),
                signed_area2: i128::from(ring.signed_area2),
                label: ring.label,
            });
        }
    }
    expected_rings.sort_by_key(|ring| (ring.cycle_id.y, ring.cycle_id.x, ring.cycle_id.direction));
    assert!(
        !expected_rings.is_empty(),
        "the real Object Marker labels have contours"
    );
    let actual_rings = stitcher.finish().unwrap();
    assert_eq!(
        actual_rings, expected_rings,
        "streamed Object Marker pages must match independent label-cell edge geometry"
    );
}

fn push_owned_label_range(
    assembler: &mut motionforge::algorithms::ObjectContourLabelBandAssembler,
    page: motionforge::BufferOutputPage,
) {
    assembler
        .push_range(page.range.offset, page.bytes)
        .expect("GraphSession label ranges are contiguous and row-aligned");
}

#[derive(Clone, Copy)]
struct ContourPageStreamConfig {
    texture: TextureDesc,
    image_extent: [u32; 2],
    core_rows: u32,
}

fn drain_assembled_contour_pages(
    assembler: &mut motionforge::algorithms::ObjectContourLabelBandAssembler,
    gpu_page: &motionforge::algorithms::GpuObjectContourEdgePage,
    edge_session: &mut GraphSession,
    stitcher: &mut motionforge::algorithms::ContourEdgeStitcher,
    page_config: ContourPageStreamConfig,
    next_output_y: &mut u32,
) {
    while let Some(page) = assembler.next_page() {
        let mut page = page.expect("assembled row band is valid");
        assert_eq!(page.origin, [0, *next_output_y]);
        assert_eq!(page.valid_extent[0], page_config.image_extent[0]);
        assert!((1..=page_config.core_rows).contains(&page.valid_extent[1]));
        assert_eq!(
            page.texture_extent,
            [page_config.image_extent[0] + 2, page.valid_extent[1] + 2]
        );
        *next_output_y += page.valid_extent[1];
        let frame = FrameDesc {
            image: page_config.texture,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(f64::from(page.origin[1])),
            index: u64::from(page.origin[1]),
        };
        page.pixels
            .resize(page_config.texture.byte_size().unwrap(), 0);
        edge_session
            .submit_buffer(frame, page.pixels)
            .expect("reuse contour edge graph for the next assembled row band");
        let (output_frame, readback) = loop {
            if let Some(output) = edge_session.poll_buffer_completed().unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        assert_eq!(output_frame, frame);
        let words = readback.into_u32s().unwrap();
        let records = gpu_page
            .decode(
                &words,
                page_config.image_extent,
                page.origin,
                page.valid_extent,
            )
            .unwrap();
        stitcher
            .push_page(page.origin, page.valid_extent, &records)
            .unwrap();
    }
}

#[derive(Clone, Copy)]
struct OracleEdge {
    slot: usize,
    start: (i32, i32),
    end: (i32, i32),
    direction: u32,
}

struct CpuContourOracle {
    records: Vec<[u32; 2]>,
    rings: Vec<GpuContourRing>,
}

fn cpu_edge_oracle(width: usize, height: usize, mask: &[bool]) -> CpuContourOracle {
    let foreground = |x: i32, y: i32| {
        x >= 0
            && y >= 0
            && x < width as i32
            && y < height as i32
            && mask[y as usize * width + x as usize]
    };
    let mut edges = Vec::new();
    let mut expected: Vec<_> = (0..width * height * 4).map(|_| [u32::MAX, 0]).collect();
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            if !foreground(x, y) {
                continue;
            }
            for (direction, neighbor, start, end) in [
                (0, (x, y - 1), (x, y), (x + 1, y)),
                (1, (x + 1, y), (x + 1, y), (x + 1, y + 1)),
                (2, (x, y + 1), (x + 1, y + 1), (x, y + 1)),
                (3, (x - 1, y), (x, y + 1), (x, y)),
            ] {
                if foreground(neighbor.0, neighbor.1) {
                    continue;
                }
                let slot = (y as usize * width + x as usize) * 4 + direction;
                edges.push(OracleEdge {
                    slot,
                    start,
                    end,
                    direction: direction as u32,
                });
            }
        }
    }
    let mut outgoing = BTreeMap::<(i32, i32), Vec<usize>>::new();
    for (index, edge) in edges.iter().enumerate() {
        outgoing.entry(edge.start).or_default().push(index);
    }
    let successors: Vec<_> = edges
        .iter()
        .map(|edge| {
            *outgoing
                .get(&edge.end)
                .expect("closed cell boundaries have outgoing edges")
                .iter()
                .min_by_key(|&&candidate| {
                    let turn = (edges[candidate].direction + 4 - edge.direction) % 4;
                    match turn {
                        1 => 0,
                        0 => 1,
                        3 => 2,
                        _ => 3,
                    }
                })
                .unwrap()
        })
        .collect();
    let mut visited = vec![false; edges.len()];
    let mut rings = Vec::new();
    for start in 0..edges.len() {
        if visited[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut current = start;
        loop {
            assert!(!visited[current], "CPU reference found a non-simple cycle");
            visited[current] = true;
            cycle.push(current);
            current = successors[current];
            if current == start {
                break;
            }
            assert!(current < edges.len(), "CPU reference successor is valid");
        }
        let anchor = cycle
            .iter()
            .map(|&edge_index| edges[edge_index].slot)
            .min()
            .unwrap();
        let anchor_position = cycle
            .iter()
            .position(|&edge_index| edges[edge_index].slot == anchor)
            .unwrap();
        cycle.rotate_left(anchor_position);
        let mut vertices = Vec::new();
        for (position, &edge_index) in cycle.iter().enumerate() {
            let slot = edges[edge_index].slot;
            let rank = position as u32;
            let previous = edges[cycle[(position + cycle.len() - 1) % cycle.len()]].direction;
            if previous != edges[edge_index].direction {
                expected[slot] = [anchor as u32, rank];
                vertices.push(GpuContourPoint {
                    x: edges[edge_index].start.0 as u32,
                    y: edges[edge_index].start.1 as u32,
                });
            }
        }
        let signed_area2 = vertices
            .iter()
            .zip(vertices.iter().cycle().skip(1))
            .take(vertices.len())
            .map(|(left, right)| {
                i64::from(left.x) * i64::from(right.y) - i64::from(right.x) * i64::from(left.y)
            })
            .sum::<i64>() as i32;
        rings.push(GpuContourRing {
            cycle_id: anchor as u32,
            vertices,
            signed_area2,
            label: None,
        });
    }
    CpuContourOracle {
        records: expected,
        rings,
    }
}

#[test]
fn compact_label_contours_match_fixed_gpu_and_cpu_oracles_and_reject_overflow() {
    let (width, height) = (5_u32, 3_u32);
    let mask = (0..width * height)
        .map(|index| index != width + 2 && index != 1 && index != width)
        .collect::<Vec<_>>();
    let mut labels = mask
        .iter()
        .map(|&foreground| if foreground { 2_u32 } else { 1_u32 })
        .collect::<Vec<_>>();
    labels.push(0);
    let cpu = cpu_edge_oracle(width as usize, height as usize, &mask);
    let edge_capacity = (0..height as usize)
        .flat_map(|y| (0..width as usize).map(move |x| (x, y)))
        .map(|(x, y)| {
            if !mask[y * width as usize + x] {
                return 0_u32;
            }
            [
                y == 0 || !mask[(y - 1) * width as usize + x],
                x + 1 == width as usize || !mask[y * width as usize + x + 1],
                y + 1 == height as usize || !mask[(y + 1) * width as usize + x],
                x == 0 || !mask[y * width as usize + x - 1],
            ]
            .into_iter()
            .filter(|&is_edge| is_edge)
            .count() as u32
        })
        .sum::<u32>();
    let active_slots = (0..height as usize)
        .flat_map(|y| (0..width as usize).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let pixel = y * width as usize + x;
            if !mask[pixel] {
                return Vec::new();
            }
            [
                (0_u32, y == 0 || !mask[pixel - width as usize]),
                (1, x + 1 == width as usize || !mask[pixel + 1]),
                (2, y + 1 == height as usize || !mask[pixel + width as usize]),
                (3, x == 0 || !mask[pixel - 1]),
            ]
            .into_iter()
            .filter_map(move |(direction, is_edge)| {
                is_edge.then_some((pixel * 4 + direction as usize) as u32)
            })
            .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let vertex_count = cpu
        .rings
        .iter()
        .map(|ring| ring.vertices.len())
        .sum::<usize>();
    assert_eq!(edge_capacity, 24);
    assert_eq!(active_slots.len() as u32, edge_capacity);
    assert!(vertex_count > 0);

    let mut graph = RenderGraph::new();
    let input_desc = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let input = graph.import_texture(input_desc).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let label_buffer = graph
        .create_buffer(BufferDesc::new(
            labels.len() as u64 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            label_buffer,
            labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let fixed = add_object_label_contour_edges_from_labels_to_graph(
        &mut graph,
        width,
        height,
        label_buffer,
    )
    .unwrap();
    let compact = add_object_label_contour_edges_sparse_slots_to_graph(
        &mut graph,
        width,
        height,
        label_buffer,
        &active_slots,
    )
    .unwrap();
    let missing_edge = add_object_label_contour_edges_sparse_slots_to_graph(
        &mut graph,
        width,
        height,
        label_buffer,
        &active_slots[..active_slots.len() - 1],
    )
    .unwrap();
    let empty_labels = [1_u32, 0];
    let empty_label_buffer = graph
        .create_buffer(BufferDesc::new(
            empty_labels.len() as u64 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            empty_label_buffer,
            empty_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let empty = add_object_label_contour_edges_sparse_slots_to_graph(
        &mut graph,
        1,
        1,
        empty_label_buffer,
        &[],
    )
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("labels", OutputResource::Buffer(label_buffer))
            .with_buffer_range(BufferRange::new(0, labels.len() as u64 * 4)),
        OutputBinding::new("fixed", OutputResource::Buffer(fixed.buffer))
            .with_buffer_range(BufferRange::new(0, fixed.byte_len)),
        OutputBinding::new("compact", OutputResource::Buffer(compact.buffer))
            .with_buffer_range(BufferRange::new(0, compact.byte_len)),
        OutputBinding::new("missing_edge", OutputResource::Buffer(missing_edge.buffer))
            .with_buffer_range(BufferRange::new(0, missing_edge.byte_len)),
        OutputBinding::new("empty_labels", OutputResource::Buffer(empty_label_buffer))
            .with_buffer_range(BufferRange::new(0, empty_labels.len() as u64 * 4)),
        OutputBinding::new("empty", OutputResource::Buffer(empty.buffer))
            .with_buffer_range(BufferRange::new(0, empty.byte_len)),
        OutputBinding::new("anchor", OutputResource::Texture(input)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("skipping sparse contour GPU oracle: {error}");
            return;
        }
        Err(error) => panic!("GPU required for compact contour oracle: {error}"),
    };
    session
        .submit_outputs(
            FrameDesc {
                image: input_desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            vec![0, 0, 0, 255],
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut values = batch
        .outputs
        .into_iter()
        .filter_map(|output| match output.value {
            motionforge::GraphOutputValue::Buffer(readback) => Some(readback.into_u32s().unwrap()),
            motionforge::GraphOutputValue::Texture { .. } => None,
            motionforge::GraphOutputValue::TextureRegion { .. } => None,
        });
    let label_words = values.next().unwrap();
    let fixed_words = values.next().unwrap();
    let compact_words = values.next().unwrap();
    let missing_edge_words = values.next().unwrap();
    let empty_label_words = values.next().unwrap();
    let empty_words = values.next().unwrap();
    assert_eq!(label_words, labels);
    let fixed_rings = fixed.decode(&fixed_words, Some(&label_words)).unwrap();
    let compact_rings = compact.decode(&compact_words, Some(&label_words)).unwrap();
    let expected_rings = cpu
        .rings
        .into_iter()
        .map(|mut ring| {
            ring.label = Some(2);
            ring
        })
        .collect::<Vec<_>>();
    assert_eq!(fixed_rings, expected_rings);
    assert_eq!(compact_rings, expected_rings);
    assert!(matches!(
        missing_edge.decode(&missing_edge_words, Some(&label_words)),
        Err(motionforge::algorithms::GpuContourDecodeError::InvalidEdgeState { state: 2, .. })
    ));
    assert_eq!(empty_label_words, empty_labels);
    assert!(
        empty
            .decode(&empty_words, Some(&empty_label_words))
            .unwrap()
            .is_empty()
    );
}

fn gpu_edge_records(width: u32, height: u32, mask: &[bool]) -> Vec<[u32; 2]> {
    let mut pixels = Vec::with_capacity(mask.len() * 4);
    for &foreground in mask {
        let value = if foreground { 255 } else { 0 };
        pixels.extend([value, value, value, 255]);
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping cell-edge GPU reference test: {error}");
            return Vec::new();
        }
    };
    session
        .submit_buffer(
            FrameDesc {
                image: desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            return readback.into_u32s().unwrap().as_chunks::<2>().0.to_vec();
        }
        std::thread::yield_now();
    }
}

#[test]
fn gpu_cell_edge_cycles_match_independent_pixel_cell_oracle() {
    let cases = [
        (2, 2, vec![true, false, false, true]),
        (
            5,
            5,
            (0..25)
                .map(|index| {
                    let x = index % 5;
                    let y = index / 5;
                    (1..=3).contains(&x)
                        && (1..=3).contains(&y)
                        && (x == 1 || x == 3 || y == 1 || y == 3)
                })
                .collect(),
        ),
        (4, 4, vec![true; 16]),
        (
            8,
            8,
            (0..64)
                .map(|index| (index / 8 + index % 8) % 2 == 0)
                .collect(),
        ),
        (
            5,
            5,
            (0..25)
                .map(|index| !(index / 5 == 2 && index % 5 == 2))
                .collect(),
        ),
        (
            7,
            3,
            (0..21)
                .map(|index| index / 7 == 1 && (1..6).contains(&(index % 7)))
                .collect(),
        ),
    ];
    for (width, height, mask) in cases {
        let expected = cpu_edge_oracle(width, height, &mask).records;
        let actual = gpu_edge_records(width as u32, height as u32, &mask);
        if actual.is_empty() {
            continue;
        }
        assert_eq!(actual, expected, "cell-edge contract for {width}x{height}");
    }
}

#[test]
fn gpu_cell_edge_cycles_match_independent_oracle_above_previous_capacity() {
    let (width, height) = (2049_usize, 1025_usize);
    let mut mask = vec![false; width * height];
    let (left, right, top, bottom) = (1018, 1030, 506, 518);
    for y in top..=bottom {
        for x in left..=right {
            let is_outer_edge = x == left || x == right || y == top || y == bottom;
            let is_hole = (1020..=1028).contains(&x) && (508..=516).contains(&y);
            mask[y * width + x] = is_outer_edge && !is_hole;
        }
    }

    let expected = cpu_edge_oracle(width, height, &mask).records;
    let actual = gpu_edge_records(width as u32, height as u32, &mask);

    assert_eq!(actual.len(), expected.len(), "full contour record length");
    for (slot, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual, expected, "contour edge slot {slot}");
    }
}

#[test]
fn contour_decoder_matches_independent_rings_for_every_three_by_three_mask() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(3, 3, TextureUsage::SAMPLED))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input).unwrap();

    for mask_bits in 0_u16..(1 << 9) {
        let mask = (0..9)
            .map(|index| mask_bits & (1 << index) != 0)
            .collect::<Vec<_>>();
        let oracle = cpu_edge_oracle(3, 3, &mask);
        let words = oracle
            .records
            .iter()
            .flat_map(|record| *record)
            .collect::<Vec<_>>();
        let actual = contours
            .decode(&words, None)
            .unwrap_or_else(|error| panic!("mask {mask_bits:09b}: {error:?}, words={words:?}"));
        assert_eq!(
            actual, oracle.rings,
            "decoded cycles for 3x3 mask {mask_bits:09b}"
        );
    }
}

#[test]
fn contour_decoder_matches_independent_rings_for_every_four_by_four_mask() {
    let (width, height) = (4_usize, 4_usize);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width as u32,
            height as u32,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let contours = add_object_contour_edges_to_graph(&mut graph, input).unwrap();

    for mask_bits in 0_u32..(1 << (width * height)) {
        let mask = (0..width * height)
            .map(|index| mask_bits & (1 << index) != 0)
            .collect::<Vec<_>>();
        let oracle = cpu_edge_oracle(width, height, &mask);
        let words = oracle
            .records
            .iter()
            .flat_map(|record| *record)
            .collect::<Vec<_>>();
        let actual = contours
            .decode(&words, None)
            .unwrap_or_else(|error| panic!("mask {mask_bits:016b}: {error:?}"));
        assert_eq!(
            actual, oracle.rings,
            "decoded cycles for 4x4 mask {mask_bits:016b}"
        );
    }
}

#[test]
fn contour_page_graph_declares_bounded_raw_edge_records() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(34, 18, TextureUsage::SAMPLED))
        .unwrap();
    let page = add_object_contour_edge_page_to_graph(&mut graph, input, 1 << 20).unwrap();
    assert_eq!([page.core_width, page.core_height], [32, 16]);
    assert_eq!(page.byte_len, 32 * 16 * 8);

    let plan = graph.finish().unwrap();
    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            motionforge::graph::Pass::MixedCompute(compute)
                if compute.shader.as_str() == "motionforge.object_contour.page_edges" =>
            {
                Some(compute)
            }
            _ => None,
        })
        .expect("page graph declares its GPU edge emitter");
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.buffer_writes, [page.buffer]);
    assert_eq!(pass.buffer_bindings.len(), 1);
    assert_eq!(pass.buffer_bindings[0].slot, 1);
    assert_eq!(pass.buffer_bindings[0].buffer, page.buffer);
    assert_eq!(
        pass.buffer_bindings[0].access,
        motionforge::graph::Access::Write
    );
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters.len(), 16);
    assert_eq!(&pass.parameters[0..4], &32_u32.to_ne_bytes());
    assert_eq!(&pass.parameters[4..8], &16_u32.to_ne_bytes());
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.id == page.buffer && buffer.desc.size == page.byte_len)
    );
    assert!(page.estimated_resident_bytes <= 1 << 20);
}

#[test]
fn contour_page_decoder_maps_valid_core_edges_to_global_coordinates() {
    use motionforge::algorithms::ObjectContourPageError;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED))
        .unwrap();
    let page = add_object_contour_edge_page_to_graph(&mut graph, input, 1 << 20).unwrap();
    let mut words = vec![0; (page.byte_len / 4) as usize];
    words[0] = 1;
    words[1] = 2;
    words[2] = 2;
    words[3] = 9;
    let records = page.decode(&words, [5, 4], [1, 1], [2, 2]).unwrap();
    assert_eq!(
        records,
        [
            motionforge::algorithms::ContourEdgeRecord {
                edge: motionforge::algorithms::ContourEdgeIdentity {
                    x: 1,
                    y: 1,
                    direction: 0,
                },
                label: Some(2),
            },
            motionforge::algorithms::ContourEdgeRecord {
                edge: motionforge::algorithms::ContourEdgeIdentity {
                    x: 2,
                    y: 1,
                    direction: 1,
                },
                label: Some(9),
            },
        ]
    );
    words[2] = 0x10;
    assert!(matches!(
        page.decode(&words, [5, 4], [1, 1], [2, 2]),
        Err(ObjectContourPageError::InvalidRecord { slot: 8, .. })
    ));
}

#[test]
fn contour_page_gpu_budget_rejects_before_graph_mutation() {
    use motionforge::algorithms::{ObjectContourPageError, add_object_contour_edge_page_to_graph};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(34, 18, TextureUsage::SAMPLED))
        .unwrap();
    assert!(matches!(
        add_object_contour_edge_page_to_graph(&mut graph, input, 1),
        Err(ObjectContourPageError::GpuBudgetExceeded { .. })
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert!(plan.buffers().is_empty());
}

#[test]
fn gpu_contour_pages_stitch_cross_page_holes_to_the_whole_image_oracle() {
    use motionforge::algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelPages,
        add_object_contour_edge_page_to_graph,
    };

    let (width, height, page_width, page_height) = (5_u32, 5_u32, 2_u32, 2_u32);
    let mask = (0..width * height)
        .map(|pixel| {
            let x = pixel % width;
            let y = pixel / width;
            (1..=3).contains(&x) && (1..=3).contains(&y) && !(x == 2 && y == 2)
        })
        .collect::<Vec<_>>();
    let labels = mask
        .iter()
        .map(|&foreground| if foreground { 2 } else { 0 })
        .collect::<Vec<_>>();
    let mut pages =
        ObjectContourLabelPages::new(width, height, page_width, page_height, &labels, 1 << 20)
            .unwrap();

    let page_texture = TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(page_texture).unwrap();
    graph
        .add_upload(input, vec![0; page_texture.byte_size().unwrap()])
        .unwrap();
    let gpu_page = add_object_contour_edge_page_to_graph(&mut graph, input, 1 << 20).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        gpu_page.buffer,
        BufferRange::new(0, gpu_page.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping paged contour GPU oracle: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: page_texture,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        page_width,
        page_height,
        ContourStitchBudget {
            scratch_bytes: 1 << 20,
            result_bytes: 1 << 20,
        },
    )
    .unwrap();
    for page in &mut pages {
        let page = page.unwrap();
        session.submit_buffer(frame, page.pixels).unwrap();
        let words = loop {
            if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
                break readback.into_u32s().unwrap();
            }
            std::thread::yield_now();
        };
        let records = gpu_page
            .decode(&words, [width, height], page.origin, page.valid_extent)
            .unwrap();
        stitcher
            .push_page(page.origin, page.valid_extent, &records)
            .unwrap();
    }
    let actual = stitcher.finish().unwrap();
    let mut expected = cpu_edge_oracle(width as usize, height as usize, &mask).rings;
    for ring in &mut expected {
        ring.label = Some(2);
    }
    let expected = expected
        .into_iter()
        .map(|ring| {
            let pixel = ring.cycle_id / 4;
            motionforge::algorithms::StitchedContourRing {
                cycle_id: motionforge::algorithms::ContourEdgeIdentity {
                    x: pixel % width,
                    y: pixel / width,
                    direction: (ring.cycle_id % 4) as u8,
                },
                vertices: ring
                    .vertices
                    .into_iter()
                    .map(|point| motionforge::algorithms::StitchedContourPoint {
                        x: point.x,
                        y: point.y,
                    })
                    .collect(),
                signed_area2: i128::from(ring.signed_area2),
                label: ring.label,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected, "two-page seam ring and hole contours");
}

#[test]
fn gpu_label_cell_edges_return_separate_ordered_rings_for_each_label() {
    use motionforge::algorithms::add_object_label_contour_edges_to_graph;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(2, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let image = graph.import_texture(desc).unwrap();
    graph
        .add_upload(image, [255, 255, 255, 255].repeat(2))
        .unwrap();
    let labels = graph
        .create_buffer(BufferDesc::new(
            12,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            labels,
            [2_u32, 3, 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect(),
        )
        .unwrap();
    let contours = add_object_label_contour_edges_to_graph(&mut graph, image, labels).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(labels)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, image, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU per-label cell edges: {error}");
            return;
        }
    };
    session
        .submit_outputs(
            FrameDesc {
                image: desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            [255, 255, 255, 255].repeat(2),
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edge_readback) = outputs.next().unwrap().value else {
        panic!("expected contour buffer output");
    };
    let GraphOutputValue::Buffer(label_readback) = outputs.next().unwrap().value else {
        panic!("expected label buffer output");
    };
    let edge_words = edge_readback.into_u32s().unwrap();
    let label_words = label_readback.into_u32s().unwrap();
    assert!(matches!(
        contours.decode(&edge_words, None),
        Err(motionforge::algorithms::GpuContourDecodeError::MissingLabels)
    ));
    assert!(matches!(
        contours.decode(&edge_words, Some(&label_words[..2])),
        Err(
            motionforge::algorithms::GpuContourDecodeError::LabelWordCount {
                expected: 3,
                actual: 2
            }
        )
    ));
    let mut failed_labels = label_words.clone();
    failed_labels[2] = 1;
    assert!(matches!(
        contours.decode(&edge_words, Some(&failed_labels)),
        Err(motionforge::algorithms::GpuContourDecodeError::InvalidLabelStatus { status: 1 })
    ));
    let rings = contours.decode(&edge_words, Some(&label_words)).unwrap();
    assert_eq!(rings.len(), 2);
    assert_eq!(
        rings.iter().map(|ring| ring.label).collect::<Vec<_>>(),
        [Some(2), Some(3)]
    );
    assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
    assert!(rings.iter().all(|ring| ring.signed_area2 == 2));
}

#[test]
fn gpu_label_only_contours_match_independent_cpu_cell_boundaries_without_full_frame_texture() {
    use motionforge::algorithms::add_object_label_contour_edges_from_labels_to_graph;
    use motionforge::graph::{Pass, ShaderId};

    for (width, height, labels) in [
        (1_u32, 1_u32, vec![2_u32]),
        (
            5_u32,
            3_u32,
            vec![1_u32, 2, 2, 1, 3, 1, 2, 1, 3, 3, 4, 4, 1, 3, 1],
        ),
        (
            5_u32,
            3_u32,
            vec![1_u32, 2, 2, 1, 3, 1, 2, u32::MAX, 3, 3, 4, 4, 1, 3, 1],
        ),
    ] {
        let pixel_count = (width * height) as usize;
        let session_input_desc =
            TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let build_graph = || {
            let mut graph = RenderGraph::new();
            let session_input = graph.import_texture(session_input_desc).unwrap();
            graph
                .add_upload(session_input, [0, 0, 0, 255].to_vec())
                .unwrap();
            let label_buffer = graph
                .create_buffer(BufferDesc::new(
                    ((pixel_count as u64) + 1) * 4,
                    BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                ))
                .unwrap();
            let mut labels_and_status = labels.clone();
            labels_and_status.push(0);
            graph
                .add_buffer_upload(
                    label_buffer,
                    labels_and_status
                        .iter()
                        .flat_map(|label| label.to_ne_bytes())
                        .collect(),
                )
                .unwrap();
            let contours = add_object_label_contour_edges_from_labels_to_graph(
                &mut graph,
                width,
                height,
                label_buffer,
            )
            .expect("canonical labels are sufficient to declare cell contours");
            (graph, session_input, label_buffer, contours)
        };
        let (metadata_graph, metadata_input, metadata_labels, metadata_contours) = build_graph();
        assert_eq!(metadata_contours.width, width);
        assert_eq!(metadata_contours.height, height);
        assert_eq!(metadata_contours.byte_len, u64::from(width * height) * 32);
        assert_eq!(metadata_contours.label_buffer, Some(metadata_labels));

        let edge_count = width * height * 4;
        let plan = metadata_graph.finish().unwrap();
        assert!(
            plan.textures().iter().all(|texture| {
                texture.id == metadata_input
                    && texture.desc.extent.width == 1
                    && texture.desc.extent.height == 1
            }),
            "only the 1x1 GraphSession anchor may be a texture"
        );
        assert!(
            plan.buffers()
                .iter()
                .any(|buffer| buffer.id == metadata_labels
                    && buffer.desc.size == u64::from(width * height + 1) * 4)
        );
        let emit = plan
            .passes()
            .iter()
            .find_map(|pass| match pass {
                Pass::MixedCompute(pass)
                    if pass.shader.as_str() == "motionforge.object_cell_edges.emit_labels" =>
                {
                    Some(pass)
                }
                _ => None,
            })
            .expect("the graph declares the labels-only edge emission shader");
        assert_eq!(
            emit.workgroups,
            [width.div_ceil(16), height.div_ceil(16), 1]
        );
        assert_eq!(
            emit.parameters,
            [width, height, edge_count, 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        assert!(emit.buffer_reads.contains(&metadata_labels));
        assert!(plan.passes().iter().any(|pass| matches!(
            pass,
            Pass::MixedCompute(pass)
                if pass.shader == ShaderId::new("motionforge.object_cell_edges.link_labels")
                    && pass.buffer_reads.contains(&metadata_labels)
        )));
        assert!(plan.passes().iter().all(|pass| match pass {
            Pass::Compute(pass) => pass.reads.is_empty(),
            Pass::MixedCompute(pass) => pass.reads.is_empty(),
            Pass::BufferCompute(_) | Pass::Upload { .. } | Pass::BufferUpload { .. } => true,
            Pass::IndirectBufferCompute(_)
            | Pass::ExternalInference(_)
            | Pass::CopyTexture { .. } => false,
        }));

        let (graph, session_input, label_buffer, contours) = build_graph();
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
                .with_buffer_range(BufferRange::new(0, contours.byte_len)),
            OutputBinding::new("labels", OutputResource::Buffer(label_buffer)),
            OutputBinding::new("anchor", OutputResource::Texture(session_input)),
        ])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, session_input, outputs, 1) {
            Ok(session) => session,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required for labels-only contour contract: {error}");
                }
                eprintln!("skipping labels-only contour contract: {error}");
                return;
            }
        };
        session
            .submit_outputs(
                FrameDesc {
                    image: session_input_desc,
                    color: ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Opaque,
                    },
                    timestamp: Timestamp(0.0),
                    index: 0,
                },
                [0, 0, 0, 255].to_vec(),
            )
            .unwrap();
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        let mut values = batch.outputs.into_iter();
        let GraphOutputValue::Buffer(edge_readback) = values.next().unwrap().value else {
            panic!("labels-only contour output is a buffer");
        };
        let GraphOutputValue::Buffer(label_readback) = values.next().unwrap().value else {
            panic!("canonical labels remain available for decoding");
        };
        assert!(matches!(
            values.next().unwrap().value,
            GraphOutputValue::Texture { .. }
        ));
        let edge_words = edge_readback.into_u32s().unwrap();
        let label_words = label_readback.into_u32s().unwrap();
        let actual = contours.decode(&edge_words, Some(&label_words)).unwrap();

        let mut expected = Vec::new();
        let unique_labels = labels
            .iter()
            .copied()
            .filter(|label| *label > 1 && *label != u32::MAX)
            .collect::<std::collections::BTreeSet<_>>();
        for label in unique_labels {
            let mask = labels
                .iter()
                .map(|value| *value == label)
                .collect::<Vec<_>>();
            let mut oracle = cpu_edge_oracle(width as usize, height as usize, &mask).rings;
            for ring in &mut oracle {
                ring.label = Some(label);
            }
            expected.extend(oracle);
        }
        expected.sort_unstable_by_key(|ring| ring.cycle_id);
        assert_eq!(
            actual, expected,
            "labels-only edges preserve exact per-label cycles, vertices, winding, and area"
        );
    }
}

#[test]
fn gpu_label_cell_edges_preserve_hole_rings_with_their_label() {
    use motionforge::algorithms::add_object_label_contour_edges_to_graph;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(3, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let image = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(9);
    let labels = (0..9)
        .map(|index| {
            if index == 4 {
                1_u32
            } else {
                let offset = index * 4;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
                2_u32
            }
        })
        .chain([0])
        .collect::<Vec<_>>();
    graph.add_upload(image, pixels.clone()).unwrap();
    let label_buffer = graph
        .create_buffer(BufferDesc::new(
            labels.len() as u64 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            label_buffer,
            labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let contours =
        add_object_label_contour_edges_to_graph(&mut graph, image, label_buffer).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(label_buffer)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, image, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU per-label hole rings: {error}");
            return;
        }
    };
    session
        .submit_outputs(
            FrameDesc {
                image: desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edges) = outputs.next().unwrap().value else {
        panic!("expected contour edge buffer");
    };
    let GraphOutputValue::Buffer(labels) = outputs.next().unwrap().value else {
        panic!("expected label buffer");
    };
    let edges = edges.into_u32s().unwrap();
    let labels = labels.into_u32s().unwrap();
    let rings = contours.decode(&edges, Some(&labels)).unwrap();
    assert_eq!(rings.len(), 2);
    assert!(rings.iter().all(|ring| ring.label == Some(2)));
    let mut areas: Vec<_> = rings.iter().map(|ring| ring.signed_area2).collect();
    areas.sort_unstable();
    assert_eq!(areas, [-2, 18]);
}
