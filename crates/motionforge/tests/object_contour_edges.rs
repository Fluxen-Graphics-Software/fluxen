#![cfg(feature = "wgpu")]

use std::collections::BTreeMap;

use motionforge::algorithms::add_object_contour_edges_to_graph;
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};
use motionforge::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, FrameDesc,
    GraphOutputValue, GraphOutputs, GraphSession, OutputBinding, OutputResource, Timestamp,
};

#[derive(Clone, Copy)]
struct OracleEdge {
    slot: usize,
    start: (i32, i32),
    end: (i32, i32),
    direction: u32,
}

fn cpu_edge_oracle(width: usize, height: usize, mask: &[bool]) -> Vec<[u32; 2]> {
    let foreground = |x: i32, y: i32| {
        x >= 0
            && y >= 0
            && x < width as i32
            && y < height as i32
            && mask[y as usize * width + x as usize]
    };
    let mut edges = Vec::new();
    let mut expected: Vec<_> = (0..width * height * 4).map(|_| [0, 0]).collect();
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
                expected[slot] = [0, 0];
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
        for (position, &edge_index) in cycle.iter().enumerate() {
            let slot = edges[edge_index].slot;
            let rank = position as u32;
            let previous = edges[cycle[(position + cycle.len() - 1) % cycle.len()]].direction;
            if previous != edges[edge_index].direction {
                expected[slot] = [anchor as u32, 0x8000_0000 | rank];
            }
        }
    }
    expected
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
        let expected = cpu_edge_oracle(width, height, &mask);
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

    let expected = cpu_edge_oracle(width, height, &mask);
    let actual = gpu_edge_records(width as u32, height as u32, &mask);

    assert_eq!(actual.len(), expected.len(), "full contour record length");
    for (slot, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual, expected, "contour edge slot {slot}");
    }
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
