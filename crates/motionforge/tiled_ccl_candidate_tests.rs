use std::collections::BTreeMap;

use crate::graph::{GraphOutputs, OutputBinding, OutputResource, RenderGraph, RuntimeRepeatRegion};
use crate::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
use crate::{
    Access, BufferBinding, BufferDesc, BufferUsage, GraphOutputValue, GraphSession,
    MixedComputePass, ProcessingSessionError, ShaderId,
};
use motionforge_algorithms::{
    ObjectComponentsTiled, add_object_components_tiled_to_graph,
    add_object_marker_fallback_to_graph, add_object_watershed_frontier_page_to_graph,
    add_object_watershed_jacobi_page_to_graph,
};
use motionforge_core::{TextureDesc, TextureUsage};

#[derive(Debug)]
struct CandidateReadback {
    candidate: ObjectComponentsTiled,
    local_labels: Vec<u32>,
    local_status: Vec<u32>,
    tile_flags: Vec<u32>,
    seam_words: Vec<u32>,
    root_a: Vec<u32>,
    root_b: Vec<u32>,
    merge_status: Vec<u32>,
    labels_and_status: Vec<u32>,
}

fn cpu_component_labels(width: usize, height: usize, foreground: &[bool]) -> Vec<u32> {
    use std::collections::VecDeque;

    assert_eq!(foreground.len(), width * height);
    let mut labels = vec![0; foreground.len()];
    for seed in 0..foreground.len() {
        if !foreground[seed] || labels[seed] != 0 {
            continue;
        }
        let label = seed as u32 + 1;
        labels[seed] = label;
        let mut queue = VecDeque::from([seed]);
        while let Some(index) = queue.pop_front() {
            let x = index % width;
            let y = index / width;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                        continue;
                    }
                    let neighbor = ny as usize * width + nx as usize;
                    if foreground[neighbor] && labels[neighbor] == 0 {
                        labels[neighbor] = label;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    labels
}

fn cpu_tile_local_labels(width: usize, height: usize, foreground: &[bool]) -> Vec<u32> {
    let mut labels = vec![0; foreground.len()];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if !foreground[index] || labels[index] != 0 {
                continue;
            }
            let label = index as u32 + 1;
            labels[index] = label;
            let mut pending = vec![index];
            while let Some(current) = pending.pop() {
                let current_x = current % width;
                let current_y = current / width;
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = current_x as i32 + dx;
                        let ny = current_y as i32 + dy;
                        if nx < 0
                            || ny < 0
                            || nx >= width as i32
                            || ny >= height as i32
                            || nx as usize / 16 != x / 16
                            || ny as usize / 16 != y / 16
                        {
                            continue;
                        }
                        let neighbor = ny as usize * width + nx as usize;
                        if foreground[neighbor] && labels[neighbor] == 0 {
                            labels[neighbor] = label;
                            pending.push(neighbor);
                        }
                    }
                }
            }
        }
    }
    labels
}

fn expected_seam_adjacency_pairs(
    width: usize,
    height: usize,
    local_labels: &[u32],
) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let a = local_labels[y * width + x];
            if a == 0 {
                continue;
            }
            for (dx, dy) in [(1_i32, 0_i32), (0, 1), (-1, 1), (1, 1)] {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                    continue;
                }
                if x / 16 == nx as usize / 16 && y / 16 == ny as usize / 16 {
                    continue;
                }
                let b = local_labels[ny as usize * width + nx as usize];
                if b != 0 {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

fn fixture_masks() -> Vec<(&'static str, usize, usize, Vec<bool>)> {
    let mut serpentine = vec![false; 33 * 33];
    for y in 2..=30 {
        if y % 2 == 0 {
            for x in 0..33 {
                serpentine[y * 33 + x] = true;
            }
        } else {
            let x = if (y - 2) % 4 == 1 { 32 } else { 0 };
            serpentine[y * 33 + x] = true;
        }
    }

    let mut four_tile_corner = vec![false; 33 * 33];
    four_tile_corner[15 * 33 + 15] = true;
    four_tile_corner[16 * 33 + 16] = true;

    let mut partial = vec![false; 17 * 19];
    for (x, y) in [(0, 0), (15, 15), (16, 16), (8, 18), (9, 18), (10, 18)] {
        partial[y * 17 + x] = true;
    }

    let mut isolated = vec![false; 33 * 33];
    for y in (1..33).step_by(3) {
        for x in (1..33).step_by(3) {
            isolated[y * 33 + x] = true;
        }
    }

    let mut vertical_seam = vec![false; 33 * 33];
    for y in 0..33 {
        vertical_seam[y * 33 + 15] = true;
        vertical_seam[y * 33 + 16] = true;
    }

    let mut horizontal_seam = vec![false; 33 * 33];
    for x in 0..33 {
        horizontal_seam[15 * 33 + x] = true;
        horizontal_seam[16 * 33 + x] = true;
    }

    let mut in_tile_serpentine = vec![false; 16 * 16];
    for row_index in 0..8 {
        let y = row_index * 2;
        for x in 0..16 {
            in_tile_serpentine[y * 16 + x] = true;
        }
        if row_index < 7 {
            let connector_x = if row_index % 2 == 0 { 15 } else { 0 };
            in_tile_serpentine[(y + 1) * 16 + connector_x] = true;
        }
    }

    vec![
        ("single pixel", 1, 1, vec![true]),
        (
            "single row",
            1,
            33,
            (0..33).map(|index| index % 3 != 1).collect(),
        ),
        (
            "single column",
            33,
            1,
            (0..33).map(|index| index % 3 != 1).collect(),
        ),
        ("in-tile long serpentine", 16, 16, in_tile_serpentine),
        ("serpentine", 33, 33, serpentine),
        ("four-tile diagonal corner", 33, 33, four_tile_corner),
        ("vertical tile seam", 33, 33, vertical_seam),
        ("horizontal tile seam", 33, 33, horizontal_seam),
        ("isolated components", 33, 33, isolated),
        ("dense multi-tile mask", 33, 33, vec![true; 33 * 33]),
        ("partial extent", 17, 19, partial),
        ("empty mask", 17, 17, vec![false; 17 * 17]),
        ("full mask", 17, 17, vec![true; 17 * 17]),
    ]
}

fn execute_candidate(
    name: &str,
    width: usize,
    height: usize,
    foreground: &[bool],
) -> Option<CandidateReadback> {
    let desc = TextureDesc::rgba8_2d(
        width as u32,
        height as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = foreground
        .iter()
        .flat_map(|&is_foreground| {
            let value = if is_foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let mask = graph.import_texture(desc).unwrap();
    graph.add_upload(mask, pixels.clone()).unwrap();
    let candidate = add_object_components_tiled_to_graph(&mut graph, mask)
        .unwrap_or_else(|error| panic!("{name}: candidate graph declaration failed: {error}"));
    let outputs = GraphOutputs::try_new(
        vec![
            ("local_labels", candidate.local_labels),
            ("local_status", candidate.local_status),
            ("tile_flags", candidate.tile_flags),
            ("seam_pairs_and_count", candidate.seam_pairs_and_count),
            ("root_a", candidate.root_a),
            ("root_b", candidate.root_b),
            ("merge_status", candidate.merge_status),
            ("labels_and_status", candidate.labels_and_status),
        ]
        .into_iter()
        .map(|(name, id)| OutputBinding::new(name, OutputResource::Buffer(id)))
        .collect(),
    )
    .expect("candidate outputs have unique stable names");
    let mut session = match GraphSession::new_outputs(graph, mask, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU=1 requires tiled candidate fixture {name}: {error}"
                );
            }
            eprintln!("skipping tiled candidate GPU fixture {name}: {error}");
            return None;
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
        .unwrap_or_else(|error| panic!("{name}: graph submission failed: {error}"));
    let batch = loop {
        match session.poll_outputs_completed() {
            Ok(Some(batch)) => break batch,
            Ok(None) => std::thread::yield_now(),
            Err(error) => panic!("{name}: graph execution/readback failed: {error}"),
        }
    };
    let mut values = BTreeMap::new();
    for output in batch.outputs {
        let GraphOutputValue::Buffer(buffer) = output.value else {
            panic!("{name}: {:?} must be a storage buffer", output.name);
        };
        values.insert(output.name, buffer.into_u32s().unwrap());
    }
    let take = |values: &mut BTreeMap<String, Vec<u32>>, name: &str| {
        values
            .remove(name)
            .unwrap_or_else(|| panic!("missing readback {name}"))
    };
    Some(CandidateReadback {
        candidate,
        local_labels: take(&mut values, "local_labels"),
        local_status: take(&mut values, "local_status"),
        tile_flags: take(&mut values, "tile_flags"),
        seam_words: take(&mut values, "seam_pairs_and_count"),
        root_a: take(&mut values, "root_a"),
        root_b: take(&mut values, "root_b"),
        merge_status: take(&mut values, "merge_status"),
        labels_and_status: take(&mut values, "labels_and_status"),
    })
}

#[test]
fn tiled_candidate_stage_readbacks_match_cpu_component_references() {
    for (name, width, height, foreground) in fixture_masks() {
        let Some(actual) = execute_candidate(name, width, height, &foreground) else {
            return;
        };
        let global = cpu_component_labels(width, height, &foreground);
        let local = cpu_tile_local_labels(width, height, &foreground);
        let dense_local = cpu_tile_local_labels(width, height, &vec![true; width * height]);
        let exact_pair_capacity =
            expected_seam_adjacency_pairs(width, height, &dense_local).len() as u64;
        assert_eq!(
            actual.candidate.extent.width as usize, width,
            "{name}: extent width"
        );
        assert_eq!(
            actual.candidate.extent.height as usize, height,
            "{name}: extent height"
        );
        assert_eq!(
            actual.local_labels, local,
            "{name}: local tile representatives"
        );
        assert_eq!(actual.local_status, [0], "{name}: local tile convergence");
        assert_eq!(
            actual.candidate.max_seam_pair_count, exact_pair_capacity,
            "{name}: exact dense seam adjacency capacity"
        );
        assert_eq!(
            actual.seam_words.len() as u64,
            2 + exact_pair_capacity * 2,
            "{name}: seam storage extent"
        );
        assert_eq!(actual.merge_status, [0], "{name}: global root convergence");
        assert_eq!(
            actual.labels_and_status.len(),
            width * height + 1,
            "{name}: final label extent"
        );
        assert_eq!(
            &actual.labels_and_status[..width * height],
            global,
            "{name}: canonical global IDs"
        );
        assert_eq!(
            actual.labels_and_status.last(),
            Some(&0),
            "{name}: successful final status"
        );

        let expected_pairs = expected_seam_adjacency_pairs(width, height, &local);
        let pair_count = actual.seam_words[0] as usize;
        assert_eq!(
            actual.seam_words[1], 0,
            "{name}: seam list did not overflow"
        );
        assert_eq!(
            pair_count,
            expected_pairs.len(),
            "{name}: complete seam adjacency count"
        );
        let mut actual_pairs = actual.seam_words[2..2 + pair_count * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0], pair[1]))
            .collect::<Vec<_>>();
        actual_pairs.sort_unstable();
        assert_eq!(
            actual_pairs, expected_pairs,
            "{name}: seam adjacency multiset"
        );

        let mut expected_roots = BTreeMap::<u32, u32>::new();
        for (&local_label, &global_label) in local.iter().zip(&global) {
            if local_label != 0 {
                expected_roots
                    .entry(local_label)
                    .and_modify(|root| *root = (*root).min(global_label))
                    .or_insert(global_label);
            }
        }
        for (local_root, global_root) in expected_roots {
            let root_index = local_root as usize - 1;
            assert_eq!(
                actual.root_a[root_index], global_root,
                "{name}: root A for {local_root}"
            );
            assert_eq!(
                actual.root_b[root_index], global_root,
                "{name}: root B for {local_root}"
            );
        }
        assert_eq!(
            actual.root_a, actual.root_b,
            "{name}: converged generations agree"
        );

        if name == "serpentine" {
            assert!(
                actual_pairs.contains(&(67, 83)),
                "serpentine: seam pair {{67,83}} is present"
            );
            assert!(
                actual_pairs.contains(&(83, 99)),
                "serpentine: seam pair {{83,99}} is present"
            );
        }
        if name == "four-tile diagonal corner" {
            assert!(
                actual_pairs.contains(&(511, 545)),
                "corner: diagonal four-tile seam is present"
            );
        }
        let tile_count = width.div_ceil(16) * height.div_ceil(16);
        assert_eq!(
            actual.tile_flags.len(),
            tile_count,
            "{name}: diagnostic tile flag extent"
        );
        assert_eq!(
            actual.tile_flags,
            vec![0; tile_count],
            "{name}: no changed root group remains after global convergence"
        );
    }
}

#[test]
fn tiled_candidate_local_runtime_exhaustion_does_not_publish_output() {
    let width = 16;
    let height = 16;
    let mut foreground = vec![false; width * height];
    for row_index in 0..8 {
        let y = row_index * 2;
        for x in 0..16 {
            foreground[y * width + x] = true;
        }
        if row_index < 7 {
            let connector_x = if row_index % 2 == 0 { 15 } else { 0 };
            foreground[(y + 1) * width + connector_x] = true;
        }
    }
    let seed = foreground.iter().position(|&value| value).unwrap();
    let mut distances = vec![usize::MAX; foreground.len()];
    distances[seed] = 0;
    let mut queue = std::collections::VecDeque::from([seed]);
    while let Some(index) = queue.pop_front() {
        let x = index % width;
        let y = index / width;
        for dy in -1_i32..=1 {
            for dx in -1_i32..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                    continue;
                }
                let neighbor = ny as usize * width + nx as usize;
                if foreground[neighbor] && distances[neighbor] == usize::MAX {
                    distances[neighbor] = distances[index] + 1;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    let path_diameter = distances
        .iter()
        .copied()
        .filter(|&distance| distance != usize::MAX)
        .max()
        .unwrap();
    assert!(
        path_diameter > 60,
        "fixture must exceed the two initial 30-round local propagation passes"
    );
    let pixels = foreground
        .iter()
        .flat_map(|&is_foreground| {
            let value = if is_foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width as u32,
        height as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let mask = graph.import_texture(desc).unwrap();
    graph.add_upload(mask, pixels.clone()).unwrap();
    let candidate = add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new(
            "labels_and_status",
            OutputResource::Buffer(candidate.labels_and_status),
        ),
        OutputBinding::new(
            "local_status",
            OutputResource::Buffer(candidate.local_status),
        ),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, mask, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 requires candidate exhaustion fixture: {error}");
            }
            eprintln!("skipping candidate exhaustion fixture: {error}");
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
    session.set_front_runtime_repeat_budget_for_test(0);

    let started = std::time::Instant::now();
    loop {
        match session.poll_outputs_completed() {
            Err(ProcessingSessionError::Backend(
                crate::WgpuBackendError::RuntimeRepeatLimitExceeded,
            )) => {
                assert_eq!(session.pending_len(), 0, "exhausted frame is retired");
                break;
            }
            Err(error) => panic!("expected local convergence exhaustion, got {error:?}"),
            Ok(Some(batch)) => panic!("exhausted candidate must not publish: {batch:?}"),
            Ok(None) => {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(30),
                    "candidate exhaustion fixture exceeded 30 seconds"
                );
                std::thread::yield_now();
            }
        }
    }
}

#[test]
fn tiled_candidate_marker_fallback_matches_global_seed_and_row_major_tie_contract() {
    let (width, height) = (33_usize, 17_usize);
    let mut foreground = vec![false; width * height];
    for x in 3..=7 {
        foreground[2 * width + x] = true;
    }
    for y in [7, 13] {
        for x in 0..width {
            foreground[y * width + x] = true;
        }
    }
    let mut peaks = vec![0_u8; width * height];
    peaks[2 * width + 4] = 255;
    peaks[2 * width + 6] = 255;
    let mut distances = vec![0.0_f32; width * height];
    for x in 3..=7 {
        distances[2 * width + x] = 2.0;
    }
    distances[2 * width + 7] = 20.0;
    for x in 0..width {
        distances[7 * width + x] = 1.0;
        distances[13 * width + x] = 3.0;
    }
    distances[7 * width + 15] = 9.0;
    distances[7 * width + 16] = 9.0;
    distances[13 * width + 31] = 12.0;

    let mask_desc = TextureDesc::rgba8_2d(
        width as u32,
        height as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let peak_desc = mask_desc;
    let distance_desc = TextureDesc::rgba32_float_2d(
        width as u32,
        height as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mask_pixels = foreground
        .iter()
        .flat_map(|&value| {
            let value = if value { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let peak_pixels = peaks
        .iter()
        .flat_map(|&peak| [peak, peak, peak, 255])
        .collect::<Vec<_>>();
    let distance_bytes = distances
        .iter()
        .flat_map(|&value| [value, 0.0, 0.0, 1.0])
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();

    let mut graph = RenderGraph::new();
    let mask = graph.import_texture(mask_desc).unwrap();
    graph.add_upload(mask, mask_pixels.clone()).unwrap();
    let peak_texture = graph.import_texture(peak_desc).unwrap();
    graph.add_upload(peak_texture, peak_pixels).unwrap();
    let distance_texture = graph.import_texture(distance_desc).unwrap();
    graph.add_upload(distance_texture, distance_bytes).unwrap();
    let candidate = add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
    let fallback = add_object_marker_fallback_to_graph(
        &mut graph,
        distance_texture,
        peak_texture,
        candidate.labels_and_status,
    )
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("fallback", OutputResource::Texture(fallback)),
        OutputBinding::new(
            "labels_and_status",
            OutputResource::Buffer(candidate.labels_and_status),
        ),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, mask, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU must execute tiled candidate fallback contract: {error}");
            }
            eprintln!("skipping tiled candidate fallback contract: {error}");
            return;
        }
    };
    session
        .submit_outputs(
            FrameDesc {
                image: mask_desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            mask_pixels,
        )
        .unwrap();
    let batch = loop {
        match session.poll_outputs_completed() {
            Ok(Some(batch)) => break batch,
            Ok(None) => std::thread::yield_now(),
            Err(error) => panic!("tiled candidate fallback execution failed: {error}"),
        }
    };
    let mut actual_fallback = None;
    let mut actual_labels = None;
    for output in batch.outputs {
        match output.value {
            GraphOutputValue::Texture { pixels, .. } if output.name == "fallback" => {
                actual_fallback = Some(pixels);
            }
            GraphOutputValue::Buffer(buffer) if output.name == "labels_and_status" => {
                actual_labels = Some(buffer.into_u32s().unwrap());
            }
            other => panic!("unexpected tiled candidate fallback output: {other:?}"),
        }
    }

    let labels = cpu_component_labels(width, height, &foreground);
    let mut expected = vec![0_u8; width * height * 4];
    for pixel in expected.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let mut components = BTreeMap::<u32, Vec<usize>>::new();
    for (index, &label) in labels.iter().enumerate() {
        if label != 0 {
            components.entry(label).or_default().push(index);
        }
    }
    for pixels in components.values() {
        let explicit = pixels
            .iter()
            .copied()
            .filter(|&index| peaks[index] >= 128)
            .collect::<Vec<_>>();
        let selected = if explicit.is_empty() {
            let winner = *pixels
                .iter()
                .max_by(|&&left, &&right| {
                    distances[left]
                        .total_cmp(&distances[right])
                        .then_with(|| right.cmp(&left))
                })
                .unwrap();
            vec![winner]
        } else {
            explicit
        };
        for index in selected {
            expected[index * 4..index * 4 + 3].fill(255);
        }
    }
    assert_eq!(
        actual_labels.as_deref().unwrap(),
        [labels.as_slice(), &[0]].concat(),
        "tiled CCL must supply canonical global labels before fallback reduction"
    );
    assert_eq!(
        actual_fallback.as_deref().unwrap(),
        expected,
        "fallback must retain all explicit peaks and choose the global row-major distance argmax"
    );
}

#[test]
fn watershed_jacobi_page_plan_declares_checked_core_output_and_shader_contract() {
    use motionforge_gpu::Pass;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            18,
            18,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = add_object_watershed_jacobi_page_to_graph(&mut graph, input, 16, 16).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.buffers().len(), 1);
    assert_eq!(plan.buffers()[0].id, output);
    assert_eq!(plan.buffers()[0].desc.size, 16 * 16 * 4);
    assert_eq!(plan.passes().len(), 1);
    let Pass::MixedCompute(pass) = &plan.passes()[0] else {
        panic!("one Jacobi page must be one compute pass");
    };
    assert_eq!(
        pass.shader.as_str(),
        "motionforge.object_watershed.jacobi_page"
    );
    assert_eq!(pass.workgroups, [1, 1, 1]);
    assert_eq!(pass.reads, [input]);
    assert!(pass.writes.is_empty());
    assert_eq!(pass.buffer_writes, [output]);
    assert_eq!(
        pass.parameters,
        [16_u32, 16]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        plan.shader_source(&pass.shader),
        Some(include_str!(
            "../algorithms/shaders/object_watershed_jacobi_page.wgsl"
        ))
    );
}

#[test]
fn watershed_frontier_page_plan_declares_stacked_input_and_interleaved_output_contract() {
    use motionforge_gpu::Pass;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            18,
            36,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = add_object_watershed_frontier_page_to_graph(&mut graph, input, 16, 16).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.buffers().len(), 1);
    assert_eq!(plan.buffers()[0].id, output);
    assert_eq!(plan.buffers()[0].desc.size, 16 * 16 * 8);
    assert_eq!(plan.passes().len(), 1);
    let Pass::MixedCompute(pass) = &plan.passes()[0] else {
        panic!("one frontier page must be one compute pass");
    };
    assert_eq!(
        pass.shader.as_str(),
        "motionforge.object_watershed.frontier_page"
    );
    assert_eq!(pass.workgroups, [1, 1, 1]);
    assert_eq!(pass.reads, [input]);
    assert!(pass.writes.is_empty());
    assert_eq!(pass.buffer_writes, [output]);
    assert_eq!(
        pass.parameters,
        [16_u32, 16, 18]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        plan.shader_source(&pass.shader),
        Some(include_str!(
            "../algorithms/shaders/object_watershed_frontier_page.wgsl"
        ))
    );

    let mut invalid_graph = RenderGraph::new();
    let invalid_input = invalid_graph
        .import_texture(TextureDesc::rgba8_2d(
            18,
            18,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert!(
        add_object_watershed_frontier_page_to_graph(&mut invalid_graph, invalid_input, 16, 16,)
            .is_err()
    );
    let invalid_plan = invalid_graph.finish().unwrap();
    assert!(invalid_plan.buffers().is_empty());
    assert!(invalid_plan.passes().is_empty());
}

fn watershed_frontier_reference_step(
    current: &[u32],
    frontier: &[u32],
    width: usize,
    height: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut next = current.to_vec();
    let mut next_frontier = vec![0_u32; current.len()];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if current[index] != 0 {
                continue;
            }
            let neighbors = [
                x.checked_sub(1).map(|neighbor_x| y * width + neighbor_x),
                (x + 1 < width).then_some(y * width + x + 1),
                y.checked_sub(1).map(|neighbor_y| neighbor_y * width + x),
                (y + 1 < height).then_some((y + 1) * width + x),
            ];
            let mut owner = 0_u32;
            let mut conflict = false;
            for neighbor in neighbors.into_iter().flatten() {
                let proposal = frontier[neighbor];
                if proposal <= 1 || proposal == u32::MAX {
                    continue;
                }
                if owner != 0 && owner != proposal {
                    conflict = true;
                } else {
                    owner = proposal;
                }
            }
            if conflict {
                next[index] = u32::MAX;
            } else if owner != 0 {
                next[index] = owner;
                next_frontier[index] = owner;
            }
        }
    }
    (next, next_frontier)
}

fn pack_watershed_frontier_page_halo(
    current: &[u32],
    frontier: &[u32],
    width: usize,
    height: usize,
    page_x: usize,
    page_y: usize,
) -> Vec<u8> {
    const PAGE: usize = 16;
    assert_eq!(current.len(), width * height);
    assert_eq!(frontier.len(), current.len());
    let input_width = PAGE + 2;
    let input_height = PAGE + 2;
    let mut bytes = Vec::with_capacity(input_width * input_height * 8);
    for (plane, background) in [(current, 1_u32), (frontier, 0_u32)] {
        for local_y in 0..input_height {
            for local_x in 0..input_width {
                let x = page_x as isize + local_x as isize - 1;
                let y = page_y as isize + local_y as isize - 1;
                let label = if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
                    plane[y as usize * width + x as usize]
                } else {
                    background
                };
                bytes.extend_from_slice(&label.to_le_bytes());
            }
        }
    }
    bytes
}

#[test]
fn watershed_frontier_page_gpu_matches_every_jacobi_generation_and_page_order_on_metal() {
    use crate::{BufferRange, GraphSession};

    const PAGE: usize = 16;
    let (width, height) = (33_usize, 9_usize);
    let image = TextureDesc::rgba8_2d(
        (PAGE + 2) as u32,
        ((PAGE + 2) * 2) as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph
        .add_upload(input, vec![0_u8; (PAGE + 2) * (PAGE + 2) * 8])
        .unwrap();
    let output =
        add_object_watershed_frontier_page_to_graph(&mut graph, input, PAGE as u32, PAGE as u32)
            .unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, (PAGE * PAGE * 8) as u64),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU must execute watershed frontier page shader: {error}");
            }
            eprintln!("skipping watershed frontier page shader: {error}");
            return;
        }
    };

    let mut current = vec![1_u32; width * height];
    for x in 0..width {
        current[4 * width + x] = 0;
    }
    for y in 0..4 {
        current[y * width + width / 2] = 0;
    }
    current[4 * width] = 2;
    current[4 * width + width - 1] = 3;
    let mut frontier = current
        .iter()
        .map(|label| {
            if *label > 1 && *label != u32::MAX {
                *label
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let columns = width.div_ceil(PAGE);
    let page_count = columns * height.div_ceil(PAGE);
    let mut frame_index = 0_u64;

    for generation in 0..=width * height {
        let (expected_state, expected_frontier) =
            watershed_frontier_reference_step(&current, &frontier, width, height);
        let expected_jacobi_state = watershed_jacobi_reference_step(width, height, &current);
        assert_eq!(
            expected_state, expected_jacobi_state,
            "CPU frontier oracle must preserve Jacobi generation {generation}"
        );
        let expected_changed = expected_jacobi_state != current;
        let expected_unreached = expected_jacobi_state.contains(&0);
        let mut order = (0..page_count).collect::<Vec<_>>();
        match generation % 3 {
            1 => order.reverse(),
            2 => order.rotate_left(1),
            _ => {}
        }
        let mut actual_state = vec![u32::MAX; width * height];
        let mut actual_frontier = vec![u32::MAX; width * height];
        for page in order {
            let page_x = page % columns * PAGE;
            let page_y = page / columns * PAGE;
            let packed = pack_watershed_frontier_page_halo(
                &current, &frontier, width, height, page_x, page_y,
            );
            let (_, readback) = session
                .process_buffer(
                    FrameDesc {
                        image,
                        color: ColorMetadata {
                            color_space: ColorSpace::Srgb,
                            alpha_mode: AlphaMode::Opaque,
                        },
                        timestamp: Timestamp(frame_index as f64),
                        index: frame_index,
                    },
                    packed,
                )
                .unwrap_or_else(|error| {
                    panic!("generation {generation}, page {page} failed: {error}")
                });
            frame_index += 1;
            let words = readback.into_u32s().unwrap();
            assert_eq!(words.len(), PAGE * PAGE * 2);
            let valid_width = width.saturating_sub(page_x).min(PAGE);
            let valid_height = height.saturating_sub(page_y).min(PAGE);
            for y in 0..valid_height {
                for x in 0..valid_width {
                    let local = (y * PAGE + x) * 2;
                    let global = (page_y + y) * width + page_x + x;
                    actual_state[global] = words[local];
                    actual_frontier[global] = words[local + 1];
                }
            }
        }
        assert_eq!(
            actual_state, expected_jacobi_state,
            "GPU frontier state must match Jacobi generation {generation}"
        );
        assert_eq!(
            actual_frontier, expected_frontier,
            "GPU frontier must contain only the newly assigned basin pixels at generation {generation}"
        );
        assert_eq!(expected_changed, actual_state != current);
        assert_eq!(expected_unreached, actual_state.contains(&0));
        if !expected_changed {
            assert!(actual_frontier.iter().all(|label| *label == 0));
            break;
        }
        current = actual_state;
        frontier = actual_frontier;
    }
    assert!(
        current.contains(&u32::MAX),
        "competing fronts must form a conflict"
    );
    assert!(
        current.contains(&0),
        "the conflict must preserve an unreached branch"
    );
}

#[test]
fn watershed_frontier_scratch_gpu_generations_match_jacobi_while_skipping_inactive_pages() {
    use crate::{BufferRange, GraphSession, watershed_page_session};

    const PAGE: usize = 16;
    let (width, height) = (65_usize, 9_usize);
    let pixels = width * height;
    let mut current = vec![1_u32; pixels];
    for x in 0..width {
        current[4 * width + x] = 0;
    }
    for y in 0..4 {
        current[y * width + width / 2] = 0;
    }
    current[4 * width] = 2;
    current[4 * width + width - 1] = 3;
    let mut frontier = current
        .iter()
        .map(|label| {
            if *label > 1 && *label != u32::MAX {
                *label
            } else {
                0
            }
        })
        .collect::<Vec<_>>();

    let image = TextureDesc::rgba8_2d(
        (PAGE + 2) as u32,
        ((PAGE + 2) * 2) as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph
        .add_upload(input, vec![0_u8; (PAGE + 2) * (PAGE + 2) * 8])
        .unwrap();
    let output =
        add_object_watershed_frontier_page_to_graph(&mut graph, input, PAGE as u32, PAGE as u32)
            .unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, (PAGE * PAGE * 8) as u64),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU must execute OOC frontier generations: {error}");
            }
            eprintln!("skipping OOC frontier generations: {error}");
            return;
        }
    };

    let scratch_parent = std::env::temp_dir();
    let mut store = watershed_page_session::WatershedFrontierScratchStore::create(
        &scratch_parent,
        width as u32,
        height as u32,
        (pixels * 12) as u64,
    )
    .unwrap();
    store.initialize(&current, &frontier).unwrap();
    let page_width = PAGE;
    let page_height = PAGE;
    let columns = width.div_ceil(page_width);
    let rows = height.div_ceil(page_height);
    let page_count = columns * rows;
    let mut schedule = watershed_page_session::WatershedFrontierPageSchedule::from_frontier_rows(
        width as u32,
        height as u32,
        PAGE as u32,
        PAGE as u32,
        |y| {
            let row_offset = usize::try_from(y)
                .ok()
                .and_then(|row| row.checked_mul(width))
                .ok_or(crate::watershed_page_session::ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            store.read_current_frontier(row_offset, width)
        },
    )
    .unwrap();
    let mut zero_count = current.iter().filter(|label| **label == 0).count();
    let mut skipped_page_observed = false;
    let mut processed_submissions = 0;
    let mut full_scan_page_submissions = 0_u64;

    for generation in 0..=pixels {
        full_scan_page_submissions += u64::try_from(page_count).unwrap();
        let expected_state = watershed_jacobi_reference_step(width, height, &current);
        let expected_frontier =
            watershed_frontier_reference_step(&current, &frontier, width, height).1;
        let mut active_pages = (0..page_count)
            .filter(|page| schedule.contains(*page))
            .collect::<Vec<_>>();
        if active_pages.len() < page_count {
            skipped_page_observed = true;
        }
        if generation % 2 == 1 {
            active_pages.reverse();
        }
        let mut next_schedule = watershed_page_session::WatershedFrontierPageSchedule::empty(
            width as u32,
            height as u32,
            PAGE as u32,
            PAGE as u32,
        )
        .unwrap();
        let mut changed = false;

        for page in active_pages {
            let page_x = page % columns * page_width;
            let page_y = page / columns * page_height;
            let valid_width = width.saturating_sub(page_x).min(page_width);
            let valid_height = height.saturating_sub(page_y).min(page_height);
            let packed = pack_watershed_frontier_page_from_scratch(
                &mut store, width, height, PAGE, page_x, page_y,
            );
            let (_, readback) = session
                .process_buffer(
                    FrameDesc {
                        image,
                        color: ColorMetadata {
                            color_space: ColorSpace::Srgb,
                            alpha_mode: AlphaMode::Opaque,
                        },
                        timestamp: Timestamp(processed_submissions as f64),
                        index: processed_submissions,
                    },
                    packed,
                )
                .unwrap_or_else(|error| {
                    panic!("generation {generation}, active page {page} failed: {error}")
                });
            processed_submissions += 1;
            let words = readback.into_u32s().unwrap();
            assert_eq!(words.len(), PAGE * PAGE * 2);

            for local_y in 0..valid_height {
                let global_y = page_y + local_y;
                let global_offset = global_y * width + page_x;
                let previous = store.read_state(global_offset, valid_width).unwrap();
                let mut next_state = Vec::with_capacity(valid_width);
                let mut next_frontier = Vec::with_capacity(valid_width);
                for (local_x, previous_label) in previous.iter().copied().enumerate() {
                    let output_index = (local_y * PAGE + local_x) * 2;
                    let state = words[output_index];
                    let frontier = words[output_index + 1];
                    changed |= state != previous_label;
                    zero_count = zero_count
                        .checked_sub(usize::from(previous_label == 0 && state != 0))
                        .and_then(|count| {
                            count.checked_add(usize::from(previous_label != 0 && state == 0))
                        })
                        .expect("watershed zero-pixel count must remain valid");
                    next_state.push(state);
                    next_frontier.push(frontier);
                }
                store.write_state(global_offset, &next_state).unwrap();
                store
                    .write_next_frontier(global_offset, &next_frontier)
                    .unwrap();
                next_schedule
                    .include_frontier_row(page_x as u32, global_y as u32, &next_frontier)
                    .unwrap();
            }
        }

        let actual_state = store.read_state(0, pixels).unwrap();
        assert_eq!(
            actual_state, expected_state,
            "scratch-backed active-page state differs at generation {generation}"
        );
        assert_eq!(
            changed,
            expected_state != current,
            "scratch-backed changed status differs at generation {generation}"
        );
        assert_eq!(
            zero_count > 0,
            expected_state.contains(&0),
            "scratch-backed unreached status differs at generation {generation}"
        );
        if !changed {
            break;
        }
        let actual_next_frontier = store.read_next_frontier(0, pixels).unwrap();
        assert_eq!(
            actual_next_frontier, expected_frontier,
            "scratch-backed frontier differs at generation {generation}"
        );
        store.swap_frontiers().unwrap();
        current = actual_state;
        frontier = expected_frontier;
        schedule = next_schedule;
    }

    assert!(
        skipped_page_observed,
        "sparse waves must skip untouched pages"
    );
    assert!(processed_submissions > 0);
    assert!(processed_submissions < full_scan_page_submissions);
    eprintln!(
        "scratch-backed GPU frontier page submissions: active={processed_submissions}, full_scan={full_scan_page_submissions}"
    );
    assert!(current.contains(&u32::MAX));
    assert!(current.contains(&0));
}

fn pack_watershed_frontier_page_from_scratch(
    store: &mut crate::watershed_page_session::WatershedFrontierScratchStore,
    width: usize,
    height: usize,
    page_extent: usize,
    page_x: usize,
    page_y: usize,
) -> Vec<u8> {
    let input_width = page_extent + 2;
    let input_height = page_extent + 2;
    let mut bytes = Vec::with_capacity(input_width * input_height * 8);
    for is_frontier in [false, true] {
        for local_y in 0..input_height {
            let global_y = page_y as isize + local_y as isize - 1;
            let mut row = vec![if is_frontier { 0_u32 } else { 1_u32 }; input_width];
            if (0..height as isize).contains(&global_y) {
                let global_x = page_x.saturating_sub(1);
                let local_start = usize::from(page_x == 0);
                let copy_width = width
                    .saturating_sub(global_x)
                    .min(input_width - local_start);
                if copy_width > 0 {
                    let offset = global_y as usize * width + global_x;
                    let source = if is_frontier {
                        store.read_current_frontier(offset, copy_width).unwrap()
                    } else {
                        store.read_state(offset, copy_width).unwrap()
                    };
                    row[local_start..local_start + copy_width].copy_from_slice(&source);
                }
            }
            for label in row {
                bytes.extend_from_slice(&label.to_le_bytes());
            }
        }
    }
    bytes
}

fn watershed_jacobi_reference_step(width: usize, height: usize, current: &[u32]) -> Vec<u32> {
    let mut next = current.to_vec();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if current[index] != 0 {
                continue;
            }
            let neighbors = [
                x.checked_sub(1).map(|neighbor_x| y * width + neighbor_x),
                (x + 1 < width).then_some(y * width + x + 1),
                y.checked_sub(1).map(|neighbor_y| neighbor_y * width + x),
                (y + 1 < height).then_some((y + 1) * width + x),
            ];
            let mut owner = 0_u32;
            let mut conflict = false;
            for neighbor_index in neighbors.into_iter().flatten() {
                let label = current[neighbor_index];
                if label <= 1 || label == u32::MAX {
                    continue;
                }
                if owner != 0 && owner != label {
                    conflict = true;
                } else {
                    owner = label;
                }
            }
            next[index] = if conflict { u32::MAX } else { owner };
        }
    }
    next
}

fn pack_watershed_page_halo(
    width: usize,
    height: usize,
    current: &[u32],
    page_x: usize,
    page_y: usize,
) -> Vec<u8> {
    const PAGE: usize = 16;
    assert_eq!(current.len(), width * height);
    let mut bytes = Vec::with_capacity((PAGE + 2) * (PAGE + 2) * 4);
    for local_y in 0..PAGE + 2 {
        for local_x in 0..PAGE + 2 {
            let x = page_x as isize + local_x as isize - 1;
            let y = page_y as isize + local_y as isize - 1;
            let label = if x >= 0 && y >= 0 && x < width as isize && y < height as isize {
                current[y as usize * width + x as usize]
            } else {
                1
            };
            bytes.extend_from_slice(&label.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn watershed_jacobi_page_gpu_matches_every_generation_and_page_order_on_metal() {
    use crate::{BufferRange, GraphSession};
    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};

    const PAGE: usize = 16;
    let (width, height) = (33_usize, 9_usize);
    let mut initial = vec![1_u32; width * height];
    for x in 0..width {
        initial[4 * width + x] = 0;
    }
    for y in 0..4 {
        initial[y * width + width / 2] = 0;
    }
    initial[4 * width] = 2;
    initial[4 * width + width - 1] = 3;

    let image = TextureDesc::rgba8_2d(
        (PAGE + 2) as u32,
        (PAGE + 2) as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let initial_upload = vec![1_u8; (PAGE + 2) * (PAGE + 2) * 4];
    graph.add_upload(input, initial_upload.clone()).unwrap();
    let output =
        add_object_watershed_jacobi_page_to_graph(&mut graph, input, PAGE as u32, PAGE as u32)
            .unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, (PAGE * PAGE * 4) as u64),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU must execute watershed Jacobi page shader: {error}");
            }
            eprintln!("skipping watershed Jacobi page shader: {error}");
            return;
        }
    };
    let columns = width.div_ceil(PAGE);
    let rows = height.div_ceil(PAGE);
    let mut frame_index = 0_u64;
    let mut current = initial;

    for generation in 0..=width * height {
        let expected_next = watershed_jacobi_reference_step(width, height, &current);
        let changed = expected_next != current;
        let unreached = expected_next.contains(&0);
        let mut page_order = (0..columns * rows).collect::<Vec<_>>();
        if generation % 2 == 1 {
            page_order.reverse();
        }
        let mut actual_next = vec![u32::MAX; width * height];
        for page in page_order {
            let page_x = page % columns * PAGE;
            let page_y = page / columns * PAGE;
            let bytes = pack_watershed_page_halo(width, height, &current, page_x, page_y);
            let (_, readback) = session
                .process_buffer(
                    FrameDesc {
                        image,
                        color: ColorMetadata {
                            color_space: ColorSpace::Srgb,
                            alpha_mode: AlphaMode::Opaque,
                        },
                        timestamp: Timestamp(frame_index as f64),
                        index: frame_index,
                    },
                    bytes,
                )
                .unwrap_or_else(|error| panic!("generation {generation}, page {page}: {error}"));
            frame_index += 1;
            let labels = readback.into_u32s().unwrap();
            let valid_width = width.saturating_sub(page_x).min(PAGE);
            let valid_height = height.saturating_sub(page_y).min(PAGE);
            for y in 0..valid_height {
                let from = y * PAGE;
                let to = (page_y + y) * width + page_x;
                actual_next[to..to + valid_width]
                    .copy_from_slice(&labels[from..from + valid_width]);
            }
        }
        assert_eq!(
            actual_next, expected_next,
            "GPU generation {generation} must match the immutable whole-frame Jacobi reference"
        );
        assert_eq!(changed, actual_next != current, "generation changed flag");
        assert_eq!(
            unreached,
            actual_next.contains(&0),
            "generation unreached flag"
        );
        if !changed {
            assert!(
                unreached,
                "competing fronts must leave the upstream tail unreached"
            );
            assert_eq!(actual_next[4 * width + width / 2], u32::MAX);
            break;
        }
        current = actual_next;
        assert!(
            generation < width * height,
            "Jacobi recurrence must converge"
        );
    }
}

fn watershed_jacobi_reference_until_stable(
    width: usize,
    height: usize,
    mut current: Vec<u32>,
    generation_limit: usize,
) -> Result<Vec<u32>, u32> {
    for _ in 0..generation_limit {
        let next = watershed_jacobi_reference_step(width, height, &current);
        if next == current {
            if next.contains(&0) {
                return Err(3);
            }
            return Ok(mark_watershed_boundaries_reference(width, height, &next));
        }
        current = next;
    }
    Err(1)
}

fn mark_watershed_boundaries_reference(width: usize, height: usize, labels: &[u32]) -> Vec<u32> {
    let mut output = labels.to_vec();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let value = labels[index];
            if value <= 1 || value == u32::MAX {
                continue;
            }
            let neighbors = [
                x.checked_sub(1).map(|neighbor_x| y * width + neighbor_x),
                (x + 1 < width).then_some(y * width + x + 1),
                y.checked_sub(1).map(|neighbor_y| neighbor_y * width + x),
                (y + 1 < height).then_some((y + 1) * width + x),
            ];
            if neighbors.into_iter().flatten().any(|neighbor_index| {
                let neighbor = labels[neighbor_index];
                neighbor > 1 && neighbor != u32::MAX && neighbor < value
            }) {
                output[index] = u32::MAX;
            }
        }
    }
    output
}

#[test]
fn watershed_paged_session_matches_whole_frame_reference_and_withholds_failures_on_metal() {
    use crate::algorithms::{ObjectWatershedPagedSession, ObjectWatershedPagedSessionError};
    use motionforge_core::CancellationToken;

    let width = 33_usize;
    let height = 1_usize;
    let mut initial = vec![1; width * height];
    initial.fill(0);
    initial[0] = 2;
    let expected = watershed_jacobi_reference_until_stable(width, height, initial.clone(), width)
        .expect("single-source corridor converges without unreached pixels");
    let session = match ObjectWatershedPagedSession::new(
        width as u32,
        height as u32,
        initial.clone(),
        0,
        0,
        width as u32,
        1_000_000,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU must create paged watershed session: {error}");
            }
            eprintln!("skipping paged watershed session contract: {error}");
            return;
        }
    };
    let actual = session
        .run(&CancellationToken::new())
        .expect("paged corridor should converge");
    assert_eq!(actual, expected, "final page-session labels and boundaries");

    let adjacent_basins = ObjectWatershedPagedSession::new(2, 1, vec![2, 3], 0, 0, 2, 100_000)
        .expect("adjacent basin labels are a valid converged state")
        .run(&CancellationToken::new())
        .expect("adjacent basin labels are already stable");
    assert_eq!(
        adjacent_basins,
        [2, u32::MAX],
        "final boundary marking must preserve the existing lower-label edge rule"
    );

    let exhausted = ObjectWatershedPagedSession::new(
        width as u32,
        height as u32,
        initial.clone(),
        0,
        0,
        1,
        1_000_000,
    )
    .expect("one-generation session plan is valid")
    .run(&CancellationToken::new());
    assert!(
        matches!(
            exhausted,
            Err(ObjectWatershedPagedSessionError::GenerationExhausted { limit: 1 })
        ),
        "a changing partial generation must not be published as complete"
    );

    let no_marker = vec![0, 1, 1, 1];
    let status = ObjectWatershedPagedSession::new(4, 1, no_marker, 0, 0, 4, 1_000_000)
        .expect("no-marker input is structurally valid")
        .run(&CancellationToken::new());
    assert!(
        matches!(
            status,
            Err(ObjectWatershedPagedSessionError::RuntimeStatus { status: 4 })
        ),
        "missing markers must keep the existing watershed status precedence"
    );

    let (width, height) = (33_usize, 9_usize);
    let mut blocked_tail = vec![1_u32; width * height];
    for x in 0..width {
        blocked_tail[4 * width + x] = 0;
    }
    for y in 0..4 {
        blocked_tail[y * width + width / 2] = 0;
    }
    blocked_tail[4 * width] = 2;
    blocked_tail[4 * width + width - 1] = 3;
    assert_eq!(
        watershed_jacobi_reference_until_stable(
            width,
            height,
            blocked_tail.clone(),
            width * height,
        ),
        Err(3),
        "independent CPU recurrence must preserve the unreached tail status"
    );
    let status = ObjectWatershedPagedSession::new(
        width as u32,
        height as u32,
        blocked_tail,
        0,
        0,
        (width * height) as u32,
        100_000,
    )
    .expect("competing fronts are valid paged input")
    .run(&CancellationToken::new());
    assert!(
        matches!(
            status,
            Err(ObjectWatershedPagedSessionError::RuntimeStatus { status: 3 })
        ),
        "the page session must withhold labels when a conflict barrier leaves foreground unreached"
    );
}

#[test]
fn watershed_frontier_paged_session_matches_jacobi_from_initial_pages_on_metal() {
    use crate::watershed_page_session::{
        ObjectWatershedFrontierPagedSession, ObjectWatershedPagedSessionError,
        PagedWatershedOptions,
    };
    use motionforge_core::CancellationToken;
    use std::sync::{Arc, Mutex};

    const WIDTH: usize = 65;
    const HEIGHT: usize = 9;
    const PAGE: u32 = 16;
    let page_shape = (PAGE, PAGE);
    let generation_limit = (WIDTH * HEIGHT) as u32;
    let scratch_limit = (WIDTH * HEIGHT * 12) as u64;

    let run_candidate = |initial: Vec<u32>, reverse_page_order: bool| {
        let callback_pages = Arc::new(Mutex::new(Vec::new()));
        let callback_pages_for_read = callback_pages.clone();
        let backend = match crate::WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("required Metal must create the frontier pager backend: {error}");
                }
                eprintln!("skipping frontier paged session: {error}");
                return None;
            }
        };
        let session = ObjectWatershedFrontierPagedSession::new_from_initial_pages_with_backend(
            WIDTH as u32,
            HEIGHT as u32,
            PagedWatershedOptions {
                generation_limit,
                maximum_host_payload_bytes: 1 << 20,
                scratch_directory: &std::env::temp_dir(),
                maximum_scratch_payload_bytes: scratch_limit,
                scratch_io_counts: None,
            },
            page_shape,
            backend,
            move |origin, extent| {
                callback_pages_for_read
                    .lock()
                    .unwrap()
                    .push((origin, extent));
                let mut page = Vec::with_capacity((extent[0] * extent[1]) as usize);
                for y in origin[1]..origin[1] + extent[1] {
                    let start = (y as usize) * WIDTH + origin[0] as usize;
                    page.extend_from_slice(&initial[start..start + extent[0] as usize]);
                }
                Ok(page)
            },
        );
        match session {
            Ok(mut session) => {
                session.set_reverse_page_order_for_test(reverse_page_order);
                let cancellation = CancellationToken::new();
                let completed = loop {
                    match session.poll(&cancellation) {
                        Ok(_) if session.is_converged() => break Ok(()),
                        Ok(_) => std::thread::yield_now(),
                        Err(error) => break Err(error),
                    }
                };
                Some(Ok((
                    completed,
                    callback_pages.lock().unwrap().clone(),
                    session,
                )))
            }
            Err(error) => Some(Err(error)),
        }
    };

    let mut connected_corridor = vec![1_u32; WIDTH * HEIGHT];
    for x in 0..WIDTH {
        connected_corridor[4 * WIDTH + x] = 0;
    }
    connected_corridor[4 * WIDTH] = 2;
    connected_corridor[4 * WIDTH + WIDTH - 1] = 3;
    let expected = watershed_jacobi_reference_until_stable(
        WIDTH,
        HEIGHT,
        connected_corridor.clone(),
        generation_limit as usize,
    )
    .expect("the two-front corridor has no unreached foreground");
    let (actual, callback_pages, mut session) =
        match run_candidate(connected_corridor.clone(), false) {
            None => return,
            Some(Ok(result)) => result,
            Some(Err(error)) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("required Metal must create the frontier pager: {error}");
                }
                eprintln!("skipping frontier paged session: {error}");
                return;
            }
        };
    actual.expect("connected frontier corridor must converge");
    assert_eq!(
        callback_pages,
        vec![
            ([0, 0], [16, 9]),
            ([16, 0], [16, 9]),
            ([32, 0], [16, 9]),
            ([48, 0], [16, 9]),
            ([64, 0], [1, 9]),
        ],
        "initial labels must be consumed as all five partial-page extents"
    );
    let mut streamed = vec![0_u32; WIDTH * HEIGHT];
    for origin_x in (0..WIDTH).step_by(PAGE as usize) {
        let extent = [(WIDTH - origin_x).min(PAGE as usize) as u32, HEIGHT as u32];
        let page = session
            .read_converged_boundary_page([origin_x as u32, 0], extent)
            .expect("converged boundary page must remain readable");
        for y in 0..HEIGHT {
            let source = y * extent[0] as usize;
            let destination = y * WIDTH + origin_x;
            streamed[destination..destination + extent[0] as usize]
                .copy_from_slice(&page[source..source + extent[0] as usize]);
        }
    }
    assert_eq!(
        streamed, expected,
        "streamed final labels and boundaries must match the independent Jacobi output"
    );
    assert_eq!(
        session
            .read_converged_boundary_page([64, 0], [1, 9])
            .expect("converged partial edge page must remain readable"),
        (0..HEIGHT)
            .map(|y| expected[y * WIDTH + 64])
            .collect::<Vec<_>>(),
        "streamed partial edge page must match the independent Jacobi output"
    );
    session
        .retire_converged_generations()
        .expect("converged frontier scratch should retire explicitly");

    let (reverse_actual, _, mut reverse_session) = match run_candidate(connected_corridor, true) {
        Some(Ok(result)) => result,
        Some(Err(error)) => panic!("reverse frontier page order must execute: {error}"),
        None => return,
    };
    reverse_actual.expect("reverse frontier corridor must converge");
    let mut reverse_streamed = vec![0_u32; WIDTH * HEIGHT];
    for origin_x in (0..WIDTH).step_by(PAGE as usize) {
        let extent = [(WIDTH - origin_x).min(PAGE as usize) as u32, HEIGHT as u32];
        let page = reverse_session
            .read_converged_boundary_page([origin_x as u32, 0], extent)
            .expect("reverse converged boundary page must remain readable");
        for y in 0..HEIGHT {
            let source = y * extent[0] as usize;
            let destination = y * WIDTH + origin_x;
            reverse_streamed[destination..destination + extent[0] as usize]
                .copy_from_slice(&page[source..source + extent[0] as usize]);
        }
    }
    assert_eq!(
        reverse_streamed, expected,
        "reverse page order must preserve exact labels and boundaries"
    );
    reverse_session.retire_converged_generations().unwrap();

    let mut blocked_corridor = vec![1_u32; WIDTH * HEIGHT];
    for x in 0..WIDTH {
        blocked_corridor[4 * WIDTH + x] = 0;
    }
    for y in 0..4 {
        blocked_corridor[y * WIDTH + WIDTH / 2] = 0;
    }
    blocked_corridor[4 * WIDTH] = 2;
    blocked_corridor[4 * WIDTH + WIDTH - 1] = 3;
    assert_eq!(
        watershed_jacobi_reference_until_stable(
            WIDTH,
            HEIGHT,
            blocked_corridor.clone(),
            generation_limit as usize,
        ),
        Err(3),
        "the independent Jacobi oracle must preserve the conflict-blocked unreached branch"
    );
    let (actual, _, _) = run_candidate(blocked_corridor, false)
        .expect("required Metal must remain available for the second candidate fixture")
        .expect("the same GPU pager must accept a valid conflict/unreached fixture");
    assert!(
        matches!(
            actual,
            Err(ObjectWatershedPagedSessionError::RuntimeStatus { status: 3 })
        ),
        "candidate must withhold final labels with the Jacobi unreached status"
    );
}

#[test]
fn watershed_frontier_paged_session_rejects_scratch_quota_before_page_reads() {
    use crate::watershed_page_session::{
        ObjectWatershedFrontierPagedSession, ObjectWatershedPagedSessionError,
        PagedWatershedOptions,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    const WIDTH: u32 = 65;
    const HEIGHT: u32 = 9;
    const PAGE: u32 = 16;
    let backend = match crate::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required Metal must create the frontier preflight backend: {error}");
            }
            eprintln!("skipping frontier preflight backend test: {error}");
            return;
        }
    };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-frontier-preflight-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();
    let page_reads = AtomicUsize::new(0);
    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let result = ObjectWatershedFrontierPagedSession::new_from_initial_pages_with_backend(
        WIDTH,
        HEIGHT,
        PagedWatershedOptions {
            generation_limit: (WIDTH * HEIGHT),
            maximum_host_payload_bytes: 1 << 20,
            scratch_directory: &scratch,
            maximum_scratch_payload_bytes: pixels * 12 - 1,
            scratch_io_counts: None,
        },
        (PAGE, PAGE),
        backend,
        |_, _| {
            page_reads.fetch_add(1, Ordering::Relaxed);
            Ok(vec![1; (PAGE * PAGE) as usize])
        },
    );
    let error = match result {
        Ok(_) => panic!("12P-1 must be rejected before the source page callback"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
            limit_bytes,
            required_bytes,
        } if limit_bytes == pixels * 12 - 1 && required_bytes == pixels * 12
    ));
    assert_eq!(page_reads.load(Ordering::Relaxed), 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn watershed_paged_session_rejects_host_budget_before_backend_creation() {
    use crate::algorithms::{ObjectWatershedPagedSession, ObjectWatershedPagedSessionError};

    let error = match ObjectWatershedPagedSession::new(33, 1, vec![1; 33], 0, 0, 33, 1) {
        Ok(_) => panic!("one byte cannot contain the two label generations and page buffers"),
        Err(error) => error,
    };
    let ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
        limit_bytes,
        required_bytes,
    } = error
    else {
        panic!("expected a typed host budget rejection before backend creation");
    };
    assert_eq!(limit_bytes, 1);
    assert!(required_bytes > limit_bytes);
}

#[test]
fn watershed_paged_session_budget_accounts_for_final_boundary_output() {
    use crate::algorithms::{ObjectWatershedPagedSession, ObjectWatershedPagedSessionError};

    fn required_bytes(pixel_count: usize) -> u64 {
        let error = match ObjectWatershedPagedSession::new(
            pixel_count as u32,
            1,
            vec![1; pixel_count],
            0,
            0,
            pixel_count as u32,
            1,
        ) {
            Ok(_) => panic!("one byte cannot admit the session payload"),
            Err(error) => error,
        };
        let ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded { required_bytes, .. } =
            error
        else {
            panic!("expected a typed host-payload rejection");
        };
        required_bytes
    }

    let one_pixel = required_bytes(1);
    let two_pixels = required_bytes(2);
    assert_eq!(
        two_pixels - one_pixel,
        12,
        "each added label pixel contributes initial state, next state, and returned output"
    );
}

#[test]
fn tiled_candidate_capacity_overflow_is_typed_and_transactional() {
    let mut graph = RenderGraph::new();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(65_536, 65_536, TextureUsage::SAMPLED))
        .unwrap();
    let error = add_object_components_tiled_to_graph(&mut graph, mask)
        .expect_err("P above the one-based u32 label domain must fail before graph mutation");
    assert!(matches!(
        error,
        motionforge_algorithms::ObjectComponentsTiledError::CapacityOverflow
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert!(plan.buffers().is_empty());
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.runtime_repeat_regions().is_empty());
}

#[test]
fn tiled_candidate_plan_reports_exact_resident_graph_buffer_payload() {
    for (width, height) in [(33_u32, 17_u32), (640, 360), (1920, 1080)] {
        let mut graph = RenderGraph::new();
        let mask = graph
            .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
            .unwrap();
        let candidate = add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
        let pixels = u64::from(width) * u64::from(height);
        let tile_count = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
        let expected_seam_bytes = candidate.max_seam_pair_count * 8 + 8;
        let expected_bytes = pixels * 16 + tile_count * 4 + expected_seam_bytes + 12;

        let plan = graph.finish().unwrap();
        let size = |buffer| {
            plan.buffers()
                .iter()
                .find(|resource| resource.id == buffer)
                .unwrap()
                .desc
                .size
        };
        assert_eq!(size(candidate.local_labels), pixels * 4, "{width}x{height}");
        assert_eq!(size(candidate.local_status), 4, "{width}x{height}");
        assert_eq!(
            size(candidate.tile_flags),
            tile_count * 4,
            "{width}x{height}"
        );
        assert_eq!(
            size(candidate.seam_pairs_and_count),
            expected_seam_bytes,
            "{width}x{height}"
        );
        assert_eq!(size(candidate.root_a), pixels * 4, "{width}x{height}");
        assert_eq!(size(candidate.root_b), pixels * 4, "{width}x{height}");
        assert_eq!(size(candidate.merge_status), 4, "{width}x{height}");
        assert_eq!(
            size(candidate.labels_and_status),
            (pixels + 1) * 4,
            "{width}x{height}"
        );
        assert_eq!(
            plan.known_payload_estimate().unwrap().buffer_bytes,
            expected_bytes,
            "all candidate graph buffers are resident concurrently at {width}x{height}"
        );
    }
}

#[test]
fn tiled_merge_check_prioritizes_pair_overflow_as_typed_runtime_failure() {
    let (width, height) = (512_u32, 1_u32);
    let pixels = vec![0_u8; width as usize * 4];
    let texture_desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture_desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();

    let storage = BufferUsage::STORAGE | BufferUsage::COPY_DST;
    let root_a = graph
        .create_buffer(BufferDesc::new(u64::from(width) * 4, storage))
        .unwrap();
    let root_b = graph
        .create_buffer(BufferDesc::new(u64::from(width) * 4, storage))
        .unwrap();
    let seam_pairs = graph.create_buffer(BufferDesc::new(8, storage)).unwrap();
    let flags = graph
        .create_buffer(BufferDesc::new(8, BufferUsage::STORAGE))
        .unwrap();
    let status = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let roots = (1..=width).collect::<Vec<_>>();
    let mut changed_roots = roots.clone();
    changed_roots[0] = 0;
    let encode_u32s = |values: &[u32]| {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>()
    };
    graph
        .add_buffer_upload(root_a, encode_u32s(&roots))
        .unwrap();
    graph
        .add_buffer_upload(root_b, encode_u32s(&changed_roots))
        .unwrap();
    graph
        .add_buffer_upload(seam_pairs, encode_u32s(&[0, 1]))
        .unwrap();

    let parameters = [width, height, width.div_ceil(16), 1, 0]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    let check_shader = ShaderId::new("motionforge.object_components_tiled_merge_check");
    let reduce_shader = ShaderId::new("motionforge.object_components_tiled_merge_reduce");
    graph
        .register_wgsl(
            check_shader.clone(),
            include_str!("../algorithms/shaders/object_components_tiled_merge_check.wgsl"),
        )
        .unwrap();
    graph
        .register_wgsl(
            reduce_shader.clone(),
            include_str!("../algorithms/shaders/object_components_tiled_merge_reduce.wgsl"),
        )
        .unwrap();
    let add_check = |graph: &mut RenderGraph, label: &str| {
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: label.into(),
                shader: check_shader.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, root_a, Access::Read),
                    BufferBinding::storage(1, root_b, Access::Read),
                    BufferBinding::storage(2, seam_pairs, Access::Read),
                    BufferBinding::storage(3, flags, Access::Write),
                ],
                buffer_reads: vec![root_a, root_b, seam_pairs],
                buffer_writes: vec![flags],
                workgroups: [2, 1, 1],
                parameters: parameters.clone(),
            })
            .unwrap()
    };
    let add_reduce = |graph: &mut RenderGraph, label: &str| {
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: label.into(),
                shader: reduce_shader.clone(),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, flags, Access::Read),
                    BufferBinding::storage(1, status, Access::Write),
                ],
                buffer_reads: vec![flags],
                buffer_writes: vec![status],
                workgroups: [1, 1, 1],
                parameters: parameters.clone(),
            })
            .unwrap()
    };
    let initial_check = add_check(&mut graph, "check simultaneous root change and overflow");
    let initial_reduce = add_reduce(&mut graph, "reduce fatal merge status");
    let repeat_check = add_check(&mut graph, "repeat merge check");
    let repeat_reduce = add_reduce(&mut graph, "repeat merge status reduction");
    graph
        .register_runtime_repeat_region(RuntimeRepeatRegion {
            initial_passes: vec![initial_check, initial_reduce],
            passes: vec![repeat_check, repeat_reduce],
            condition_buffer: status,
            condition_offset: 0,
            rounds_per_chunk: 1,
            chunks_per_submission: 1,
            maximum_repeats: 1,
        })
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("input", OutputResource::Texture(input)),
        OutputBinding::new("status", OutputResource::Buffer(status)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 requires tiled merge status fixture: {error}");
            }
            eprintln!("skipping tiled merge status GPU fixture: {error}");
            return;
        }
    };
    session
        .submit_outputs(
            FrameDesc {
                image: texture_desc,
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

    let started = std::time::Instant::now();
    loop {
        match session.poll_outputs_completed() {
            Err(ProcessingSessionError::RuntimeAlgorithmStatus { status: 2 }) => break,
            Err(error) => panic!("expected typed fatal status 2, got {error:?}"),
            Ok(Some(_)) => panic!("fatal algorithm status must not publish selected outputs"),
            Ok(None) => {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(30),
                    "merge status fixture exceeded 30 seconds"
                );
                std::thread::yield_now();
            }
        }
    }
}
