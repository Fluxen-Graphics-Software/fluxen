use super::*;
use fluxen_gpu::Pass;

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn certified_tile_watershed_rejects_invalid_extent_mask_marker_status_and_seams() {
    use ObjectWatershedTileCertificateError as CertificateError;

    assert_eq!(
        certify_independent_watershed_tiles(0, 1, &[], &[0]),
        Err(CertificateError::InvalidExtent)
    );
    assert_eq!(
        certify_independent_watershed_tiles(u32::MAX, 2, &[], &[0]),
        Err(CertificateError::InvalidExtent)
    );
    assert_eq!(
        certify_independent_watershed_tiles(2, 2, &[true; 3], &[0; 5]),
        Err(CertificateError::InvalidInputLength)
    );
    assert_eq!(
        certify_independent_watershed_tiles(2, 2, &[true; 4], &[0; 4]),
        Err(CertificateError::InvalidInputLength)
    );
    assert_eq!(
        certify_independent_watershed_tiles(2, 2, &[true; 4], &[0, 0, 0, 0, 1]),
        Err(CertificateError::UpstreamFailure)
    );
    assert_eq!(
        certify_independent_watershed_tiles(2, 2, &[true; 4], &[0; 5]),
        Err(CertificateError::UnseededForegroundComponent)
    );

    let mut horizontal = vec![false; 32 * 16];
    horizontal[7 * 32 + 15] = true;
    horizontal[7 * 32 + 16] = true;
    assert!(matches!(
        certify_independent_watershed_tiles(32, 16, &horizontal, &[0; 32 * 16 + 1]),
        Err(CertificateError::TileBoundaryCrossing { position: [15, 7] })
    ));

    let mut vertical = vec![false; 16 * 32];
    vertical[15 * 16 + 7] = true;
    vertical[16 * 16 + 7] = true;
    assert!(matches!(
        certify_independent_watershed_tiles(16, 32, &vertical, &[0; 16 * 32 + 1]),
        Err(CertificateError::TileBoundaryCrossing { position: [7, 15] })
    ));
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn certified_tile_watershed_graph_declares_exact_shader_resources_and_partial_dispatch() {
    let width = 17;
    let height = 19;
    let pixel_count = width * height;
    let foreground = vec![false; pixel_count as usize];
    let markers = vec![0; pixel_count as usize + 1];
    let certificate = certify_independent_watershed_tiles(width, height, &foreground, &markers)
        .expect("empty foreground has no cross-tile components to merge");

    let mut graph = RenderGraph::new();
    let image = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let marker_buffer = graph
        .create_buffer(BufferDesc::new(
            u64::from(pixel_count + 1) * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_buffer_upload(marker_buffer, vec![0; (pixel_count as usize + 1) * 4])
        .unwrap();
    let output = add_object_watershed_to_graph_until_converged_for_independent_tiles(
        &mut graph,
        image,
        marker_buffer,
        certificate,
    )
    .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 2);
    assert!(matches!(
        &plan.passes()[0],
        Pass::BufferUpload { buffer, .. } if *buffer == marker_buffer
    ));
    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass) => Some(pass),
            other => {
                assert!(matches!(other, Pass::BufferUpload { .. }));
                None
            }
        })
        .expect("certified tile watershed declares one mixed compute pass");
    assert_eq!(
        pass.shader,
        ShaderId::new("motionforge.object_watershed.tile_local_independent")
    );
    assert_eq!(pass.reads, [image]);
    assert!(pass.writes.is_empty());
    assert_eq!(pass.buffer_reads, [marker_buffer]);
    assert_eq!(pass.buffer_writes, [output]);
    assert_eq!(pass.workgroups, [2, 2, 1]);
    assert!(pass.parameters.is_empty());
    assert_eq!(
        pass.buffer_bindings
            .iter()
            .map(|binding| (binding.slot, binding.buffer, binding.access))
            .collect::<Vec<_>>(),
        [(1, marker_buffer, Access::Read), (2, output, Access::Write)]
    );
    assert_eq!(
        plan.shader_source(&pass.shader),
        Some(include_str!("shaders/object_watershed_tile_local.wgsl"))
    );
    let output_resource = plan
        .buffers()
        .iter()
        .find(|resource| resource.id == output)
        .expect("output buffer is declared");
    assert_eq!(output_resource.desc.size, u64::from(pixel_count + 1) * 4);
    assert!(output_resource.desc.usage.contains(BufferUsage::COPY_SRC));
}

#[test]
fn compact_contour_decode_restores_order_and_validates_header() {
    let mut graph = fluxen_gpu::RenderGraph::new();
    let buffer = graph
        .create_buffer(fluxen_core::BufferDesc::new(
            3 * 2 * 32,
            fluxen_core::BufferUsage::STORAGE | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let contours = GpuObjectContourEdges {
        buffer,
        byte_len: 3 * 2 * 32,
        width: 3,
        height: 2,
        label_buffer: Some(buffer),
    };
    let mut compact = vec![0xffff_fffc, 1, 4, 0, u32::MAX];
    compact.extend_from_slice(&[22, 0, 2, 0, 0, 0, 15, 0, 3, 9, 0, 1]);
    compact.resize(35, 0);
    let labels = [2, 2, 2, 2, 2, 2, 0];

    let rings = contours.decode(&compact, Some(&labels)).unwrap();

    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].cycle_id, 0);
    assert_eq!(rings[0].label, Some(2));
    assert_eq!(
        rings[0].vertices,
        [
            GpuContourPoint { x: 0, y: 0 },
            GpuContourPoint { x: 3, y: 0 },
            GpuContourPoint { x: 3, y: 2 },
            GpuContourPoint { x: 0, y: 2 },
        ]
    );
    assert_eq!(rings[0].signed_area2, 12);

    let mut failed = compact;
    failed[3] = 3;
    assert_eq!(
        contours.decode(&failed, Some(&labels)),
        Err(GpuContourDecodeError::InvalidEdgeState {
            slot: u32::MAX as usize,
            state: 3,
        })
    );
}

#[test]
fn sparse_contour_builder_bounds_resources_and_declares_compact_index_passes() {
    let mut graph = fluxen_gpu::RenderGraph::new();
    let labels = graph
        .create_buffer(fluxen_core::BufferDesc::new(
            7 * 4,
            fluxen_core::BufferUsage::STORAGE
                | fluxen_core::BufferUsage::COPY_DST
                | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_buffer_upload(labels, vec![0; 7 * 4]).unwrap();
    let active_slots = [0, 3, 4, 23];
    let contours = add_object_label_contour_edges_sparse_slots_to_graph(
        &mut graph,
        3,
        2,
        labels,
        &active_slots,
    )
    .unwrap();
    assert_eq!(contours.byte_len, 20 + 12 * active_slots.len() as u64);
    assert_eq!(
        graph.buffer_desc(contours.buffer).unwrap().size,
        contours.byte_len
    );
    let mut invalid_graph = fluxen_gpu::RenderGraph::new();
    let invalid_labels = invalid_graph
        .create_buffer(fluxen_core::BufferDesc::new(
            7 * 4,
            fluxen_core::BufferUsage::STORAGE
                | fluxen_core::BufferUsage::COPY_DST
                | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    invalid_graph
        .add_buffer_upload(invalid_labels, vec![0; 7 * 4])
        .unwrap();
    assert!(matches!(
        add_object_label_contour_edges_sparse_slots_to_graph(
            &mut invalid_graph,
            3,
            2,
            invalid_labels,
            &[0, 4, 4],
        ),
        Err(ObjectThresholdError::InvalidRange)
    ));
    assert_eq!(invalid_graph.finish().unwrap().passes().len(), 1);
    let plan = graph.finish().unwrap();

    let sparse_link = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.object_cell_edges.sparse_link" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("sparse link shader is declared");
    assert_eq!(sparse_link.workgroups, [1, 1, 1]);
    assert_eq!(
        sparse_link.parameters,
        [3_u32, 2, 4, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    let bindings = &sparse_link.buffer_bindings;
    assert_eq!(
        bindings
            .iter()
            .map(|binding| binding.slot)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(bindings[0].buffer, labels);
    assert_eq!(
        bindings
            .iter()
            .map(|binding| binding.access)
            .collect::<Vec<_>>(),
        [
            fluxen_gpu::Access::Read,
            fluxen_gpu::Access::Read,
            fluxen_gpu::Access::Write,
        ]
    );
    assert_ne!(bindings[1].buffer, bindings[0].buffer);
    assert_ne!(bindings[2].buffer, bindings[0].buffer);
    let jump_count = plan
        .passes()
        .iter()
        .filter(|pass| {
            matches!(pass, Pass::BufferCompute(pass) if pass.shader.as_str() == "motionforge.object_cell_edges.cycle_jump")
        })
        .count();
    assert_eq!(jump_count, 2);
}

#[test]
fn sparse_contour_builder_emits_empty_header_without_compute_passes() {
    let mut graph = fluxen_gpu::RenderGraph::new();
    let labels = graph
        .create_buffer(fluxen_core::BufferDesc::new(
            2 * 4,
            fluxen_core::BufferUsage::STORAGE
                | fluxen_core::BufferUsage::COPY_DST
                | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            labels,
            [1_u32, 0].into_iter().flat_map(u32::to_ne_bytes).collect(),
        )
        .unwrap();
    let contours =
        add_object_label_contour_edges_sparse_slots_to_graph(&mut graph, 1, 1, labels, &[])
            .unwrap();
    assert_eq!(contours.byte_len, 20);
    assert_eq!(graph.buffer_desc(contours.buffer).unwrap().size, 20);
    let plan = graph.finish().unwrap();
    assert!(
        plan.passes()
            .iter()
            .all(|pass| !matches!(pass, Pass::BufferCompute(_) | Pass::MixedCompute(_)))
    );
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn compact_contour_builder_bounds_storage_and_declares_append_contract() {
    let mut graph = fluxen_gpu::RenderGraph::new();
    let labels = graph
        .create_buffer(fluxen_core::BufferDesc::new(
            7 * 4,
            fluxen_core::BufferUsage::STORAGE
                | fluxen_core::BufferUsage::COPY_DST
                | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_buffer_upload(labels, vec![0; 7 * 4]).unwrap();
    let contours = add_object_label_contour_edges_compacted_for_capacity_to_graph(
        &mut graph, 3, 2, labels, 10,
    )
    .unwrap();
    assert_eq!(contours.byte_len, 20 + 12 * 10);
    assert_eq!(
        graph.buffer_desc(contours.buffer).unwrap().size,
        contours.byte_len
    );
    assert!(matches!(
        add_object_label_contour_edges_compacted_for_capacity_to_graph(
            &mut graph, 3, 2, labels, 15,
        ),
        Err(ObjectThresholdError::InvalidRange)
    ));

    let mut equal_capacity_graph = fluxen_gpu::RenderGraph::new();
    let labels = equal_capacity_graph
        .create_buffer(fluxen_core::BufferDesc::new(
            5 * 4,
            fluxen_core::BufferUsage::STORAGE
                | fluxen_core::BufferUsage::COPY_DST
                | fluxen_core::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    equal_capacity_graph
        .add_buffer_upload(labels, vec![0; 5 * 4])
        .unwrap();
    assert!(matches!(
        add_object_label_contour_edges_compacted_for_capacity_to_graph(
            &mut equal_capacity_graph,
            4,
            1,
            labels,
            9,
        ),
        Err(ObjectThresholdError::InvalidRange)
    ));

    let plan = graph.finish().unwrap();
    let append = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.object_cell_edges.compact_atomic" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("compact append shader is declared");
    assert_eq!(append.workgroups, [1, 1, 1]);
    assert_eq!(
        append.parameters,
        [3_u32, 2, 24, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        append
            .buffer_bindings
            .iter()
            .find(|binding| binding.slot == 4)
            .map(|binding| binding.access),
        Some(fluxen_gpu::Access::ReadWrite)
    );
}

#[cfg(test)]
fn watershed_jacobi_reference(initial: &[u32], width: usize, height: usize) -> Vec<u32> {
    let mut labels = initial.to_vec();
    loop {
        let mut next = labels.clone();
        let mut changed = false;
        for index in 0..labels.len() {
            if labels[index] != 0 {
                continue;
            }
            let mut owner = 0;
            let mut conflict = false;
            for_each_test_neighbor(index, width, height, |neighbor| {
                let label = labels[neighbor];
                if label <= 1 || label == u32::MAX {
                    return;
                }
                if owner != 0 && owner != label {
                    conflict = true;
                } else {
                    owner = label;
                }
            });
            next[index] = if conflict { u32::MAX } else { owner };
            changed |= next[index] != 0;
        }
        labels = next;
        if !changed {
            let before_check = labels.clone();
            for index in 0..labels.len() {
                let label = before_check[index];
                if label <= 1 || label == u32::MAX {
                    continue;
                }
                let mut lower_neighbor = false;
                for_each_test_neighbor(index, width, height, |neighbor| {
                    let other = before_check[neighbor];
                    lower_neighbor |= other > 1 && other != u32::MAX && other < label;
                });
                if lower_neighbor {
                    labels[index] = u32::MAX;
                }
            }
            return labels;
        }
    }
}

#[cfg(test)]
fn watershed_layer_worklist(initial: &[u32], width: usize, height: usize) -> (Vec<u32>, usize) {
    let mut labels = initial.to_vec();
    let mut active = labels
        .iter()
        .enumerate()
        .filter_map(|(index, &label)| (label > 1 && label != u32::MAX).then_some(index))
        .collect::<Vec<_>>();
    let mut probes = 0;
    while !active.is_empty() {
        let mut proposals = vec![0; labels.len()];
        let mut candidates = Vec::new();
        for &index in &active {
            let owner = labels[index];
            for_each_test_neighbor(index, width, height, |neighbor| {
                probes += 1;
                if labels[neighbor] != 0 {
                    return;
                }
                if proposals[neighbor] == 0 {
                    proposals[neighbor] = owner;
                    candidates.push(neighbor);
                } else if proposals[neighbor] != owner {
                    proposals[neighbor] = u32::MAX;
                }
            });
        }
        active.clear();
        for index in candidates {
            labels[index] = proposals[index];
            if labels[index] > 1 && labels[index] != u32::MAX {
                active.push(index);
            }
        }
    }

    let before_check = labels.clone();
    for index in 0..labels.len() {
        let label = before_check[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let mut lower_neighbor = false;
        for_each_test_neighbor(index, width, height, |neighbor| {
            let other = before_check[neighbor];
            lower_neighbor |= other > 1 && other != u32::MAX && other < label;
        });
        if lower_neighbor {
            labels[index] = u32::MAX;
        }
    }
    (labels, probes)
}

#[cfg(test)]
fn for_each_test_neighbor(index: usize, width: usize, height: usize, mut visit: impl FnMut(usize)) {
    let x = index % width;
    let y = index / width;
    if x > 0 {
        visit(index - 1);
    }
    if x + 1 < width {
        visit(index + 1);
    }
    if y > 0 {
        visit(index - width);
    }
    if y + 1 < height {
        visit(index + width);
    }
}

#[test]
fn watershed_layer_worklist_matches_jacobi_exhaustively_and_has_linear_probe_bound() {
    let (width, height) = (4, 2);
    let pixel_count = width * height;
    let mut checked = 0;
    for mut encoding in 0..4_usize.pow(pixel_count as u32) {
        let mut labels = vec![0; pixel_count];
        let mut has_seed = false;
        for label in &mut labels {
            *label = match encoding % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            has_seed |= *label > 1;
            encoding /= 4;
        }
        if !has_seed {
            continue;
        }
        let expected = watershed_jacobi_reference(&labels, width, height);
        let (actual, probes) = watershed_layer_worklist(&labels, width, height);
        assert_eq!(actual, expected, "initial labels {labels:?}");
        assert!(
            probes <= 4 * pixel_count,
            "probe count {probes}: {labels:?}"
        );
        checked += 1;
    }
    assert!(
        checked > 60_000,
        "checked only {checked} seeded assignments"
    );
}

#[test]
fn watershed_layer_worklist_processes_a_long_corridor_once_per_basin_pixel() {
    let width = 161;
    let labels = std::iter::once(2)
        .chain(std::iter::repeat_n(0, width - 1))
        .collect::<Vec<_>>();
    let expected = watershed_jacobi_reference(&labels, width, 1);
    let (actual, probes) = watershed_layer_worklist(&labels, width, 1);

    assert_eq!(actual, expected);
    assert_eq!(probes, 2 * (width - 1));
    assert!(probes <= 4 * width);
}

fn brute_force_object_component_tile_seam_pair_count(width: u32, height: u32) -> u64 {
    use std::collections::BTreeSet;

    assert!(
        width <= 35 && height <= 35,
        "reference fixture must stay bounded"
    );
    let mut edges = BTreeSet::new();
    for y in 0..height {
        for x in 0..width {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let neighbor_x = i64::from(x) + dx;
                    let neighbor_y = i64::from(y) + dy;
                    if neighbor_x < 0
                        || neighbor_y < 0
                        || neighbor_x >= i64::from(width)
                        || neighbor_y >= i64::from(height)
                    {
                        continue;
                    }
                    let neighbor_x = neighbor_x as u32;
                    let neighbor_y = neighbor_y as u32;
                    if x / 16 == neighbor_x / 16 && y / 16 == neighbor_y / 16 {
                        continue;
                    }
                    let first = u64::from(y) * u64::from(width) + u64::from(x);
                    let second = u64::from(neighbor_y) * u64::from(width) + u64::from(neighbor_x);
                    edges.insert((first.min(second), first.max(second)));
                }
            }
        }
    }
    edges.len() as u64
}

#[test]
fn object_component_tile_seam_pair_capacity_matches_brute_force_8_neighbor_edges() {
    use super::object_marker::object_components_tile_seam_pair_capacity;

    for (width, height, expected) in [
        (1, 1, 0),
        (16, 16, 0),
        (17, 1, 1),
        (1, 17, 1),
        (17, 17, 96),
        (33, 33, 380),
    ] {
        assert_eq!(
            brute_force_object_component_tile_seam_pair_count(width, height),
            expected,
            "independent reference hand case {width}x{height}"
        );
        assert_eq!(
            object_components_tile_seam_pair_capacity(width, height),
            Some(expected),
            "production capacity for {width}x{height}"
        );
    }

    for height in 1..=35 {
        for width in 1..=35 {
            let expected = brute_force_object_component_tile_seam_pair_count(width, height);
            assert_eq!(
                object_components_tile_seam_pair_capacity(width, height),
                Some(expected),
                "all unique 8-neighbor seam edges for {width}x{height}"
            );
        }
    }

    assert_eq!(
        object_components_tile_seam_pair_capacity(u32::MAX, u32::MAX),
        None,
        "unrepresentable global row-major labels must reject checked capacity arithmetic"
    );
}

#[test]
fn object_marker_out_of_core_scratch_plan_checks_all_external_storage_terms() {
    use super::{ObjectMarkerOutOfCoreCclPlan, ObjectMarkerOutOfCoreError};

    let plan = ObjectMarkerOutOfCoreCclPlan::new(33, 17, 16, 16).unwrap();
    assert_eq!(plan.extent(), (33, 17));
    assert_eq!(plan.page_count(), 6);
    assert_eq!(plan.page_extent(), (16, 16));
    assert_eq!(plan.maximum_page_pixels(), 256);
    assert_eq!(plan.maximum_page_working_bytes(), 6_400);
    assert_eq!(plan.canonical_label_count(), 561);
    assert_eq!(plan.label_scratch_bytes(), 2_244);
    assert_eq!(plan.parent_scratch_bytes(), 2_248);
    assert_eq!(plan.seam_scratch_bytes(), 1_528);
    assert_eq!(plan.scratch_bytes(), 6_020);
    assert_eq!(plan.check_scratch_quota(6_020), Ok(()));
    assert_eq!(
        plan.check_scratch_quota(6_019),
        Err(ObjectMarkerOutOfCoreError::ScratchQuotaExceeded {
            required_bytes: 6_020,
            maximum_bytes: 6_019,
        })
    );
    assert_eq!(
        ObjectMarkerOutOfCoreCclPlan::new(0, 17, 16, 16),
        Err(ObjectMarkerOutOfCoreError::InvalidExtent)
    );
    assert_eq!(
        ObjectMarkerOutOfCoreCclPlan::new(u32::MAX, u32::MAX, 16, 16),
        Err(ObjectMarkerOutOfCoreError::ExtentOverflow)
    );
}

fn reference_out_of_core_seam_edges(
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
) -> u64 {
    let mut count = 0;
    for y in 0..height {
        for x in 0..width {
            for (dx, dy) in [(1_i64, 0_i64), (-1, 1), (0, 1), (1, 1)] {
                let nx = i64::from(x) + dx;
                let ny = i64::from(y) + dy;
                if nx >= 0 && ny >= 0 && nx < i64::from(width) && ny < i64::from(height) {
                    let nx = nx as u32;
                    let ny = ny as u32;
                    if x / page_width != nx / page_width || y / page_height != ny / page_height {
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

#[test]
fn object_marker_out_of_core_seam_capacity_matches_exhaustive_8_neighbor_reference() {
    use super::ObjectMarkerOutOfCoreCclPlan;

    for height in 1..=17 {
        for width in 1..=17 {
            for page_height in 1..=6 {
                for page_width in 1..=6 {
                    let plan =
                        ObjectMarkerOutOfCoreCclPlan::new(width, height, page_width, page_height)
                            .unwrap();
                    assert_eq!(
                        plan.seam_scratch_bytes() / 8,
                        reference_out_of_core_seam_edges(width, height, page_width, page_height),
                        "{width}x{height}, pages {page_width}x{page_height}"
                    );
                }
            }
        }
    }
}

#[test]
fn out_of_core_ccl_uses_global_canonical_ids_and_respects_connectivity() {
    use super::{
        ObjectMarkerConnectivity, ObjectMarkerOutOfCoreCclOptions, ObjectMarkerOutOfCoreCclPlan,
        ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePageSink,
        ObjectMarkerOutOfCorePageSource,
    };
    use std::{io, time::SystemTime};

    struct Source {
        width: u32,
        pixels: Vec<u8>,
        reads: Vec<u64>,
        fail_at: Option<u64>,
        invalid_value: bool,
    }
    impl ObjectMarkerOutOfCorePageSource for Source {
        fn read_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<()> {
            self.reads.push(page_index);
            if self.fail_at == Some(page_index) {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "source failure"));
            }
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let source_index = ((origin[1] + y) * self.width + origin[0] + x) as usize;
                    destination[(y * extent[0] + x) as usize] = self.pixels[source_index];
                }
            }
            if self.invalid_value && !destination.is_empty() {
                destination[0] = 2;
            }
            Ok(())
        }
    }

    type SinkPage = (u64, [u32; 2], [u32; 2], Vec<u32>);

    #[derive(Default)]
    struct Sink {
        pages: Vec<SinkPage>,
        committed: bool,
        aborted: bool,
        began: bool,
        fail_begin: bool,
        fail_write: bool,
        fail_commit: bool,
        fail_abort: bool,
    }
    impl ObjectMarkerOutOfCorePageSink for Sink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            if self.fail_begin {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "sink begin failure",
                ));
            }
            self.began = true;
            Ok(())
        }
        fn write_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            labels: &[u32],
        ) -> io::Result<()> {
            if self.fail_write {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "sink write failure",
                ));
            }
            self.pages
                .push((page_index, origin, extent, labels.to_vec()));
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            if self.fail_commit {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "sink commit failure",
                ));
            }
            self.committed = true;
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            if self.fail_abort {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "sink abort failure",
                ));
            }
            self.aborted = true;
            self.pages.clear();
            Ok(())
        }
    }

    let unique = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-outcore-contract-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();
    let plan = ObjectMarkerOutOfCoreCclPlan::new(2, 2, 1, 1).unwrap();
    let options = ObjectMarkerOutOfCoreCclOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Four,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    let report = plan
        .execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(report.component_count, 2);
    assert_eq!(report.page_working_bytes, plan.maximum_page_working_bytes());
    assert!(sink.committed);
    assert!(!sink.aborted);
    let labels = sink
        .pages
        .into_iter()
        .flat_map(|page| page.3)
        .collect::<Vec<_>>();
    assert_eq!(labels, [1, 0, 0, 4]);

    let options = ObjectMarkerOutOfCoreCclOptions {
        connectivity: ObjectMarkerConnectivity::Eight,
        ..options.clone()
    };
    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    let report = plan
        .execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(report.component_count, 1);
    let labels = sink
        .pages
        .into_iter()
        .flat_map(|page| page.3)
        .collect::<Vec<_>>();
    assert_eq!(labels, [1, 0, 0, 1]);

    let reverse_options = ObjectMarkerOutOfCoreCclOptions {
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
        ..options.clone()
    };
    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    plan.execute(&mut source, &mut sink, &reverse_options, |_| false)
        .unwrap();
    assert_eq!(source.reads, [3, 2, 1, 0]);
    let reverse_labels = sink
        .pages
        .into_iter()
        .flat_map(|page| page.3)
        .collect::<Vec<_>>();
    assert_eq!(reverse_labels, labels);

    let mut over_budget = options.clone();
    over_budget.maximum_scratch_bytes -= 1;
    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &over_budget, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::BudgetExceeded { .. })
    ));
    assert!(source.reads.is_empty());
    assert!(!sink.began && !sink.committed && !sink.aborted);

    let mut under_working_budget = options.clone();
    under_working_budget.maximum_page_working_bytes -= 1;
    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &under_working_budget, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::BudgetExceeded { .. })
    ));
    assert!(source.reads.is_empty() && !sink.began);

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: Some(1),
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SourceIo { page_index: 1, .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed && sink.pages.is_empty());

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: true,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::InvalidMaskValue { value: 2, .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed);

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |phase| {
            phase == super::ObjectMarkerOutOfCorePhase::Commit
        }),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::Cancelled {
                phase: super::ObjectMarkerOutOfCorePhase::Commit
            }
        ))
    ));
    assert!(sink.aborted && !sink.committed && sink.pages.is_empty());

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink {
        fail_write: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SinkIo { .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed && sink.pages.is_empty());

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink {
        fail_commit: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SinkIo {
                phase: super::ObjectMarkerOutOfCorePhase::Commit,
                ..
            }
        ))
    ));
    assert!(sink.aborted && !sink.committed && sink.pages.is_empty());

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink {
        fail_write: true,
        fail_abort: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::AbortFailed { .. })
    ));

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| true),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::Cancelled { .. }
        ))
    ));
    assert!(source.reads.is_empty());
    assert!(sink.aborted && !sink.committed);

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |phase| {
            phase == super::ObjectMarkerOutOfCorePhase::ResolveSeams
        }),
        Err(super::ObjectMarkerOutOfCoreRunError::Failed(
            super::ObjectMarkerOutOfCoreFailure::Cancelled {
                phase: super::ObjectMarkerOutOfCorePhase::ResolveSeams
            }
        ))
    ));
    assert!(sink.aborted && !sink.committed);

    let mut source = Source {
        width: 2,
        pixels: vec![1, 0, 0, 1],
        reads: Vec::new(),
        fail_at: None,
        invalid_value: false,
    };
    let mut sink = Sink {
        fail_begin: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreRunError::Begin(_))
    ));
    assert!(!sink.began && !sink.aborted && !sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_matches_independent_cpu_oracle_on_fragmented_and_long_paths() {
    use super::{
        ObjectMarkerConnectivity, ObjectMarkerOutOfCoreCclOptions, ObjectMarkerOutOfCoreCclPlan,
        ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePageSink,
        ObjectMarkerOutOfCorePageSource,
    };
    use std::{collections::VecDeque, io, time::SystemTime};

    struct Source {
        width: u32,
        pixels: Vec<u8>,
    }
    impl ObjectMarkerOutOfCorePageSource for Source {
        fn read_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<()> {
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let source = ((origin[1] + y) * self.width + origin[0] + x) as usize;
                    destination[(y * extent[0] + x) as usize] = self.pixels[source];
                }
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct Sink {
        width: u32,
        height: u32,
        labels: Vec<u32>,
        committed: bool,
    }
    impl ObjectMarkerOutOfCorePageSink for Sink {
        fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.width = extent[0];
            self.height = extent[1];
            self.labels = vec![u32::MAX; (extent[0] * extent[1]) as usize];
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            labels: &[u32],
        ) -> io::Result<()> {
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let destination = ((origin[1] + y) * self.width + origin[0] + x) as usize;
                    self.labels[destination] = labels[(y * extent[0] + x) as usize];
                }
            }
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            self.committed = true;
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            self.labels.clear();
            self.committed = false;
            Ok(())
        }
    }

    fn cpu_reference(mask: &[u8], width: u32, height: u32, eight: bool) -> Vec<u32> {
        let mut labels = vec![0; mask.len()];
        let mut queue = VecDeque::new();
        for start in 0..mask.len() {
            if mask[start] == 0 || labels[start] != 0 {
                continue;
            }
            let canonical = start as u32 + 1;
            labels[start] = canonical;
            queue.push_back(start);
            while let Some(index) = queue.pop_front() {
                let x = index as i64 % i64::from(width);
                let y = index as i64 / i64::from(width);
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if (dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0) {
                            continue;
                        }
                        let nx = x + dx;
                        let ny = y + dy;
                        if nx < 0 || ny < 0 || nx >= i64::from(width) || ny >= i64::from(height) {
                            continue;
                        }
                        let neighbor = ny as usize * width as usize + nx as usize;
                        if mask[neighbor] != 0 && labels[neighbor] == 0 {
                            labels[neighbor] = canonical;
                            queue.push_back(neighbor);
                        }
                    }
                }
            }
        }
        labels
    }

    let unique = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-outcore-oracle-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();

    let mut fixtures = vec![
        (1_u32, 1_u32, vec![1]),
        (1_u32, 11_u32, vec![0; 11]),
        (11_u32, 1_u32, vec![1; 11]),
        (
            19_u32,
            13_u32,
            (0..19 * 13).map(|index| u8::from(index % 2 == 0)).collect(),
        ),
    ];
    let (width, height) = (35_usize, 27_usize);
    let mut snake = vec![0; width * height];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            snake[y * width + x] = 1;
        }
        if y + 1 < height {
            let connector_x = if (y / 2) % 2 == 0 { width - 1 } else { 0 };
            snake[(y + 1) * width + connector_x] = 1;
        }
    }
    fixtures.push((width as u32, height as u32, snake));

    for (width, height, mask) in fixtures {
        for connectivity in [
            ObjectMarkerConnectivity::Four,
            ObjectMarkerConnectivity::Eight,
        ] {
            let expected = cpu_reference(
                &mask,
                width,
                height,
                connectivity == ObjectMarkerConnectivity::Eight,
            );
            for page_order in [
                ObjectMarkerOutOfCorePageOrder::RowMajor,
                ObjectMarkerOutOfCorePageOrder::Reverse,
            ] {
                let plan = ObjectMarkerOutOfCoreCclPlan::new(width, height, 7, 5).unwrap();
                let options = ObjectMarkerOutOfCoreCclOptions {
                    scratch_directory: scratch.clone(),
                    maximum_scratch_bytes: plan.scratch_bytes(),
                    maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                    connectivity,
                    page_order,
                };
                let mut source = Source {
                    width,
                    pixels: mask.clone(),
                };
                let mut sink = Sink::default();
                let report = plan
                    .execute(&mut source, &mut sink, &options, |_| false)
                    .unwrap();
                assert!(
                    sink.committed,
                    "{width}x{height}, {connectivity:?}, {page_order:?}"
                );
                assert_eq!(
                    sink.labels, expected,
                    "{width}x{height}, {connectivity:?}, {page_order:?}"
                );
                assert_eq!(
                    report.component_count,
                    expected
                        .iter()
                        .copied()
                        .filter(|label| *label != 0)
                        .collect::<std::collections::BTreeSet<_>>()
                        .len() as u64
                );
                assert_eq!(report.page_working_bytes, plan.maximum_page_working_bytes());
                assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
            }
        }
    }
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_marker_fallback_matches_global_statistics_oracle() {
    use super::{
        ObjectMarkerOutOfCoreFallbackOptions, ObjectMarkerOutOfCoreFallbackPlan,
        ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCoreStatsPageSink,
        ObjectMarkerOutOfCoreStatsPageSource,
    };
    use std::{io, time::SystemTime};

    struct Source {
        width: u32,
        labels: Vec<u32>,
        distance: Vec<f32>,
        peaks: Vec<u8>,
        reads: Vec<u64>,
        fail_at: Option<u64>,
        nonfinite_at: Option<usize>,
        skip_global_at: Option<usize>,
        invalid_label_at: Option<usize>,
        invalid_peak_at: Option<usize>,
    }
    impl ObjectMarkerOutOfCoreStatsPageSource for Source {
        fn read_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            labels: &mut [u32],
            distances: &mut [f32],
            explicit_peaks: &mut [u8],
        ) -> io::Result<()> {
            self.reads.push(page_index);
            if self.fail_at == Some(page_index) {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "statistics source failure",
                ));
            }
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let global = ((origin[1] + y) * self.width + origin[0] + x) as usize;
                    let local = (y * extent[0] + x) as usize;
                    if self.skip_global_at == Some(global) {
                        continue;
                    }
                    labels[local] = self.labels[global];
                    distances[local] = self.distance[global];
                    explicit_peaks[local] = self.peaks[global];
                    if self.invalid_label_at == Some(global) {
                        labels[local] = u32::MAX;
                    }
                    if self.invalid_peak_at == Some(global) {
                        explicit_peaks[local] = 2;
                    }
                    if self.nonfinite_at == Some(global) {
                        distances[local] = f32::NAN;
                    }
                }
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct Sink {
        width: u32,
        output: Vec<u8>,
        committed: bool,
        aborted: bool,
        began: bool,
        fail_begin: bool,
        fail_write: bool,
        fail_commit: bool,
        fail_abort: bool,
    }
    impl ObjectMarkerOutOfCoreStatsPageSink for Sink {
        fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            if self.fail_begin {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "statistics begin failure",
                ));
            }
            self.began = true;
            self.width = extent[0];
            self.output = vec![u8::MAX; (extent[0] * extent[1]) as usize];
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            markers: &[u8],
        ) -> io::Result<()> {
            if self.fail_write {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "statistics sink failure",
                ));
            }
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let destination = ((origin[1] + y) * self.width + origin[0] + x) as usize;
                    self.output[destination] = markers[(y * extent[0] + x) as usize];
                }
            }
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            if self.fail_commit {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "statistics commit failure",
                ));
            }
            self.committed = true;
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            self.output.clear();
            self.aborted = true;
            if self.fail_abort {
                Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "statistics abort failure",
                ))
            } else {
                Ok(())
            }
        }
    }

    fn cpu_reference(labels: &[u32], distances: &[f32], peaks: &[u8]) -> Vec<u8> {
        use std::collections::BTreeMap;
        let mut by_component = BTreeMap::<u32, (bool, f32, usize)>::new();
        for index in 0..labels.len() {
            let label = labels[index];
            if label == 0 {
                continue;
            }
            let distance = if distances[index] < 0.0 {
                0.0
            } else {
                distances[index]
            };
            let entry = by_component
                .entry(label)
                .or_insert((false, f32::NEG_INFINITY, usize::MAX));
            entry.0 |= peaks[index] == 1;
            if distance > entry.1 || (distance == entry.1 && index < entry.2) {
                entry.1 = distance;
                entry.2 = index;
            }
        }
        labels
            .iter()
            .enumerate()
            .map(|(index, label)| {
                u8::from(
                    *label != 0
                        && (peaks[index] == 1
                            || (!by_component[label].0 && by_component[label].2 == index)),
                )
            })
            .collect()
    }

    let width = 5_u32;
    let height = 3_u32;
    let labels = vec![1, 1, 1, 0, 0, 6, 6, 6, 0, 0, 0, 0, 0, 0, 15];
    let distances = vec![
        4.0, 2.0, 9.0, 100.0, 0.0, 5.0, 7.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0,
    ];
    let peaks = vec![1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let expected = cpu_reference(&labels, &distances, &peaks);
    assert_eq!(expected[0], 1);
    assert_eq!(expected[2], 1);
    assert_eq!(
        expected[6], 1,
        "equal maxima across a page seam choose the earliest global pixel"
    );
    assert_eq!(expected[7], 0);
    assert_eq!(expected[14], 1, "all-negative distances clamp to zero");
    assert_eq!(expected[3], 0, "background peaks are ignored");

    let unique = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-outcore-stats-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();
    for order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let plan = ObjectMarkerOutOfCoreFallbackPlan::new(width, height, 2, 2).unwrap();
        assert_eq!(plan.scratch_bytes(), 255);
        assert_eq!(plan.maximum_page_pixels(), 4);
        assert_eq!(plan.maximum_page_working_bytes(), 4_196);
        let options = ObjectMarkerOutOfCoreFallbackOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order: order,
            upstream_ccl_status: 0,
        };
        let mut source = Source {
            width,
            labels: labels.clone(),
            distance: distances.clone(),
            peaks: peaks.clone(),
            reads: Vec::new(),
            fail_at: None,
            nonfinite_at: None,
            skip_global_at: None,
            invalid_label_at: None,
            invalid_peak_at: None,
        };
        let mut sink = Sink::default();
        let report = plan
            .execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();
        assert_eq!(sink.output, expected, "{order:?}");
        assert!(sink.committed && !sink.aborted);
        assert_eq!(report.seeded_component_count, 1);
        assert_eq!(report.component_count, 3);
        assert_eq!(report.fallback_component_count, 2);
        assert_eq!(source.reads.len() as u64, plan.page_count());
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    }

    let stress_width = 129_u32;
    let stress_height = 97_u32;
    let stress_pixels = (stress_width * stress_height) as usize;
    let mut stress_labels = vec![0_u32; stress_pixels];
    let mut stress_distances = vec![0.0_f32; stress_pixels];
    let mut stress_peaks = vec![0_u8; stress_pixels];
    for x in 0..stress_width {
        let index = x as usize;
        stress_labels[index] = 1;
        stress_distances[index] = if x % 2 == 0 { f32::INFINITY } else { 3.0 };
        stress_peaks[index] = u8::from(x == 64);
    }
    for y in (2..stress_height).step_by(2) {
        for x in (0..stress_width).step_by(2) {
            let index = (y * stress_width + x) as usize;
            stress_labels[index] = index as u32 + 1;
            stress_distances[index] = ((index * 37) % 101) as f32 - 25.0;
            stress_peaks[index] = u8::from(index.is_multiple_of(17));
        }
    }
    let stress_expected = cpu_reference(&stress_labels, &stress_distances, &stress_peaks);
    for order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let stress_plan =
            ObjectMarkerOutOfCoreFallbackPlan::new(stress_width, stress_height, 64, 64).unwrap();
        let stress_options = ObjectMarkerOutOfCoreFallbackOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: stress_plan.scratch_bytes(),
            maximum_page_working_bytes: stress_plan.maximum_page_working_bytes(),
            page_order: order,
            upstream_ccl_status: 0,
        };
        let mut stress_source = Source {
            width: stress_width,
            labels: stress_labels.clone(),
            distance: stress_distances.clone(),
            peaks: stress_peaks.clone(),
            reads: Vec::new(),
            fail_at: None,
            nonfinite_at: None,
            skip_global_at: None,
            invalid_label_at: None,
            invalid_peak_at: None,
        };
        let mut stress_sink = Sink::default();
        let stress_report = stress_plan
            .execute(
                &mut stress_source,
                &mut stress_sink,
                &stress_options,
                |_| false,
            )
            .unwrap();
        assert_eq!(stress_sink.output, stress_expected, "stress {order:?}");
        let component_labels = stress_labels
            .iter()
            .copied()
            .filter(|label| *label != 0)
            .collect::<std::collections::BTreeSet<_>>();
        let seeded_components = component_labels
            .iter()
            .filter(|label| {
                stress_labels
                    .iter()
                    .zip(&stress_peaks)
                    .any(|(pixel_label, peak)| pixel_label == *label && *peak == 1)
            })
            .count() as u64;
        assert_eq!(stress_report.component_count, component_labels.len() as u64);
        assert_eq!(stress_report.seeded_component_count, seeded_components);
        assert_eq!(
            stress_report.fallback_component_count,
            component_labels.len() as u64 - seeded_components
        );
        assert_eq!(stress_source.reads.len() as u64, stress_plan.page_count());
        assert!(stress_sink.committed && !stress_sink.aborted);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    }

    let dense_width = 64_u32;
    let dense_height = 64_u32;
    let dense_count = (dense_width * dense_height) as usize;
    let dense_plan =
        ObjectMarkerOutOfCoreFallbackPlan::new(dense_width, dense_height, 64, 64).unwrap();
    let dense_options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: dense_plan.scratch_bytes(),
        maximum_page_working_bytes: dense_plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        upstream_ccl_status: 0,
    };
    let dense_labels = vec![1; dense_count];
    let dense_distances = (0..dense_count)
        .map(|index| (index % 31) as f32)
        .collect::<Vec<_>>();
    let mut dense_peaks = vec![0; dense_count];
    dense_peaks[13] = 1;
    dense_peaks[17] = 1;
    let dense_expected = cpu_reference(&dense_labels, &dense_distances, &dense_peaks);
    let mut dense_source = Source {
        width: dense_width,
        labels: dense_labels,
        distance: dense_distances,
        peaks: dense_peaks,
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut dense_sink = Sink::default();
    let dense_report = dense_plan
        .execute(&mut dense_source, &mut dense_sink, &dense_options, |_| {
            false
        })
        .unwrap();
    assert_eq!(dense_sink.output, dense_expected);
    assert_eq!(dense_report.component_count, 1);
    assert_eq!(dense_report.seeded_component_count, 1);
    assert_eq!(dense_report.fallback_component_count, 0);
    assert!(dense_sink.committed && !dense_sink.aborted);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let infinite_peak_plan = ObjectMarkerOutOfCoreFallbackPlan::new(1, 1, 1, 1).unwrap();
    let infinite_peak_options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: infinite_peak_plan.scratch_bytes(),
        maximum_page_working_bytes: infinite_peak_plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        upstream_ccl_status: 0,
    };
    let mut infinite_peak_source = Source {
        width: 1,
        labels: vec![1],
        distance: vec![f32::INFINITY],
        peaks: vec![1],
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut infinite_peak_sink = Sink::default();
    infinite_peak_plan
        .execute(
            &mut infinite_peak_source,
            &mut infinite_peak_sink,
            &infinite_peak_options,
            |_| false,
        )
        .expect("positive infinity is valid when an explicit marker exists");
    assert_eq!(infinite_peak_sink.output, [1]);
    assert!(infinite_peak_sink.committed && !infinite_peak_sink.aborted);

    let infinite_tie_plan = ObjectMarkerOutOfCoreFallbackPlan::new(2, 1, 1, 1).unwrap();
    let infinite_tie_options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: infinite_tie_plan.scratch_bytes(),
        maximum_page_working_bytes: infinite_tie_plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
        upstream_ccl_status: 0,
    };
    let mut infinite_tie_source = Source {
        width: 2,
        labels: vec![1, 1],
        distance: vec![f32::INFINITY; 2],
        peaks: vec![0, 0],
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut infinite_tie_sink = Sink::default();
    infinite_tie_plan
        .execute(
            &mut infinite_tie_source,
            &mut infinite_tie_sink,
            &infinite_tie_options,
            |_| false,
        )
        .expect("positive-infinity maxima must be supported by the global reduction");
    assert_eq!(
        infinite_tie_sink.output,
        [1, 0],
        "positive-infinity ties choose the first global row-major pixel even for reverse page input"
    );
    assert!(infinite_tie_sink.committed && !infinite_tie_sink.aborted);

    let one_pixel_plan = ObjectMarkerOutOfCoreFallbackPlan::new(1, 1, 1, 1).unwrap();
    let one_pixel_options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: one_pixel_plan.scratch_bytes(),
        maximum_page_working_bytes: one_pixel_plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        upstream_ccl_status: 0,
    };
    let mut one_pixel_source = Source {
        width: 1,
        labels: vec![1],
        distance: vec![0.0],
        peaks: vec![0],
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut one_pixel_sink = Sink::default();
    let scratch_counts = super::ScratchIoByteCounts::default();
    one_pixel_plan
        .execute_with_scratch_io_counts(
            &mut one_pixel_source,
            &mut one_pixel_sink,
            &one_pixel_options,
            |_| false,
            scratch_counts.clone(),
        )
        .unwrap();
    assert_eq!(one_pixel_sink.output, [1]);
    assert_eq!(
        scratch_counts.bytes_written(),
        17,
        "statistics scratch relies on zero-filled file extension rather than writing a full sentinel pass"
    );
    assert_eq!(scratch_counts.bytes_read(), 29);

    let plan = ObjectMarkerOutOfCoreFallbackPlan::new(width, height, 2, 2).unwrap();
    let options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes() - 1,
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        upstream_ccl_status: 0,
    };
    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::BudgetExceeded { .. })
    ));
    assert!(source.reads.is_empty() && !sink.began);

    let page_budget_options = ObjectMarkerOutOfCoreFallbackOptions {
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes() - 1,
        ..options.clone()
    };
    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &page_budget_options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::BudgetExceeded {
            kind: super::ObjectMarkerOutOfCoreBudgetKind::PageWorkingSet,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == plan.maximum_page_working_bytes()
            && maximum_bytes + 1 == required_bytes
    ));
    assert!(source.reads.is_empty() && !sink.began);

    let mut begin_failure_source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut begin_failure_sink = Sink {
        fail_begin: true,
        ..Sink::default()
    };
    let begin_options = ObjectMarkerOutOfCoreFallbackOptions {
        maximum_scratch_bytes: plan.scratch_bytes(),
        ..options.clone()
    };
    assert!(matches!(
        plan.execute(
            &mut begin_failure_source,
            &mut begin_failure_sink,
            &begin_options,
            |_| false
        ),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Begin(_))
    ));
    assert!(!begin_failure_sink.began && !begin_failure_sink.aborted);
    assert!(begin_failure_source.reads.is_empty());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let options = ObjectMarkerOutOfCoreFallbackOptions {
        maximum_scratch_bytes: plan.scratch_bytes(),
        ..options
    };
    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: Some(5),
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::NonFiniteDistance { .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let mut negative_infinite_distances = distances.clone();
    negative_infinite_distances[5] = f32::NEG_INFINITY;
    let mut negative_infinite_source = Source {
        width,
        labels: labels.clone(),
        distance: negative_infinite_distances,
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut negative_infinite_sink = Sink::default();
    assert!(matches!(
        plan.execute(
            &mut negative_infinite_source,
            &mut negative_infinite_sink,
            &options,
            |_| false
        ),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::NonFiniteDistance {
                value: f32::NEG_INFINITY,
                ..
            }
        ))
    ));
    assert!(negative_infinite_sink.aborted && !negative_infinite_sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let mut incomplete_source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: Some(5),
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut incomplete_sink = Sink::default();
    assert!(matches!(
        plan.execute(
            &mut incomplete_source,
            &mut incomplete_sink,
            &options,
            |_| false
        ),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::InvalidCanonicalLabel {
                label: u32::MAX,
                ..
            }
        ))
    ));
    assert!(incomplete_sink.aborted && !incomplete_sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let mut status_options = options.clone();
    status_options.upstream_ccl_status = 1;
    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &status_options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::UpstreamCclStatus { status: 1 })
    ));
    assert!(source.reads.is_empty() && !sink.began);

    for (invalid_label_at, invalid_peak_at) in [(Some(5), None), (None, Some(0))] {
        let mut source = Source {
            width,
            labels: labels.clone(),
            distance: distances.clone(),
            peaks: peaks.clone(),
            reads: Vec::new(),
            fail_at: None,
            nonfinite_at: None,
            skip_global_at: None,
            invalid_label_at,
            invalid_peak_at,
        };
        let mut sink = Sink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |_| false),
            Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
                super::ObjectMarkerOutOfCoreFailure::InvalidCanonicalLabel { .. }
                    | super::ObjectMarkerOutOfCoreFailure::InvalidPeakValue { .. }
            ))
        ));
        assert!(sink.aborted && !sink.committed);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    }

    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: Some(1),
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SourceIo { page_index: 1, .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed);

    for cancelled_phase in [
        super::ObjectMarkerOutOfCorePhase::CollectStatistics,
        super::ObjectMarkerOutOfCorePhase::EmitFallback,
    ] {
        let mut source = Source {
            width,
            labels: labels.clone(),
            distance: distances.clone(),
            peaks: peaks.clone(),
            reads: Vec::new(),
            fail_at: None,
            nonfinite_at: None,
            skip_global_at: None,
            invalid_label_at: None,
            invalid_peak_at: None,
        };
        let mut sink = Sink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |phase| phase == cancelled_phase),
            Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
                super::ObjectMarkerOutOfCoreFailure::Cancelled { phase }
            )) if phase == cancelled_phase
        ));
        assert!(sink.aborted && !sink.committed);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    }

    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink {
        fail_write: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SinkIo { .. }
        ))
    ));
    assert!(sink.aborted && !sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let mut source = Source {
        width,
        labels: labels.clone(),
        distance: distances.clone(),
        peaks: peaks.clone(),
        reads: Vec::new(),
        fail_at: Some(0),
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink {
        fail_abort: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::AbortFailed {
            failure: super::ObjectMarkerOutOfCoreFailure::SourceIo { page_index: 0, .. },
            abort,
        }) if abort.to_string().contains("statistics abort failure")
    ));
    assert!(sink.aborted && !sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let mut source = Source {
        width,
        labels,
        distance: distances,
        peaks,
        reads: Vec::new(),
        fail_at: None,
        nonfinite_at: None,
        skip_global_at: None,
        invalid_label_at: None,
        invalid_peak_at: None,
    };
    let mut sink = Sink {
        fail_commit: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(super::ObjectMarkerOutOfCoreFallbackError::Failed(
            super::ObjectMarkerOutOfCoreFailure::SinkIo {
                phase: super::ObjectMarkerOutOfCorePhase::Commit,
                ..
            }
        ))
    ));
    assert!(sink.aborted && !sink.committed);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn pointer_jump_runtime_plan_uses_even_chunks_and_the_pixel_bound() {
    use super::object_marker::add_object_components_pointer_jump_until_converged_to_graph;

    let (width, height, initial_rounds) = (33_u32, 33_u32, 1_u32);
    let pixel_count = u64::from(width) * u64::from(height);
    let mut graph = RenderGraph::new();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let labels = add_object_components_pointer_jump_until_converged_to_graph(
        &mut graph,
        mask,
        initial_rounds,
    )
    .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.buffers()
            .iter()
            .find(|buffer| buffer.id == labels)
            .unwrap()
            .desc
            .size,
        (pixel_count + 1) * 4
    );
    let regions = plan.runtime_repeat_regions();
    assert_eq!(regions.len(), 1);
    let region = &regions[0];
    assert_eq!(region.condition_buffer, labels);
    assert_eq!(region.condition_offset, pixel_count * 4);
    assert!(region.rounds_per_chunk > 0 && region.rounds_per_chunk.is_multiple_of(2));
    assert_eq!(region.chunks_per_submission, 1);
    let propagation_rounds =
        initial_rounds as u64 + region.rounds_per_chunk as u64 * region.maximum_repeats;
    assert!(
        propagation_rounds >= pixel_count,
        "initial plus bounded repeat rounds cover the P-round proof"
    );
    assert!(
        initial_rounds as u64
            + region.rounds_per_chunk as u64 * region.maximum_repeats.saturating_sub(1)
            < pixel_count,
        "repeat count is the smallest chunk count sufficient to cover the universal P-round bound"
    );

    let region_passes = |pass_ids: &[fluxen_gpu::PassId]| {
        pass_ids
            .iter()
            .map(|pass_id| {
                let index = plan
                    .pass_ids()
                    .iter()
                    .position(|candidate| candidate == pass_id)
                    .expect("runtime pass belongs to the plan");
                &plan.passes()[index]
            })
            .collect::<Vec<_>>()
    };
    let repeat_passes = region_passes(&region.passes);
    let repeat_propagation = repeat_passes
        .iter()
        .filter_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_pointer_jump" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(repeat_propagation.len(), region.rounds_per_chunk as usize);
    assert_eq!(repeat_passes.len(), repeat_propagation.len() + 2);
    assert!(matches!(
        repeat_passes[repeat_passes.len() - 2],
        Pass::BufferCompute(pass)
            if pass.shader.as_str() == "motionforge.object_components_check"
    ));
    assert!(matches!(
        repeat_passes[repeat_passes.len() - 1],
        Pass::BufferCompute(pass)
            if pass.shader.as_str() == "motionforge.object_components_check_reduce"
    ));
    for pass in &repeat_propagation {
        let source = pass.bindings[0].buffer;
        let destination = pass.bindings[1].buffer;
        assert_ne!(source, destination, "ping-pong generations never alias");
    }
    assert!(
        repeat_propagation
            .windows(2)
            .all(|pair| { pair[0].bindings[1].buffer == pair[1].bindings[0].buffer })
    );
    assert_eq!(
        repeat_propagation.last().unwrap().bindings[1].buffer,
        repeat_propagation.first().unwrap().bindings[0].buffer,
        "an even repeat chunk restores ping-pong parity"
    );
    let first_repeat_pass = region.passes.first().unwrap();
    let repeat_start = plan
        .pass_ids()
        .iter()
        .position(|candidate| candidate == first_repeat_pass)
        .unwrap();
    let initial_status_end = plan
        .pass_ids()
        .iter()
        .position(|candidate| candidate == region.initial_passes.last().unwrap())
        .unwrap();
    assert_eq!(initial_status_end + 1, repeat_start);
}

#[test]
fn tiled_component_candidate_declares_checked_resources_and_ordered_runtime_stages() {
    use super::object_marker::add_object_components_tiled_to_graph;
    use fluxen_gpu::Pass;

    const TILE_INIT: &str = "motionforge.object_components_tiled_local_init";
    const TILE_PROPAGATE: &str = "motionforge.object_components_tiled_local_propagate";
    const TILE_CHECK: &str = "motionforge.object_components_tiled_local_check";
    const TILE_REDUCE: &str = "motionforge.object_components_tiled_local_reduce";
    const SEAM_PAIRS: &str = "motionforge.object_components_tiled_seam_pairs";
    const ROOT_INIT: &str = "motionforge.object_components_tiled_roots_init";
    const ROOT_MERGE: &str = "motionforge.object_components_tiled_roots_merge";
    const MERGE_CHECK: &str = "motionforge.object_components_tiled_merge_check";
    const MERGE_REDUCE: &str = "motionforge.object_components_tiled_merge_reduce";
    const FLATTEN: &str = "motionforge.object_components_tiled_flatten";

    let (width, height) = (17_u32, 17_u32);
    let pixel_count = u64::from(width) * u64::from(height);
    let tile_columns = width.div_ceil(16);
    let tile_rows = height.div_ceil(16);
    let tile_count = u64::from(tile_columns) * u64::from(tile_rows);
    let max_pairs = brute_force_object_component_tile_seam_pair_count(width, height);
    assert_eq!(max_pairs, 96);

    let mut graph = RenderGraph::new();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let candidate = add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
    assert_eq!(candidate.extent, Extent::new_2d(width, height));
    assert_eq!(candidate.max_seam_pair_count, max_pairs);
    assert_ne!(candidate.root_a, candidate.root_b);

    let plan = graph.finish().unwrap();
    let resource_size = |id| {
        plan.buffers()
            .iter()
            .find(|buffer| buffer.id == id)
            .unwrap_or_else(|| panic!("candidate buffer {id:?} is declared"))
            .desc
            .size
    };
    let expected_sizes = [
        (candidate.local_labels, pixel_count * 4),
        (candidate.local_status, 4),
        (candidate.tile_flags, tile_count * 4),
        (candidate.seam_pairs_and_count, 8 + max_pairs * 8),
        (candidate.root_a, pixel_count * 4),
        (candidate.root_b, pixel_count * 4),
        (candidate.merge_status, 4),
        (candidate.labels_and_status, (pixel_count + 1) * 4),
    ];
    for (buffer, expected_size) in expected_sizes {
        assert_eq!(resource_size(buffer), expected_size, "buffer {buffer:?}");
        assert!(
            plan.buffers()
                .iter()
                .find(|resource| resource.id == buffer)
                .unwrap()
                .desc
                .usage
                .contains(BufferUsage::COPY_SRC),
            "diagnostic candidate buffers must be selectable as graph outputs"
        );
    }

    let shader_and_workgroups = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::MixedCompute(pass) => (pass.shader.as_str(), pass.workgroups),
            Pass::BufferCompute(pass) => (pass.shader.as_str(), pass.workgroups),
            Pass::Compute(pass) => (pass.shader.as_str(), pass.workgroups),
            other => panic!("candidate declares compute-only stages, got {other:?}"),
        })
        .collect::<Vec<_>>();
    let position = |shader: &str| {
        shader_and_workgroups
            .iter()
            .position(|(candidate, _)| *candidate == shader)
            .unwrap_or_else(|| panic!("missing candidate stage {shader}"))
    };
    let ordered_stages = [
        TILE_INIT,
        TILE_PROPAGATE,
        TILE_CHECK,
        TILE_REDUCE,
        SEAM_PAIRS,
        ROOT_INIT,
        ROOT_MERGE,
        MERGE_CHECK,
        MERGE_REDUCE,
        FLATTEN,
    ];
    let ordered_positions = ordered_stages.map(position);
    assert!(
        ordered_positions.windows(2).all(|pair| pair[0] < pair[1]),
        "local labeling, seam construction, root merging, and flattening stay ordered"
    );
    for stage in [TILE_INIT, TILE_PROPAGATE, TILE_CHECK, SEAM_PAIRS, FLATTEN] {
        assert_eq!(
            shader_and_workgroups[position(stage)].1,
            [2, 2, 1],
            "{stage}"
        );
    }
    assert_eq!(shader_and_workgroups[position(ROOT_INIT)].1, [2, 1, 1]);
    assert_eq!(shader_and_workgroups[position(ROOT_MERGE)].1, [2, 1, 1]);
    for stage in [TILE_REDUCE, MERGE_REDUCE] {
        assert_eq!(
            shader_and_workgroups[position(stage)].1,
            [1, 1, 1],
            "{stage}"
        );
    }
    let flatten_pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.shader.as_str() == FLATTEN => Some(pass),
            _ => None,
        })
        .expect("parameterized flatten must use the mixed compute backend path");
    assert_eq!(
        flatten_pass.parameters.len(),
        5 * std::mem::size_of::<u32>()
    );
    assert_eq!(flatten_pass.buffer_bindings.len(), 5);

    for shader in [ROOT_INIT, ROOT_MERGE, MERGE_CHECK] {
        let pass = plan
            .passes()
            .iter()
            .find_map(|pass| match pass {
                Pass::MixedCompute(pass) if pass.shader.as_str() == shader => Some(pass),
                _ => None,
            })
            .expect("linearized dispatch stage is declared");
        assert_eq!(pass.parameters.len(), 6 * std::mem::size_of::<u32>());
    }

    let regions = plan.runtime_repeat_regions();
    assert_eq!(regions.len(), 2, "local and seam roots converge separately");
    assert_eq!(regions[0].condition_buffer, candidate.local_status);
    assert_eq!(regions[0].condition_offset, 0);
    assert_eq!(regions[0].rounds_per_chunk, 60);
    assert_eq!(regions[0].chunks_per_submission, 1);
    assert_eq!(regions[0].maximum_repeats, 4);
    assert_eq!(regions[1].condition_buffer, candidate.merge_status);
    assert_eq!(regions[1].condition_offset, 0);
    assert_eq!(regions[1].rounds_per_chunk % 2, 0);
    assert!(
        regions[1].rounds_per_chunk as u64 * (regions[1].maximum_repeats + 1) >= pixel_count,
        "initial and repeated root chunks cover the P-round convergence bound"
    );
    assert!(
        regions
            .iter()
            .all(|region| region.chunks_per_submission > 0)
    );

    let pass_position = |pass_id| {
        plan.pass_ids()
            .iter()
            .position(|candidate| *candidate == pass_id)
            .expect("runtime pass is part of the plan")
    };
    let local_initial_positions = regions[0]
        .initial_passes
        .iter()
        .map(|pass| pass_position(*pass))
        .collect::<Vec<_>>();
    let local_repeat_positions = regions[0]
        .passes
        .iter()
        .map(|pass| pass_position(*pass))
        .collect::<Vec<_>>();
    let merge_initial_positions = regions[1]
        .initial_passes
        .iter()
        .map(|pass| pass_position(*pass))
        .collect::<Vec<_>>();
    let merge_repeat_positions = regions[1]
        .passes
        .iter()
        .map(|pass| pass_position(*pass))
        .collect::<Vec<_>>();
    assert!(
        local_initial_positions
            .windows(2)
            .all(|pair| pair[0] + 1 == pair[1])
    );
    assert!(
        local_repeat_positions
            .windows(2)
            .all(|pair| pair[0] + 1 == pair[1])
    );
    assert!(
        merge_initial_positions
            .windows(2)
            .all(|pair| pair[0] + 1 == pair[1])
    );
    assert!(
        merge_repeat_positions
            .windows(2)
            .all(|pair| pair[0] + 1 == pair[1])
    );
    assert!(local_repeat_positions.last().unwrap() < merge_initial_positions.first().unwrap());

    let mut overflow_graph = RenderGraph::new();
    let oversized_mask = overflow_graph
        .import_texture(TextureDesc::rgba8_2d(65_536, 65_536, TextureUsage::SAMPLED))
        .unwrap();
    assert!(
        add_object_components_tiled_to_graph(&mut overflow_graph, oversized_mask).is_err(),
        "P above the one-based u32 label domain must fail before resource declarations"
    );
    let unchanged = overflow_graph.finish().unwrap();
    assert!(unchanged.passes().is_empty());
    assert!(unchanged.buffers().is_empty());
    assert_eq!(unchanged.textures().len(), 1);
    assert!(unchanged.runtime_repeat_regions().is_empty());
}

#[test]
fn tiled_component_candidate_dispatch_axes_fit_webgpu_guaranteed_limit() {
    use super::object_marker::add_object_components_tiled_to_graph;

    const GUARANTEED_AXIS_LIMIT: u32 = 65_535;
    let (width, height) = (3840_u32, 2160_u32);
    let mut graph = RenderGraph::new();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
    let plan = graph.finish().unwrap();

    for (pass_index, pass) in plan.passes().iter().enumerate() {
        let workgroups = match pass {
            Pass::MixedCompute(pass) => pass.workgroups,
            Pass::BufferCompute(pass) => pass.workgroups,
            Pass::Compute(pass) => pass.workgroups,
            other => panic!("candidate pass {pass_index} is compute-only, got {other:?}"),
        };
        for (axis, count) in workgroups.into_iter().enumerate() {
            assert!(
                count <= GUARANTEED_AXIS_LIMIT,
                "pass {pass_index} workgroup axis {axis} requests {count}; WebGPU guarantees at most {GUARANTEED_AXIS_LIMIT}"
            );
        }
    }
}

#[test]
fn tiled_component_candidate_large_merge_dispatch_axes_fit_webgpu_limit() {
    use super::object_marker::add_object_components_tiled_to_graph;

    const GUARANTEED_AXIS_LIMIT: u32 = 65_535;
    let (width, height) = (4096_u32, 4096_u32);
    let mut graph = RenderGraph::new();
    let mask = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    add_object_components_tiled_to_graph(&mut graph, mask).unwrap();
    let plan = graph.finish().unwrap();

    let dispatches = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::MixedCompute(pass) => (pass.shader.as_str(), pass.workgroups),
            Pass::BufferCompute(pass) => (pass.shader.as_str(), pass.workgroups),
            Pass::Compute(pass) => (pass.shader.as_str(), pass.workgroups),
            other => panic!("candidate pass must be compute-only, got {other:?}"),
        })
        .collect::<Vec<_>>();
    for shader in [
        "motionforge.object_components_tiled_roots_merge",
        "motionforge.object_components_tiled_merge_check",
    ] {
        let (_, workgroups) = dispatches
            .iter()
            .find(|(candidate, _)| *candidate == shader)
            .unwrap_or_else(|| panic!("missing tiled candidate dispatch {shader}"));
        for (axis, count) in workgroups.iter().copied().enumerate() {
            assert!(
                count <= GUARANTEED_AXIS_LIMIT,
                "{shader} axis {axis} requests {count}; P=16,777,216 requires splitting the 65,536 one-dimensional groups"
            );
        }
        assert_eq!(workgroups[0], GUARANTEED_AXIS_LIMIT);
        assert!(
            workgroups[1] > 1,
            "{shader} splits the linear grid across Y"
        );
        assert!(
            u64::from(workgroups[0]) * u64::from(workgroups[1]) >= 65_536,
            "{shader} covers all 65,536 groups needed for P=16,777,216"
        );
    }
    assert!(
        dispatches
            .iter()
            .all(|(_, groups)| { groups.iter().all(|&count| count <= GUARANTEED_AXIS_LIMIT) })
    );
}

#[test]
fn production_shader_assets_are_non_empty_and_have_compute_entry_points() {
    let sources = [
        TEMPORAL_BLEND_WGSL,
        BLEND_WGSL,
        COLOR_CONVERSION_WGSL,
        LEVELS_WGSL,
        EXPOSURE_WGSL,
        BRIGHTNESS_CONTRAST_WGSL,
        GAMMA_WGSL,
        WHITE_BALANCE_WGSL,
        LIFT_GAMMA_GAIN_WGSL,
        SATURATION_WGSL,
        VIBRANCE_WGSL,
        HUE_ROTATE_WGSL,
        COLOR_GRADE_WGSL,
        COLOR_GRADE_CHAIN_WGSL,
        COLOR_GRADE_LUT_WGSL,
        LUT3D_WGSL,
        WARP_AFFINE_WGSL,
        WARP_PROJECTIVE_WGSL,
        WARP_BILINEAR_TRANSLATION_WGSL,
        WARP_TRANSLATION_WGSL,
        SOBEL_WGSL,
        GAUSSIAN_HORIZONTAL_WGSL,
        GAUSSIAN_VERTICAL_WGSL,
        FFT_STAGE_WGSL,
        FFT_BIT_REVERSE_WGSL,
        PHASE_CORRELATION_LUMA_WGSL,
        PHASE_CORRELATION_CROSS_POWER_WGSL,
        DENSE_OPTICAL_FLOW_WGSL,
        DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL,
        DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL,
        DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL,
        OBJECT_MARKER_THRESHOLD_FLOAT_WGSL,
        OBJECT_MARKER_THRESHOLD_UINT_WGSL,
        MORPHOLOGY_WGSL,
        MORPHOLOGY_ARITHMETIC_WGSL,
    ];
    assert!(
        sources
            .iter()
            .all(|source| !source.trim().is_empty() && source.contains("@compute"))
    );
}

#[test]
fn focus_stack_declares_a_complete_multiscale_graph_for_non_aligned_inputs() {
    let width = 19;
    let height = 13;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let inputs = [
        graph.import_texture(descriptor).unwrap(),
        graph.import_texture(descriptor).unwrap(),
    ];
    let output = FocusStack::new(4)
        .unwrap()
        .add_to_graph(&mut graph, &inputs)
        .unwrap();
    let output_desc = graph.texture_desc(output).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, inputs[0]);
    assert_eq!(plan.passes().len(), 25);
    let compute = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(pass) => pass,
            _ => panic!("focus-stack graph must contain compute passes only"),
        })
        .collect::<Vec<_>>();
    assert!(compute.iter().all(|pass| pass.writes.len() == 1));
    assert!(
        compute
            .iter()
            .all(|pass| pass.workgroups[0] > 0 && pass.workgroups[1] > 0)
    );
    let conversions = compute
        .iter()
        .filter(|pass| pass.label.starts_with("focus float conversion"))
        .collect::<Vec<_>>();
    assert_eq!(conversions.len(), 2);
    assert!(conversions.iter().all(|pass| pass.shader
        == ShaderId::new("motionforge.focus.convert")
        && pass.reads.len() == 1
        && pass.parameters.len() == 16
        && pass.workgroups == [2, 1, 1]));
    let downsample = compute
        .iter()
        .find(|pass| pass.label.contains("image 0 level 1"))
        .unwrap();
    assert_eq!(
        downsample.shader,
        ShaderId::new("motionforge.focus.downsample")
    );
    assert_eq!(downsample.workgroups, [1, 1, 1]);
    assert_eq!(
        downsample.parameters,
        [19_u32, 13, 10, 7]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus Laplacian"))
            .count(),
        6
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus weights initialize"))
            .count(),
        3
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus weights and Laplacian blend"))
            .count(),
        3
    );
    assert_eq!(
        compute
            .iter()
            .filter(|pass| pass.label.starts_with("focus pyramid reconstruct"))
            .count(),
        3
    );
    let accumulation = compute
        .iter()
        .find(|pass| pass.label.starts_with("focus weights and Laplacian blend"))
        .unwrap();
    assert_eq!(
        accumulation.shader,
        ShaderId::new("motionforge.focus.accumulate")
    );
    assert_eq!(accumulation.reads.len(), 2);
    assert_eq!(accumulation.parameters.len(), 16);
    let reconstruction = compute
        .iter()
        .find(|pass| pass.label.starts_with("focus pyramid reconstruct"))
        .unwrap();
    assert_eq!(
        reconstruction.shader,
        ShaderId::new("motionforge.focus.reconstruct")
    );
    assert_eq!(reconstruction.reads.len(), 3);
    assert_eq!(reconstruction.parameters.len(), 16);
    assert_eq!(output_desc.format, PixelFormat::Rgba8);
    assert_eq!(output_desc.extent, Extent::new_2d(width, height));
}

#[test]
fn focus_stack_accumulates_arbitrary_frame_counts_with_two_sampled_inputs_per_pass() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(3, 3, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let inputs = (0..15)
        .map(|_| graph.import_texture(descriptor).unwrap())
        .collect::<Vec<_>>();
    FocusStack::new(1)
        .unwrap()
        .add_to_graph(&mut graph, &inputs)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 30);
    assert!(plan.passes().iter().all(|pass| match pass {
        Pass::Compute(pass) => pass.reads.len() <= 2,
        _ => false,
    }));
}

#[test]
fn focus_stack_cpu_reference_selects_the_sharper_registered_detail() {
    let width = 16;
    let height = 12;
    let mut soft = vec![128_u8; width * height * 4];
    let mut sharp = soft.clone();
    for y in 3..9 {
        for x in 3..13 {
            let offset = (y * width + x) * 4;
            let value = if x % 2 == 0 { 240 } else { 16 };
            sharp[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    for pixel in soft.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let output = focus_stack_rgba8(
        &[soft.clone(), sharp.clone()],
        width as u32,
        height as u32,
        3,
    )
    .unwrap();
    let region_energy = |image: &[u8]| -> u32 {
        (4..8)
            .flat_map(|y| (5..10).map(move |x| (y * width + x) * 4))
            .map(|offset| image[offset].abs_diff(image[offset + 4]) as u32)
            .sum()
    };
    assert!(region_energy(&output) > 5 * region_energy(&soft));
    assert_eq!(
        focus_stack_rgba8(&[Vec::new(), Vec::new()], 0, 1, 2),
        Err(FocusStackError::InvalidExtent)
    );
}

#[test]
fn panorama_registration_builds_a_gpu_peak_reduction_to_one_rgba32_control_texel() {
    let width = 8;
    let height = 8;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let reduction = PanoramaRegistration::new(width, height)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();
    let final_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == reduction)
        .unwrap()
        .desc;
    assert_eq!(final_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(final_desc.extent, Extent::new_2d(1, 1));

    let panorama_passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(compute)
                if compute.shader.as_str().starts_with("motionforge.panorama.") =>
            {
                Some(compute)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(panorama_passes.len(), 8);
    assert_eq!(
        panorama_passes
            .iter()
            .map(|pass| pass.shader.as_str())
            .collect::<Vec<_>>(),
        [
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_filter",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_reduce",
            "motionforge.panorama.peak_pack",
        ]
    );
    for shader in [
        "motionforge.panorama.peak_reduce",
        "motionforge.panorama.peak_filter",
        "motionforge.panorama.peak_pack",
    ] {
        assert!(plan.shader_source(&ShaderId::new(shader)).is_some());
    }

    let peak_reduce_passes = panorama_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader == ShaderId::new("motionforge.panorama.peak_reduce"))
        .collect::<Vec<_>>();
    assert_eq!(peak_reduce_passes.len(), 6);
    let expected_reduce_extents = [
        Extent::new_2d(4, 4),
        Extent::new_2d(2, 2),
        Extent::new_2d(1, 1),
        Extent::new_2d(4, 4),
        Extent::new_2d(2, 2),
        Extent::new_2d(1, 1),
    ];
    let expected_reduce_parameters = [
        [8_u32, 8, 4, 4, 1],
        [4, 4, 2, 2, 0],
        [2, 2, 1, 1, 0],
        [8, 8, 4, 4, 1],
        [4, 4, 2, 2, 0],
        [2, 2, 1, 1, 0],
    ];
    for ((pass, expected_extent), expected_parameters) in peak_reduce_passes
        .iter()
        .zip(expected_reduce_extents)
        .zip(expected_reduce_parameters)
    {
        assert_eq!(pass.reads.len(), 1);
        assert_eq!(pass.writes.len(), 1);
        assert_eq!(pass.parameters.len(), 20);
        assert_eq!(
            pass.parameters,
            expected_parameters
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(pass.workgroups, [1, 1, 1]);
        let descriptor = plan
            .textures()
            .iter()
            .find(|texture| texture.id == pass.writes[0])
            .unwrap()
            .desc;
        assert_eq!(descriptor.format, PixelFormat::Rgba32Float);
        assert_eq!(descriptor.extent, expected_extent);
    }

    let filter = panorama_passes[3];
    assert_eq!(filter.reads.len(), 2);
    assert_eq!(filter.writes.len(), 1);
    assert_eq!(filter.reads[1], peak_reduce_passes[2].writes[0]);
    let correlation_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == filter.reads[0])
        .unwrap()
        .desc;
    assert_eq!(correlation_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(correlation_desc.extent, Extent::new_2d(width, height));
    assert_eq!(filter.parameters.len(), 16);
    assert_eq!(
        filter.parameters,
        [width, height, 2, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(filter.workgroups, [1, 1, 1]);
    let filter_output = plan
        .textures()
        .iter()
        .find(|texture| texture.id == filter.writes[0])
        .unwrap()
        .desc;
    assert_eq!(filter_output.format, PixelFormat::Rgba32Float);
    assert_eq!(filter_output.extent, Extent::new_2d(width, height));
    assert_eq!(peak_reduce_passes[3].reads, filter.writes);
    let peak_desc = plan
        .textures()
        .iter()
        .find(|texture| texture.id == peak_reduce_passes[2].writes[0])
        .unwrap()
        .desc;
    assert_eq!(peak_desc.extent, Extent::new_2d(1, 1));
    assert_eq!(peak_desc.format, PixelFormat::Rgba32Float);

    let pack = panorama_passes[7];
    assert_eq!(pack.reads.len(), 2);
    assert_eq!(
        pack.reads,
        vec![
            peak_reduce_passes[2].writes[0],
            peak_reduce_passes[5].writes[0]
        ]
    );
    assert_eq!(pack.writes, vec![reduction]);
    assert_eq!(pack.parameters.len(), 16);
    assert_eq!(
        pack.parameters,
        [width, height, 0, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(pack.workgroups, [1, 1, 1]);
}

#[test]
fn panorama_registration_decodes_translation_and_rejects_invalid_or_ambiguous_records() {
    let registration = PanoramaRegistration::new(16, 8).unwrap();
    let alignment = registration
        .decode(&panorama_peak_record(3.0, -1.0, 0.8, 0.2))
        .unwrap();
    assert_eq!(alignment.translation(), MotionVector { dx: 3, dy: -1 });
    assert!((alignment.confidence() - 0.75).abs() <= f32::EPSILON);

    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.8, 0.8)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.001, 0.00098)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&panorama_peak_record(0.0, 0.0, 0.00005, 0.0)),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert!(matches!(
        registration.decode(&[0_u8; 15]),
        Err(PanoramaError::InvalidPeakRecord { .. })
    ));
}

#[test]
fn panorama_registration_rejects_extents_that_cannot_support_peak_suppression() {
    assert!(matches!(
        PanoramaRegistration::new(8, 4),
        Err(PanoramaError::InsufficientRegistrationExtent {
            width: 8,
            height: 4,
            minimum: 8,
        })
    ));
}

#[test]
fn panorama_registration_rejects_a_diagonal_peak_with_less_than_thirty_percent_overlap() {
    let registration = PanoramaRegistration::new(8, 8).unwrap();
    assert!(matches!(
        registration.decode(&panorama_peak_record(4.0, 4.0, 0.8, 0.2)),
        Err(PanoramaError::InsufficientOverlap { .. })
    ));
}

#[test]
fn panorama_stitch_graph_declares_union_canvas_shift_direction_and_gpu_blend() {
    let width = 8;
    let height = 8;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let alignment = PanoramaRegistration::new(width, height)
        .unwrap()
        .decode(&panorama_peak_record(2.0, 0.0, 0.8, 0.2))
        .unwrap();
    let output = PanoramaStitch::new(2)
        .unwrap()
        .add_to_graph(&mut graph, reference, current, alignment)
        .unwrap();
    let output_desc = graph.texture_desc(output.texture).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(output.extent, Extent::new_2d(10, 8));
    assert_eq!(output.origin, (-2, 0));
    assert_eq!(output_desc.extent, output.extent);
    assert_eq!(output_desc.format, PixelFormat::Rgba8);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(stitch) = &plan.passes()[0] else {
        panic!("panorama composition must be declared as a graph compute pass");
    };
    assert_eq!(stitch.shader, ShaderId::new("motionforge.panorama.stitch"));
    assert_eq!(stitch.reads, vec![reference, current]);
    assert_eq!(stitch.writes, vec![output.texture]);
    assert_eq!(stitch.workgroups, [1, 1, 1]);
    assert_eq!(
        stitch.parameters,
        [
            8_u32,
            8,
            10,
            8,
            (-2_i32) as u32,
            0,
            (-2_i32) as u32,
            0,
            2,
            0,
            0,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>()
    );
}

#[test]
fn panorama_cpu_reference_places_current_capture_opposite_its_measured_scene_shift() {
    let width = 8;
    let height = 4;
    let reference = solid_rgba8(width, height, [240, 16, 16, 128]);
    let current = solid_rgba8(width, height, [16, 16, 240, 64]);
    let panorama = stitch_panorama_rgba8(
        &reference,
        &current,
        width as u32,
        height as u32,
        MotionVector { dx: 2, dy: 0 },
        2,
    )
    .unwrap();

    assert_eq!(panorama.origin, (-2, 0));
    assert_eq!(panorama.extent, Extent::new_2d(10, 4));
    assert_eq!(panorama.pixels.len(), 10 * 4 * 4);
    assert_eq!(
        panorama_pixel(&panorama.pixels, 10, 0, 1),
        [16, 16, 240, 64]
    );
    assert_eq!(
        panorama_pixel(&panorama.pixels, 10, 9, 1),
        [240, 16, 16, 128]
    );
    let overlap_center = panorama_pixel(&panorama.pixels, 10, 5, 1);
    assert!(overlap_center[0] > 16 && overlap_center[2] > 16);
    assert_eq!(overlap_center[3], 96);
}

#[test]
fn panorama_cpu_reference_rejects_non_overlapping_translation_and_bad_inputs() {
    let image = solid_rgba8(8, 4, [32, 64, 96, 255]);
    assert!(matches!(
        stitch_panorama_rgba8(&image, &image, 8, 4, MotionVector { dx: 8, dy: 0 }, 2,),
        Err(PanoramaError::InsufficientOverlap { .. })
    ));
    assert!(
        stitch_panorama_rgba8(
            &image[..image.len() - 4],
            &image,
            8,
            4,
            MotionVector { dx: 1, dy: 0 },
            2,
        )
        .is_err()
    );
}

fn panorama_peak_record(dx: f32, dy: f32, peak: f32, runner_up: f32) -> [u8; 16] {
    let mut record = [0_u8; 16];
    for (index, value) in [dx, dy, peak, runner_up].into_iter().enumerate() {
        record[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    record
}

fn solid_rgba8(width: usize, height: usize, color: [u8; 4]) -> Vec<u8> {
    color.repeat(width * height)
}

fn panorama_pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let offset = (y * width + x) * 4;
    pixels[offset..offset + 4].try_into().unwrap()
}

#[test]
fn morphology_gpu_graph_declares_typed_grayscale_operations() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = GrayscaleMorphologyConfig::new(MorphologyRadius::square(1).unwrap());

    let output = MorphologyConfig::from(config)
        .add_to_graph(&mut graph, input, MorphologyOperation::Dilate)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("morphology must lower to a texture compute pass");
    };
    assert_eq!(pass.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(pass.parameters.len(), 64);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.morphology")),
        Some(MORPHOLOGY_WGSL)
    );
}

#[test]
fn morphology_gpu_graph_declares_binary_parameters_and_composite_topology() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());

    let output = MorphologyConfig::from(config)
        .add_transform_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 2);
    let Pass::Compute(first) = &plan.passes()[0] else {
        panic!("opening must begin with erosion");
    };
    let Pass::Compute(second) = &plan.passes()[1] else {
        panic!("opening must end with dilation");
    };
    assert_eq!(first.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(second.shader, ShaderId::new("motionforge.morphology"));
    assert_eq!(first.parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(first.parameters[36..40].try_into().unwrap()),
        128
    );
    assert_eq!(
        u32::from_ne_bytes(first.parameters[32..36].try_into().unwrap()),
        1
    );
    assert_eq!(first.writes.len(), 1);
    assert_eq!(second.reads, first.writes);
}

#[test]
fn morphology_gpu_graph_declares_arithmetic_composites_and_supports_binary_primitives() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            7,
            5,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());

    let primitive = MorphologyConfig::from(config)
        .add_to_graph(&mut graph, input, MorphologyOperation::Dilate)
        .unwrap();
    let composite = MorphologyConfig::from(config)
        .add_transform_to_graph(&mut graph, input, MorphologyTransform::Gradient)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(primitive, input);
    assert_ne!(composite, input);
    assert_eq!(plan.passes().len(), 4);
    let Pass::Compute(binary) = &plan.passes()[0] else {
        panic!("binary primitive must be a compute pass");
    };
    assert_eq!(binary.parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(binary.parameters[32..36].try_into().unwrap()),
        1
    );
    let Pass::Compute(arithmetic) = &plan.passes()[3] else {
        panic!("gradient must end with arithmetic pass");
    };
    assert_eq!(
        arithmetic.shader,
        ShaderId::new("motionforge.morphology.arithmetic")
    );
    assert_eq!(arithmetic.reads.len(), 2);
    assert_eq!(arithmetic.writes, vec![composite]);
}

#[test]
fn morphology_binary_parameter_abi_carries_threshold_and_alpha_policy() {
    let mut config = BinaryMorphologyConfig::new(96, MorphologyRadius::square(1).unwrap());
    config.alpha = MorphologyAlphaPolicy::Process;
    let parameters = config.parameters(MorphologyOperation::Erode, 1, 1);
    assert_eq!(parameters.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(parameters[32..36].try_into().unwrap()),
        1
    );
    assert_eq!(
        u32::from_ne_bytes(parameters[36..40].try_into().unwrap()),
        96
    );
    assert_eq!(
        u32::from_ne_bytes(parameters[24..28].try_into().unwrap()),
        2
    );
}

#[test]
fn gpu_statistics_equalization_plan_declares_complete_rgba8_pipeline() {
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_equalization(EqualizationConfig)
        .expect("RGBA8 equalization must be supported");

    assert_eq!(plan.extent(), Extent::new_2d(17, 13));
    assert_eq!(plan.format(), PixelFormat::Rgba8);
    assert_eq!(
        plan.stages().as_slice(),
        &[
            StatisticsStage::ClearHistogram,
            StatisticsStage::BuildHistogram,
            StatisticsStage::ReduceHistogram,
            StatisticsStage::BuildLut,
            StatisticsStage::ApplyLut,
        ]
    );
    assert_eq!(plan.dispatches()[1].workgroups(), [2, 1, 1]);
    assert_eq!(plan.dispatches()[2].workgroups(), [1, 1, 1]);
    assert!(
        plan.shader_source(StatisticsStage::BuildHistogram)
            .contains("atomicAdd")
    );
    assert!(
        plan.shader_source(StatisticsStage::ApplyLut)
            .contains("textureStore")
    );
}

#[test]
fn gpu_statistics_auto_levels_plan_contains_percentile_parameters() {
    let config = AutoLevelsGpuConfig::new(0.01, 0.99).expect("valid percentiles");
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_auto_levels(config)
        .expect("RGBA8 auto-levels must be supported");

    assert_eq!(
        plan.stages().as_slice(),
        &[
            StatisticsStage::ClearHistogram,
            StatisticsStage::BuildHistogram,
            StatisticsStage::ReduceHistogram,
            StatisticsStage::BuildLut,
            StatisticsStage::ApplyLut,
        ]
    );
    assert_eq!(plan.parameters().low_percentile, 0.01);
    assert_eq!(plan.parameters().high_percentile, 0.99);
    assert_eq!(plan.parameters().bins, 256);
}

#[test]
fn gpu_statistics_rejects_non_rgba8_formats_without_fallback() {
    for format in [
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ] {
        let error = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), format)
            .build_equalization(EqualizationConfig)
            .expect_err("unsupported formats must not silently use a CPU fallback");

        assert_eq!(error, StatisticsGpuError::UnsupportedFormat { format });
    }
}

#[test]
fn gpu_statistics_wgsl_assets_parse_and_validate() {
    for stage in StatisticsStage::ALL {
        let source = stage.shader_source();
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("WGSL parse failed for {stage:?}: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("WGSL validation failed for {stage:?}: {error}"));
    }
}

#[test]
fn gpu_watershed_contract_is_bounded_and_shader_validates() {
    let config = GpuWatershedConfig::new(37, 20, 64).expect("valid watershed config");
    assert_eq!(config.workgroups(), [3, 2, 1]);
    let module = naga::front::wgsl::parse_str(config.shader_source())
        .expect("GPU watershed WGSL must parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("GPU watershed WGSL must validate");
    assert!(GpuWatershedConfig::new(1, 1, 0).is_err());
    assert_eq!(config.tie_policy_word(), 0);
    assert_eq!(
        config
            .with_tie_policy(GpuWatershedTiePolicy::HighestMarker)
            .tie_policy_word(),
        1
    );
}

#[test]
fn gpu_statistics_histogram_and_lut_plans_keep_storage_resources_explicit() {
    let histogram = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), PixelFormat::Rgba8)
        .build_histogram()
        .expect("RGBA8 histogram must be supported");
    assert_eq!(histogram.stages().len(), 3);
    assert_eq!(
        histogram.dispatches()[0].resources(),
        &[StatisticsResource::Histogram, StatisticsResource::Partials]
    );

    let lut = GpuStatisticsGraphBuilder::new(Extent::new_2d(1, 1), PixelFormat::Rgba8)
        .build_lut()
        .expect("RGBA8 LUT must be supported");
    assert_eq!(lut.stages().len(), 4);
    assert_eq!(lut.dispatches()[3].stage(), StatisticsStage::BuildLut);
}

#[test]
fn gpu_equalization_builds_a_mixed_texture_storage_graph() {
    let plan = GpuStatisticsGraphBuilder::new(Extent::new_2d(17, 13), PixelFormat::Rgba8)
        .build_equalization(EqualizationConfig)
        .unwrap();
    let pixels = vec![128_u8; 17 * 13 * 4];
    let (graph, output) = plan
        .into_equalization_graph(pixels)
        .expect("equalization graph must be executable");
    assert_eq!(graph.textures().len(), 2);
    assert_eq!(graph.buffers().len(), 3);
    assert_eq!(graph.passes().len(), 6);
    let fluxen_gpu::Pass::MixedCompute(last) = graph.passes().last().unwrap() else {
        panic!("equalization output must be a mixed pass");
    };
    assert_eq!(last.writes, vec![output]);
    assert!(
        graph
            .passes()
            .iter()
            .any(|pass| matches!(pass, fluxen_gpu::Pass::MixedCompute(_)))
    );
}

#[test]
fn gpu_statistics_rejects_invalid_extents_and_percentiles() {
    let error = GpuStatisticsGraphBuilder::new(Extent::new_2d(0, 1), PixelFormat::Rgba8)
        .build_histogram()
        .expect_err("zero-sized images cannot produce dispatches");
    assert_eq!(error, StatisticsGpuError::InvalidExtent);

    assert!(AutoLevelsGpuConfig::new(0.5, 0.5).is_err());
    assert!(AutoLevelsGpuConfig::new(-0.1, 0.9).is_err());
}

#[test]
fn production_shader_assets_parse_and_validate_as_wgsl() {
    let sources = [
        ("temporal_blend", TEMPORAL_BLEND_WGSL),
        ("temporal_denoise", TEMPORAL_DENOISE_WGSL),
        ("interpolate", INTERPOLATE_WGSL),
        ("blend", BLEND_WGSL),
        ("apply_mask", APPLY_MASK_WGSL),
        ("color_conversion", COLOR_CONVERSION_WGSL),
        ("levels", LEVELS_WGSL),
        ("exposure", EXPOSURE_WGSL),
        ("brightness_contrast", BRIGHTNESS_CONTRAST_WGSL),
        ("gamma", GAMMA_WGSL),
        ("white_balance", WHITE_BALANCE_WGSL),
        ("lift_gamma_gain", LIFT_GAMMA_GAIN_WGSL),
        ("saturation", SATURATION_WGSL),
        ("vibrance", VIBRANCE_WGSL),
        ("hue_rotate", HUE_ROTATE_WGSL),
        ("color_grade", COLOR_GRADE_WGSL),
        ("color_grade_chain", COLOR_GRADE_CHAIN_WGSL),
        ("color_grade_lut", COLOR_GRADE_LUT_WGSL),
        ("lut3d", LUT3D_WGSL),
        ("warp_affine", WARP_AFFINE_WGSL),
        ("warp_projective", WARP_PROJECTIVE_WGSL),
        ("warp_bilinear_translation", WARP_BILINEAR_TRANSLATION_WGSL),
        ("warp_translation", WARP_TRANSLATION_WGSL),
        ("rolling_shutter", ROLLING_SHUTTER_WGSL),
        ("sobel", SOBEL_WGSL),
        ("gaussian_horizontal", GAUSSIAN_HORIZONTAL_WGSL),
        ("gaussian_vertical", GAUSSIAN_VERTICAL_WGSL),
        ("morphology", MORPHOLOGY_WGSL),
        ("fft_stage", FFT_STAGE_WGSL),
        ("fft_bit_reverse", FFT_BIT_REVERSE_WGSL),
        ("phase_correlation_luma", PHASE_CORRELATION_LUMA_WGSL),
        (
            "phase_correlation_cross_power",
            PHASE_CORRELATION_CROSS_POWER_WGSL,
        ),
        ("dense_optical_flow", DENSE_OPTICAL_FLOW_WGSL),
        (
            "dense_optical_flow_horizontal_primary",
            DENSE_OPTICAL_FLOW_HORIZONTAL_PRIMARY_WGSL,
        ),
        (
            "dense_optical_flow_horizontal_secondary",
            DENSE_OPTICAL_FLOW_HORIZONTAL_SECONDARY_WGSL,
        ),
        (
            "dense_optical_flow_vertical_solve",
            DENSE_OPTICAL_FLOW_VERTICAL_SOLVE_WGSL,
        ),
        (
            "object_marker_threshold_float",
            OBJECT_MARKER_THRESHOLD_FLOAT_WGSL,
        ),
        (
            "object_marker_threshold_uint",
            OBJECT_MARKER_THRESHOLD_UINT_WGSL,
        ),
        ("lens_flare", LENS_FLARE_WGSL),
        ("lens_flare_occluded", LENS_FLARE_OCCLUDED_WGSL),
        ("lens_flare_multi", LENS_FLARE_MULTI_WGSL),
        ("lens_flare_multi_occluded", LENS_FLARE_MULTI_OCCLUDED_WGSL),
        (
            "lens_flare_multi_confidence",
            LENS_FLARE_MULTI_CONFIDENCE_WGSL,
        ),
        (
            "luminance_source_reduction",
            LUMINANCE_SOURCE_REDUCTION_WGSL,
        ),
        ("luminance_source", LUMINANCE_SOURCE_WGSL),
    ];

    for (name, source) in sources {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("WGSL parse failed for {name}: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("WGSL validation failed for {name}: {error}"));
    }
}

#[test]
fn color_conversion_round_trips_srgb_and_alpha_modes() {
    let input = [128, 64, 32, 128];
    let to_linear_premultiplied = ColorConversion::new(
        TransferFunction::Srgb,
        TransferFunction::Linear,
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
    );
    let to_srgb_straight = ColorConversion::new(
        TransferFunction::Linear,
        TransferFunction::Srgb,
        AlphaMode::Premultiplied,
        AlphaMode::Straight,
    );
    let intermediate = to_linear_premultiplied.apply_rgba8(&input, 1, 1).unwrap();
    let output = to_srgb_straight.apply_rgba8(&intermediate, 1, 1).unwrap();
    assert_eq!(output[3], input[3]);
    for (actual, expected) in output[..3].iter().zip(input[..3].iter()) {
        assert!((*actual as i16 - *expected as i16).abs() <= 2);
    }
}

#[test]
fn color_conversion_graph_preserves_image_semantics() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_image(ImageDesc::rgba8_color(32, 24).unwrap())
        .unwrap();
    let output = ColorConversion::new(
        TransferFunction::Srgb,
        TransferFunction::Linear,
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
    )
    .add_to_graph(&mut graph, input)
    .unwrap();
    let image = graph.image_desc(output).unwrap();
    assert_eq!(image.color.color_space, ColorSpace::Linear);
    assert_eq!(image.color.alpha_mode, AlphaMode::Premultiplied);
    assert_eq!(graph.finish().unwrap().passes().len(), 1);
}

#[test]
fn tiny_sigma_blur_preserves_constant_pixels_and_serializes_a_unit_impulse() {
    let pixel = [80, 120, 200, 255];
    for radius in [1, 31] {
        for sigma in [1.0e-20, f32::MIN_POSITIVE, f32::from_bits(1)] {
            let blur = GaussianBlur::new(radius, sigma).unwrap();
            let actual = blur_rgba8(&pixel, 1, 1, blur).unwrap();
            assert_eq!(actual, pixel, "constant pixel, {blur:?}");

            let mut impulse = vec![0.0; 2 * radius as usize + 1];
            impulse[radius as usize] = 1.0;
            assert_eq!(blur.weights(), impulse, "limiting Gaussian, {blur:?}");
            let bytes = blur.parameters(Extent::new_2d(1, 1));
            let uniform = bytes[16..16 + 4 * impulse.len()]
                .chunks_exact(4)
                .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(uniform, impulse, "serialized weights, {blur:?}");
        }
    }
}

#[test]
fn blur_preserves_constant_image() {
    let input = vec![128_u8; 4 * 4 * 4];
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let output = blur_rgba8(&input, 4, 4, config).unwrap();
    assert_eq!(output, input);
}

#[test]
fn tiled_blur_matches_full_frame_clamp_reference() {
    let width = 19;
    let height = 13;
    let input = (0..width * height * 4)
        .map(|index| ((index * 17) % 256) as u8)
        .collect::<Vec<_>>();
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let full = blur_rgba8(&input, width, height, config).unwrap();
    let tiled = blur_rgba8_tiled(
        &input,
        width,
        height,
        config,
        TileShape::new(7, 5, 2).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(tiled, full);
}

#[test]
fn tiled_blur_requires_a_kernel_sized_halo() {
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let error = blur_rgba8_tiled(
        &[0; 4 * 4 * 4],
        4,
        4,
        config,
        TileShape::new(2, 2, 1).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap_err();
    assert_eq!(
        error,
        BlurError::InsufficientHalo {
            required: 2,
            actual: 1,
        }
    );
}

#[test]
fn workgroups_cover_partial_tiles() {
    let config = GaussianBlur::new(1, 1.0).unwrap();
    assert_eq!(
        config.workgroups(Extent::new_2d(17, 33), [16, 16]),
        [2, 3, 1]
    );
}

#[test]
fn cross_correlation_finds_integer_translation() {
    let width = 8;
    let height = 6;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17) % 251) as u8;
            reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                value,
                value / 2,
                255 - value,
                255,
            ]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width - 1 {
            let source = (y * width + x) * 4;
            let destination = (y * width + x + 1) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let estimate =
        cross_correlate_rgba8(&reference, &current, width as u32, height as u32, 2).unwrap();
    assert_eq!((estimate.dx, estimate.dy), (1, 0));
    assert!(estimate.score > 0.99);
    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
    assert!(estimate.confidence() > 0.99);
}

#[test]
fn phase_correlation_finds_periodic_translation() {
    let width = 8;
    let height = 8;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17) % 251) as u8;
            reference[(y * width + x) * 4..(y * width + x) * 4 + 4].copy_from_slice(&[
                value,
                value / 2,
                255 - value,
                255,
            ]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let estimate =
        phase_correlate_rgba8(&reference, &current, width as u32, height as u32).unwrap();
    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: 0 });
    assert!(estimate.confidence() > 0.9);
}

#[test]
fn correlation_surface_readback_extracts_peak_and_validates_shape() {
    let width = 8_u32;
    let height = 8_u32;
    let mut surface = vec![0_u8; (width * height * 16) as usize];
    let peak = ((height * 7 + 1) * 16) as usize;
    surface[peak..peak + 4].copy_from_slice(&0.97_f32.to_ne_bytes());
    let estimate = translation_from_correlation_surface(&surface, width, height).unwrap();

    assert_eq!(estimate.vector(), MotionVector { dx: 1, dy: -1 });
    assert!((estimate.confidence() - 0.97).abs() < f32::EPSILON);
    assert_eq!(
        translation_from_correlation_surface(&surface[..surface.len() - 1], width, height),
        Err(MotionError::CorrelationSurfaceLength {
            expected: surface.len(),
            actual: surface.len() - 1,
        })
    );
}

#[test]
fn dense_optical_flow_estimates_a_small_translation() {
    let width = 32_usize;
    let height = 24_usize;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 19 + y * 37 + (x * y) % 29) % 251) as u8;
            let offset = (y * width + x) * 4;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let field =
        dense_optical_flow_rgba8(&reference, &current, width as u32, height as u32, 3).unwrap();
    let center = field.get(16, 12).unwrap();
    assert_eq!(field.descriptor().extent, Extent::new_2d(32, 24));
    assert!((center.dx - 1.0).abs() < 0.4, "dx was {}", center.dx);
    assert!(center.dy.abs() < 0.4, "dy was {}", center.dy);
    assert!(center.confidence > 0.1);
    assert_eq!(field.get(width as u32, 0), None);
}

#[test]
fn dense_optical_flow_matches_independent_scalar_reference_across_radii() {
    let width = 53_u32;
    let height = 39_u32;
    let reference = deterministic_flow_texture(width, height, 0x1234_5678);
    let current = deterministic_flow_texture(width, height, 0x9abc_def0);

    for radius in [1, 3, 5] {
        let actual = dense_optical_flow_rgba8(&reference, &current, width, height, radius).unwrap();
        let expected = scalar_dense_flow_reference(&reference, &current, width, height, radius);
        assert_eq!(actual.extent(), (width, height));
        assert_eq!(actual.values().len(), expected.len());
        for (index, (actual, expected)) in actual.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_eq!(
                actual.confidence == 0.0,
                expected.confidence == 0.0,
                "singular classification mismatch at ({x}, {y}) for radius {radius}: actual={actual:?}, expected={expected:?}"
            );
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "dy");
            assert_flow_component_close(
                actual.confidence,
                expected.confidence,
                x,
                y,
                radius,
                "confidence",
            );

            let border = radius + 1;
            if x < border || y < border || x + border >= width || y + border >= height {
                assert_eq!(
                    *actual,
                    DenseMotionVector::default(),
                    "non-estimable border must stay zero at ({x}, {y}) for radius {radius}"
                );
            }
        }

        let tiled = dense_optical_flow_rgba8_tiled(
            &reference,
            &current,
            width,
            height,
            radius,
            TileShape::new(13, 11, radius + 1).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
        assert_eq!(tiled.values().len(), expected.len());
        for (index, (actual, expected)) in tiled.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "tiled dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "tiled dy");
            assert_flow_component_close(
                actual.confidence,
                expected.confidence,
                x,
                y,
                radius,
                "tiled confidence",
            );
        }
    }
}

#[test]
fn dense_optical_flow_matches_scalar_reference_for_flat_singular_inputs() {
    let width = 31_u32;
    let height = 23_u32;
    let reference = vec![0_u8; (width * height * 4) as usize];
    let current = (0..width * height)
        .flat_map(|_| [40, 40, 40, 255])
        .collect::<Vec<_>>();

    for radius in [1, 3, 5] {
        let actual = dense_optical_flow_rgba8(&reference, &current, width, height, radius).unwrap();
        let expected = scalar_dense_flow_reference(&reference, &current, width, height, radius);
        assert_eq!(actual.values().len(), expected.len());
        for (index, (actual, expected)) in actual.values().iter().zip(&expected).enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            assert_flow_component_close(actual.dx, expected.dx, x, y, radius, "flat dx");
            assert_flow_component_close(actual.dy, expected.dy, x, y, radius, "flat dy");
            assert_eq!(
                actual.confidence, 0.0,
                "singular flat window confidence at ({x}, {y}), radius {radius}"
            );
        }
    }
}

fn deterministic_flow_texture(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..width * height)
        .flat_map(|index| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let x = index % width;
            let y = index / width;
            let red = ((state ^ x.wrapping_mul(37)) & 0xff) as u8;
            let green = ((state.rotate_left(9) ^ y.wrapping_mul(53)) & 0xff) as u8;
            let blue = ((state.rotate_right(7) ^ (x * 11 + y * 17)) & 0xff) as u8;
            [red, green, blue, (index.wrapping_mul(29) & 0xff) as u8]
        })
        .collect()
}

fn scalar_dense_flow_reference(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Vec<DenseMotionVector> {
    let to_luminance = |image: &[u8]| {
        image
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * f32::from(pixel[0])
                    + 0.587 * f32::from(pixel[1])
                    + 0.114 * f32::from(pixel[2])
            })
            .collect::<Vec<_>>()
    };
    let reference_luma = to_luminance(reference);
    let current_luma = to_luminance(current);
    let mut result = vec![DenseMotionVector::default(); (width * height) as usize];
    let radius = radius as i32;

    for y in radius + 1..height as i32 - radius - 1 {
        for x in radius + 1..width as i32 - radius - 1 {
            let mut xx = 0.0_f32;
            let mut xy = 0.0_f32;
            let mut yy = 0.0_f32;
            let mut xt = 0.0_f32;
            let mut yt = 0.0_f32;
            let mut gradient_energy = 0.0_f32;
            for sample_y in (y - radius)..=(y + radius) {
                for sample_x in (x - radius)..=(x + radius) {
                    let center = (sample_y as u32 * width + sample_x as u32) as usize;
                    let left = center - 1;
                    let right = center + 1;
                    let top = center - width as usize;
                    let bottom = center + width as usize;
                    let ix = (reference_luma[right] - reference_luma[left]) * 0.5;
                    let iy = (reference_luma[bottom] - reference_luma[top]) * 0.5;
                    let it = current_luma[center] - reference_luma[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }

            let determinant = xx * yy - xy * xy;
            if determinant > 1.0e-6 {
                let dx = (xy * yt - yy * xt) / determinant;
                let dy = (xy * xt - xx * yt) / determinant;
                let confidence =
                    (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
                result[(y as u32 * width + x as u32) as usize] =
                    DenseMotionVector { dx, dy, confidence };
            }
        }
    }
    result
}

fn assert_flow_component_close(
    actual: f32,
    expected: f32,
    x: u32,
    y: u32,
    radius: u32,
    component: &str,
) {
    let tolerance = 5e-4 + 5e-4 * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{component} differs at ({x}, {y}), radius {radius}: actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
    );
}

#[test]
fn tiled_dense_optical_flow_matches_full_frame_reference() {
    let width = 37_usize;
    let height = 29_usize;
    let mut reference = vec![0_u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 23 + y * 31 + (x * y) % 41) % 251) as u8;
            let offset = (y * width + x) * 4;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = (y * width + source_x) * 4;
            let destination = (y * width + x) * 4;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }

    let full = dense_optical_flow_rgba8(&reference, &current, 37, 29, 3).unwrap();
    let tiled = dense_optical_flow_rgba8_tiled(
        &reference,
        &current,
        37,
        29,
        3,
        TileShape::new(11, 9, 4).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap();
    assert_eq!(tiled, full);
}

#[test]
fn tiled_dense_optical_flow_requires_gradient_halo() {
    let input = vec![0_u8; 16 * 16 * 4];
    let error = dense_optical_flow_rgba8_tiled(
        &input,
        &input,
        16,
        16,
        3,
        TileShape::new(8, 8, 3).unwrap(),
        BorderPolicy::Clamp,
    )
    .unwrap_err();
    assert_eq!(error, MotionError::InvalidFlowWindow);
}

#[test]
fn dense_motion_reduces_to_a_confidence_weighted_trajectory() {
    let make_field = |dx: f32, dy: f32| {
        DenseMotionField::new(
            2,
            1,
            vec![
                DenseMotionVector {
                    dx,
                    dy,
                    confidence: 1.0,
                },
                DenseMotionVector {
                    dx: 100.0,
                    dy: 100.0,
                    confidence: 0.1,
                },
            ],
        )
    };
    let trajectory =
        trajectory_from_dense_motion(&[make_field(2.0, 0.5), make_field(1.0, -0.5)], 0.5).unwrap();
    assert_eq!(trajectory.len(), 3);
    assert_eq!(trajectory[1], TrajectoryPoint { x: 2.0, y: 0.5 });
    assert_eq!(trajectory[2], TrajectoryPoint { x: 3.0, y: 0.0 });
}

#[test]
fn gpu_dense_optical_flow_builds_a_two_input_float_field() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(32, 24, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = DenseOpticalFlow::new(32, 24, 3)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.dense_optical_flow")),
        Some(DENSE_OPTICAL_FLOW_WGSL)
    );
}

#[test]
fn gpu_dense_optical_flow_declares_two_horizontal_maps_and_a_vertical_solve() {
    let width = 37_u32;
    let height = 29_u32;
    let radius = 5_u32;
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = DenseOpticalFlow::new(width, height, radius)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let output_desc = graph.texture_desc(output).unwrap();
    assert_eq!(
        output_desc,
        TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE,)
    );
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.passes().len(),
        3,
        "large-radius flow uses three passes"
    );
    let [
        Pass::Compute(horizontal_primary),
        Pass::Compute(horizontal_secondary),
        Pass::Compute(vertical_solve),
    ] = plan.passes()
    else {
        panic!("dense-flow candidate must be exactly three compute passes");
    };
    assert_eq!(
        horizontal_primary.shader.as_str(),
        "motionforge.dense_optical_flow.horizontal_primary"
    );
    assert_eq!(
        horizontal_secondary.shader.as_str(),
        "motionforge.dense_optical_flow.horizontal_secondary"
    );
    assert_eq!(
        vertical_solve.shader.as_str(),
        "motionforge.dense_optical_flow.vertical_solve"
    );
    assert_eq!(horizontal_primary.reads, [reference, current]);
    assert_eq!(horizontal_secondary.reads, [reference, current]);
    assert_eq!(horizontal_primary.writes.len(), 1);
    assert_eq!(horizontal_secondary.writes.len(), 1);
    let primary_map = horizontal_primary.writes[0];
    let secondary_map = horizontal_secondary.writes[0];
    assert_ne!(primary_map, secondary_map);
    assert_eq!(vertical_solve.reads, [primary_map, secondary_map]);
    assert_eq!(vertical_solve.writes, [output]);

    let expected_workgroups = [width.div_ceil(16), height.div_ceil(16), 1];
    let expected_parameters = [
        width.to_ne_bytes(),
        height.to_ne_bytes(),
        radius.to_ne_bytes(),
        0_u32.to_ne_bytes(),
    ]
    .concat();
    for pass in [horizontal_primary, horizontal_secondary, vertical_solve] {
        assert_eq!(pass.workgroups, expected_workgroups);
        assert_eq!(pass.parameters, expected_parameters);
        assert!(
            plan.shader_source(&pass.shader)
                .is_some_and(|source| !source.is_empty())
        );
    }

    let map_desc =
        TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    for texture in [primary_map, secondary_map] {
        assert_eq!(
            plan.textures()
                .iter()
                .find(|resource| resource.id == texture)
                .unwrap()
                .desc,
            map_desc
        );
    }
    assert_eq!(
        plan.textures().len(),
        5,
        "two inputs, two moment maps, and one result must be declared"
    );
    for texture in [primary_map, secondary_map, output] {
        assert_eq!(
            plan.textures()
                .iter()
                .find(|resource| resource.id == texture)
                .unwrap()
                .desc
                .format,
            PixelFormat::Rgba32Float
        );
    }

    let inspection = plan.allocation_inspection();
    let primary_lifetime = inspection.texture(primary_map).unwrap().lifetime;
    let secondary_lifetime = inspection.texture(secondary_map).unwrap().lifetime;
    let output_lifetime = inspection.texture(output).unwrap().lifetime;
    assert_eq!(primary_lifetime.first_use, Some(0));
    assert_eq!(primary_lifetime.last_use, Some(2));
    assert_eq!(secondary_lifetime.first_use, Some(1));
    assert_eq!(secondary_lifetime.last_use, Some(2));
    assert_eq!(output_lifetime.first_use, Some(2));
    assert_eq!(output_lifetime.last_use, Some(2));
    assert!(primary_lifetime.overlaps(secondary_lifetime));
    assert_eq!(
        inspection.peak_live_textures(),
        4,
        "two external inputs plus two live moment maps form the peak"
    );
}

#[test]
fn fft_round_trips_a_two_dimensional_signal() {
    let input = (0..16)
        .map(|index| Complex32::new(index as f32 * 0.25, (index % 3) as f32 - 1.0))
        .collect::<Vec<_>>();
    let spectrum = fft_2d(&input, 4, 4).unwrap();
    let output = ifft_2d(&spectrum, 4, 4).unwrap();

    for (actual, expected) in output.iter().zip(input.iter()) {
        assert!((actual.re - expected.re).abs() < 0.0001);
        assert!((actual.im - expected.im).abs() < 0.0001);
    }
}

#[test]
fn fft_rejects_invalid_shapes_and_lengths() {
    assert_eq!(fft_2d(&[], 0, 4), Err(FftError::ZeroExtent));
    assert_eq!(
        fft_2d(&[Complex32::default(); 9], 3, 3),
        Err(FftError::NonPowerOfTwo)
    );
    assert_eq!(
        fft_2d(&[Complex32::default(); 3], 2, 2),
        Err(FftError::InputLength {
            expected: 4,
            actual: 3,
        })
    );
}

#[test]
fn gpu_fft_builds_separable_radix_two_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = Fft2d::forward(4, 4)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 6);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.fft.stage")),
        Some(FFT_STAGE_WGSL)
    );
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(plan.passes().iter().all(|pass| {
        matches!(pass, fluxen_gpu::Pass::Compute(compute) if
            matches!(compute.parameters.len(), 16 | 32))
    }));
}

#[test]
fn gpu_phase_correlation_builds_the_complete_graph() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    let output = PhaseCorrelation::new(4, 4)
        .unwrap()
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 21);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(
        plan.shader_source(&ShaderId::new("motionforge.phase_correlation.cross_power"))
            .is_some()
    );
}

#[test]
fn blur_builds_two_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = GaussianBlur::new(2, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 2);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert!(matches!(
        (&plan.passes()[0], &plan.passes()[1]),
        (
            fluxen_gpu::Pass::Compute(horizontal),
            fluxen_gpu::Pass::Compute(vertical),
        ) if horizontal.label == "gaussian blur horizontal"
            && horizontal.reads == vec![input]
            && horizontal.writes == vec![plan.textures()[1].id]
            && horizontal.shader.as_str() == "motionforge.gaussian.horizontal"
            && horizontal.workgroups == [2, 2, 1]
            && vertical.label == "gaussian blur vertical"
            && vertical.reads == vec![plan.textures()[1].id]
            && vertical.writes == vec![output]
            && vertical.shader.as_str() == "motionforge.gaussian.vertical"
            && vertical.workgroups == [2, 2, 1]
    ));
}

#[test]
fn sobel_detects_a_vertical_edge() {
    let mut input = vec![0_u8; 5 * 5 * 4];
    for y in 0..5 {
        for x in 3..5 {
            input[(y * 5 + x) * 4..(y * 5 + x) * 4 + 3].fill(255);
            input[(y * 5 + x) * 4 + 3] = 255;
        }
    }
    let output = sobel_rgba8(&input, 5, 5).unwrap();
    assert!(output[(2 * 5 + 2) * 4] > 200);
    assert_eq!(output[(2 * 5 + 2) * 4 + 3], input[(2 * 5 + 2) * 4 + 3]);
}

#[test]
fn sobel_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = Sobel.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    let fluxen_gpu::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("Sobel must emit a compute pass");
    };
    assert_eq!(pass.label, "sobel gradient");
    assert_eq!(pass.reads, vec![input]);
    assert_eq!(pass.writes, vec![output]);
    assert_eq!(pass.shader.as_str(), "motionforge.sobel.gradient");
    assert_eq!(pass.workgroups, [2, 2, 1]);
    assert_eq!(pass.parameters, Sobel.parameters(Extent::new_2d(32, 24)));
}

#[test]
fn translation_warp_samples_with_transparent_border() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    let output = warp_rgba8_translation(&input, 2, 2, TranslationWarp::new(1, 0)).unwrap();
    assert_eq!(
        output,
        vec![4, 5, 6, 255, 0, 0, 0, 0, 10, 11, 12, 255, 0, 0, 0, 0,]
    );
}

#[test]
fn translation_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = TranslationWarp::new(-2, 3)
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert!(matches!(
        &plan.passes()[0],
        fluxen_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
    ));
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.translation")),
        Some(WARP_TRANSLATION_WGSL)
    );
}

#[test]
fn bilinear_translation_warp_interpolates_and_uses_transparent_border() {
    let input = vec![0, 0, 0, 255, 100, 100, 100, 255];
    let output =
        warp_rgba8_bilinear_translation(&input, 2, 1, BilinearTranslationWarp::new(0.5, 0.0))
            .unwrap();
    assert_eq!(output, vec![50, 50, 50, 255, 50, 50, 50, 128]);
}

#[test]
fn bilinear_translation_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = BilinearTranslationWarp::new(0.25, -1.5)
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert!(matches!(
        &plan.passes()[0],
        fluxen_gpu::Pass::Compute(pass) if pass.workgroups == [2, 2, 1]
    ));
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.bilinear-translation")),
        Some(WARP_BILINEAR_TRANSLATION_WGSL)
    );
}

#[test]
fn affine_warp_identity_preserves_pixels() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    assert_eq!(
        warp_rgba8_affine(&input, 2, 2, AffineWarp::identity()).unwrap(),
        input
    );
}

#[test]
fn affine_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = AffineWarp::new([1.0, 0.0, 0.25], [0.0, 1.0, -1.5])
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.affine")),
        Some(WARP_AFFINE_WGSL)
    );
}

#[test]
fn projective_warp_identity_preserves_pixels() {
    let input = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255];
    assert_eq!(
        warp_rgba8_projective(&input, 2, 2, ProjectiveWarp::identity()).unwrap(),
        input
    );
    assert!(ProjectiveWarp::new([0.0; 9]).is_err());
}

#[test]
fn projective_warp_builds_one_pass_graph() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(fluxen_core::TextureDesc::rgba8_2d(
            17,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = ProjectiveWarp::new([1.0, 0.0, 0.25, 0.0, 1.0, -1.5, 0.001, 0.0, 1.0])
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.warp.projective")),
        Some(WARP_PROJECTIVE_WGSL)
    );
}

#[test]
fn temporal_blend_validates_weight_and_blends_rgba8_pixels() {
    assert!(TemporalBlend::new(-0.1).is_err());
    assert!(TemporalBlend::new(f32::NAN).is_err());
    let config = TemporalBlend::new(0.25).unwrap();
    let current = [100, 50, 0, 255];
    let history = [0, 50, 100, 255];

    assert_eq!(
        temporal_blend_rgba8(&current, &history, 1, 1, config).unwrap(),
        vec![75, 50, 25, 255]
    );
}

#[test]
fn temporal_blend_rejects_invalid_input_lengths() {
    let config = TemporalBlend::new(0.5).unwrap();
    assert_eq!(
        temporal_blend_rgba8(&[0; 3], &[0; 4], 1, 1, config),
        Err(TemporalError::InputLength {
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        temporal_blend_rgba8(&[0; 4], &[0; 3], 1, 1, config),
        Err(TemporalError::InputLength {
            expected: 4,
            actual: 3
        })
    );
}

#[test]
fn temporal_denoise_rejects_outliers_and_interpolates_between_frames() {
    let denoise = TemporalDenoise::new(0.5, 0.1).unwrap();
    assert_eq!(
        temporal_denoise_rgba8(&[100, 100, 100, 255], &[90, 90, 90, 255], 1, 1, denoise).unwrap(),
        vec![95, 95, 95, 255]
    );
    assert_eq!(
        temporal_denoise_rgba8(&[255, 0, 0, 255], &[0, 255, 0, 255], 1, 1, denoise).unwrap(),
        vec![255, 0, 0, 255]
    );
    let interpolation = FrameInterpolation::new(0.25).unwrap();
    assert_eq!(
        interpolate_rgba8(&[0, 20, 40, 255], &[100, 60, 20, 255], 1, 1, interpolation).unwrap(),
        vec![25, 30, 35, 255]
    );
}

#[test]
fn trajectory_smoothing_is_centered_and_validates_samples() {
    let samples = [
        TrajectoryPoint { x: 0.0, y: 0.0 },
        TrajectoryPoint { x: 3.0, y: 6.0 },
        TrajectoryPoint { x: 6.0, y: 12.0 },
    ];
    assert_eq!(
        smooth_trajectory(&samples, 1).unwrap(),
        vec![
            TrajectoryPoint { x: 1.5, y: 3.0 },
            TrajectoryPoint { x: 3.0, y: 6.0 },
            TrajectoryPoint { x: 4.5, y: 9.0 },
        ]
    );
    assert_eq!(
        smooth_trajectory(&samples, 0),
        Err(TrajectoryError::ZeroRadius)
    );
    assert_eq!(
        smooth_trajectory(
            &[TrajectoryPoint {
                x: f32::INFINITY,
                y: 0.0,
            }],
            1,
        ),
        Err(TrajectoryError::NonFiniteSample)
    );
}

#[test]
fn stabilization_corrections_target_the_smoothed_path() {
    let samples = [
        TrajectoryPoint { x: 0.0, y: 0.0 },
        TrajectoryPoint { x: 3.0, y: 6.0 },
        TrajectoryPoint { x: 6.0, y: 12.0 },
    ];
    let config = StabilizationConfig::new(1).unwrap();
    assert_eq!(
        stabilization_corrections(&samples, config).unwrap(),
        vec![
            TrajectoryPoint { x: 1.5, y: 3.0 },
            TrajectoryPoint { x: 0.0, y: 0.0 },
            TrajectoryPoint { x: -1.5, y: -3.0 },
        ]
    );
    assert_eq!(
        StabilizationConfig::new(0),
        Err(TrajectoryError::ZeroRadius)
    );
}

#[test]
fn stabilization_transform_encodes_centered_zoom_and_correction() {
    let transform = StabilizationTransform::new(
        TrajectoryPoint { x: 2.0, y: -3.0 },
        StabilizationCrop::Zoom(2.0),
    )
    .unwrap();
    let affine = transform.affine(Extent::new_2d(100, 80));
    assert_eq!(affine.x, [0.5, 0.0, 23.0]);
    assert_eq!(affine.y, [0.0, 0.5, 23.0]);
    assert_eq!(
        StabilizationTransform::new(TrajectoryPoint::default(), StabilizationCrop::Zoom(0.0)),
        Err(TrajectoryError::InvalidZoom)
    );
}

#[test]
fn deflicker_exposure_moves_measured_luminance_toward_target() {
    let config = Deflicker::new(0.5, 1.0).unwrap();
    let exposure = config.exposure(0.25).unwrap();
    assert!((exposure.stops - 1.0).abs() < f32::EPSILON);
    assert_eq!(
        Deflicker::new(1.1, 1.0),
        Err(ColorEffectError::InvalidDeflicker)
    );
}

#[test]
fn rolling_shutter_reference_preserves_center_row_and_validates_model() {
    let config = RollingShutterCorrection::new(2.0, 0.0, 1.0).unwrap();
    let input = (0..12_u8)
        .flat_map(|value| [value, value, value, 255])
        .collect::<Vec<_>>();
    let output = rolling_shutter_rgba8(&input, 4, 3, config).unwrap();
    assert_eq!(&output[16..20], &input[16..20]);
    assert!(RollingShutterCorrection::new(0.0, 0.0, 2.0).is_err());
}

#[test]
fn blend_reference_matches_basic_modes_and_alpha_compositing() {
    let background = [64, 128, 192, 255];
    let foreground = [128, 64, 32, 255];
    assert_eq!(
        blend_rgba8(
            &background,
            &foreground,
            1,
            1,
            Blend::new(BlendMode::Multiply, 1.0).unwrap(),
        )
        .unwrap(),
        vec![32, 32, 24, 255]
    );
    assert_eq!(
        blend_rgba8(
            &background,
            &foreground,
            1,
            1,
            Blend::new(BlendMode::Screen, 0.0).unwrap(),
        )
        .unwrap(),
        background
    );

    let translucent = [255, 0, 0, 128];
    let result = blend_rgba8(
        &[0, 0, 255, 255],
        &translucent,
        1,
        1,
        Blend::new(BlendMode::Normal, 1.0).unwrap(),
    )
    .unwrap();
    assert_eq!(result[3], 255);
    assert!(result[0] > 120 && result[2] > 120);
}

#[test]
fn hsl_conversion_round_trips_primary_colors() {
    assert_eq!(super::blend::hsl_to_rgb((0.0, 1.0, 0.5)), [1.0, 0.0, 0.0]);
    assert_eq!(
        super::blend::hsl_to_rgb((1.0 / 3.0, 1.0, 0.5)),
        [0.0, 1.0, 0.0]
    );
    assert_eq!(
        super::blend::hsl_to_rgb((2.0 / 3.0, 1.0, 0.5)),
        [0.0, 0.0, 1.0]
    );
}

#[test]
fn dissolve_reference_is_deterministic_and_opacity_sensitive() {
    let background = (0..16).flat_map(|_| [0, 0, 0, 255]).collect::<Vec<_>>();
    let foreground = (0..16)
        .flat_map(|_| [255, 255, 255, 255])
        .collect::<Vec<_>>();
    let sparse = blend_rgba8(
        &background,
        &foreground,
        4,
        4,
        Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
    )
    .unwrap();
    let dense = blend_rgba8(
        &background,
        &foreground,
        4,
        4,
        Blend::new(BlendMode::Dissolve, 0.75).unwrap(),
    )
    .unwrap();
    assert_eq!(
        sparse,
        blend_rgba8(
            &background,
            &foreground,
            4,
            4,
            Blend::new(BlendMode::Dissolve, 0.25).unwrap(),
        )
        .unwrap()
    );
    assert!(
        sparse
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] == 255)
            .count()
            <= dense
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] == 255)
                .count()
    );
}

#[test]
fn blend_rejects_invalid_opacity_and_builds_one_graph_pass() {
    assert_eq!(
        Blend::new(BlendMode::Screen, f32::NAN),
        Err(BlendError::InvalidOpacity)
    );
    let mut graph = RenderGraph::new();
    let background = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let output = Blend::new(BlendMode::Overlay, 0.75)
        .unwrap()
        .add_to_graph(&mut graph, background, foreground)
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.blend")),
        Some(BLEND_WGSL)
    );
}
