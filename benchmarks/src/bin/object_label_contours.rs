use std::time::{Duration, Instant};

use motionforge::algorithms::{
    ContourEdgeIdentity, ContourEdgeRecord, ContourEdgeStitcher, ContourStitchBudget,
    GpuObjectContourEdges, StitchedContourRing,
    add_object_label_contour_edges_from_labels_to_graph,
};
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};
use motionforge::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, FrameDesc,
    GraphOutputValue, GraphOutputs, GraphSession, OutputBinding, OutputResource, Timestamp,
};

const DEFAULT_WIDTH: u32 = 640;
const DEFAULT_HEIGHT: u32 = 360;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let width = env_u32("MOTIONFORGE_LABEL_CONTOUR_WIDTH", DEFAULT_WIDTH)?;
    let height = env_u32("MOTIONFORGE_LABEL_CONTOUR_HEIGHT", DEFAULT_HEIGHT)?;
    let warmups = env_usize("MOTIONFORGE_LABEL_CONTOUR_WARMUPS", 5)?;
    let samples = env_usize("MOTIONFORGE_LABEL_CONTOUR_SAMPLES", 31)?.max(1);
    let selected = std::env::var("MOTIONFORGE_LABEL_CONTOUR_CASE").ok();
    let cases = label_cases(width, height)?;
    let mut ran_case = false;
    let adapter = motionforge::wgpu::WgpuBackend::new()?.adapter().get_info();

    println!(
        "multi_label_contours build_profile={} platform={}-{} backend={} adapter_probe_name={:?} adapter_probe_vendor={} adapter_probe_type={:?} adapter_probe_driver={:?} extent={}x{} warmups={} samples={} timing=gpu-submit-readback-decode oracle=cpu-edge-enumeration-plus-contour-stitcher",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::var("WGPU_BACKEND").unwrap_or_else(|_| "default".into()),
        adapter.name,
        adapter.vendor,
        adapter.device_type,
        adapter.driver,
        width,
        height,
        warmups,
        samples,
    );

    for (name, labels) in cases {
        if selected.as_deref().is_some_and(|case| case != name) {
            continue;
        }
        ran_case = true;
        benchmark_case(&name, width, height, labels, warmups, samples)?;
    }
    if !ran_case {
        return Err("MOTIONFORGE_LABEL_CONTOUR_CASE did not match a fixture".into());
    }
    Ok(())
}

fn env_u32(name: &str, default: u32) -> Result<u32, Box<dyn std::error::Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn std::error::Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn label_cases(width: u32, height: u32) -> Result<Vec<(String, Vec<u32>)>, &'static str> {
    let pixel_count = width
        .checked_mul(height)
        .filter(|count| *count > 0)
        .ok_or("fixture extent must be nonzero and fit u32 pixels")?;
    let mut cases = Vec::new();

    let mut adjacent = vec![1; pixel_count as usize];
    let split_x = width / 2;
    for y in 0..height {
        for x in 0..width {
            adjacent[(y * width + x) as usize] = if x < split_x { 2 } else { 3 };
        }
    }
    cases.push(("adjacent_labels".into(), adjacent));

    let mut islands = vec![1; pixel_count as usize];
    let mut next_label = 2_u32;
    for y in (4..height).step_by(20) {
        for x in (4..width).step_by(20) {
            let end_x = (x + 8).min(width);
            let end_y = (y + 8).min(height);
            for island_y in y..end_y {
                for island_x in x..end_x {
                    islands[(island_y * width + island_x) as usize] = next_label;
                }
            }
            next_label = next_label
                .checked_add(1)
                .ok_or("fixture label count exceeded u32")?;
        }
    }
    cases.push(("many_small_components".into(), islands));

    let mut hole = vec![1; pixel_count as usize];
    let margin_x = (width / 4).max(1);
    let margin_y = (height / 4).max(1);
    for y in margin_y..height - margin_y {
        for x in margin_x..width - margin_x {
            if x < margin_x + 8
                || x + 8 >= width - margin_x
                || y < margin_y + 8
                || y + 8 >= height - margin_y
            {
                hole[(y * width + x) as usize] = 7;
            }
        }
    }
    cases.push(("label_with_hole".into(), hole));

    let mut partial = vec![1; pixel_count as usize];
    for y in 0..height {
        for x in 0..width {
            let tile_x = x / 16;
            let tile_y = y / 16;
            if (tile_x + tile_y).is_multiple_of(2) {
                let label = 2 + tile_y * width.div_ceil(16) + tile_x;
                partial[(y * width + x) as usize] = label;
            }
        }
    }
    cases.push(("partial_workgroup_extent".into(), partial));

    Ok(cases)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RingSummary {
    cycle_id: u32,
    label: u32,
    vertices: Vec<(u32, u32)>,
    signed_area2: i32,
}

fn summarize_gpu(rings: &[motionforge::algorithms::GpuContourRing]) -> Vec<RingSummary> {
    let mut summaries = rings
        .iter()
        .map(|ring| RingSummary {
            cycle_id: ring.cycle_id,
            label: ring.label.expect("label contour has an object label"),
            vertices: ring
                .vertices
                .iter()
                .map(|point| (point.x, point.y))
                .collect(),
            signed_area2: ring.signed_area2,
        })
        .collect::<Vec<_>>();
    summaries.sort_unstable_by_key(|ring| (ring.cycle_id, ring.label));
    summaries
}

fn reference_rings(
    width: u32,
    height: u32,
    labels: &[u32],
) -> Result<(Vec<RingSummary>, usize), Box<dyn std::error::Error>> {
    let mut edges = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let label = labels[(y * width + x) as usize];
            if label <= 1 || label == u32::MAX {
                continue;
            }
            for (direction, dx, dy) in [(0, 0_i64, -1_i64), (1, 1, 0), (2, 0, 1), (3, -1, 0)] {
                let neighbor_x = i64::from(x) + dx;
                let neighbor_y = i64::from(y) + dy;
                let neighbor = if neighbor_x < 0
                    || neighbor_y < 0
                    || neighbor_x >= i64::from(width)
                    || neighbor_y >= i64::from(height)
                {
                    1
                } else {
                    labels[(neighbor_y as u32 * width + neighbor_x as u32) as usize]
                };
                if neighbor != label {
                    edges.push(ContourEdgeRecord {
                        edge: ContourEdgeIdentity { x, y, direction },
                        label: Some(label),
                    });
                }
            }
        }
    }

    let edge_count = edges.len();
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        height,
        ContourStitchBudget {
            scratch_bytes: u64::MAX,
            result_bytes: u64::MAX,
        },
    )?;
    stitcher.push_page([0, 0], [width, height], &edges)?;
    let mut rings = stitcher
        .finish()?
        .into_iter()
        .map(|ring| summarize_cpu(ring, width))
        .collect::<Result<Vec<_>, _>>()?;
    rings.sort_unstable_by_key(|ring| (ring.cycle_id, ring.label));
    Ok((rings, edge_count))
}

fn summarize_cpu(ring: StitchedContourRing, width: u32) -> Result<RingSummary, &'static str> {
    let pixel = ring
        .cycle_id
        .y
        .checked_mul(width)
        .and_then(|row| row.checked_add(ring.cycle_id.x))
        .ok_or("cycle identity overflow")?;
    let cycle_id = pixel
        .checked_mul(4)
        .and_then(|slot| slot.checked_add(u32::from(ring.cycle_id.direction)))
        .ok_or("cycle identity overflow")?;
    let label = ring.label.ok_or("CPU label contour lost its label")?;
    Ok(RingSummary {
        cycle_id,
        label,
        vertices: ring
            .vertices
            .iter()
            .map(|point| (point.x, point.y))
            .collect(),
        signed_area2: i32::try_from(ring.signed_area2).map_err(|_| "ring area exceeds i32")?,
    })
}

fn benchmark_case(
    name: &str,
    width: u32,
    height: u32,
    labels: Vec<u32>,
    warmups: usize,
    samples: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let (expected, active_edges) = reference_rings(width, height, &labels)?;
    if expected.is_empty() {
        return Err(format!("fixture {name} generated no object contours").into());
    }

    let mut labels_with_status = labels;
    labels_with_status.push(0);
    let label_bytes = labels_with_status
        .iter()
        .flat_map(|label| label.to_ne_bytes())
        .collect::<Vec<_>>();
    let label_buffer_bytes = u64::try_from(label_bytes.len())?;
    let anchor_desc = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let edge_count = u64::from(width) * u64::from(height) * 4;

    let mut graph = RenderGraph::new();
    let session_anchor = graph.import_texture(anchor_desc)?;
    graph.add_upload(session_anchor, [0, 0, 0, 255].to_vec())?;
    let session_labels = graph.create_buffer(BufferDesc::new(
        label_buffer_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
    ))?;
    graph.add_buffer_upload(
        session_labels,
        labels_with_status
            .iter()
            .flat_map(|label| label.to_ne_bytes())
            .collect(),
    )?;
    let output = add_object_label_contour_edges_from_labels_to_graph(
        &mut graph,
        width,
        height,
        session_labels,
    )?;
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("edges", OutputResource::Buffer(output.buffer))
            .with_buffer_range(BufferRange::new(0, output.byte_len)),
        OutputBinding::new("anchor", OutputResource::Texture(session_anchor)),
    ])?;
    let mut session = GraphSession::new_outputs(graph, session_anchor, outputs, 1)?;
    let frame = FrameDesc {
        image: anchor_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let anchor_bytes = [0, 0, 0, 255];

    for _ in 0..warmups {
        let (_, actual) = run_once(
            &mut session,
            frame,
            &anchor_bytes,
            output,
            &labels_with_status,
        )?;
        ensure_exact_rings(name, &actual, &expected)?;
    }

    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (elapsed, actual) = run_once(
            &mut session,
            frame,
            &anchor_bytes,
            output,
            &labels_with_status,
        )?;
        ensure_exact_rings(name, &actual, &expected)?;
        timings.push(elapsed);
    }
    timings.sort_unstable();
    let median = percentile(&timings, 50);
    let p95 = percentile(&timings, 95);
    let labels_count = labels_with_status
        .iter()
        .copied()
        .filter(|label| *label > 1 && *label != u32::MAX)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    println!(
        "case={name} exact_cpu_rings=true width={width} height={height} labels={labels_count} rings={} vertices={} active_edges={active_edges} possible_edges={edge_count} label_buffer_bytes={label_buffer_bytes} edge_readback_bytes={} warmups={warmups} samples={samples} performance_gate={} median_us={} p95_us={} raw_us={:?}",
        expected.len(),
        expected
            .iter()
            .map(|ring| ring.vertices.len())
            .sum::<usize>(),
        output.byte_len,
        performance_gate(warmups, samples),
        median.as_micros(),
        p95.as_micros(),
        timings.iter().map(Duration::as_micros).collect::<Vec<_>>(),
    );
    Ok(())
}

fn run_once(
    session: &mut GraphSession,
    frame: FrameDesc,
    anchor: &[u8; 4],
    output: GpuObjectContourEdges,
    labels: &[u32],
) -> Result<(Duration, Vec<RingSummary>), Box<dyn std::error::Error>> {
    let start = Instant::now();
    session.submit_outputs(frame, anchor.to_vec())?;
    let words = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            let Some(GraphOutputValue::Buffer(readback)) =
                batch.outputs.into_iter().next().map(|output| output.value)
            else {
                return Err("contour graph returned a non-buffer output".into());
            };
            break readback.into_u32s()?;
        }
        std::thread::yield_now();
    };
    let rings = output.decode(&words, Some(labels))?;
    Ok((start.elapsed(), summarize_gpu(&rings)))
}

fn ensure_exact_rings(
    name: &str,
    actual: &[RingSummary],
    expected: &[RingSummary],
) -> Result<(), Box<dyn std::error::Error>> {
    if actual != expected {
        return Err(format!(
            "fixture {name} differs from independent CPU contours: GPU rings/vertices={}, CPU rings/vertices={}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    Ok(())
}

fn percentile(samples: &[Duration], percentile: usize) -> Duration {
    samples[(samples.len() * percentile).div_ceil(100).saturating_sub(1)]
}

fn performance_gate(warmups: usize, samples: usize) -> bool {
    !cfg!(debug_assertions) && warmups >= 5 && samples >= 31
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_label_fixture_matrix_has_distinct_object_topologies() {
        let cases = label_cases(641, 359).unwrap();
        assert_eq!(
            cases
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            [
                "adjacent_labels",
                "many_small_components",
                "label_with_hole",
                "partial_workgroup_extent",
            ]
        );
        assert!(cases.iter().all(|(_, labels)| labels.len() == 641 * 359));
        let adjacent = reference_rings(641, 359, &cases[0].1).unwrap().0;
        assert_eq!(adjacent.len(), 2);
        let islands = reference_rings(641, 359, &cases[1].1).unwrap().0;
        assert!(islands.len() > 100);
        let holes = reference_rings(641, 359, &cases[2].1).unwrap().0;
        assert_eq!(holes.len(), 2);
        assert!(!641_u32.is_multiple_of(16));
        assert!(!359_u32.is_multiple_of(16));
    }

    #[test]
    fn performance_gate_requires_release_and_minimum_sample_counts() {
        assert_eq!(performance_gate(5, 31), !cfg!(debug_assertions));
        assert!(!performance_gate(4, 31));
        assert!(!performance_gate(5, 30));
    }
}
