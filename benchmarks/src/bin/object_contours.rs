use std::time::Instant;

use motionforge::algorithms::{
    ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelBandAssembler,
    ObjectContourLabelPages, add_object_contour_edge_page_to_graph,
    add_object_contour_edges_to_graph,
};
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};
use motionforge::{
    Access, AlphaMode, BufferBinding, BufferDesc, BufferRange, BufferUsage, ColorMetadata,
    ColorSpace, FrameDesc, GraphSession, MixedComputePass, ShaderId, Timestamp,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("MOTIONFORGE_CONTOUR_BENCH_ROW_STREAM").is_some() {
        return benchmark_row_stream_mode();
    }
    let dimensions = if std::env::var_os("MOTIONFORGE_CONTOUR_BENCH_FULL_HD").is_some() {
        vec![(WIDTH, HEIGHT), (1920, 1080)]
    } else {
        vec![(WIDTH, HEIGHT)]
    };

    for (width, height) in dimensions {
        for (name, mask) in cases(width, height) {
            benchmark_case(&name, width, height, &mask)?;
            benchmark_paged_case(&name, width, height, &mask, "contour_paged")?;
        }
    }
    Ok(())
}

fn benchmark_row_stream_mode() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = if std::env::var_os("MOTIONFORGE_CONTOUR_BENCH_FULL_HD").is_some() {
        vec![(WIDTH, HEIGHT), (1920, 1080)]
    } else {
        vec![(WIDTH, HEIGHT)]
    };
    let selected_case = std::env::var("MOTIONFORGE_CONTOUR_BENCH_CASE").ok();
    let samples = env_usize("MOTIONFORGE_CONTOUR_BENCH_SAMPLES", 7)?.max(1);
    let warmups = env_usize("MOTIONFORGE_CONTOUR_BENCH_WARMUPS", 2)?;
    let mut ran_case = false;
    for (width, height) in dimensions {
        for (name, mask) in cases(width, height) {
            if selected_case
                .as_deref()
                .is_some_and(|selected| selected != name)
            {
                continue;
            }
            ran_case = true;
            benchmark_paged_case(
                &name,
                width,
                height,
                &mask,
                "contour_paged_sequential_baseline_non_interleaved",
            )?;
            benchmark_row_stream_case(&name, width, height, &mask, warmups, samples)?;
        }
    }
    if !ran_case {
        return Err("MOTIONFORGE_CONTOUR_BENCH_CASE did not match any fixture".into());
    }
    Ok(())
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn std::error::Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

#[derive(Clone, Copy, Default)]
struct RowStreamTiming {
    wall: std::time::Duration,
    label_submit: std::time::Duration,
    label_poll_readback: std::time::Duration,
    assembly: std::time::Duration,
    edge_submit: std::time::Duration,
    edge_readback: std::time::Duration,
    stitch: std::time::Duration,
}

struct RowStreamCounts {
    label_pages: u64,
    label_graph_submissions: u64,
    label_readback_submissions: u64,
    edge_pages: u64,
    edge_graph_submissions: u64,
    edge_readback_submissions: u64,
    label_readback_bytes: u64,
    edge_readback_bytes: u64,
    edge_records: usize,
    rings: usize,
    vertices: usize,
}

fn benchmark_row_stream_case(
    name: &str,
    width: u32,
    height: u32,
    mask: &[bool],
    warmups: usize,
    sample_count: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    const CORE_ROWS: u32 = 120;
    if !height.is_multiple_of(CORE_ROWS) {
        return Err(format!("{height} rows must be divisible by {CORE_ROWS}").into());
    }
    let pixels = mask
        .iter()
        .flat_map(|&foreground| {
            let value = if foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let label_row_bytes = u64::from(width) * 4;
    let label_page_bytes = label_row_bytes * u64::from(CORE_ROWS);
    let assembler_host_budget = label_page_bytes
        .checked_add(label_row_bytes * u64::from(CORE_ROWS + 1))
        .and_then(|bytes| {
            u64::from(width + 2)
                .checked_mul(u64::from(CORE_ROWS + 2))
                .and_then(|pixels| pixels.checked_mul(4))
                .and_then(|page_bytes| bytes.checked_add(page_bytes))
        })
        .ok_or("row-stream host budget estimate overflowed")?;

    let graph_build_start = Instant::now();
    let label_descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut label_graph = RenderGraph::new();
    let label_input = label_graph.import_texture(label_descriptor)?;
    label_graph.add_upload(label_input, pixels.clone())?;
    let label_output = label_graph.create_buffer(BufferDesc::new(
        u64::from(width) * u64::from(height) * 4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let label_shader = ShaderId::new(format!("benchmark.object_contour.labels.{width}x{height}"));
    label_graph.register_wgsl(
        label_shader.clone(),
        format!(
            r#"
                @group(0) @binding(0) var source: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> labels: array<u32>;
                const WIDTH: u32 = {width}u;
                const HEIGHT: u32 = {height}u;

                @compute @workgroup_size(16, 16, 1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                    if (id.x >= WIDTH || id.y >= HEIGHT) {{ return; }}
                    let pixel = textureLoad(source, vec2<i32>(id.xy), 0);
                    labels[id.y * WIDTH + id.x] = select(0u, 2u, pixel.r > 0.5);
                }}
            "#
        ),
    )?;
    label_graph.add_mixed_compute_pass(MixedComputePass {
        label: "benchmark foreground labels".into(),
        shader: label_shader,
        reads: vec![label_input],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(1, label_output, Access::Write)],
        buffer_reads: vec![],
        buffer_writes: vec![label_output],
        workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
        parameters: vec![],
    })?;
    let mut label_session = GraphSession::new_buffer_output_stream(
        label_graph,
        label_input,
        label_output,
        BufferRange::new(0, label_row_bytes * u64::from(height)),
        label_page_bytes,
        1,
    )?;

    let page_texture = TextureDesc::rgba8_2d(
        width + 2,
        CORE_ROWS + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut edge_graph = RenderGraph::new();
    let edge_input = edge_graph.import_texture(page_texture)?;
    edge_graph.add_upload(
        edge_input,
        vec![
            0;
            page_texture
                .byte_size()
                .ok_or("page texture size overflow")?
        ],
    )?;
    let edge_output =
        add_object_contour_edge_page_to_graph(&mut edge_graph, edge_input, 16 * 1024 * 1024)?;
    let mut edge_session = GraphSession::new_buffer_output(
        edge_graph,
        edge_input,
        edge_output.buffer,
        BufferRange::new(0, edge_output.byte_len),
        1,
    )?;
    let graph_build = graph_build_start.elapsed();

    let edge_capacity = u64::from(width) * u64::from(height) * 4;
    let page_grid_count = u64::from(height / CORE_ROWS);
    let stitch_scratch_budget = edge_capacity
        .checked_mul(std::mem::size_of::<motionforge::algorithms::ContourEdgeRecord>() as u64)
        .and_then(|bytes| bytes.checked_add(edge_capacity.div_ceil(8)))
        .and_then(|bytes| bytes.checked_add(page_grid_count.div_ceil(8)))
        .ok_or("row-stream stitcher scratch estimate overflowed")?;
    let stitch_result_budget = 64 * 1024 * 1024;
    let mut timings = Vec::with_capacity(sample_count);
    let mut latest_counts = None;
    for sample in 0..(warmups + sample_count) {
        let label_frame = label_descriptor_frame(label_descriptor, sample as u64);
        let edge_frame = label_descriptor_frame(page_texture, sample as u64);
        let (timing, counts) = run_row_stream_sample(
            width,
            height,
            mask,
            &pixels,
            label_page_bytes,
            assembler_host_budget,
            edge_output,
            &mut label_session,
            &mut edge_session,
            &label_frame,
            &edge_frame,
            stitch_scratch_budget,
            stitch_result_budget,
        )?;
        if sample >= warmups {
            timings.push(timing);
            latest_counts = Some(counts);
        }
    }
    let counts = latest_counts.ok_or("row-stream benchmark recorded no measured sample")?;
    println!(
        "contour_row_stream case={name} width={width} height={height} core_rows={CORE_ROWS} bands={} samples={sample_count} warmups={warmups} graph_build_us={} full_wall_median_us={} full_wall_p95_us={} label_submit_median_us={} label_poll_readback_median_us={} label_poll_readback_p95_us={} assembly_median_us={} assembly_p95_us={} edge_submit_median_us={} edge_submit_p95_us={} edge_readback_median_us={} edge_readback_p95_us={} stitch_median_us={} stitch_p95_us={} label_graph_submissions={} label_readback_submissions={} edge_graph_submissions={} edge_readback_submissions={} label_pages={} edge_pages={} label_readback_bytes={} edge_readback_bytes={} page_gpu_resident_bytes={} assembler_host_payload_budget_bytes={assembler_host_budget} stitch_scratch_budget_bytes={stitch_scratch_budget} stitch_result_budget_bytes={stitch_result_budget} records={} rings={} vertices={}",
        page_grid_count,
        graph_build.as_micros(),
        duration_median(&timings, |timing| timing.wall).as_micros(),
        duration_p95(&timings, |timing| timing.wall).as_micros(),
        duration_median(&timings, |timing| timing.label_submit).as_micros(),
        duration_median(&timings, |timing| timing.label_poll_readback).as_micros(),
        duration_p95(&timings, |timing| timing.label_poll_readback).as_micros(),
        duration_median(&timings, |timing| timing.assembly).as_micros(),
        duration_p95(&timings, |timing| timing.assembly).as_micros(),
        duration_median(&timings, |timing| timing.edge_submit).as_micros(),
        duration_p95(&timings, |timing| timing.edge_submit).as_micros(),
        duration_median(&timings, |timing| timing.edge_readback).as_micros(),
        duration_p95(&timings, |timing| timing.edge_readback).as_micros(),
        duration_median(&timings, |timing| timing.stitch).as_micros(),
        duration_p95(&timings, |timing| timing.stitch).as_micros(),
        counts.label_graph_submissions,
        counts.label_readback_submissions,
        counts.edge_graph_submissions,
        counts.edge_readback_submissions,
        counts.label_pages,
        counts.edge_pages,
        counts.label_readback_bytes,
        counts.edge_readback_bytes,
        edge_output.estimated_resident_bytes,
        counts.edge_records,
        counts.rings,
        counts.vertices,
    );
    Ok(())
}

fn label_descriptor_frame(descriptor: TextureDesc, index: u64) -> FrameDesc {
    FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64),
        index,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_row_stream_sample(
    width: u32,
    height: u32,
    mask: &[bool],
    pixels: &[u8],
    label_page_bytes: u64,
    assembler_host_budget: u64,
    edge_output: motionforge::algorithms::GpuObjectContourEdgePage,
    label_session: &mut GraphSession,
    edge_session: &mut GraphSession,
    label_frame: &FrameDesc,
    edge_frame: &FrameDesc,
    stitch_scratch_budget: u64,
    stitch_result_budget: u64,
) -> Result<(RowStreamTiming, RowStreamCounts), Box<dyn std::error::Error>> {
    const CORE_ROWS: u32 = 120;
    let wall_start = Instant::now();
    let label_submit_start = Instant::now();
    label_session.submit_buffer(*label_frame, pixels.to_vec())?;
    let label_submit = label_submit_start.elapsed();
    let mut assembler = ObjectContourLabelBandAssembler::new(
        width,
        height,
        CORE_ROWS,
        label_page_bytes,
        assembler_host_budget,
    )?;
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        CORE_ROWS,
        ContourStitchBudget {
            scratch_bytes: stitch_scratch_budget,
            result_bytes: stitch_result_budget,
        },
    )?;
    let mut timing = RowStreamTiming {
        label_submit,
        ..RowStreamTiming::default()
    };
    let mut counts = RowStreamCounts {
        label_pages: 0,
        label_graph_submissions: 0,
        label_readback_submissions: 0,
        edge_pages: 0,
        edge_graph_submissions: 0,
        edge_readback_submissions: 0,
        label_readback_bytes: 0,
        edge_readback_bytes: 0,
        edge_records: 0,
        rings: 0,
        vertices: 0,
    };

    loop {
        let poll_start = Instant::now();
        let event = loop {
            if let Some(event) = label_session.poll_buffer_page()? {
                break event;
            }
            std::thread::yield_now();
        };
        timing.label_poll_readback += poll_start.elapsed();
        match event {
            motionforge::BufferOutputStreamEvent::Page(page) => {
                if page.descriptor != *label_frame {
                    return Err("label stream returned a mismatched frame descriptor".into());
                }
                let byte_offset = page.range.offset;
                let byte_length = page.range.size;
                let assembly_start = Instant::now();
                for (pixel_offset, label_bytes) in page.bytes.as_chunks::<4>().0.iter().enumerate()
                {
                    let global_pixel = (byte_offset / 4) as usize + pixel_offset;
                    let expected_label = if mask[global_pixel] { 2_u32 } else { 0 };
                    let actual_label = u32::from_ne_bytes(*label_bytes);
                    if actual_label != expected_label {
                        return Err(format!(
                            "streamed label differs at pixel {global_pixel}: {actual_label} != {expected_label}"
                        )
                        .into());
                    }
                }
                assembler.push_range(byte_offset, page.bytes)?;
                counts.label_pages += 1;
                counts.label_readback_bytes += byte_length;
                timing.assembly += assembly_start.elapsed();
                emit_ready_bands(
                    width,
                    height,
                    &mut assembler,
                    edge_output,
                    edge_session,
                    *edge_frame,
                    &mut stitcher,
                    &mut timing,
                    &mut counts,
                )?;
            }
            motionforge::BufferOutputStreamEvent::Complete {
                descriptor,
                total_bytes,
                page_count,
                graph_submissions,
                continuation_submissions,
                readback_submissions,
                ..
            } => {
                if descriptor != *label_frame
                    || total_bytes != u64::from(width) * u64::from(height) * 4
                    || page_count != counts.label_pages
                    || continuation_submissions != 0
                {
                    return Err("unexpected label-stream completion metadata".into());
                }
                counts.label_graph_submissions = graph_submissions;
                counts.label_readback_submissions = readback_submissions;
                let assembly_start = Instant::now();
                assembler.finish()?;
                timing.assembly += assembly_start.elapsed();
                emit_ready_bands(
                    width,
                    height,
                    &mut assembler,
                    edge_output,
                    edge_session,
                    *edge_frame,
                    &mut stitcher,
                    &mut timing,
                    &mut counts,
                )?;
                break;
            }
            motionforge::BufferOutputStreamEvent::Cancelled { .. } => {
                return Err("unexpected cancellation in benchmark label stream".into());
            }
        }
    }
    if counts.label_pages != u64::from(height / CORE_ROWS)
        || counts.label_graph_submissions != 1
        || counts.label_readback_submissions != counts.label_pages
    {
        return Err("label stream page/submission counts do not match the configured grid".into());
    }
    let stitch_start = Instant::now();
    let rings = stitcher.finish()?;
    timing.stitch += stitch_start.elapsed();
    let expected_label_bytes = u64::from(width) * u64::from(height) * 4;
    let expected_edge_bytes = u64::from(width) * u64::from(height) * 8;
    let expected_bands = u64::from(height / CORE_ROWS);
    if counts.label_readback_bytes != expected_label_bytes
        || counts.edge_readback_bytes != expected_edge_bytes
        || counts.edge_pages != expected_bands
        || counts.edge_graph_submissions != expected_bands
        || counts.edge_readback_submissions != expected_bands
    {
        return Err("row-band page, submission, or byte counts are incomplete".into());
    }
    counts.rings = rings.len();
    counts.vertices = rings.iter().map(|ring| ring.vertices.len()).sum();
    std::hint::black_box(counts.vertices);
    timing.wall = wall_start.elapsed();
    Ok((timing, counts))
}

#[allow(clippy::too_many_arguments)]
fn emit_ready_bands(
    width: u32,
    height: u32,
    assembler: &mut ObjectContourLabelBandAssembler,
    edge_output: motionforge::algorithms::GpuObjectContourEdgePage,
    edge_session: &mut GraphSession,
    frame: FrameDesc,
    stitcher: &mut ContourEdgeStitcher,
    timing: &mut RowStreamTiming,
    counts: &mut RowStreamCounts,
) -> Result<(), Box<dyn std::error::Error>> {
    loop {
        let assembly_start = Instant::now();
        let next_page = assembler.next_page();
        timing.assembly += assembly_start.elapsed();
        let Some(page) = next_page else {
            break;
        };
        let page = page?;
        if page.texture_extent[1] != 122 {
            return Err("row-stream contour band has an unexpected padded height".into());
        }
        let edge_submit_start = Instant::now();
        edge_session.submit_buffer(frame, page.pixels)?;
        timing.edge_submit += edge_submit_start.elapsed();
        let edge_readback_start = Instant::now();
        let words = readback_words(edge_session)?;
        timing.edge_readback += edge_readback_start.elapsed();
        let records =
            edge_output.decode(&words, [width, height], page.origin, page.valid_extent)?;
        counts.edge_records += records.len();
        counts.edge_readback_bytes += edge_output.byte_len;
        counts.edge_pages += 1;
        counts.edge_graph_submissions += 1;
        counts.edge_readback_submissions += 1;
        let stitch_start = Instant::now();
        stitcher.push_page(page.origin, page.valid_extent, &records)?;
        timing.stitch += stitch_start.elapsed();
    }
    Ok(())
}

fn duration_median(
    timings: &[RowStreamTiming],
    select: impl Fn(&RowStreamTiming) -> std::time::Duration,
) -> std::time::Duration {
    duration_percentile(timings, 50, select)
}

fn duration_p95(
    timings: &[RowStreamTiming],
    select: impl Fn(&RowStreamTiming) -> std::time::Duration,
) -> std::time::Duration {
    duration_percentile(timings, 95, select)
}

fn duration_percentile(
    timings: &[RowStreamTiming],
    percentile: usize,
    select: impl Fn(&RowStreamTiming) -> std::time::Duration,
) -> std::time::Duration {
    let mut values = timings.iter().map(select).collect::<Vec<_>>();
    values.sort_unstable();
    values[(values.len() * percentile).div_ceil(100).saturating_sub(1)]
}

fn benchmark_paged_case(
    name: &str,
    width: u32,
    height: u32,
    mask: &[bool],
    output_prefix: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let (page_width, page_height) = (256_u32, 256_u32);
    let labels = mask
        .iter()
        .map(|&foreground| if foreground { 2 } else { 0 })
        .collect::<Vec<_>>();
    let page_texture = TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let graph_build_start = Instant::now();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(page_texture)?;
    graph.add_upload(
        input,
        vec![
            0;
            page_texture
                .byte_size()
                .ok_or("page texture size overflow")?
        ],
    )?;
    let page_output = add_object_contour_edge_page_to_graph(&mut graph, input, 16 * 1024 * 1024)?;
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        page_output.buffer,
        BufferRange::new(0, page_output.byte_len),
        1,
    )?;
    let graph_build = graph_build_start.elapsed();
    let frame = FrameDesc {
        image: page_texture,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let edge_capacity = u64::from(width) * u64::from(height) * 4;
    let scratch_budget = edge_capacity
        .checked_mul(std::mem::size_of::<motionforge::algorithms::ContourEdgeRecord>() as u64)
        .and_then(|bytes| bytes.checked_add(edge_capacity.div_ceil(8)))
        .and_then(|bytes| {
            let pages =
                u64::from(width.div_ceil(page_width)) * u64::from(height.div_ceil(page_height));
            bytes.checked_add(pages.div_ceil(8))
        })
        .ok_or("paged contour scratch estimate overflowed")?;
    let page_count =
        u64::from(width.div_ceil(page_width)) * u64::from(height.div_ceil(page_height));
    let mut samples = Vec::with_capacity(7);
    let mut total_edges = 0_usize;
    for sample in 0..9 {
        let start = Instant::now();
        let mut page_iter = ObjectContourLabelPages::new(
            width,
            height,
            page_width,
            page_height,
            &labels,
            u64::try_from(
                page_texture
                    .byte_size()
                    .ok_or("page texture size overflow")?,
            )?,
        )?;
        let mut stitcher = ContourEdgeStitcher::new(
            width,
            height,
            page_width,
            page_height,
            ContourStitchBudget {
                scratch_bytes: scratch_budget,
                result_bytes: 64 * 1024 * 1024,
            },
        )?;
        let mut edge_count = 0_usize;
        for page in &mut page_iter {
            let page = page?;
            session.submit_buffer(frame, page.pixels)?;
            let words = readback_words(&mut session)?;
            let records =
                page_output.decode(&words, [width, height], page.origin, page.valid_extent)?;
            edge_count += records.len();
            stitcher.push_page(page.origin, page.valid_extent, &records)?;
        }
        let rings = stitcher.finish()?;
        std::hint::black_box(rings.iter().map(|ring| ring.vertices.len()).sum::<usize>());
        if sample >= 2 {
            total_edges = edge_count;
            samples.push(start.elapsed());
        }
    }
    samples.sort_unstable();
    println!(
        "{output_prefix} case={name} width={width} height={height} pages={page_count} submissions={page_count} graph_build_us={} median_us={} p95_us={} edges={total_edges} page_estimated_gpu_bytes={} total_readback_bytes={} host_edge_budget_bytes={scratch_budget}",
        graph_build.as_micros(),
        samples[samples.len() / 2].as_micros(),
        samples[(samples.len() * 95).div_ceil(100) - 1].as_micros(),
        page_output.estimated_resident_bytes,
        page_output.byte_len * page_count,
    );
    Ok(())
}

fn cases(width: u32, height: u32) -> Vec<(String, Vec<bool>)> {
    let count = (width * height) as usize;
    let mut cases = Vec::new();

    let mut rectangle = vec![false; count];
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            rectangle[(y * width + x) as usize] = true;
        }
    }
    cases.push(("solid_rectangle".into(), rectangle));

    let mut ring = vec![false; count];
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            if x < width / 4 + 8
                || x >= width * 3 / 4 - 8
                || y < height / 4 + 8
                || y >= height * 3 / 4 - 8
            {
                ring[(y * width + x) as usize] = true;
            }
        }
    }
    cases.push(("rectangle_with_hole".into(), ring));

    let checkerboard = (0..count)
        .map(|index| ((index as u32 % width) + (index as u32 / width)).is_multiple_of(2))
        .collect();
    cases.push(("checkerboard".into(), checkerboard));

    let mut islands = vec![false; count];
    for y in (8..height).step_by(24) {
        for x in (8..width).step_by(24) {
            for dy in 0..8.min(height - y) {
                for dx in 0..8.min(width - x) {
                    islands[((y + dy) * width + x + dx) as usize] = true;
                }
            }
        }
    }
    cases.push(("many_islands".into(), islands));

    let mut snake = vec![false; count];
    let mut y = 4_u32;
    let mut right = true;
    while y + 2 < height {
        let (start, end) = if right {
            (4, width - 4)
        } else {
            (width - 4, 4)
        };
        for x in start.min(end)..=start.max(end) {
            snake[(y * width + x) as usize] = true;
        }
        if y + 2 < height {
            let x = if right { width - 4 } else { 4 };
            snake[(y * width + x) as usize] = true;
            snake[((y + 1) * width + x) as usize] = true;
            snake[((y + 2) * width + x) as usize] = true;
        }
        y += 3;
        right = !right;
    }
    cases.push(("thin_snake".into(), snake));

    let sparse = (0..count)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let dx = x as i64 - (width / 2) as i64;
            let dy = y as i64 - (height / 2) as i64;
            dx * dx + dy * dy <= 80_i64 * 80
        })
        .collect();
    cases.push(("single_disk".into(), sparse));
    cases
}

fn benchmark_case(
    name: &str,
    width: u32,
    height: u32,
    mask: &[bool],
) -> Result<(), Box<dyn std::error::Error>> {
    let pixels = mask
        .iter()
        .flat_map(|&foreground| {
            let value = if foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(input, pixels.clone())?;
    let output = add_object_contour_edges_to_graph(&mut graph, input)?;
    let edge_count = u64::from(width) * u64::from(height) * 4;
    let jump_rounds = (u32::BITS - (edge_count as u32 - 1).leading_zeros()).max(1);
    let declared_passes = 8 + usize::try_from(jump_rounds).unwrap_or(usize::MAX) * 2;
    let fixed_readback_bytes = output.byte_len;
    let estimated_storage_bytes = edge_count * 36;
    let graph_build_start = Instant::now();
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    )?;
    let graph_build = graph_build_start.elapsed();

    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let cold_start = Instant::now();
    session.submit_buffer(frame, pixels.clone())?;
    let cold_words = readback_words(&mut session)?;
    let cold_time = cold_start.elapsed();
    output.decode(&cold_words, None)?;

    let mut warm_times = Vec::with_capacity(5);
    let mut rings = Vec::new();
    let mut latest_words = Vec::new();
    for _ in 0..5 {
        let gpu_start = Instant::now();
        session.submit_buffer(frame, pixels.clone())?;
        let words = readback_words(&mut session)?;
        warm_times.push(gpu_start.elapsed());
        rings = output.decode(&words, None)?;
        latest_words = words;
    }
    warm_times.sort_unstable();
    let gpu_readback_time = warm_times[warm_times.len() / 2];
    for _ in 0..3 {
        std::hint::black_box(output.decode(std::hint::black_box(&latest_words), None)?);
    }
    let mut decode_times = Vec::with_capacity(31);
    for _ in 0..31 {
        let decode_start = Instant::now();
        let decoded = output.decode(std::hint::black_box(&latest_words), None)?;
        decode_times.push(decode_start.elapsed());
        std::hint::black_box(decoded);
    }
    decode_times.sort_unstable();
    let decode_median = decode_times[decode_times.len() / 2];
    let decode_p95 = decode_times[(decode_times.len() * 95).div_ceil(100) - 1];
    let returned_vertices = rings.iter().map(|ring| ring.vertices.len()).sum::<usize>();
    println!(
        "contour_baseline case={name} width={width} height={height} graph_build_us={} gpu_cold_us={} gpu_steady_median_us={} decode_median_us={} decode_p95_us={} graph_passes={declared_passes} returned_vertices={returned_vertices} rings={} readback_bytes={fixed_readback_bytes} estimated_storage_bytes={estimated_storage_bytes}",
        graph_build.as_micros(),
        cold_time.as_micros(),
        gpu_readback_time.as_micros(),
        decode_median.as_micros(),
        decode_p95.as_micros(),
        rings.len(),
    );
    Ok(())
}

fn readback_words(session: &mut GraphSession) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    loop {
        if let Some((_, readback)) = session.poll_buffer_completed()? {
            return Ok(readback.into_u32s()?);
        }
        std::thread::yield_now();
    }
}
