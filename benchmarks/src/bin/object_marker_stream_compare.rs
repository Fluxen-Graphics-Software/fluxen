use std::{error::Error, time::Instant};

use motionforge::{
    AlphaMode, BufferOutputStreamEvent, BufferRange, ColorMetadata, ColorSpace, FrameDesc,
    GraphOutputValue, GraphSession, Timestamp,
    algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelBandAssembler,
        ObjectContourLabelPages, StitchedContourRing, add_object_contour_edge_page_to_graph,
    },
    graph::{
        GraphOutputs, ObjectMarkerConfig, ObjectMarkerNode, OutputBinding, OutputResource,
        RenderGraph,
    },
    prelude::{TextureDesc, TextureUsage},
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const CORE_ROWS: u32 = 64;
const WARMUPS: usize = 5;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }
    let samples = env_usize("MOTIONFORGE_OBJECT_MARKER_STREAM_SAMPLES", 31)?;
    let warmups = env_usize("MOTIONFORGE_OBJECT_MARKER_STREAM_WARMUPS", WARMUPS)?;
    if samples == 0 {
        return Err("MOTIONFORGE_OBJECT_MARKER_STREAM_SAMPLES must be positive".into());
    }
    let pixels = sparse_mask();
    let config = ObjectMarkerConfig {
        include_contours: false,
        ..ObjectMarkerConfig::default()
    };
    let label_bytes = u64::from(WIDTH) * u64::from(HEIGHT) * 4;
    let total_bytes = label_bytes + 4;
    let row_bytes = u64::from(WIDTH) * 4;
    let label_page_bytes = row_bytes * u64::from(CORE_ROWS);
    let expected_pages = total_bytes.div_ceil(label_page_bytes);

    let (mut whole_session, whole_output, descriptor) = build_whole_session(&pixels, config)?;
    let (mut stream_session, stream_output, stream_descriptor) =
        build_stream_session(&pixels, config, label_page_bytes)?;
    if descriptor != stream_descriptor {
        return Err("matched routes produced different frame descriptors".into());
    }
    let mut contour_runner = ContourRunner::new()?;

    println!(
        "ObjectMarkerNode matched readback benchmark extent={}x{} pattern=sparse_disks component_solver=Synchronous samples={samples} warmups={warmups} core_rows={CORE_ROWS} label_bytes={label_bytes} status_bytes=4; timing excludes parity verification, no speedup is implied",
        WIDTH, HEIGHT
    );
    let mut whole_times = Vec::with_capacity(samples);
    let mut stream_times = Vec::with_capacity(samples);
    let mut final_whole = None;
    let mut final_stream = None;
    for iteration in 0..warmups + samples {
        let stream_first = iteration.is_multiple_of(2);
        let (whole, stream) = if stream_first {
            let stream = run_stream(
                &mut stream_session,
                stream_output,
                stream_descriptor,
                &pixels,
                WIDTH,
                HEIGHT,
                label_bytes,
                total_bytes,
                label_page_bytes,
                expected_pages,
                false,
                &mut contour_runner,
            )?;
            let whole = run_whole(
                &mut whole_session,
                whole_output,
                descriptor,
                &pixels,
                WIDTH,
                HEIGHT,
                &mut contour_runner,
            )?;
            (whole, stream)
        } else {
            let whole = run_whole(
                &mut whole_session,
                whole_output,
                descriptor,
                &pixels,
                WIDTH,
                HEIGHT,
                &mut contour_runner,
            )?;
            let stream = run_stream(
                &mut stream_session,
                stream_output,
                stream_descriptor,
                &pixels,
                WIDTH,
                HEIGHT,
                label_bytes,
                total_bytes,
                label_page_bytes,
                expected_pages,
                false,
                &mut contour_runner,
            )?;
            (whole, stream)
        };
        if whole.rings != stream.rings {
            return Err("stream and whole-label routes differ in stitched contours".into());
        }
        if iteration >= warmups {
            whole_times.push(whole.elapsed);
            stream_times.push(stream.elapsed);
            final_whole = Some(whole);
            final_stream = Some(stream);
        }
    }
    let whole = final_whole.ok_or("benchmark produced no whole-label sample")?;
    let stream = final_stream.ok_or("benchmark produced no stream sample")?;
    let parity_whole = run_whole(
        &mut whole_session,
        whole_output,
        descriptor,
        &pixels,
        WIDTH,
        HEIGHT,
        &mut contour_runner,
    )?;
    let parity_stream = run_stream(
        &mut stream_session,
        stream_output,
        stream_descriptor,
        &pixels,
        WIDTH,
        HEIGHT,
        label_bytes,
        total_bytes,
        label_page_bytes,
        expected_pages,
        true,
        &mut contour_runner,
    )?;
    verify_reference(&parity_whole.labels, &parity_whole.rings, WIDTH, HEIGHT)?;
    if parity_whole.labels != parity_stream.labels || parity_whole.rings != parity_stream.rings {
        return Err("stream and whole-label routes differ in labels or stitched contours".into());
    }
    print_result("whole_label", &whole_times, &whole);
    print_result("range_stream", &stream_times, &stream);
    println!(
        "parity labels_bitwise_identical=true contour_rings_identical=true rings={} vertices={} reference_preflight=1",
        parity_stream.rings.len(),
        parity_stream
            .rings
            .iter()
            .map(|ring| ring.vertices.len())
            .sum::<usize>()
    );
    Ok(())
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn build_graph(
    pixels: &[u8],
    config: ObjectMarkerConfig,
    contour_stream: bool,
) -> Result<
    (
        RenderGraph,
        motionforge::TextureId,
        motionforge::graph::ObjectMarkerOutput,
        FrameDesc,
    ),
    Box<dyn Error>,
> {
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(
            WIDTH,
            HEIGHT,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image)?;
    graph.add_upload(input, pixels.to_vec())?;
    let output = if contour_stream {
        graph.attach(ObjectMarkerNode::for_contour_stream(input, config)?)?
    } else {
        graph.attach(ObjectMarkerNode::with_config(input, config))?
    };
    Ok((graph, input, output, descriptor))
}

fn build_whole_session(
    pixels: &[u8],
    config: ObjectMarkerConfig,
) -> Result<(GraphSession, motionforge::BufferId, FrameDesc), Box<dyn Error>> {
    let (graph, input, output, descriptor) = build_graph(pixels, config, false)?;
    let bindings = GraphOutputs::try_new(vec![OutputBinding::new(
        "labels",
        OutputResource::Buffer(output.labels_and_status),
    )])?;
    let session = GraphSession::new_outputs(graph, input, bindings, 1)?;
    Ok((session, output.labels_and_status, descriptor))
}

fn build_stream_session(
    pixels: &[u8],
    config: ObjectMarkerConfig,
    page_bytes: u64,
) -> Result<(GraphSession, motionforge::BufferId, FrameDesc), Box<dyn Error>> {
    let (graph, input, output, descriptor) = build_graph(pixels, config, true)?;
    let range = BufferRange::new(0, u64::from(WIDTH) * u64::from(HEIGHT) * 4 + 4);
    let session = GraphSession::new_buffer_output_stream(
        graph,
        input,
        output.labels_and_status,
        range,
        page_bytes,
        1,
    )?;
    Ok((session, output.labels_and_status, descriptor))
}

struct RouteResult {
    elapsed: std::time::Duration,
    labels: Vec<u32>,
    rings: Vec<StitchedContourRing>,
    label_ranges: u64,
    label_readbacks: u64,
    label_bytes: u64,
    graph_submissions: u64,
    continuation_submissions: Option<u64>,
    contour_pages: u64,
    contour_readbacks: u64,
    contour_bytes: u64,
}

fn run_whole(
    session: &mut GraphSession,
    _output: motionforge::BufferId,
    descriptor: FrameDesc,
    pixels: &[u8],
    width: u32,
    height: u32,
    contours: &mut ContourRunner,
) -> Result<RouteResult, Box<dyn Error>> {
    let start = Instant::now();
    contours.reset_counts();
    session.submit_outputs(descriptor, pixels.to_vec())?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            break batch;
        }
        std::thread::yield_now();
    };
    let graph_submissions = match batch.report.submissions {
        motionforge::ReportValue::Available(count) => count as u64,
        motionforge::ReportValue::Unavailable(_) => {
            return Err("submission count unavailable".into());
        }
    };
    let mut values = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(readback) = values.next().ok_or("missing whole labels")?.value
    else {
        return Err("whole-label output was not a buffer".into());
    };
    let labels = readback.into_u32s()?;
    check_status(&labels, width, height)?;
    let rings =
        contours.decode_whole_labels(&labels[..(width * height) as usize], width, height)?;
    let result = RouteResult {
        elapsed: start.elapsed(),
        labels,
        rings,
        label_ranges: 1,
        label_readbacks: 1,
        label_bytes: (u64::from(width) * u64::from(height) + 1) * 4,
        graph_submissions,
        continuation_submissions: None,
        contour_pages: contours.last_pages,
        contour_readbacks: contours.last_pages,
        contour_bytes: contours.last_bytes,
    };
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn run_stream(
    session: &mut GraphSession,
    _output: motionforge::BufferId,
    descriptor: FrameDesc,
    pixels: &[u8],
    width: u32,
    height: u32,
    label_bytes: u64,
    total_bytes: u64,
    page_bytes: u64,
    expected_pages: u64,
    collect_labels: bool,
    contours: &mut ContourRunner,
) -> Result<RouteResult, Box<dyn Error>> {
    let start = Instant::now();
    contours.reset_counts();
    session.submit_buffer(descriptor, pixels.to_vec())?;
    let row_bytes = u64::from(width) * 4;
    let host_budget = page_bytes
        .checked_add(row_bytes * u64::from(CORE_ROWS + 1))
        .and_then(|bytes| {
            u64::from(width + 2)
                .checked_mul(u64::from(CORE_ROWS + 2))
                .and_then(|pixels| pixels.checked_mul(4))
                .and_then(|page| bytes.checked_add(page))
        })
        .ok_or("assembler host budget overflow")?;
    let mut assembler =
        ObjectContourLabelBandAssembler::new(width, height, CORE_ROWS, page_bytes, host_budget)?;
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        CORE_ROWS,
        ContourStitchBudget {
            scratch_bytes: 64 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
        },
    )?;
    let mut labels = if collect_labels {
        Vec::with_capacity((width * height + 1) as usize)
    } else {
        Vec::new()
    };
    let mut label_ranges = 0_u64;
    let mut label_readbacks = 0_u64;
    let mut label_readback_bytes = 0_u64;
    let mut label_offset = 0_u64;
    let mut status = None;
    let (graph_submissions, continuation_submissions) = loop {
        let event = loop {
            if let Some(event) = session.poll_buffer_page()? {
                break event;
            }
            std::thread::yield_now();
        };
        match event {
            BufferOutputStreamEvent::Page(mut page) => {
                if page.descriptor != descriptor || page.range.offset != label_offset {
                    return Err("label stream returned a gap or mismatched frame".into());
                }
                let end = page.range.offset + page.range.size;
                if end > total_bytes || page.range.size != page.bytes.len() as u64 {
                    return Err("label stream range is outside the declared output".into());
                }
                let label_end = end.min(label_bytes);
                let status_word = if page.range.offset <= label_bytes && end > label_bytes {
                    let status_offset = usize::try_from(label_bytes - page.range.offset)?;
                    Some(u32::from_ne_bytes(
                        page.bytes[status_offset..status_offset + 4].try_into()?,
                    ))
                } else {
                    None
                };
                if page.range.offset < label_end {
                    if !page.range.offset.is_multiple_of(row_bytes) {
                        return Err("label stream range is not row aligned".into());
                    }
                    let len = usize::try_from(label_end - page.range.offset)?;
                    if !len.is_multiple_of(4) {
                        return Err("label range ended inside a word".into());
                    }
                    for bytes in page.bytes[..len].as_chunks::<4>().0 {
                        let actual = u32::from_ne_bytes(*bytes);
                        if collect_labels {
                            labels.push(actual);
                        }
                    }
                    page.bytes.truncate(len);
                    assembler.push_range(page.range.offset, page.bytes)?;
                    contours.drain_bands(&mut assembler, &mut stitcher, width, height)?;
                }
                let status_offset = page.range.offset.max(label_bytes);
                if status_offset < end {
                    if status_offset != label_bytes || end != total_bytes || status.is_some() {
                        return Err("malformed status trailer range".into());
                    }
                    let code = status_word.ok_or("missing status trailer bytes")?;
                    if code != 0 {
                        return Err(format!("nonzero status trailer {code}").into());
                    }
                    status = Some(code);
                    if collect_labels {
                        labels.push(code);
                    }
                }
                label_offset = end;
                label_ranges += 1;
                label_readbacks += 1;
                label_readback_bytes += page.range.size;
            }
            BufferOutputStreamEvent::Complete {
                descriptor: completed,
                total_bytes: completed_bytes,
                page_count,
                graph_submissions: submissions,
                continuation_submissions: continuations,
                readback_submissions,
            } => {
                if completed != descriptor
                    || completed_bytes != total_bytes
                    || page_count != label_ranges
                    || readback_submissions != label_readbacks
                    || page_count != expected_pages
                    || label_offset != total_bytes
                    || status != Some(0)
                {
                    return Err("incomplete streamed-label completion metadata".into());
                }
                assembler.finish()?;
                contours.drain_bands(&mut assembler, &mut stitcher, width, height)?;
                break (submissions, continuations);
            }
            BufferOutputStreamEvent::Cancelled { .. } => {
                return Err("unexpected cancellation in label stream".into());
            }
        }
    };
    let rings = stitcher.finish()?;
    let result = RouteResult {
        elapsed: start.elapsed(),
        labels,
        rings,
        label_ranges,
        label_readbacks,
        label_bytes: label_readback_bytes,
        graph_submissions,
        continuation_submissions: Some(continuation_submissions),
        contour_pages: contours.last_pages,
        contour_readbacks: contours.last_pages,
        contour_bytes: contours.last_bytes,
    };
    Ok(result)
}

struct ContourRunner {
    session: GraphSession,
    output: motionforge::algorithms::GpuObjectContourEdgePage,
    descriptor: FrameDesc,
    last_pages: u64,
    last_bytes: u64,
}

impl ContourRunner {
    fn new() -> Result<Self, Box<dyn Error>> {
        let texture = TextureDesc::rgba8_2d(
            WIDTH + 2,
            CORE_ROWS + 2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(texture)?;
        graph.add_upload(
            input,
            vec![0; texture.byte_size().ok_or("contour texture size overflow")?],
        )?;
        let output = add_object_contour_edge_page_to_graph(&mut graph, input, 16 << 20)?;
        let session = GraphSession::new_buffer_output(
            graph,
            input,
            output.buffer,
            BufferRange::new(0, output.byte_len),
            1,
        )?;
        let descriptor = FrameDesc {
            image: texture,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        Ok(Self {
            session,
            output,
            descriptor,
            last_pages: 0,
            last_bytes: 0,
        })
    }

    fn reset_counts(&mut self) {
        self.last_pages = 0;
        self.last_bytes = 0;
    }

    fn run_page(
        &mut self,
        mut page: motionforge::algorithms::ObjectContourLabelPage,
        stitcher: &mut ContourEdgeStitcher,
        width: u32,
        height: u32,
    ) -> Result<(), Box<dyn Error>> {
        let required_extent = [width + 2, CORE_ROWS + 2];
        if page.texture_extent != required_extent {
            if page.texture_extent[0] != required_extent[0]
                || page.texture_extent[1] > required_extent[1]
            {
                return Err("contour page extent exceeds the reusable page session".into());
            }
            let row_bytes = usize::try_from(u64::from(required_extent[0]) * 4)?;
            let mut padded = vec![0; row_bytes * usize::try_from(required_extent[1])?];
            let source_row_bytes = usize::try_from(u64::from(page.texture_extent[0]) * 4)?;
            for row in 0..usize::try_from(page.texture_extent[1])? {
                let source_start = row * source_row_bytes;
                let target_start = row * row_bytes;
                padded[target_start..target_start + source_row_bytes]
                    .copy_from_slice(&page.pixels[source_start..source_start + source_row_bytes]);
            }
            page.pixels = padded;
            page.texture_extent = required_extent;
        }
        self.session.submit_buffer(self.descriptor, page.pixels)?;
        let words = loop {
            if let Some((_, readback)) = self.session.poll_buffer_completed()? {
                break readback.into_u32s()?;
            }
            std::thread::yield_now();
        };
        let records =
            self.output
                .decode(&words, [width, height], page.origin, page.valid_extent)?;
        stitcher.push_page(page.origin, page.valid_extent, &records)?;
        self.last_pages += 1;
        self.last_bytes += self.output.byte_len;
        Ok(())
    }

    fn decode_whole_labels(
        &mut self,
        labels: &[u32],
        width: u32,
        height: u32,
    ) -> Result<Vec<StitchedContourRing>, Box<dyn Error>> {
        self.reset_counts();
        let mut pages =
            ObjectContourLabelPages::new(width, height, width, CORE_ROWS, labels, 16 << 20)?;
        let mut stitcher = new_stitcher(width, height)?;
        for page in &mut pages {
            self.run_page(page?, &mut stitcher, width, height)?;
        }
        Ok(stitcher.finish()?)
    }

    fn drain_bands(
        &mut self,
        assembler: &mut ObjectContourLabelBandAssembler,
        stitcher: &mut ContourEdgeStitcher,
        width: u32,
        height: u32,
    ) -> Result<(), Box<dyn Error>> {
        while let Some(page) = assembler.next_page() {
            self.run_page(page?, stitcher, width, height)?;
        }
        Ok(())
    }
}

fn new_stitcher(width: u32, height: u32) -> Result<ContourEdgeStitcher, Box<dyn Error>> {
    Ok(ContourEdgeStitcher::new(
        width,
        height,
        width,
        CORE_ROWS,
        ContourStitchBudget {
            scratch_bytes: 64 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
        },
    )?)
}

fn check_status(labels: &[u32], width: u32, height: u32) -> Result<(), Box<dyn Error>> {
    let expected = (width * height + 1) as usize;
    if labels.len() != expected || labels[expected - 1] != 0 {
        return Err(format!(
            "whole-label output has bad length/status: {} words",
            labels.len()
        )
        .into());
    }
    Ok(())
}

fn verify_reference(
    labels: &[u32],
    rings: &[StitchedContourRing],
    width: u32,
    height: u32,
) -> Result<(), Box<dyn Error>> {
    check_status(labels, width, height)?;
    if rings.is_empty() {
        return Err("ObjectMarker contour reference is empty".into());
    }
    Ok(())
}

fn print_result(name: &str, times: &[std::time::Duration], result: &RouteResult) {
    let mut millis = times
        .iter()
        .map(|time| time.as_secs_f64() * 1000.0)
        .collect::<Vec<_>>();
    millis.sort_by(f64::total_cmp);
    let median = percentile(&millis, 0.50);
    let p95 = percentile(&millis, 0.95);
    println!(
        "route={name} total_median_ms={median:.3} total_p95_ms={p95:.3} samples_ms={:?} label_ranges={} label_readbacks={} label_readback_bytes={} graph_submissions={} continuation_submissions={:?} contour_pages={} contour_readbacks={} contour_readback_bytes={} rings={} labels={:?}",
        times
            .iter()
            .map(|time| time.as_secs_f64() * 1000.0)
            .collect::<Vec<_>>(),
        result.label_ranges,
        result.label_readbacks,
        result.label_bytes,
        result.graph_submissions,
        result.continuation_submissions,
        result.contour_pages,
        result.contour_readbacks,
        result.contour_bytes,
        result.rings.len(),
        (!result.labels.is_empty()).then(|| active_labels(&result.labels)),
    );
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = ((sorted.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

fn active_labels(labels: &[u32]) -> usize {
    labels[..labels.len() - 1]
        .iter()
        .copied()
        .filter(|label| *label > 1 && *label != u32::MAX)
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

fn sparse_mask() -> Vec<u8> {
    let mut pixels = [0_u8, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize);
    let radius = HEIGHT / 8;
    for center_x in [WIDTH / 3, WIDTH * 2 / 3] {
        for y in HEIGHT / 2 - radius..=HEIGHT / 2 + radius {
            for x in center_x - radius..=center_x + radius {
                let dx = x as i64 - center_x as i64;
                let dy = y as i64 - (HEIGHT / 2) as i64;
                if dx * dx + dy * dy <= i64::from(radius * radius) {
                    let offset = ((y * WIDTH + x) * 4) as usize;
                    pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
    }
    pixels
}
