use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    graph::{
        GraphOutputs, ObjectMarkerConfig, ObjectMarkerNode, ObjectMarkerPagedOptions,
        OutputBinding, OutputResource, RenderGraph,
    },
    prelude::{TextureDesc, TextureUsage},
};

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }

    let width = env_u32("MOTIONFORGE_OBJECT_MARKER_PAGED_WIDTH", 640)?;
    let height = env_u32("MOTIONFORGE_OBJECT_MARKER_PAGED_HEIGHT", 360)?;
    let warmups = env_usize("MOTIONFORGE_OBJECT_MARKER_PAGED_WARMUPS", 5)?;
    let samples = env_usize("MOTIONFORGE_OBJECT_MARKER_PAGED_SAMPLES", 31)?;
    if width == 0 || height == 0 || samples == 0 {
        return Err("extent and sample count must be positive".into());
    }
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or("pixel count overflow")?;
    let scratch_bytes = pixel_count.checked_mul(8).ok_or("scratch size overflow")?;
    let host_budget = pixel_count
        .checked_mul(96)
        .and_then(|bytes| bytes.checked_add(4096))
        .ok_or("host budget overflow")?;
    let scratch_directory = std::env::var_os("MOTIONFORGE_OBJECT_MARKER_PAGED_SCRATCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let pattern = std::env::var("MOTIONFORGE_OBJECT_MARKER_PAGED_PATTERN")
        .unwrap_or_else(|_| "sparse_disks".into());
    let pixels = fixture(width, height, &pattern)?;
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let (mut whole, whole_input, whole_output) = build_whole_session(descriptor.image, &pixels)?;
    let (mut paged, paged_input, paged_contours) = build_paged_session(
        descriptor.image,
        &pixels,
        ObjectMarkerPagedOptions {
            maximum_host_payload_bytes: host_budget,
            scratch_directory,
            maximum_scratch_payload_bytes: scratch_bytes,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
        },
    )?;

    println!(
        "Object Marker whole-frame vs scratch-paged GraphSession: extent={width}x{height}, pattern={pattern}, warmups={warmups}, samples={samples}, scratch_quota={scratch_bytes}B; parity is checked outside timed intervals"
    );
    let mut whole_times = Vec::with_capacity(samples);
    let mut paged_times = Vec::with_capacity(samples);
    let mut whole_contour_bytes = 0;
    let mut paged_contour_bytes = 0;
    let mut active_label_edges = 0;
    let trace = std::env::var("MOTIONFORGE_OBJECT_MARKER_PAGED_TRACE").as_deref() == Ok("1");
    for iteration in 0..(warmups + samples) {
        let (whole_result, paged_result) = if iteration.is_multiple_of(2) {
            let whole_result =
                run_whole(&mut whole, whole_input, whole_output, descriptor, &pixels)?;
            if trace {
                eprintln!(
                    "pair {iteration}: whole-frame completed in {:.3} ms",
                    whole_result.elapsed.as_secs_f64() * 1000.0
                );
            }
            let paged_result =
                run_paged(&mut paged, paged_input, paged_contours, descriptor, &pixels)?;
            if trace {
                eprintln!(
                    "pair {iteration}: scratch-paged completed in {:.3} ms",
                    paged_result.elapsed.as_secs_f64() * 1000.0
                );
            }
            (whole_result, paged_result)
        } else {
            let paged_result =
                run_paged(&mut paged, paged_input, paged_contours, descriptor, &pixels)?;
            if trace {
                eprintln!(
                    "pair {iteration}: scratch-paged completed in {:.3} ms",
                    paged_result.elapsed.as_secs_f64() * 1000.0
                );
            }
            let whole_result =
                run_whole(&mut whole, whole_input, whole_output, descriptor, &pixels)?;
            if trace {
                eprintln!(
                    "pair {iteration}: whole-frame completed in {:.3} ms",
                    whole_result.elapsed.as_secs_f64() * 1000.0
                );
            }
            (whole_result, paged_result)
        };
        if whole_result.labels != paged_result.labels {
            return Err(format!("whole-frame and paged labels differ on pair {iteration}").into());
        }
        if whole_result.rings != paged_result.rings {
            return Err(format!("whole-frame and paged rings differ on pair {iteration}").into());
        }
        active_label_edges = count_active_label_edges(width, height, &paged_result.labels);
        if iteration >= warmups {
            whole_times.push(whole_result.elapsed);
            paged_times.push(paged_result.elapsed);
            whole_contour_bytes = whole_result.contour_bytes;
            paged_contour_bytes = paged_result.contour_bytes;
        }
    }

    report("whole_frame", &mut whole_times);
    report("scratch_paged", &mut paged_times);
    println!(
        "exact label and contour-ring parity passed for {} measured pairs; active_label_edges={active_label_edges}; contour_readback_bytes whole={} paged={}; scratch files removed per frame",
        samples, whole_contour_bytes, paged_contour_bytes,
    );
    Ok(())
}

struct TimedLabels {
    elapsed: Duration,
    labels: Vec<u32>,
    rings: Vec<motionforge::algorithms::GpuContourRing>,
    contour_bytes: usize,
}

fn build_graph(
    descriptor: TextureDesc,
    pixels: &[u8],
) -> Result<
    (
        RenderGraph,
        motionforge::TextureId,
        motionforge::graph::ObjectMarkerOutput,
    ),
    Box<dyn Error>,
> {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(input, pixels.to_vec())?;
    let output = graph.attach(ObjectMarkerNode::with_config(
        input,
        ObjectMarkerConfig {
            include_contours: true,
            ..ObjectMarkerConfig::default()
        },
    ))?;
    Ok((graph, input, output))
}

fn build_whole_session(
    descriptor: TextureDesc,
    pixels: &[u8],
) -> Result<
    (
        GraphSession,
        motionforge::TextureId,
        motionforge::graph::ObjectMarkerOutput,
    ),
    Box<dyn Error>,
> {
    let (graph, input, output) = build_graph(descriptor, pixels)?;
    let contours = output.contours.ok_or("contours are enabled")?;
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new(
            "labels_and_status",
            OutputResource::Buffer(output.labels_and_status),
        ),
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(motionforge::BufferRange::new(0, contours.byte_len)),
    ])?;
    Ok((
        GraphSession::new_outputs(graph, input, outputs, 1)?,
        input,
        output,
    ))
}

fn build_paged_session(
    descriptor: TextureDesc,
    pixels: &[u8],
    options: ObjectMarkerPagedOptions,
) -> Result<
    (
        GraphSession,
        motionforge::TextureId,
        motionforge::algorithms::GpuObjectContourEdges,
    ),
    Box<dyn Error>,
> {
    let (graph, input, output) = build_graph(descriptor, pixels)?;
    let contours = output.contours.ok_or("contours are enabled")?;
    Ok((
        GraphSession::new_object_marker_paged(graph, input, output, options)?,
        input,
        contours,
    ))
}

fn run_whole(
    session: &mut GraphSession,
    _input: motionforge::TextureId,
    output: motionforge::graph::ObjectMarkerOutput,
    descriptor: FrameDesc,
    pixels: &[u8],
) -> Result<TimedLabels, Box<dyn Error>> {
    let start = Instant::now();
    session.submit_outputs(descriptor, pixels.to_vec())?;
    let batch = poll_batch(session)?;
    let elapsed = start.elapsed();
    let (labels, rings, contour_bytes) = take_result(
        batch.outputs,
        output.contours.ok_or("contours are enabled")?,
    )?;
    validate_status(
        &labels,
        descriptor.image.extent.width,
        descriptor.image.extent.height,
    )?;
    Ok(TimedLabels {
        elapsed,
        labels,
        rings,
        contour_bytes,
    })
}

fn run_paged(
    session: &mut GraphSession,
    _input: motionforge::TextureId,
    contours: motionforge::algorithms::GpuObjectContourEdges,
    descriptor: FrameDesc,
    pixels: &[u8],
) -> Result<TimedLabels, Box<dyn Error>> {
    let start = Instant::now();
    session.submit_outputs(descriptor, pixels.to_vec())?;
    let batch = poll_batch(session)?;
    let elapsed = start.elapsed();
    let (labels, rings, contour_bytes) = take_result(batch.outputs, contours)?;
    validate_status(
        &labels,
        descriptor.image.extent.width,
        descriptor.image.extent.height,
    )?;
    Ok(TimedLabels {
        elapsed,
        labels,
        rings,
        contour_bytes,
    })
}

fn poll_batch(session: &mut GraphSession) -> Result<motionforge::GraphOutputBatch, Box<dyn Error>> {
    loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            return Ok(batch);
        }
        std::thread::yield_now();
    }
}

type DecodedContourResult = (
    Vec<u32>,
    Vec<motionforge::algorithms::GpuContourRing>,
    usize,
);

fn take_result(
    outputs: Vec<motionforge::GraphOutput>,
    contours: motionforge::algorithms::GpuObjectContourEdges,
) -> Result<DecodedContourResult, Box<dyn Error>> {
    let output = outputs
        .iter()
        .find(|output| output.name == "labels_and_status")
        .ok_or("completed batch has no labels_and_status output")?;
    let GraphOutputValue::Buffer(labels) = &output.value else {
        return Err("labels_and_status output is not a buffer".into());
    };
    let labels = labels.clone().into_u32s()?;
    let output = outputs
        .iter()
        .find(|output| output.name == "contours")
        .ok_or("completed batch has no contours output")?;
    let GraphOutputValue::Buffer(edge_readback) = &output.value else {
        return Err("contours output is not a buffer".into());
    };
    let bytes = edge_readback.as_bytes().len();
    let edge_words = edge_readback.clone().into_u32s()?;
    let rings = contours.decode(&edge_words, Some(&labels))?;
    Ok((labels, rings, bytes))
}

fn validate_status(labels: &[u32], width: u32, height: u32) -> Result<(), Box<dyn Error>> {
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))?;
    if labels.len() != pixel_count + 1 || labels[pixel_count] != 0 {
        return Err(format!(
            "invalid label output: {} words for {width}x{height}, status {:?}",
            labels.len(),
            labels.last()
        )
        .into());
    }
    Ok(())
}

fn count_active_label_edges(width: u32, height: u32, labels: &[u32]) -> usize {
    let width = width as usize;
    let height = height as usize;
    labels[..width * height]
        .iter()
        .enumerate()
        .map(|(index, &label)| {
            if label <= 1 || label == u32::MAX {
                return 0;
            }
            let x = index % width;
            let y = index / width;
            [
                (y > 0).then(|| index - width),
                (x + 1 < width).then(|| index + 1),
                (y + 1 < height).then(|| index + width),
                (x > 0).then(|| index - 1),
            ]
            .into_iter()
            .filter(|neighbor| neighbor.map_or(1, |neighbor| labels[neighbor]) != label)
            .count()
        })
        .sum()
}

fn fixture(width: u32, height: u32, pattern: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut pixels = vec![0_u8; width as usize * height as usize * 4];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let inside = match pattern {
                "sparse_disks" => {
                    [(0.32_f32, 0.50_f32), (0.68, 0.50)]
                        .into_iter()
                        .any(|(cx, cy)| {
                            let dx = x as f32 / width as f32 - cx;
                            let dy = y as f32 / height as f32 - cy;
                            dx * dx + dy * dy < 0.055_f32.powi(2)
                        })
                }
                "dense_block" => {
                    x >= width as usize / 20
                        && x < width as usize - width as usize / 20
                        && y >= height as usize / 20
                        && y < height as usize - height as usize / 20
                }
                "fragmented_grid" => x % 12 < 8 && y % 12 < 8,
                "checkerboard" => (x + y) % 2 == 0,
                _ => return Err(format!("unknown Object Marker fixture pattern: {pattern}").into()),
            };
            let offset = (y * width as usize + x) * 4;
            let value = if inside { 255 } else { 0 };
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    Ok(pixels)
}

fn report(route: &str, samples: &mut [Duration]) {
    let mut millis: Vec<f64> = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1000.0)
        .collect();
    millis.sort_by(f64::total_cmp);
    println!(
        "{route}: median_ms={:.3}, p95_ms={:.3}, samples_ms={:?}",
        percentile(&millis, 0.50),
        percentile(&millis, 0.95),
        millis
    );
}

fn percentile(values: &[f64], quantile: f64) -> f64 {
    values[((values.len() - 1) as f64 * quantile).round() as usize]
}

fn env_u32(name: &str, default: u32) -> Result<u32, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}
