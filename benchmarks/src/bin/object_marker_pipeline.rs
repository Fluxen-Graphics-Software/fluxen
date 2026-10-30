use std::{collections::BTreeSet, error::Error, time::Instant};

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    algorithms::GpuContourRing,
    graph::{
        GraphOutputs, ObjectMarkerComponentSolver, ObjectMarkerConfig, ObjectMarkerNode,
        OutputBinding, OutputResource, RenderGraph,
    },
    prelude::{TextureDesc, TextureUsage},
};

const WARMUPS: usize = 3;

#[derive(Clone, Copy)]
struct IterationBudgets {
    components: u32,
    watershed: u32,
    component_solver: ObjectMarkerComponentSolver,
}

#[derive(Clone, Copy)]
struct BenchmarkSettings {
    samples: usize,
    poll_interval: std::time::Duration,
}

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }

    let defaults = ObjectMarkerConfig::default();
    let legacy_budget = parse_optional_budget("MOTIONFORGE_OBJECT_MARKER_ITERATIONS")?;
    let component_iteration_budget = parse_budget(
        "MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS",
        legacy_budget.unwrap_or(defaults.component_iteration_budget),
    )?;
    let watershed_iteration_budget = parse_budget(
        "MOTIONFORGE_OBJECT_MARKER_WATERSHED_ITERATIONS",
        legacy_budget.unwrap_or(defaults.watershed_iteration_budget),
    )?;
    let component_solver = match std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER") {
        Ok(value) if value == "synchronous" => ObjectMarkerComponentSolver::Synchronous,
        Ok(value) if value == "pointer-jump" => ObjectMarkerComponentSolver::PointerJumping,
        Ok(value) => return Err(format!("unsupported component solver: {value}").into()),
        Err(std::env::VarError::NotPresent) => ObjectMarkerComponentSolver::Synchronous,
        Err(error) => return Err(error.into()),
    };
    let budgets = IterationBudgets {
        components: component_iteration_budget,
        watershed: watershed_iteration_budget,
        component_solver,
    };
    let samples = match std::env::var("MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 11,
        Err(error) => return Err(error.into()),
    };
    if samples == 0 {
        return Err("MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES must be positive".into());
    }
    let poll_interval_us = match std::env::var("MOTIONFORGE_OBJECT_MARKER_BENCH_POLL_INTERVAL_US") {
        Ok(value) => value.parse::<u64>()?,
        Err(std::env::VarError::NotPresent) => 500,
        Err(error) => return Err(error.into()),
    };
    if poll_interval_us == 0 {
        return Err("MOTIONFORGE_OBJECT_MARKER_BENCH_POLL_INTERVAL_US must be positive".into());
    }
    let poll_interval = std::time::Duration::from_micros(poll_interval_us);
    let settings = BenchmarkSettings {
        samples,
        poll_interval,
    };
    println!(
        "Object Marker complete graph benchmark; component_solver={component_solver:?}, component_iterations={component_iteration_budget}, watershed_iterations={watershed_iteration_budget}, samples={samples}, warmups={WARMUPS}, poll_interval_us={poll_interval_us}"
    );
    for (width, height) in [(640, 360), (1920, 1080)] {
        for pattern in [MaskPattern::SparseObjects, MaskPattern::GridIslands] {
            benchmark_case(width, height, pattern, budgets, settings)?;
        }
    }
    Ok(())
}

fn parse_budget(name: &str, default: u32) -> Result<u32, Box<dyn Error>> {
    Ok(parse_optional_budget(name)?.unwrap_or(default))
}

fn parse_optional_budget(name: &str) -> Result<Option<u32>, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value.parse::<u32>()?)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn benchmark_case(
    width: u32,
    height: u32,
    pattern: MaskPattern,
    budgets: IterationBudgets,
    settings: BenchmarkSettings,
) -> Result<(), Box<dyn Error>> {
    let pixels = make_mask(width, height, pattern);
    let contours = benchmark_mode(width, height, pattern, budgets, &pixels, true, settings)?;
    let labels_only = benchmark_mode(width, height, pattern, budgets, &pixels, false, settings)?;
    if contours.labels != labels_only.labels {
        return Err(format!(
            "contour and labels-only outputs differ for {} {}x{}",
            pattern.name(),
            width,
            height
        )
        .into());
    }
    let labels_count = active_label_count(&contours.labels);
    let labels_only_count = active_label_count(&labels_only.labels);
    if labels_count != labels_only_count {
        return Err("label counts differ despite bitwise label equality".into());
    }
    if budgets.component_solver == ObjectMarkerComponentSolver::PointerJumping {
        let synchronous = benchmark_mode(
            width,
            height,
            pattern,
            IterationBudgets {
                components: ObjectMarkerConfig::default().component_iteration_budget,
                watershed: budgets.watershed,
                component_solver: ObjectMarkerComponentSolver::Synchronous,
            },
            &pixels,
            false,
            settings,
        )?;
        if synchronous.labels != labels_only.labels {
            return Err(format!(
                "pointer-jump labels differ from synchronous reference for {} {}x{}",
                pattern.name(),
                width,
                height
            )
            .into());
        }
        println!(
            "pattern={} extent={}x{} synchronous_reference_component_iterations=256 synchronous_reference_labels_only_median_ms={:.3} synchronous_reference_p95_ms={:.3} synchronous_reference_passes={} labels_bitwise_identical=true",
            pattern.name(),
            width,
            height,
            synchronous.execution_median_ms,
            synchronous.execution_p95_ms,
            synchronous.pass_count,
        );
    }
    println!(
        "pattern={} extent={}x{} component_solver={:?} component_iterations={} watershed_iterations={} contour_passes={} contours_gpu_plus_readback_median_ms={:.3} contours_gpu_plus_readback_p95_ms={:.3} contours_gpu_plus_readback_samples_ms={:?} contours_decode_median_ms={:.3} contours_readback_bytes={} contours_submissions={:?} contours_poll_calls={:?} contours_poll_cpu_median_ms={:.3} contours_gpu_copy_count={:?} rings={} labels={} status={} labels_only_passes={} labels_only_gpu_plus_readback_median_ms={:.3} labels_only_gpu_plus_readback_p95_ms={:.3} labels_only_gpu_plus_readback_samples_ms={:?} labels_only_decode_median_ms={:.3} labels_only_readback_bytes={} labels_only_submissions={:?} labels_only_poll_calls={:?} labels_only_poll_cpu_median_ms={:.3} labels_only_gpu_copy_count={:?} labels_only_labels={} labels_bitwise_identical=true",
        pattern.name(),
        width,
        height,
        budgets.component_solver,
        budgets.components,
        budgets.watershed,
        contours.pass_count,
        contours.execution_median_ms,
        contours.execution_p95_ms,
        contours.execution_samples_ms,
        contours.decode_median_ms,
        contours.readback_bytes,
        contours.submission_counts,
        contours.poll_counts,
        contours.poll_cpu_median_ms,
        contours.gpu_copy_counts,
        contours
            .ring_count
            .ok_or("contour mode did not return rings")?,
        labels_count,
        contours.status,
        labels_only.pass_count,
        labels_only.execution_median_ms,
        labels_only.execution_p95_ms,
        labels_only.execution_samples_ms,
        labels_only.decode_median_ms,
        labels_only.readback_bytes,
        labels_only.submission_counts,
        labels_only.poll_counts,
        labels_only.poll_cpu_median_ms,
        labels_only.gpu_copy_counts,
        labels_only_count,
    );
    Ok(())
}

struct ModeResult {
    execution_median_ms: f64,
    execution_p95_ms: f64,
    execution_samples_ms: Vec<f64>,
    decode_median_ms: f64,
    readback_bytes: u64,
    ring_count: Option<usize>,
    labels: Vec<u32>,
    status: u32,
    pass_count: usize,
    submission_counts: Vec<usize>,
    poll_counts: Vec<usize>,
    poll_cpu_median_ms: f64,
    gpu_copy_counts: Vec<usize>,
}

fn benchmark_mode(
    width: u32,
    height: u32,
    pattern: MaskPattern,
    budgets: IterationBudgets,
    pixels: &[u8],
    include_contours: bool,
    settings: BenchmarkSettings,
) -> Result<ModeResult, Box<dyn Error>> {
    let (graph, _, _, _) = build_graph(width, height, pixels, budgets, include_contours)?;
    let plan = graph.finish()?;
    let pass_count = plan.passes().len();
    let (graph, input, output, descriptor) =
        build_graph(width, height, pixels, budgets, include_contours)?;
    let labels_bytes = (u64::from(width) * u64::from(height) + 1) * 4;
    let contour_output = output.contours;
    let readback_bytes = labels_bytes + contour_output.map_or(0, |contour| contour.byte_len);
    let mut bindings = Vec::with_capacity(2);
    if let Some(contour) = contour_output {
        bindings.push(
            OutputBinding::new("contours", OutputResource::Buffer(contour.buffer))
                .with_buffer_range(motionforge::BufferRange::new(0, contour.byte_len)),
        );
    }
    bindings.push(OutputBinding::new(
        "labels",
        OutputResource::Buffer(output.labels_and_status),
    ));
    let mut session = GraphSession::new_outputs(graph, input, GraphOutputs::try_new(bindings)?, 1)?;
    let contour_decoder = contour_output;
    for _ in 0..WARMUPS {
        let warmup = execute_sample(
            &mut session,
            descriptor,
            pixels,
            contour_decoder,
            settings.poll_interval,
        )?;
        validate_output(
            &warmup.rings,
            &warmup.labels,
            width,
            height,
            pattern,
            include_contours,
        )?;
    }
    let mut execution_samples = Vec::with_capacity(settings.samples);
    let mut decode_samples = Vec::with_capacity(settings.samples);
    let mut submission_counts = Vec::with_capacity(settings.samples);
    let mut poll_counts = Vec::with_capacity(settings.samples);
    let mut poll_cpu_samples = Vec::with_capacity(settings.samples);
    let mut gpu_copy_counts = Vec::with_capacity(settings.samples);
    let mut final_result = None;
    for _ in 0..settings.samples {
        let result = execute_sample(
            &mut session,
            descriptor,
            pixels,
            contour_decoder,
            settings.poll_interval,
        )?;
        validate_output(
            &result.rings,
            &result.labels,
            width,
            height,
            pattern,
            include_contours,
        )?;
        execution_samples.push(result.execution_time.as_secs_f64() * 1000.0);
        decode_samples.push(result.decode_time.as_secs_f64() * 1000.0);
        submission_counts.push(result.submissions);
        poll_counts.push(result.poll_calls);
        poll_cpu_samples.push(result.poll_cpu_time.as_secs_f64() * 1000.0);
        gpu_copy_counts.push(result.gpu_copy_count);
        final_result = Some(result);
    }
    let raw_execution_samples = execution_samples.clone();
    execution_samples.sort_by(f64::total_cmp);
    decode_samples.sort_by(f64::total_cmp);
    poll_cpu_samples.sort_by(f64::total_cmp);
    let result = final_result.ok_or("benchmark had no timed samples")?;
    Ok(ModeResult {
        execution_median_ms: percentile(&execution_samples, 0.5),
        execution_p95_ms: percentile(&execution_samples, 0.95),
        execution_samples_ms: raw_execution_samples,
        decode_median_ms: percentile(&decode_samples, 0.5),
        readback_bytes,
        ring_count: contour_decoder.map(|_| result.rings.len()),
        labels: result.labels,
        status: result.status,
        pass_count,
        submission_counts,
        poll_counts,
        poll_cpu_median_ms: percentile(&poll_cpu_samples, 0.5),
        gpu_copy_counts,
    })
}

fn percentile(sorted_samples: &[f64], percentile: f64) -> f64 {
    let index = ((sorted_samples.len() as f64 * percentile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted_samples.len() - 1);
    sorted_samples[index]
}

struct SampleResult {
    execution_time: std::time::Duration,
    decode_time: std::time::Duration,
    rings: Vec<GpuContourRing>,
    labels: Vec<u32>,
    status: u32,
    submissions: usize,
    poll_calls: usize,
    poll_cpu_time: std::time::Duration,
    gpu_copy_count: usize,
}

fn execute_sample(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    pixels: &[u8],
    contours: Option<motionforge::algorithms::GpuObjectContourEdges>,
    poll_interval: std::time::Duration,
) -> Result<SampleResult, Box<dyn Error>> {
    let execution_start = Instant::now();
    session.submit_outputs(descriptor, pixels.to_vec())?;
    let mut poll_calls = 0;
    let mut poll_cpu_time = std::time::Duration::ZERO;
    let batch = loop {
        poll_calls += 1;
        let poll_start = Instant::now();
        let completed = session.poll_outputs_completed()?;
        poll_cpu_time += poll_start.elapsed();
        if let Some(batch) = completed {
            break batch;
        }
        std::thread::sleep(poll_interval);
    };
    let execution_time = execution_start.elapsed();
    let submissions = match batch.report.submissions {
        motionforge::ReportValue::Available(value) => value,
        motionforge::ReportValue::Unavailable(_) => {
            return Err("GraphSession did not report GPU submission count".into());
        }
    };
    let gpu_copy_count = match batch.report.gpu_copy_count {
        motionforge::ReportValue::Available(value) => value,
        motionforge::ReportValue::Unavailable(_) => {
            return Err("GraphSession did not report GPU copy count".into());
        }
    };
    if poll_calls < submissions {
        return Err(format!(
            "GraphSession completed {submissions} GPU submissions in only {poll_calls} polls"
        )
        .into());
    }

    let mut outputs = batch.outputs.into_iter();
    let edge_readback = if contours.is_some() {
        let GraphOutputValue::Buffer(readback) =
            outputs.next().ok_or("missing contour output")?.value
        else {
            return Err("contour output has the wrong resource type".into());
        };
        Some(readback)
    } else {
        None
    };
    let GraphOutputValue::Buffer(label_readback) =
        outputs.next().ok_or("missing label output")?.value
    else {
        return Err("label output has the wrong resource type".into());
    };
    let decode_start = Instant::now();
    let edge_words = edge_readback
        .map(|readback| readback.into_u32s())
        .transpose()?;
    let labels = label_readback.into_u32s()?;
    let rings = match (contours, edge_words) {
        (Some(contours), Some(words)) => contours.decode(&words, Some(&labels))?,
        (None, None) => Vec::new(),
        _ => return Err("contour readback presence did not match graph declaration".into()),
    };
    let status = *labels.last().ok_or("label readback is empty")?;
    let decode_time = decode_start.elapsed();
    Ok(SampleResult {
        execution_time,
        decode_time,
        rings,
        labels,
        status,
        submissions,
        poll_calls,
        poll_cpu_time,
        gpu_copy_count,
    })
}

fn build_graph(
    width: u32,
    height: u32,
    pixels: &[u8],
    budgets: IterationBudgets,
    include_contours: bool,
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
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image)?;
    graph.add_upload(input, pixels.to_vec())?;
    let output = graph.attach(ObjectMarkerNode::with_config(
        input,
        ObjectMarkerConfig {
            component_iteration_budget: budgets.components,
            watershed_iteration_budget: budgets.watershed,
            component_solver: budgets.component_solver,
            include_contours,
            ..ObjectMarkerConfig::default()
        },
    ))?;
    Ok((graph, input, output, descriptor))
}

fn validate_output(
    rings: &[GpuContourRing],
    labels: &[u32],
    width: u32,
    height: u32,
    pattern: MaskPattern,
    include_contours: bool,
) -> Result<(), Box<dyn Error>> {
    let pixel_count = (width * height) as usize;
    if labels.len() != pixel_count + 1 {
        return Err(format!(
            "label buffer has {} words; expected {}",
            labels.len(),
            pixel_count + 1
        )
        .into());
    }
    let status = labels[pixel_count];
    if status != 0 {
        return Err(format!("Object Marker watershed status is {status}").into());
    }
    let foreground = labels[..pixel_count]
        .iter()
        .filter(|&&label| label != 0 && label != u32::MAX)
        .count();
    if foreground == 0 || (include_contours && rings.is_empty()) {
        return Err(format!(
            "Object Marker produced no labeled foreground or contours for {}x{} {pattern:?}",
            width, height
        )
        .into());
    }
    Ok(())
}

fn active_label_count(labels: &[u32]) -> usize {
    labels[..labels.len() - 1]
        .iter()
        .copied()
        .filter(|label| *label != 0 && *label != u32::MAX)
        .collect::<BTreeSet<_>>()
        .len()
}

#[derive(Clone, Copy, Debug)]
enum MaskPattern {
    SparseObjects,
    GridIslands,
}

impl MaskPattern {
    const fn name(self) -> &'static str {
        match self {
            Self::SparseObjects => "sparse_objects",
            Self::GridIslands => "grid_islands",
        }
    }
}

fn make_mask(width: u32, height: u32, pattern: MaskPattern) -> Vec<u8> {
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    let mut set_foreground = |x: u32, y: u32| {
        let index = ((y * width + x) * 4) as usize;
        pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
    };
    match pattern {
        MaskPattern::SparseObjects => {
            let radius = height / 8;
            for center_x in [width / 3, width * 2 / 3] {
                for y in height / 2 - radius..=height / 2 + radius {
                    for x in center_x - radius..=center_x + radius {
                        let dx = x as i64 - center_x as i64;
                        let dy = y as i64 - (height / 2) as i64;
                        if dx * dx + dy * dy <= i64::from(radius * radius) {
                            set_foreground(x, y);
                        }
                    }
                }
            }
        }
        MaskPattern::GridIslands => {
            let cell = 32_u32;
            let island = 24_u32;
            for origin_y in (8..height.saturating_sub(island)).step_by(cell as usize) {
                for origin_x in (8..width.saturating_sub(island)).step_by(cell as usize) {
                    for y in origin_y..origin_y + island {
                        for x in origin_x..origin_x + island {
                            set_foreground(x, y);
                        }
                    }
                }
            }
        }
    }
    pixels
}
