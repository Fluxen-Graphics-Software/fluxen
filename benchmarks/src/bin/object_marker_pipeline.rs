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
const SOLVER_COMPARE_WARMUPS: usize = 5;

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
        Ok(value) if value == "resident-tiled" => ObjectMarkerComponentSolver::ResidentTiled,
        Ok(value) => return Err(format!("unsupported component solver: {value}").into()),
        Err(std::env::VarError::NotPresent) => ObjectMarkerComponentSolver::Synchronous,
        Err(error) => return Err(error.into()),
    };
    let budgets = IterationBudgets {
        components: component_iteration_budget,
        watershed: watershed_iteration_budget,
        component_solver,
    };
    let compare_candidate = std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_CANDIDATE")
        .is_ok_and(|value| value == "1");
    let compare_solvers =
        std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS").is_ok_and(|value| value == "1");
    let compare_adversarial = std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_ADVERSARIAL")
        .is_ok_and(|value| value == "1");
    let compare_dense_checkerboard =
        std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_DENSE_CHECKERBOARD")
            .is_ok_and(|value| value == "1");
    let samples = match std::env::var("MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) if compare_solvers => 31,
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
    if let Ok(value) = std::env::var("MOTIONFORGE_OBJECT_MARKER_MEASURE_SOLVER") {
        let measured_solver = match value.as_str() {
            "synchronous" => ObjectMarkerComponentSolver::Synchronous,
            "pointer-jump" => ObjectMarkerComponentSolver::PointerJumping,
            "resident-tiled" => ObjectMarkerComponentSolver::ResidentTiled,
            _ => return Err(format!("unsupported measured solver: {value}").into()),
        };
        let extents = if compare_adversarial {
            vec![(129, 97)]
        } else {
            vec![(640, 360), (1920, 1080)]
        };
        let patterns = if compare_adversarial {
            vec![
                MaskPattern::Serpentine,
                MaskPattern::FragmentedIslands,
                MaskPattern::DenseForeground,
                MaskPattern::CheckerboardIslands,
            ]
        } else if compare_dense_checkerboard {
            vec![
                MaskPattern::DenseForeground,
                MaskPattern::CheckerboardIslands,
            ]
        } else {
            vec![MaskPattern::SparseObjects, MaskPattern::GridIslands]
        };
        println!(
            "Object Marker isolated solver benchmark; solver={measured_solver:?}, component_iterations={component_iteration_budget}, watershed_iterations={watershed_iteration_budget}, samples={samples}, warmups={WARMUPS}, parity_checks=output validation only"
        );
        let measured_budgets = IterationBudgets {
            components: component_iteration_budget,
            watershed: watershed_iteration_budget,
            component_solver: measured_solver,
        };
        for (width, height) in extents {
            for pattern in patterns.iter().copied() {
                benchmark_case(width, height, pattern, measured_budgets, settings)?;
            }
        }
        return Ok(());
    }
    if compare_solvers || compare_candidate {
        let compared_solvers = if compare_candidate {
            [
                ObjectMarkerComponentSolver::Synchronous,
                ObjectMarkerComponentSolver::ResidentTiled,
            ]
        } else {
            [
                ObjectMarkerComponentSolver::Synchronous,
                ObjectMarkerComponentSolver::PointerJumping,
            ]
        };
        let smoke = std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_SMOKE")
            .is_ok_and(|value| value == "1");
        let compare_warmups = match std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPARE_WARMUPS") {
            Ok(value) => value.parse::<usize>()?,
            Err(std::env::VarError::NotPresent) if smoke => 0,
            Err(std::env::VarError::NotPresent) => SOLVER_COMPARE_WARMUPS,
            Err(error) => return Err(error.into()),
        };
        println!(
            "Object Marker paired solver benchmark; solvers={compared_solvers:?}, component_iterations={component_iteration_budget}, watershed_iterations={watershed_iteration_budget}, samples={samples}, warmups={compare_warmups}, poll_interval_us={poll_interval_us}, smoke={smoke}, parity_checks=outside_timed_sections"
        );
        let extents = if compare_adversarial {
            vec![(129, 97)]
        } else if smoke {
            vec![(640, 360)]
        } else {
            vec![(640, 360), (1920, 1080)]
        };
        let patterns = if compare_adversarial {
            vec![
                MaskPattern::Serpentine,
                MaskPattern::FragmentedIslands,
                MaskPattern::DenseForeground,
                MaskPattern::CheckerboardIslands,
            ]
        } else if compare_dense_checkerboard {
            vec![
                MaskPattern::DenseForeground,
                MaskPattern::CheckerboardIslands,
            ]
        } else if smoke {
            vec![MaskPattern::SparseObjects]
        } else {
            vec![MaskPattern::SparseObjects, MaskPattern::GridIslands]
        };
        for (width, height) in extents {
            for pattern in patterns.iter().copied() {
                benchmark_solver_pair_case(
                    width,
                    height,
                    pattern,
                    IterationBudgets {
                        components: component_iteration_budget,
                        watershed: watershed_iteration_budget,
                        component_solver: ObjectMarkerComponentSolver::Synchronous,
                    },
                    settings,
                    compare_warmups,
                    compared_solvers,
                )?;
            }
        }
        return Ok(());
    }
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

fn benchmark_solver_pair_case(
    width: u32,
    height: u32,
    pattern: MaskPattern,
    budgets: IterationBudgets,
    settings: BenchmarkSettings,
    warmups: usize,
    solvers: [ObjectMarkerComponentSolver; 2],
) -> Result<(), Box<dyn Error>> {
    let pixels = make_mask(width, height, pattern);
    let mut sessions = [
        build_mode_session(
            width,
            height,
            IterationBudgets {
                components: budgets.components,
                watershed: budgets.watershed,
                component_solver: solvers[0],
            },
            &pixels,
            true,
        )?,
        build_mode_session(
            width,
            height,
            IterationBudgets {
                components: budgets.components,
                watershed: budgets.watershed,
                component_solver: solvers[1],
            },
            &pixels,
            true,
        )?,
    ];
    if sessions[0].descriptor != sessions[1].descriptor {
        return Err("solver comparison descriptors differ".into());
    }
    let mut times = [
        Vec::with_capacity(settings.samples),
        Vec::with_capacity(settings.samples),
    ];
    let mut prior_pair: Option<[Vec<u32>; 2]> = None;
    for iteration in 0..warmups + settings.samples {
        let order = solver_order(iteration);
        let mut pair: [Option<SampleResult>; 2] = [None, None];
        for solver in order {
            let session = &mut sessions[solver];
            let result = execute_sample(
                &mut session.session,
                session.descriptor,
                &pixels,
                session.contours,
                settings.poll_interval,
            )?;
            validate_output(&result.rings, &result.labels, width, height, pattern, true)?;
            session.last_rings = result.rings.len();
            session.last_vertices = result.rings.iter().map(|ring| ring.vertices.len()).sum();
            pair[solver] = Some(result);
        }
        let synchronous = pair[0].take().ok_or("missing synchronous sample")?;
        let pointer_jump = pair[1].take().ok_or("missing pointer-jump sample")?;
        if synchronous.labels != pointer_jump.labels || synchronous.rings != pointer_jump.rings {
            return Err(format!(
                "solver outputs differ for {:?} vs. {:?} on {} {}x{} at paired iteration {iteration}",
                solvers[0],
                solvers[1],
                pattern.name(),
                width,
                height
            )
            .into());
        }
        if iteration >= warmups {
            times[0].push(synchronous.execution_time.as_secs_f64() * 1000.0);
            times[1].push(pointer_jump.execution_time.as_secs_f64() * 1000.0);
            prior_pair = Some([synchronous.labels, pointer_jump.labels]);
        }
    }
    let sync_sorted = sorted(times[0].clone());
    let jump_sorted = sorted(times[1].clone());
    let ratios = times[0]
        .iter()
        .zip(&times[1])
        .map(|(sync, jump)| jump / sync)
        .collect::<Vec<_>>();
    let ratios_sorted = sorted(ratios.clone());
    let parity = prior_pair.ok_or("solver benchmark produced no measured pair")?;
    println!(
        "pattern={} extent={}x{} solver_a={:?} solver_a_median_ms={:.3} solver_a_p95_ms={:.3} solver_a_samples_ms={:?} solver_b={:?} solver_b_median_ms={:.3} solver_b_p95_ms={:.3} solver_b_samples_ms={:?} paired_b_over_a_ratio_median={:.3} paired_ratio_p95={:.3} paired_ratios={:?} labels_bitwise_identical={} rings_equal=true rings={} vertices={}",
        pattern.name(),
        width,
        height,
        solvers[0],
        percentile(&sync_sorted, 0.5),
        percentile(&sync_sorted, 0.95),
        times[0],
        solvers[1],
        percentile(&jump_sorted, 0.5),
        percentile(&jump_sorted, 0.95),
        times[1],
        percentile(&ratios_sorted, 0.5),
        percentile(&ratios_sorted, 0.95),
        ratios,
        parity[0] == parity[1],
        sessions[1].last_rings,
        sessions[1].last_vertices,
    );
    Ok(())
}

struct SolverBenchmarkSession {
    session: GraphSession,
    descriptor: FrameDesc,
    contours: Option<motionforge::algorithms::GpuObjectContourEdges>,
    last_rings: usize,
    last_vertices: usize,
}

fn build_mode_session(
    width: u32,
    height: u32,
    budgets: IterationBudgets,
    pixels: &[u8],
    include_contours: bool,
) -> Result<SolverBenchmarkSession, Box<dyn Error>> {
    let (graph, input, output, descriptor) =
        build_graph(width, height, pixels, budgets, include_contours)?;
    let contour_output = output.contours;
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
    Ok(SolverBenchmarkSession {
        session: GraphSession::new_outputs(graph, input, GraphOutputs::try_new(bindings)?, 1)?,
        descriptor,
        contours: contour_output,
        last_rings: 0,
        last_vertices: 0,
    })
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn solver_order(iteration: usize) -> [usize; 2] {
    if iteration.is_multiple_of(2) {
        [0, 1]
    } else {
        [1, 0]
    }
}

#[cfg(test)]
mod tests {
    use super::{MaskPattern, make_mask, solver_order};

    #[test]
    fn solver_pair_order_alternates_to_balance_device_drift() {
        assert_eq!(solver_order(0), [0, 1]);
        assert_eq!(solver_order(1), [1, 0]);
        assert_eq!(solver_order(2), [0, 1]);
        assert_eq!(solver_order(3), [1, 0]);
    }

    #[test]
    fn serpentine_benchmark_mask_is_one_four_connected_path() {
        let width = 129;
        let height = 97;
        let mask = make_mask(width, height, MaskPattern::Serpentine);
        let foreground_pixels = mask
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] == 255)
            .count();
        assert_eq!(foreground_pixels, width as usize * 49 + 48);
        assert_eq!(mask[(96 * width * 4) as usize], 255);
        assert_eq!(mask[((96 * width + width - 1) * 4) as usize], 255);

        let mut reached = vec![false; width as usize * height as usize];
        let mut pending = std::collections::VecDeque::from([0_usize]);
        reached[0] = true;
        while let Some(index) = pending.pop_front() {
            let x = index % width as usize;
            let y = index / width as usize;
            let neighbors = [
                x.checked_sub(1).map(|next_x| y * width as usize + next_x),
                (x + 1 < width as usize).then_some(y * width as usize + x + 1),
                y.checked_sub(1).map(|next_y| next_y * width as usize + x),
                (y + 1 < height as usize).then_some((y + 1) * width as usize + x),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                let byte = neighbor * 4;
                if mask[byte] == 255 && !reached[neighbor] {
                    reached[neighbor] = true;
                    pending.push_back(neighbor);
                }
            }
        }
        assert_eq!(
            reached
                .into_iter()
                .zip(mask.as_chunks::<4>().0)
                .filter(|(was_reached, pixel)| *was_reached && pixel[0] == 255)
                .count(),
            foreground_pixels,
            "all foreground pixels must form one 4-connected path"
        );
    }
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
    Serpentine,
    FragmentedIslands,
    DenseForeground,
    CheckerboardIslands,
}

impl MaskPattern {
    const fn name(self) -> &'static str {
        match self {
            Self::SparseObjects => "sparse_objects",
            Self::GridIslands => "grid_islands",
            Self::Serpentine => "serpentine_path",
            Self::FragmentedIslands => "fragmented_islands",
            Self::DenseForeground => "dense_foreground",
            Self::CheckerboardIslands => "checkerboard_islands",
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
        MaskPattern::Serpentine => {
            for y in (0..height).step_by(2) {
                for x in 0..width {
                    set_foreground(x, y);
                }
                let connector_x = if (y / 2).is_multiple_of(2) {
                    width - 1
                } else {
                    0
                };
                if y + 1 < height {
                    set_foreground(connector_x, y + 1);
                }
            }
        }
        MaskPattern::FragmentedIslands => {
            let island = 5_u32;
            let spacing = 9_u32;
            for origin_y in (4..height.saturating_sub(island)).step_by(spacing as usize) {
                for origin_x in (4..width.saturating_sub(island)).step_by(spacing as usize) {
                    for y in origin_y..origin_y + island {
                        for x in origin_x..origin_x + island {
                            set_foreground(x, y);
                        }
                    }
                }
            }
        }
        MaskPattern::DenseForeground => {
            for y in 0..height {
                for x in 0..width {
                    set_foreground(x, y);
                }
            }
        }
        MaskPattern::CheckerboardIslands => {
            let cell = 6_u32;
            let island = 5_u32;
            for origin_y in (4..height.saturating_sub(island)).step_by(cell as usize) {
                let cell_y = origin_y / cell;
                for origin_x in (4..width.saturating_sub(island)).step_by(cell as usize) {
                    let cell_x = origin_x / cell;
                    if (cell_x + cell_y).is_multiple_of(2) {
                        for y in origin_y..origin_y + island {
                            for x in origin_x..origin_x + island {
                                set_foreground(x, y);
                            }
                        }
                    }
                }
            }
        }
    }
    pixels
}

#[cfg(test)]
mod mask_pattern_tests {
    use super::{MaskPattern, make_mask};

    #[test]
    fn dense_and_checkerboard_workloads_have_distinct_adversarial_occupancy() {
        let (width, height) = (129, 97);
        let dense = make_mask(width, height, MaskPattern::DenseForeground);
        let checkerboard = make_mask(width, height, MaskPattern::CheckerboardIslands);
        let count_foreground = |pixels: &[u8]| {
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] > 0)
                .count()
        };

        assert_eq!(count_foreground(&dense), (width * height) as usize);
        let checkerboard_count = count_foreground(&checkerboard);
        assert!(checkerboard_count > 0);
        assert!(checkerboard_count < (width * height / 2) as usize);
    }
}
