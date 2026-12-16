use std::{
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use motionforge::algorithms::{Exposure, exposure_rgba8};
use motionforge::graph::{
    ExposureNode, GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue, RenderGraph,
};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use motionforge::{GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput};
use opencv::{
    core::{self, CV_8UC3, CV_8UC4, Mat, Scalar},
    prelude::{MatTraitConst, MatTraitConstManual, MatTraitManual},
};

const WARMUPS: usize = 5;
const PAIRED_SAMPLES: usize = 31;
const EXPOSURE_STOPS: [f32; 2] = [1.0, 0.5];
const RGB_LEVELS: [u8; 8] = [17, 43, 71, 89, 127, 173, 211, 239];

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run the Exposure comparison".into());
    }
    core::set_use_optimized(true)?;
    let opencv_version = core::get_version_string()?;
    let opencv_cpu_features = opencv_cpu_feature_summary()?;
    let backend_probe = motionforge::wgpu::WgpuBackend::new()?;
    let adapter = backend_probe.adapter().get_info();
    drop(backend_probe);
    println!(
        "benchmark=exposure_compare classification=exploratory_unmatched_boundary opencv_version={opencv_version:?} opencv_optimized=true opencv_threads={} opencv_cpu_features={opencv_cpu_features:?} wgpu_backend={:?} adapter={:?} device={:?} driver={:?} driver_info={:?} os={} arch={} release=true warmups={WARMUPS} paired_samples={PAIRED_SAMPLES} pairing=alternating material_slowdown_threshold=5% open_cv_boundary=host_resident_conversion_rgba_reassembly_and_output_copy motionforge_boundary=GraphSession_upload_dispatch_readback keyframe_parse_binding_evaluator_measured=false resource_counters=logical_payload_estimates",
        core::get_num_threads()?,
        adapter.backend,
        adapter.name,
        adapter.device,
        adapter.driver,
        adapter.driver_info,
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    for (width, height) in [(640, 360), (1920, 1080)] {
        for stops in EXPOSURE_STOPS {
            compare_exposure(width, height, stops, &opencv_cpu_features)?;
        }
        compare_static_and_varying_snapshots(width, height)?;
    }
    Ok(())
}

fn compare_exposure(
    width: u32,
    height: u32,
    stops: f32,
    opencv_cpu_features: &str,
) -> Result<(), Box<dyn Error>> {
    let input = fixture(width, height);
    let config = Exposure::new(stops)?;
    let expected = exposure_rgba8(&input, width, height, config)?;

    let setup_start = Instant::now();
    let mut opencv = OpenCvExposure::new(width, height, &input, stops)?;
    let opencv_setup = setup_start.elapsed();
    let graph_setup_start = Instant::now();
    let (mut session, _parameter) = make_session(width, height, stops)?;
    let graph_setup = graph_setup_start.elapsed();

    // Exact parity is a prerequisite. A mismatch rejects this comparator workload before timing.
    opencv.run()?;
    assert_exact(&expected, &opencv.output()?, "OpenCV Exposure parity")?;
    let frame = frame_desc(width, height);
    for index in 0..WARMUPS as u64 {
        let actual = run_gpu(&mut session, frame_for_index(frame, index), &input, None)?;
        assert_gpu_close(&expected, &actual, "MotionForge Exposure warmup")?;
    }
    for _ in 0..WARMUPS {
        opencv.run()?;
        assert_exact(&expected, &opencv.output()?, "OpenCV Exposure warmup")?;
    }

    let mut opencv_samples = Vec::with_capacity(PAIRED_SAMPLES);
    let mut motionforge_samples = Vec::with_capacity(PAIRED_SAMPLES);
    let mut paired_deltas = Vec::with_capacity(PAIRED_SAMPLES);
    for sample in 0..PAIRED_SAMPLES {
        let descriptor = frame_for_index(frame, (WARMUPS + sample) as u64);
        let (opencv_elapsed, motionforge_elapsed) = if sample % 2 == 0 {
            let opencv_elapsed = time_opencv(&mut opencv, &expected, sample)?;
            let motionforge_elapsed =
                time_gpu(&mut session, descriptor, &input, None, &expected, sample)?;
            (opencv_elapsed, motionforge_elapsed)
        } else {
            let motionforge_elapsed =
                time_gpu(&mut session, descriptor, &input, None, &expected, sample)?;
            let opencv_elapsed = time_opencv(&mut opencv, &expected, sample)?;
            (opencv_elapsed, motionforge_elapsed)
        };
        opencv_samples.push(opencv_elapsed);
        motionforge_samples.push(motionforge_elapsed);
        paired_deltas
            .push(motionforge_elapsed.as_nanos() as i128 - opencv_elapsed.as_nanos() as i128);
    }

    report_samples(
        width,
        height,
        stops,
        "opencv_host_resident_convert_and_rgba_reassembly",
        &opencv_samples,
    );
    report_samples(
        width,
        height,
        stops,
        "motionforge_graphsession_upload_dispatch_readback",
        &motionforge_samples,
    );
    println!(
        "workload={width}x{height} stops={stops} input_payload_bytes={} output_payload_bytes={} opencv_resident_payload_estimate_bytes={} opencv_scratch_payload_estimate_bytes={} opencv_output_mat_payload_estimate_bytes={} opencv_scratch_is_subset_of_resident=true motionforge_upload_payload_estimate_bytes={} motionforge_readback_payload_estimate_bytes={} motionforge_persistent_texture_estimate_bytes={} motionforge_intermediate_bytes=0 motionforge_dispatches=1 opencv_setup_ms={:.3} motionforge_graph_session_setup_ms={:.3} comparator_boundary_matched=false opencv_cpu_oracle_parity=exact motionforge_cpu_oracle_rgb_tolerance_bytes=1 motionforge_alpha_parity=exact opencv_build_cpu_features={:?} parameter_registered=true",
        input.len(),
        expected.len(),
        opencv.resident_bytes(),
        opencv.scratch_bytes(),
        opencv.output_bytes(),
        input.len(),
        expected.len(),
        input.len() + expected.len(),
        milliseconds(opencv_setup),
        milliseconds(graph_setup),
        opencv_cpu_features,
    );
    println!(
        "paired_motionforge_minus_opencv_median_ms={:.3} paired_motionforge_minus_opencv_p95_ms={:.3} raw_paired_delta_ms={}",
        percentile_signed_ms(&paired_deltas, 0.5),
        percentile_signed_ms(&paired_deltas, 0.95),
        paired_deltas
            .iter()
            .map(|value| format!("{:.3}", *value as f64 / 1_000_000.0))
            .collect::<Vec<_>>()
            .join(","),
    );
    Ok(())
}

fn compare_static_and_varying_snapshots(width: u32, height: u32) -> Result<(), Box<dyn Error>> {
    let input = fixture(width, height);
    let setup_start = Instant::now();
    let (mut session, parameter) = make_session(width, height, 0.0)?;
    let setup = setup_start.elapsed();
    let expected_static = exposure_rgba8(&input, width, height, Exposure::new(0.0)?)?;
    let frame = frame_desc(width, height);
    for index in 0..WARMUPS as u64 {
        let static_pixels = run_gpu(
            &mut session,
            frame_for_index(frame, index * 2),
            &input,
            None,
        )?;
        assert_gpu_close(&expected_static, &static_pixels, "static Exposure warmup")?;
        let stops = varying_stops(index as usize);
        let expected = exposure_rgba8(&input, width, height, Exposure::new(stops)?)?;
        let output = run_gpu(
            &mut session,
            frame_for_index(frame, index * 2 + 1),
            &input,
            Some(GraphParameterSnapshot::try_new(vec![
                GraphParameterUpdate::new(parameter, GraphParameterValue::F32(stops)),
            ])?),
        )?;
        assert_gpu_close(&expected, &output, "varying Exposure warmup")?;
    }

    let mut static_samples = Vec::with_capacity(PAIRED_SAMPLES);
    let mut varying_samples = Vec::with_capacity(PAIRED_SAMPLES);
    let mut snapshot_setup_samples = Vec::with_capacity(PAIRED_SAMPLES);
    let mut paired_deltas = Vec::with_capacity(PAIRED_SAMPLES);
    for pair in 0..PAIRED_SAMPLES {
        let static_index = (WARMUPS + pair) as u64 * 2;
        let varying_index = static_index + 1;
        let stops = varying_stops(pair);
        let expected = exposure_rgba8(&input, width, height, Exposure::new(stops)?)?;
        let (static_elapsed, varying_elapsed, dynamic_creation) = if pair % 2 == 0 {
            let static_elapsed = time_gpu(
                &mut session,
                frame_for_index(frame, static_index),
                &input,
                None,
                &expected_static,
                pair,
            )?;
            let start = Instant::now();
            let dynamic_snapshot =
                GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
                    parameter,
                    GraphParameterValue::F32(stops),
                )])?;
            let dynamic_creation = start.elapsed();
            let varying_elapsed = time_gpu(
                &mut session,
                frame_for_index(frame, varying_index),
                &input,
                Some(dynamic_snapshot),
                &expected,
                pair,
            )?;
            (static_elapsed, varying_elapsed, dynamic_creation)
        } else {
            let start = Instant::now();
            let dynamic_snapshot =
                GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
                    parameter,
                    GraphParameterValue::F32(stops),
                )])?;
            let dynamic_creation = start.elapsed();
            let varying_elapsed = time_gpu(
                &mut session,
                frame_for_index(frame, varying_index),
                &input,
                Some(dynamic_snapshot),
                &expected,
                pair,
            )?;
            let static_elapsed = time_gpu(
                &mut session,
                frame_for_index(frame, static_index),
                &input,
                None,
                &expected_static,
                pair,
            )?;
            (static_elapsed, varying_elapsed, dynamic_creation)
        };
        static_samples.push(static_elapsed);
        varying_samples.push(varying_elapsed);
        snapshot_setup_samples.push(dynamic_creation);
        paired_deltas.push(varying_elapsed.as_nanos() as i128 - static_elapsed.as_nanos() as i128);
    }
    println!(
        "benchmark=exposure_snapshot_transport_pilot workload={width}x{height} warmups={WARMUPS} paired_samples={PAIRED_SAMPLES} setup_ms={:.3} graph_sessions=1 graph_rebuilds_per_frame=0 pipeline_rebuilds_per_frame=0 snapshot_payload_estimate_bytes=4 input_payload_bytes={} output_payload_bytes={} dispatches_per_frame=1 keyframe_parse_binding_evaluator_measured=false",
        milliseconds(setup),
        input.len(),
        expected_static.len(),
    );
    report_simple("static_parameter", &static_samples);
    report_simple("varying_snapshot", &varying_samples);
    println!(
        "snapshot_construction_median_us={:.3} paired_varying_minus_static_median_ms={:.3} paired_varying_minus_static_p95_ms={:.3} raw_snapshot_construction_us={} raw_paired_delta_ms={}",
        percentile(&snapshot_setup_samples, 0.5) * 1000.0,
        percentile_signed_ms(&paired_deltas, 0.5),
        percentile_signed_ms(&paired_deltas, 0.95),
        raw_milliseconds(&snapshot_setup_samples),
        paired_deltas
            .iter()
            .map(|value| format!("{:.3}", *value as f64 / 1_000_000.0))
            .collect::<Vec<_>>()
            .join(","),
    );
    Ok(())
}

struct OpenCvExposure {
    rgb: Mat,
    alpha: Mat,
    scaled_rgb: Mat,
    output_rgba: Mat,
    gain: f64,
}

impl OpenCvExposure {
    fn new(width: u32, height: u32, rgba: &[u8], stops: f32) -> opencv::Result<Self> {
        let rows = height as i32;
        let columns = width as i32;
        let mut rgb = Mat::new_rows_cols_with_default(rows, columns, CV_8UC3, Scalar::all(0.0))?;
        let mut alpha = Mat::new_rows_cols_with_default(
            rows,
            columns,
            opencv::core::CV_8UC1,
            Scalar::all(0.0),
        )?;
        let mut rgb_bytes = Vec::with_capacity((width * height * 3) as usize);
        let mut alpha_bytes = Vec::with_capacity((width * height) as usize);
        let (pixels, remainder) = rgba.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(opencv::Error::new(
                core::StsBadArg,
                "Exposure input must contain complete RGBA pixels",
            ));
        }
        for pixel in pixels {
            rgb_bytes.extend_from_slice(&pixel[..3]);
            alpha_bytes.push(pixel[3]);
        }
        rgb.data_bytes_mut()?.copy_from_slice(&rgb_bytes);
        alpha.data_bytes_mut()?.copy_from_slice(&alpha_bytes);
        Ok(Self {
            rgb,
            alpha,
            scaled_rgb: Mat::new_rows_cols_with_default(rows, columns, CV_8UC3, Scalar::all(0.0))?,
            output_rgba: Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?,
            gain: f64::from(2.0_f32.powf(stops)),
        })
    }

    fn run(&mut self) -> opencv::Result<()> {
        self.rgb
            .convert_to(&mut self.scaled_rgb, CV_8UC3, self.gain, 0.0)?;
        core::mix_channels(&self.scaled_rgb, &mut self.output_rgba, &[0, 0, 1, 1, 2, 2])?;
        core::insert_channel(&self.alpha, &mut self.output_rgba, 3)
    }

    fn output(&self) -> opencv::Result<Vec<u8>> {
        Ok(self.output_rgba.data_bytes()?.to_vec())
    }

    fn resident_bytes(&self) -> usize {
        self.rgb.total() * 3
            + self.alpha.total()
            + self.scaled_rgb.total() * 3
            + self.output_rgba.total() * 4
    }

    fn scratch_bytes(&self) -> usize {
        self.scaled_rgb.total() * 3
    }

    fn output_bytes(&self) -> usize {
        self.output_rgba.total() * 4
    }
}

fn make_session(
    width: u32,
    height: u32,
    stops: f32,
) -> Result<(GraphSession, motionforge::graph::GraphParameterId), Box<dyn Error>> {
    let texture = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let config = Exposure::new(stops)?;
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture)?;
    let output = graph.attach(ExposureNode::with_animatable_stops(input, config))?;
    let parameter = graph
        .parameters_for_output(output)
        .into_iter()
        .find(|slot| slot.name == "exposure.stops")
        .ok_or("Exposure did not register the frame-varying stops parameter")?
        .id;
    let inputs = GraphInputs::try_new(vec![motionforge::graph::InputBinding::new(
        "image",
        motionforge::graph::InputResource::Texture(input),
    )])?;
    let outputs = GraphOutputs::try_new(vec![motionforge::graph::OutputBinding::new(
        "image",
        motionforge::graph::OutputResource::Texture(output),
    )])?;
    let session = GraphSession::new_with_inputs(graph, inputs, "image", outputs, 1)?;
    Ok((session, parameter))
}

fn run_gpu(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    pixels: &[u8],
    snapshot: Option<GraphParameterSnapshot>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let inputs = [GraphSessionInput {
        name: "image",
        pixels,
    }];
    if let Some(snapshot) = snapshot {
        session.submit_inputs_with_parameters(descriptor, &inputs, snapshot)?;
    } else {
        session.submit_inputs(descriptor, &inputs)?;
    }
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            break batch;
        }
        std::thread::yield_now();
    };
    let output = batch
        .outputs
        .into_iter()
        .find(|output| output.name == "image")
        .ok_or("Exposure output was not returned")?;
    match output.value {
        GraphOutputValue::Texture { pixels, .. } => Ok(pixels),
        GraphOutputValue::Buffer(_) => Err("Exposure output unexpectedly used a buffer".into()),
    }
}

fn time_gpu(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    pixels: &[u8],
    snapshot: Option<GraphParameterSnapshot>,
    expected: &[u8],
    sample: usize,
) -> Result<Duration, Box<dyn Error>> {
    let started = Instant::now();
    let actual = run_gpu(session, descriptor, pixels, snapshot)?;
    let elapsed = started.elapsed();
    assert_gpu_close(expected, &actual, &format!("MotionForge sample {sample}"))?;
    black_box(actual);
    Ok(elapsed)
}

fn time_opencv(
    operation: &mut OpenCvExposure,
    expected: &[u8],
    sample: usize,
) -> Result<Duration, Box<dyn Error>> {
    let started = Instant::now();
    operation.run()?;
    let output = operation.output()?;
    let elapsed = started.elapsed();
    assert_exact(expected, &output, &format!("OpenCV sample {sample}"))?;
    black_box(output);
    Ok(elapsed)
}

fn fixture(width: u32, height: u32) -> Vec<u8> {
    (0..width * height)
        .flat_map(|index| {
            let x = index as usize;
            [
                RGB_LEVELS[x % RGB_LEVELS.len()],
                RGB_LEVELS[(x / 3 + 2) % RGB_LEVELS.len()],
                RGB_LEVELS[(x / 7 + 5) % RGB_LEVELS.len()],
                (x.wrapping_mul(37) % 256) as u8,
            ]
        })
        .collect()
}

fn frame_desc(width: u32, height: u32) -> FrameDesc {
    FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn frame_for_index(mut descriptor: FrameDesc, index: u64) -> FrameDesc {
    descriptor.index = index;
    descriptor.timestamp = Timestamp(index as f64 / 24.0);
    descriptor
}

fn assert_exact(expected: &[u8], actual: &[u8], label: &str) -> Result<(), Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err(format!(
            "{label}: output size {} != expected {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    if let Some((index, (expected, actual))) = expected
        .iter()
        .zip(actual)
        .enumerate()
        .find(|(_, (expected, actual))| expected != actual)
    {
        return Err(
            format!("{label}: byte {index} differs: expected {expected}, got {actual}").into(),
        );
    }
    Ok(())
}

fn assert_gpu_close(expected: &[u8], actual: &[u8], label: &str) -> Result<(), Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err(format!("{label}: output size mismatch").into());
    }
    let mut maximum_rgb_error = 0_u8;
    for (index, (&expected, &actual)) in expected.iter().zip(actual).enumerate() {
        if index % 4 == 3 {
            if expected != actual {
                return Err(format!("{label}: alpha differs at byte {index}").into());
            }
        } else {
            maximum_rgb_error = maximum_rgb_error.max(expected.abs_diff(actual));
        }
    }
    if maximum_rgb_error > 1 {
        return Err(format!("{label}: RGB max error {maximum_rgb_error} exceeds one byte").into());
    }
    Ok(())
}

fn varying_stops(index: usize) -> f32 {
    [-0.75, -0.25, 0.25, 0.75][index % 4]
}

fn report_samples(width: u32, height: u32, stops: f32, implementation: &str, values: &[Duration]) {
    println!(
        "benchmark=exposure_compare workload={width}x{height} stops={stops} implementation={implementation} samples={} median_ms={:.3} p95_ms={:.3} raw_ms={}",
        values.len(),
        percentile(values, 0.5),
        percentile(values, 0.95),
        raw_milliseconds(values),
    );
}

fn report_simple(label: &str, values: &[Duration]) {
    println!(
        "{label} median_ms={:.3} p95_ms={:.3} raw_ms={}",
        percentile(values, 0.5),
        percentile(values, 0.95),
        raw_milliseconds(values),
    );
}

fn percentile(values: &[Duration], fraction: f64) -> f64 {
    let mut sorted = values
        .iter()
        .map(|value| milliseconds(*value))
        .collect::<Vec<_>>();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len().saturating_sub(1));
    sorted[index]
}

fn percentile_signed_ms(values: &[i128], fraction: f64) -> f64 {
    let mut sorted = values
        .iter()
        .map(|value| *value as f64 / 1_000_000.0)
        .collect::<Vec<_>>();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len().saturating_sub(1));
    sorted[index]
}

fn raw_milliseconds(values: &[Duration]) -> String {
    values
        .iter()
        .map(|value| format!("{:.3}", milliseconds(*value)))
        .collect::<Vec<_>>()
        .join(",")
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn opencv_cpu_feature_summary() -> Result<String, Box<dyn Error>> {
    let build_info = core::get_build_information()?;
    let Some((_, feature_lines)) = build_info.split_once("CPU/HW features:") else {
        return Ok("unreported".into());
    };
    let summary = feature_lines
        .lines()
        .take_while(|line| !line.trim().is_empty())
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" ");
    Ok(if summary.is_empty() {
        "unreported".into()
    } else {
        summary
    })
}
