use std::{
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use motionforge::{
    GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput,
    algorithms::{Glow, GlowMode},
    graph::{
        ExecutionReport, GlowNode, InputBinding, InputResource, OutputBinding, OutputResource,
        RenderGraph,
    },
    prelude::{FrameDesc, ImageDesc, TextureUsage, Timestamp},
};
use opencv::{
    core::{self, CV_32FC3, Mat, Point, Scalar, Vec3f},
    imgproc,
    prelude::{MatTraitConstManual, MatTraitManual},
};

const MATERIAL_SLOWDOWN_RATIO: f64 = 1.05;
const RGB_TOLERANCE: u8 = 2;
const ENCODE_LUT_MAX: usize = u16::MAX as usize;
const INTENSITY: f32 = 1.25;
const LUMINANCE_GATE: f32 = 0.3;

type BenchResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
struct Workload {
    width: u32,
    height: u32,
    radius: u32,
    mode: GlowMode,
}

#[derive(Clone, Copy)]
struct CpuStages {
    emission: Duration,
    gaussian: Duration,
    composite: Duration,
}

struct OpenCvGlow {
    workload: Workload,
    emission: Mat,
    halo: Mat,
    output: Vec<u8>,
    kernel: Vec<f32>,
    srgb_to_linear: [f32; 256],
    linear_to_srgb: Vec<u8>,
}

impl OpenCvGlow {
    fn new(workload: Workload) -> opencv::Result<Self> {
        let float_image = || {
            Mat::new_rows_cols_with_default(
                workload.height as i32,
                workload.width as i32,
                CV_32FC3,
                Scalar::all(0.0),
            )
        };
        let sigma = f64::from(workload.radius) / 3.0;
        let radius = workload.radius as i32;
        let weights = (-radius..=radius)
            .map(|offset| (-f64::from(offset * offset) / (2.0 * sigma * sigma)).exp())
            .collect::<Vec<_>>();
        let normalization: f64 = weights.iter().sum();
        Ok(Self {
            workload,
            emission: float_image()?,
            halo: float_image()?,
            output: vec![0; workload.width as usize * workload.height as usize * 4],
            kernel: weights
                .into_iter()
                .map(|weight| (weight / normalization) as f32)
                .collect(),
            srgb_to_linear: std::array::from_fn(|byte| decode_srgb(byte as u8) as f32),
            linear_to_srgb: (0..=ENCODE_LUT_MAX)
                .map(|index| encode_srgb(index as f64 / ENCODE_LUT_MAX as f64))
                .collect(),
        })
    }

    fn run(&mut self, rgba: &[u8]) -> opencv::Result<CpuStages> {
        let source = rgba.as_chunks::<4>().0;
        let start = Instant::now();
        for (pixel, emission) in source.iter().zip(self.emission.data_typed_mut::<Vec3f>()?) {
            let red = self.srgb_to_linear[usize::from(pixel[0])];
            let green = self.srgb_to_linear[usize::from(pixel[1])];
            let blue = self.srgb_to_linear[usize::from(pixel[2])];
            let luminance = red * 0.2126 + green * 0.7152 + blue * 0.0722;
            let alpha = if luminance >= LUMINANCE_GATE {
                f32::from(pixel[3]) * (1.0 / 255.0)
            } else {
                0.0
            };
            emission[0] = red * alpha;
            emission[1] = green * alpha;
            emission[2] = blue * alpha;
        }
        let emission = start.elapsed();
        let filter_start = Instant::now();
        let kernel = Mat::from_slice(&self.kernel)?;
        imgproc::sep_filter_2d(
            &self.emission,
            &mut self.halo,
            -1,
            &kernel,
            &kernel,
            Point::new(-1, -1),
            0.0,
            core::BORDER_REPLICATE,
        )?;
        let gaussian = filter_start.elapsed();
        let composite_start = Instant::now();
        let halo = self.halo.data_typed::<Vec3f>()?;
        let destination = self.output.as_chunks_mut::<4>().0;
        match self.workload.mode {
            GlowMode::Add => composite::<false>(
                source,
                halo,
                destination,
                &self.srgb_to_linear,
                &self.linear_to_srgb,
            ),
            GlowMode::Screen => composite::<true>(
                source,
                halo,
                destination,
                &self.srgb_to_linear,
                &self.linear_to_srgb,
            ),
        }
        Ok(CpuStages {
            emission,
            gaussian,
            composite: composite_start.elapsed(),
        })
    }
}

fn composite<const SCREEN: bool>(
    source: &[[u8; 4]],
    halo: &[Vec3f],
    destination: &mut [[u8; 4]],
    decode: &[f32; 256],
    encode: &[u8],
) {
    for ((pixel, halo), output) in source.iter().zip(halo).zip(destination) {
        if pixel[3] == 0 {
            *output = *pixel;
            continue;
        }
        output[3] = pixel[3];
        for channel in 0..3 {
            let base = decode[usize::from(pixel[channel])];
            let glow = INTENSITY * halo[channel];
            let linear = if SCREEN {
                1.0 - (1.0 - base) * (1.0 - glow.clamp(0.0, 1.0))
            } else {
                base + glow
            };
            let index = (linear.clamp(0.0, 1.0) * ENCODE_LUT_MAX as f32).round() as usize;
            output[channel] = encode[index];
        }
    }
}

fn decode_srgb(byte: u8) -> f64 {
    let value = f64::from(byte) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn encode_srgb(value: f64) -> u8 {
    let value = value.clamp(0.0, 1.0);
    let encoded = if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u8
}

fn independent_reference(input: &[u8], workload: Workload) -> Vec<u8> {
    let width = workload.width as i32;
    let height = workload.height as i32;
    let radius = workload.radius as i32;
    let sigma = f64::from(workload.radius) / 3.0;
    let offset = |x, y| (y * width + x) as usize * 4;
    let mut output = input.to_vec();
    for y in 0..height {
        for x in 0..width {
            let center = offset(x, y);
            if input[center + 3] == 0 {
                continue;
            }
            let mut emission = [0.0_f64; 3];
            let mut normalization = 0.0;
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let weight = (-f64::from(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                    normalization += weight;
                    let sample =
                        offset((x + dx).clamp(0, width - 1), (y + dy).clamp(0, height - 1));
                    let rgb = [
                        decode_srgb(input[sample]),
                        decode_srgb(input[sample + 1]),
                        decode_srgb(input[sample + 2]),
                    ];
                    let luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    if luminance >= f64::from(LUMINANCE_GATE) {
                        let gain = weight * f64::from(input[sample + 3]) / 255.0;
                        for channel in 0..3 {
                            emission[channel] += rgb[channel] * gain;
                        }
                    }
                }
            }
            for channel in 0..3 {
                let base = decode_srgb(input[center + channel]);
                let halo = f64::from(INTENSITY) * emission[channel] / normalization;
                let output_linear = match workload.mode {
                    GlowMode::Add => base + halo,
                    GlowMode::Screen => 1.0 - (1.0 - base) * (1.0 - halo.clamp(0.0, 1.0)),
                };
                output[center + channel] = encode_srgb(output_linear);
            }
        }
    }
    output
}

fn fixture(workload: Workload) -> Vec<u8> {
    let mut pixels = (0..workload.height)
        .flat_map(|y| {
            (0..workload.width).flat_map(move |x| {
                let alpha = if (x + y * 17).is_multiple_of(53) {
                    0
                } else {
                    [64, 128, 224, 255][((x + 3 * y) % 4) as usize]
                };
                [
                    (x * 19 + y * 23) as u8,
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    alpha,
                ]
            })
        })
        .collect::<Vec<_>>();
    pixels[..4].copy_from_slice(&[255, 230, 198, 255]);
    pixels[4..8].copy_from_slice(&[255, 245, 255, 0]);
    pixels
}

fn graph_session(workload: Workload) -> BenchResult<(GraphSession, FrameDesc)> {
    let mut desc = ImageDesc::rgba8_color(workload.width, workload.height)?;
    desc.texture.usage |= TextureUsage::COPY_DST;
    let mut graph = RenderGraph::new();
    let input = graph.import_image(desc.clone())?;
    let config = Glow::new(
        workload.radius,
        INTENSITY,
        Some(LUMINANCE_GATE),
        workload.mode,
    )?;
    let output = graph.attach(GlowNode::new(input, config))?;
    let session = GraphSession::new_with_inputs(
        graph,
        GraphInputs::try_new(vec![InputBinding::new(
            "image",
            InputResource::Texture(input),
        )])?,
        "image",
        GraphOutputs::try_new(vec![OutputBinding::new(
            "glow",
            OutputResource::Texture(output),
        )])?,
        1,
    )?;
    Ok((
        session,
        FrameDesc {
            image: desc.texture,
            color: desc.color,
            index: 0,
            timestamp: Timestamp(0.0),
        },
    ))
}

fn run_wgpu(
    session: &mut GraphSession,
    mut descriptor: FrameDesc,
    frame_index: usize,
    rgba: &[u8],
) -> BenchResult<(Vec<u8>, ExecutionReport)> {
    descriptor.index = frame_index as u64;
    descriptor.timestamp = Timestamp(frame_index as f64 / 24.0);
    session.submit_inputs(
        descriptor,
        &[GraphSessionInput {
            name: "image",
            pixels: rgba,
        }],
    )?;
    loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            assert_eq!(batch.descriptor, descriptor);
            let output = batch
                .outputs
                .into_iter()
                .next()
                .ok_or("missing Glow output")?;
            let GraphOutputValue::Texture {
                descriptor: result,
                pixels,
            } = output.value
            else {
                return Err("Glow returned a non-texture output".into());
            };
            assert_eq!(result.extent, descriptor.image.extent);
            assert_eq!(result.format, descriptor.image.format);
            return Ok((pixels, batch.report));
        }
        std::thread::yield_now();
    }
}

fn compare_pixels(source: &[u8], expected: &[u8], actual: &[u8], label: &str) -> u8 {
    assert_eq!(source.len(), expected.len(), "{label}");
    assert_eq!(source.len(), actual.len(), "{label}");
    let mut max_rgb = 0;
    for (index, ((source, expected), actual)) in source
        .chunks_exact(4)
        .zip(expected.chunks_exact(4))
        .zip(actual.chunks_exact(4))
        .enumerate()
    {
        assert_eq!(actual[3], source[3], "{label}: alpha at {index}");
        if source[3] == 0 {
            assert_eq!(actual, source, "{label}: hidden RGB at {index}");
        } else {
            for channel in 0..3 {
                let error = actual[channel].abs_diff(expected[channel]);
                assert!(
                    error <= RGB_TOLERANCE,
                    "{label}: pixel {index} channel {channel}, expected {}, actual {}",
                    expected[channel],
                    actual[channel]
                );
                max_rgb = max_rgb.max(error);
            }
        }
    }
    max_rgb
}

fn small_oracles() -> BenchResult<()> {
    for mode in [GlowMode::Add, GlowMode::Screen] {
        let workload = Workload {
            width: 17,
            height: 13,
            radius: 5,
            mode,
        };
        let rgba = fixture(workload);
        let expected = independent_reference(&rgba, workload);
        let mut cpu = OpenCvGlow::new(workload)?;
        cpu.run(&rgba)?;
        let opencv_error = compare_pixels(&rgba, &expected, &cpu.output, "OpenCV f64 oracle");
        let (mut gpu, descriptor) = graph_session(workload)?;
        let (actual, _) = run_wgpu(&mut gpu, descriptor, 0, &rgba)?;
        let gpu_error = compare_pixels(&rgba, &expected, &actual, "MotionForge f64 oracle");
        println!(
            "oracle=direct_f64 size=17x13 mode={mode:?} max_rgb_opencv={opencv_error} max_rgb_motionforge={gpu_error} alpha=exact hidden_rgb=exact"
        );
    }
    Ok(())
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn percentile(values: impl IntoIterator<Item = f64>, fraction: f64) -> f64 {
    let mut values = values.into_iter().collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    values[((values.len() as f64 * fraction).ceil() as usize) - 1]
}

fn sample_workload(workload: Workload, warmups: usize, sample_count: usize) -> BenchResult<bool> {
    let rgba = fixture(workload);
    let setup_start = Instant::now();
    let mut cpu = OpenCvGlow::new(workload)?;
    let cpu_setup = setup_start.elapsed();
    let setup_start = Instant::now();
    let (mut gpu, descriptor) = graph_session(workload)?;
    let gpu_setup = setup_start.elapsed();

    let mut cpu_times = Vec::with_capacity(sample_count);
    let mut gpu_times = Vec::with_capacity(sample_count);
    let mut stage_times = Vec::with_capacity(sample_count);
    let mut ratios = Vec::with_capacity(sample_count);
    let mut max_rgb = 0;
    let run_cpu = |cpu: &mut OpenCvGlow| -> BenchResult<_> {
        let start = Instant::now();
        let stages = cpu.run(black_box(&rgba))?;
        black_box(cpu.output.as_slice());
        Ok((start.elapsed(), stages))
    };
    let mut run_gpu = |index| -> BenchResult<_> {
        let start = Instant::now();
        let (pixels, report) = run_wgpu(&mut gpu, descriptor, index, black_box(&rgba))?;
        Ok((start.elapsed(), pixels, report))
    };

    for index in 0..(warmups + sample_count) {
        let ((cpu_elapsed, stages), (gpu_elapsed, actual, report)) = if index % 2 == 0 {
            (run_cpu(&mut cpu)?, run_gpu(index)?)
        } else {
            let gpu_result = run_gpu(index)?;
            (run_cpu(&mut cpu)?, gpu_result)
        };
        let rgb = compare_pixels(&rgba, &cpu.output, &actual, "matched Glow paired output");
        max_rgb = max_rgb.max(rgb);
        let measured = index >= warmups;
        if index == warmups {
            println!(
                "runtime_report width={} height={} radius={} mode={:?} submissions={:?} host_input_bytes={:?} host_output_bytes={:?} host_copies={:?} gpu_copies={:?}",
                workload.width,
                workload.height,
                workload.radius,
                workload.mode,
                report.submissions,
                report.host_input_bytes,
                report.host_output_bytes,
                report.host_copy_count,
                report.gpu_copy_count,
            );
        }
        println!(
            "sample width={} height={} radius={} mode={:?} index={index} measured={measured} order={} opencv_ms={:.6} motionforge_ms={:.6} prefilter_ms={:.6} gaussian_ms={:.6} composite_ms={:.6} max_rgb_error={rgb}",
            workload.width,
            workload.height,
            workload.radius,
            workload.mode,
            if index % 2 == 0 {
                "opencv-first"
            } else {
                "motionforge-first"
            },
            milliseconds(cpu_elapsed),
            milliseconds(gpu_elapsed),
            milliseconds(stages.emission),
            milliseconds(stages.gaussian),
            milliseconds(stages.composite),
        );
        if measured {
            cpu_times.push(cpu_elapsed);
            gpu_times.push(gpu_elapsed);
            stage_times.push(stages);
            ratios.push(gpu_elapsed.as_secs_f64() / cpu_elapsed.as_secs_f64());
        }
    }
    let cpu_median = percentile(cpu_times.iter().copied().map(milliseconds), 0.5);
    let cpu_p95 = percentile(cpu_times.iter().copied().map(milliseconds), 0.95);
    let gpu_median = percentile(gpu_times.iter().copied().map(milliseconds), 0.5);
    let gpu_p95 = percentile(gpu_times.iter().copied().map(milliseconds), 0.95);
    let median_ratio = percentile(ratios.iter().copied(), 0.5);
    let p95_ratio = percentile(ratios.iter().copied(), 0.95);
    let pixel_count = rgba.len() / 4;
    println!(
        "summary width={} height={} radius={} mode={:?} samples={sample_count} opencv_median_ms={cpu_median:.6} opencv_p95_ms={cpu_p95:.6} motionforge_median_ms={gpu_median:.6} motionforge_p95_ms={gpu_p95:.6} paired_median_ratio={median_ratio:.6} paired_p95_ratio={p95_ratio:.6} alpha=exact hidden_rgb=exact max_rgb_error={max_rgb} opencv_setup_ms={:.6} motionforge_setup_ms={:.6} opencv_prefilter_p50_ms={:.6} opencv_gaussian_p50_ms={:.6} opencv_composite_p50_ms={:.6} input_bytes={} output_bytes={} opencv_declared_f32_scratch_bytes={} motionforge_declared_f32_scratch_bytes={} motionforge_logical_upload_bytes={} motionforge_logical_readback_bytes={} motionforge_declared_dispatches=4",
        workload.width,
        workload.height,
        workload.radius,
        workload.mode,
        milliseconds(cpu_setup),
        milliseconds(gpu_setup),
        percentile(
            stage_times
                .iter()
                .map(|sample| milliseconds(sample.emission)),
            0.5
        ),
        percentile(
            stage_times
                .iter()
                .map(|sample| milliseconds(sample.gaussian)),
            0.5
        ),
        percentile(
            stage_times
                .iter()
                .map(|sample| milliseconds(sample.composite)),
            0.5
        ),
        rgba.len(),
        rgba.len(),
        pixel_count * 24,
        pixel_count * 48,
        rgba.len(),
        rgba.len(),
    );
    Ok(median_ratio <= MATERIAL_SLOWDOWN_RATIO)
}

fn main() -> BenchResult<()> {
    if cfg!(debug_assertions) || std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err(
            "run the Glow comparison in release mode with MOTIONFORGE_REQUIRE_GPU=1".into(),
        );
    }
    core::set_use_optimized(true)?;
    let opencv_version = core::get_version_string()?;
    let opencv_build = core::get_build_information()?;
    let features = opencv_build
        .split_once("CPU/HW features:")
        .map(|(_, after)| {
            after
                .lines()
                .take_while(|line| !line.trim().is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_else(|| "unreported".into());
    let backend = motionforge::wgpu::WgpuBackend::new()?;
    let adapter = backend.adapter().get_info();
    drop(backend);

    let pilot = std::env::var("MOTIONFORGE_GLOW_COMPARE_PILOT").as_deref() == Ok("1");
    let (warmups, samples) = if pilot { (1, 3) } else { (5, 31) };
    println!(
        "benchmark=glow_compare mode={} opencv={opencv_version:?} optimized=true opencv_threads={} opencv_cpu_features={features:?} adapter={:?} device={:?} backend={:?} driver={:?} os={} arch={} warmups={warmups} samples={samples} ratio_limit={MATERIAL_SLOWDOWN_RATIO:.2} timing=host_rgba8_to_completed_host_rgba8 resource_counters=declared_and_estimated",
        if pilot {
            "rejection_pilot"
        } else {
            "balanced_release"
        },
        core::get_num_threads()?,
        adapter.name,
        adapter.device,
        adapter.backend,
        adapter.driver,
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    small_oracles()?;
    let mut all_workloads_pass = true;
    for (width, height, radius) in [(640, 360, 7), (1920, 1080, 21)] {
        for mode in [GlowMode::Add, GlowMode::Screen] {
            all_workloads_pass &= sample_workload(
                Workload {
                    width,
                    height,
                    radius,
                    mode,
                },
                warmups,
                samples,
            )?;
        }
    }
    if !all_workloads_pass {
        return Err(format!("Glow exceeds the {MATERIAL_SLOWDOWN_RATIO:.2} paired median limit in at least one workload").into());
    }
    println!(
        "decision={}",
        if pilot {
            "survived_rejection_pilot"
        } else {
            "matched_parity_passed"
        }
    );
    Ok(())
}
