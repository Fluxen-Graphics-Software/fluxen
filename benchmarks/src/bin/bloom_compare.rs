use std::{
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use motionforge::{
    GraphInputs, GraphOutputValue, GraphOutputs, GraphSession, GraphSessionInput,
    algorithms::Bloom,
    graph::{
        BloomNode, ExecutionReport, InputBinding, InputResource, OutputBinding, OutputResource,
        RenderGraph,
    },
    prelude::{FrameDesc, ImageDesc, TextureUsage, Timestamp},
};
use opencv::{
    core::{self, CV_32FC3, Mat, Point, Scalar, Size, Vec3f},
    imgproc,
    prelude::{MatTraitConstManual, MatTraitManual},
};

const MATERIAL_SLOWDOWN_RATIO: f64 = 1.05;
const RGB_TOLERANCE: u8 = 2;
const ENCODE_LUT_MAX: usize = u16::MAX as usize;
const INTENSITY: f32 = 1.25;
const THRESHOLD: f32 = 0.22;
const KNEE: f32 = 0.12;

type BenchResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
struct Workload {
    width: u32,
    height: u32,
    radius: u32,
}

#[derive(Clone, Copy)]
struct CpuStages {
    emission: Duration,
    gaussian: Duration,
    reconstruction: Duration,
}

struct Level {
    width: usize,
    height: usize,
    raw: Mat,
    band: Mat,
    doubled: Mat,
}

struct OpenCvBloom {
    workload: Workload,
    levels: Vec<Level>,
    output: Vec<u8>,
    kernel: [f32; 5],
    decode: [f32; 256],
    encode: Vec<u8>,
}

fn extents(workload: Workload) -> Vec<(usize, usize)> {
    let (mut width, mut height) = (workload.width as usize, workload.height as usize);
    let mut extents = Vec::new();
    for _ in 0..=workload.radius.ilog2() {
        width = width.div_ceil(2);
        height = height.div_ceil(2);
        extents.push((width, height));
        if (width, height) == (1, 1) {
            break;
        }
    }
    extents
}

impl OpenCvBloom {
    fn new(workload: Workload) -> opencv::Result<Self> {
        let float_image = |width: usize, height: usize| {
            Mat::new_rows_cols_with_default(height as i32, width as i32, CV_32FC3, Scalar::all(0.0))
        };
        let levels = extents(workload)
            .into_iter()
            .map(|(width, height)| {
                Ok(Level {
                    width,
                    height,
                    raw: float_image(width, height)?,
                    band: float_image(width, height)?,
                    doubled: float_image(width * 2, height * 2)?,
                })
            })
            .collect::<opencv::Result<Vec<_>>>()?;
        let coefficients = [
            (-2.0_f64).exp(),
            (-0.5_f64).exp(),
            1.0,
            (-0.5_f64).exp(),
            (-2.0_f64).exp(),
        ];
        let normalization = coefficients.iter().sum::<f64>();
        Ok(Self {
            workload,
            levels,
            output: vec![0; workload.width as usize * workload.height as usize * 4],
            kernel: coefficients.map(|weight| (weight / normalization) as f32),
            decode: std::array::from_fn(|byte| decode_srgb(byte as u8) as f32),
            encode: (0..=ENCODE_LUT_MAX)
                .map(|index| encode_srgb(index as f64 / ENCODE_LUT_MAX as f64))
                .collect(),
        })
    }

    fn scratch_bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|level| level.width * level.height * 6 * 12)
            .sum()
    }

    fn run(&mut self, rgba: &[u8]) -> opencv::Result<CpuStages> {
        let source = rgba.as_chunks::<4>().0;
        let width = self.workload.width as usize;
        let height = self.workload.height as usize;
        let emission_started = Instant::now();
        let first = &mut self.levels[0];
        reduce_2x(
            width,
            height,
            |index| emit(source[index], &self.decode),
            first.raw.data_typed_mut::<Vec3f>()?,
        );
        for index in 1..self.levels.len() {
            let (finer, coarser) = self.levels.split_at_mut(index);
            let parent = &finer[index - 1];
            let input = parent.raw.data_typed::<Vec3f>()?;
            reduce_2x(
                parent.width,
                parent.height,
                |index| [input[index][0], input[index][1], input[index][2]],
                coarser[0].raw.data_typed_mut::<Vec3f>()?,
            );
        }
        let emission = emission_started.elapsed();
        let gaussian_started = Instant::now();
        let kernel = Mat::from_slice(&self.kernel)?;
        for level in &mut self.levels {
            imgproc::sep_filter_2d(
                &level.raw,
                &mut level.band,
                -1,
                &kernel,
                &kernel,
                Point::new(-1, -1),
                0.0,
                core::BORDER_REPLICATE,
            )?;
        }
        let gaussian = gaussian_started.elapsed();
        let reconstruction_started = Instant::now();
        let strength = INTENSITY / self.levels.len() as f32;
        for index in (1..self.levels.len()).rev() {
            let (finer, coarser) = self.levels.split_at_mut(index);
            let child = &mut coarser[0];
            restore_2x(child)?;
            let parent = &mut finer[index - 1];
            let restored = child.doubled.data_typed::<Vec3f>()?;
            for (row, parent_row) in parent
                .band
                .data_typed_mut::<Vec3f>()?
                .chunks_exact_mut(parent.width)
                .enumerate()
            {
                let start = row * child.width * 2;
                for (band, halo) in parent_row
                    .iter_mut()
                    .zip(&restored[start..start + parent.width])
                {
                    for channel in 0..3 {
                        band[channel] += halo[channel];
                    }
                }
            }
        }
        let first = &mut self.levels[0];
        restore_2x(first)?;
        let halo = first.doubled.data_typed::<Vec3f>()?;
        for (y, output_row) in self
            .output
            .as_chunks_mut::<4>()
            .0
            .chunks_exact_mut(width)
            .enumerate()
        {
            let halo_start = y * first.width * 2;
            let source_start = y * width;
            for ((destination, pixel), halo) in output_row
                .iter_mut()
                .zip(&source[source_start..source_start + width])
                .zip(&halo[halo_start..halo_start + width])
            {
                if pixel[3] == 0 {
                    *destination = *pixel;
                    continue;
                }
                destination[3] = pixel[3];
                for channel in 0..3 {
                    let linear =
                        self.decode[usize::from(pixel[channel])] + halo[channel] * strength;
                    let index = (linear.clamp(0.0, 1.0) * ENCODE_LUT_MAX as f32).round() as usize;
                    destination[channel] = self.encode[index];
                }
            }
        }
        Ok(CpuStages {
            emission,
            gaussian,
            reconstruction: reconstruction_started.elapsed(),
        })
    }
}

fn reduce_2x(
    width: usize,
    height: usize,
    get: impl Fn(usize) -> [f32; 3],
    destination: &mut [Vec3f],
) {
    for (y, row) in destination.chunks_exact_mut(width.div_ceil(2)).enumerate() {
        let top = y * 2 * width;
        let bottom = (y * 2 + 1).min(height - 1) * width;
        for (x, pixel) in row.iter_mut().enumerate() {
            let left = x * 2;
            let right = (left + 1).min(width - 1);
            let a = get(top + left);
            let b = get(top + right);
            let c = get(bottom + left);
            let d = get(bottom + right);
            for channel in 0..3 {
                pixel[channel] = (a[channel] + b[channel] + c[channel] + d[channel]) * 0.25;
            }
        }
    }
}

fn restore_2x(level: &mut Level) -> opencv::Result<()> {
    imgproc::resize(
        &level.band,
        &mut level.doubled,
        Size::new((level.width * 2) as i32, (level.height * 2) as i32),
        0.0,
        0.0,
        imgproc::INTER_LINEAR,
    )
}

fn emit(pixel: [u8; 4], decode: &[f32; 256]) -> [f32; 3] {
    let rgb = std::array::from_fn::<_, 3, _>(|index| decode[usize::from(pixel[index])]);
    let luminance = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
    if luminance == 0.0 {
        return [0.0; 3];
    }
    let d = luminance - THRESHOLD;
    let soft = (d + KNEE).clamp(0.0, 2.0 * KNEE);
    let extracted = d.max(0.0).max(soft * (soft / KNEE) * 0.25);
    let gain = (extracted / luminance) * (f32::from(pixel[3]) / 255.0);
    rgb.map(|channel| channel * gain)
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

struct ReferenceImage {
    width: usize,
    height: usize,
    pixels: Vec<[f64; 3]>,
}

impl ReferenceImage {
    fn make(width: usize, height: usize, mut pixel: impl FnMut(usize, usize) -> [f64; 3]) -> Self {
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                pixels.push(pixel(x, y));
            }
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn read(&self, x: isize, y: isize) -> [f64; 3] {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.pixels[y * self.width + x]
    }

    fn child(&self) -> Self {
        Self::make(self.width.div_ceil(2), self.height.div_ceil(2), |x, y| {
            let x = (x * 2) as isize;
            let y = (y * 2) as isize;
            let a = self.read(x, y);
            let b = self.read(x + 1, y);
            let c = self.read(x, y + 1);
            let d = self.read(x + 1, y + 1);
            std::array::from_fn(|channel| {
                (a[channel] + b[channel] + c[channel] + d[channel]) * 0.25
            })
        })
    }

    fn gaussian(&self) -> Self {
        Self::make(self.width, self.height, |x, y| {
            let mut total = [0.0; 3];
            let mut normalization = 0.0;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let weight = (-f64::from(dx * dx + dy * dy) / 2.0).exp();
                    let sample = self.read(x as isize + dx as isize, y as isize + dy as isize);
                    normalization += weight;
                    for channel in 0..3 {
                        total[channel] += sample[channel] * weight;
                    }
                }
            }
            total.map(|value| value / normalization)
        })
    }

    fn restore_sample(&self, x: usize, y: usize) -> [f64; 3] {
        let sx = (x as f64 + 0.5) / 2.0 - 0.5;
        let sy = (y as f64 + 0.5) / 2.0 - 0.5;
        let (x0, y0) = (sx.floor() as isize, sy.floor() as isize);
        let (fx, fy) = (sx - sx.floor(), sy - sy.floor());
        let a = self.read(x0, y0);
        let b = self.read(x0 + 1, y0);
        let c = self.read(x0, y0 + 1);
        let d = self.read(x0 + 1, y0 + 1);
        std::array::from_fn(|channel| {
            (a[channel] * (1.0 - fx) + b[channel] * fx) * (1.0 - fy)
                + (c[channel] * (1.0 - fx) + d[channel] * fx) * fy
        })
    }
}

fn independent_reference(input: &[u8], workload: Workload) -> Vec<u8> {
    let width = workload.width as usize;
    let height = workload.height as usize;
    let source = input.as_chunks::<4>().0;
    let mut emission = ReferenceImage::make(width, height, |x, y| {
        let pixel = source[y * width + x];
        let rgb = [
            decode_srgb(pixel[0]),
            decode_srgb(pixel[1]),
            decode_srgb(pixel[2]),
        ];
        let luminance = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        if luminance <= 0.0 {
            return [0.0; 3];
        }
        let knee = f64::from(KNEE);
        let excess = luminance - f64::from(THRESHOLD);
        let curve = (excess + knee).clamp(0.0, 2.0 * knee).powi(2) / (4.0 * knee);
        let energy = excess.max(curve) * f64::from(pixel[3]) / (255.0 * luminance);
        rgb.map(|value| value * energy)
    });
    let mut levels = Vec::new();
    for _ in 0..=workload.radius.ilog2() {
        emission = emission.child();
        levels.push(emission.gaussian());
        if (emission.width, emission.height) == (1, 1) {
            break;
        }
    }
    let strength = f64::from(INTENSITY) / levels.len() as f64;
    let halo = levels
        .into_iter()
        .rev()
        .reduce(|coarse, fine| {
            ReferenceImage::make(fine.width, fine.height, |x, y| {
                let finer = fine.pixels[y * fine.width + x];
                let coarse = coarse.restore_sample(x, y);
                std::array::from_fn(|channel| finer[channel] + coarse[channel])
            })
        })
        .expect("Bloom always has its initial half-resolution level");

    let mut output = input.to_vec();
    for (index, (input, output)) in source.iter().zip(output.as_chunks_mut::<4>().0).enumerate() {
        if input[3] != 0 {
            let halo = halo.restore_sample(index % width, index / width);
            for channel in 0..3 {
                output[channel] =
                    encode_srgb(decode_srgb(input[channel]) + strength * halo[channel]);
            }
        }
    }
    output
}

fn gpu_scratch_bytes(workload: Workload) -> usize {
    let levels = extents(workload);
    let level_pixels = levels
        .iter()
        .map(|(width, height)| width * height)
        .sum::<usize>();
    let coarsest_pixels = levels.last().map_or(0, |(width, height)| width * height);
    (level_pixels * 4 - coarsest_pixels) * 16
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
    if pixels.len() >= 8 {
        pixels[4..8].copy_from_slice(&[255, 245, 255, 0]);
    }
    pixels
}

fn graph_session(workload: Workload) -> BenchResult<(GraphSession, FrameDesc)> {
    let mut desc = ImageDesc::rgba8_color(workload.width, workload.height)?;
    desc.texture.usage |= TextureUsage::COPY_DST;
    let mut graph = RenderGraph::new();
    let input = graph.import_image(desc.clone())?;
    let config = Bloom::new(workload.radius, INTENSITY, THRESHOLD, KNEE)?;
    let output = graph.attach(BloomNode::new(input, config))?;
    let session = GraphSession::new_with_inputs(
        graph,
        GraphInputs::try_new(vec![InputBinding::new(
            "image",
            InputResource::Texture(input),
        )])?,
        "image",
        GraphOutputs::try_new(vec![OutputBinding::new(
            "bloom",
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
                .ok_or("missing Bloom output")?;
            let GraphOutputValue::Texture {
                descriptor: result,
                pixels,
            } = output.value
            else {
                return Err("Bloom returned a non-texture output".into());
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
    for (width, height, radius) in [(17, 13, 8), (1, 17, 8), (1, 1, 32)] {
        let workload = Workload {
            width,
            height,
            radius,
        };
        let rgba = fixture(workload);
        let expected = independent_reference(&rgba, workload);
        let mut cpu = OpenCvBloom::new(workload)?;
        cpu.run(&rgba)?;
        let opencv_error = compare_pixels(&rgba, &expected, &cpu.output, "OpenCV f64 oracle");
        let (mut gpu, descriptor) = graph_session(workload)?;
        let (actual, _) = run_wgpu(&mut gpu, descriptor, 0, &rgba)?;
        let gpu_error = compare_pixels(&rgba, &expected, &actual, "MotionForge f64 oracle");
        println!(
            "oracle=direct_f64 size={width}x{height} radius={radius} max_rgb_opencv={opencv_error} max_rgb_motionforge={gpu_error} alpha=exact hidden_rgb=exact"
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
    let mut cpu = OpenCvBloom::new(workload)?;
    let cpu_setup = setup_start.elapsed();
    let setup_start = Instant::now();
    let (mut gpu, descriptor) = graph_session(workload)?;
    let gpu_setup = setup_start.elapsed();

    let mut cpu_times = Vec::with_capacity(sample_count);
    let mut gpu_times = Vec::with_capacity(sample_count);
    let mut stage_times = Vec::with_capacity(sample_count);
    let mut ratios = Vec::with_capacity(sample_count);
    let mut max_rgb = 0;
    let run_cpu = |cpu: &mut OpenCvBloom| -> BenchResult<_> {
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
        let rgb = compare_pixels(&rgba, &cpu.output, &actual, "matched Bloom paired output");
        max_rgb = max_rgb.max(rgb);
        let measured = index >= warmups;
        if index == warmups {
            println!(
                "runtime_report width={} height={} radius={} submissions={:?} host_input_bytes={:?} host_output_bytes={:?} host_copies={:?} gpu_copies={:?}",
                workload.width,
                workload.height,
                workload.radius,
                report.submissions,
                report.host_input_bytes,
                report.host_output_bytes,
                report.host_copy_count,
                report.gpu_copy_count,
            );
        }
        println!(
            "sample width={} height={} radius={} index={index} measured={measured} order={} opencv_ms={:.6} motionforge_ms={:.6} prefilter_ms={:.6} gaussian_ms={:.6} reconstruct_composite_ms={:.6} max_rgb_error={rgb}",
            workload.width,
            workload.height,
            workload.radius,
            if index % 2 == 0 {
                "opencv-first"
            } else {
                "motionforge-first"
            },
            milliseconds(cpu_elapsed),
            milliseconds(gpu_elapsed),
            milliseconds(stages.emission),
            milliseconds(stages.gaussian),
            milliseconds(stages.reconstruction),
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
    println!(
        "summary width={} height={} radius={} samples={sample_count} opencv_median_ms={cpu_median:.6} opencv_p95_ms={cpu_p95:.6} motionforge_median_ms={gpu_median:.6} motionforge_p95_ms={gpu_p95:.6} paired_median_ratio={median_ratio:.6} paired_p95_ratio={p95_ratio:.6} alpha=exact hidden_rgb=exact max_rgb_error={max_rgb} opencv_setup_ms={:.6} motionforge_setup_ms={:.6} opencv_prefilter_p50_ms={:.6} opencv_gaussian_p50_ms={:.6} opencv_reconstruct_composite_p50_ms={:.6} input_bytes={} output_bytes={} opencv_declared_f32_scratch_bytes={} motionforge_declared_f32_scratch_bytes={} motionforge_logical_upload_bytes={} motionforge_logical_readback_bytes={} motionforge_declared_dispatches={} levels={}",
        workload.width,
        workload.height,
        workload.radius,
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
                .map(|sample| milliseconds(sample.reconstruction)),
            0.5
        ),
        rgba.len(),
        rgba.len(),
        cpu.scratch_bytes(),
        gpu_scratch_bytes(workload),
        rgba.len(),
        rgba.len(),
        4 * cpu.levels.len(),
        cpu.levels.len(),
    );
    Ok(median_ratio <= MATERIAL_SLOWDOWN_RATIO)
}

fn main() -> BenchResult<()> {
    if cfg!(debug_assertions) || std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err(
            "run the Bloom comparison in release mode with MOTIONFORGE_REQUIRE_GPU=1".into(),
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

    let pilot = std::env::var("MOTIONFORGE_BLOOM_COMPARE_PILOT").as_deref() == Ok("1");
    let (warmups, samples) = if pilot { (1, 3) } else { (5, 31) };
    println!(
        "benchmark=bloom_compare mode={} opencv={opencv_version:?} optimized=true opencv_threads={} opencv_cpu_features={features:?} adapter={:?} device={:?} backend={:?} driver={:?} os={} arch={} warmups={warmups} samples={samples} ratio_limit={MATERIAL_SLOWDOWN_RATIO:.2} timing=host_rgba8_to_completed_host_rgba8 resource_counters=declared_and_estimated",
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
    for (width, height, radius) in [(640, 360, 8), (1920, 1080, 32)] {
        all_workloads_pass &= sample_workload(
            Workload {
                width,
                height,
                radius,
            },
            warmups,
            samples,
        )?;
    }
    if !all_workloads_pass {
        return Err(format!("Bloom exceeds the {MATERIAL_SLOWDOWN_RATIO:.2} paired median limit in at least one workload").into());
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
