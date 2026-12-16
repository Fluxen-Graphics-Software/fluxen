use std::{
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use motionforge::effects::{DispatchShape, EffectContext, EffectError, EffectNode, ShaderPass};
use motionforge::graph::{
    BlendMaskFit, BlendNode, GraphInputs, GraphSessionInput, InputBinding, InputResource,
    OutputBinding, OutputResource, RenderGraph, UnaryEffectNode,
};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use motionforge::{Blend, BlendMode, GraphOutputValue, GraphOutputs, GraphSession};
use opencv::{
    core::{self, CV_8UC1, CV_8UC4, CV_32F, CV_32FC1, CV_32FC4, Mat, Scalar, Vector},
    imgproc,
    prelude::{MatTraitConst, MatTraitConstManual, MatTraitManual},
};

const WARMUPS: usize = 5;
const SAMPLES: usize = 31;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run the Blend comparison".into());
    }
    core::set_use_optimized(true)?;
    let version = core::get_version_string()?;
    let backend = motionforge::wgpu::WgpuBackend::new()?;
    let adapter = backend.adapter().get_info();
    drop(backend);
    println!(
        "benchmark=blend_mask_fit_compare opencv_version={version:?} opencv_optimized=true wgpu_backend={:?} adapter={:?} device={:?} driver={:?} warmups={WARMUPS} paired_samples={SAMPLES} fit=contain offsets=40,-12 material_slowdown_threshold=5%",
        adapter.backend, adapter.name, adapter.device, adapter.driver
    );
    for (width, height, matte_width, matte_height) in [(640, 360, 320, 180), (1920, 1080, 960, 540)]
    {
        run_workload(width, height, matte_width, matte_height)?;
    }
    Ok(())
}

fn run_workload(
    width: u32,
    height: u32,
    matte_width: u32,
    matte_height: u32,
) -> Result<(), Box<dyn Error>> {
    let background = pixels(width, height, 17);
    let foreground = pixels(width, height, 83);
    let matte = pixels(matte_width, matte_height, 149);
    let mut opencv = OpenCvBlend::new(
        width,
        height,
        matte_width,
        matte_height,
        &background,
        &foreground,
        &matte,
        40,
        -12,
    )?;
    let graph_started = Instant::now();
    let mut session = make_session(width, height, matte_width, matte_height, true)?;
    let mut two_pass_session = make_session(width, height, matte_width, matte_height, false)?;
    let graph_setup = graph_started.elapsed();
    let descriptor = frame_desc(width, height);
    let mut reference_cpu = foreground.clone();
    apply_reference_matte(
        &mut reference_cpu,
        &matte,
        width,
        height,
        matte_width,
        matte_height,
        40,
        -12,
    );
    let expected = motionforge::algorithms::blend_rgba8(
        &background,
        &reference_cpu,
        width,
        height,
        Blend::new(BlendMode::Normal, 1.0)?,
    )?;

    for warmup in 0..WARMUPS {
        opencv.run()?;
        assert_close(&expected, &opencv.output()?, 1, "OpenCV warmup")?;
        let (_, actual) = run_gpu(
            &mut session,
            frame_for_index(descriptor, warmup as u64),
            &background,
            &foreground,
            &matte,
        )?;
        assert_close(&expected, &actual, 1, "MotionForge warmup")?;
        let (_, two_pass_actual) = run_gpu(
            &mut two_pass_session,
            frame_for_index(descriptor, warmup as u64),
            &background,
            &foreground,
            &matte,
        )?;
        assert_close(&expected, &two_pass_actual, 1, "two-pass warmup")?;
    }

    let mut opencv_samples = Vec::with_capacity(SAMPLES);
    let mut motionforge_samples = Vec::with_capacity(SAMPLES);
    let mut two_pass_samples = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        if sample % 2 == 0 {
            opencv_samples.push(time_opencv(&mut opencv)?);
            two_pass_samples.push(time_gpu(
                &mut two_pass_session,
                frame_for_index(descriptor, (WARMUPS + sample) as u64),
                &background,
                &foreground,
                &matte,
                &expected,
            )?);
            motionforge_samples.push(time_gpu(
                &mut session,
                frame_for_index(descriptor, (WARMUPS + sample) as u64),
                &background,
                &foreground,
                &matte,
                &expected,
            )?);
        } else {
            motionforge_samples.push(time_gpu(
                &mut session,
                frame_for_index(descriptor, (WARMUPS + sample) as u64),
                &background,
                &foreground,
                &matte,
                &expected,
            )?);
            two_pass_samples.push(time_gpu(
                &mut two_pass_session,
                frame_for_index(descriptor, (WARMUPS + sample) as u64),
                &background,
                &foreground,
                &matte,
                &expected,
            )?);
            opencv_samples.push(time_opencv(&mut opencv)?);
        }
    }
    report(
        width,
        height,
        "opencv_remap_plus_vectorized_normal_composite",
        &opencv_samples,
    );
    report(
        width,
        height,
        "motionforge_two_pass_graphsession_upload_gpu_readback",
        &two_pass_samples,
    );
    report(
        width,
        height,
        "motionforge_graphsession_upload_gpu_readback",
        &motionforge_samples,
    );
    println!(
        "benchmark=blend_mask_fit_parity width={width} height={height} matte_width={matte_width} matte_height={matte_height} output=max_1_byte_channel_error fused_gpu_passes=1 fused_intermediate_bytes_written_and_read=0 two_pass_gpu_passes=2 two_pass_intermediate_bytes_written_and_read={} transfer_input_bytes={} fused_setup_ms={:.3} opencv_build_info={:?}",
        u64::from(width) * u64::from(height) * 8,
        background.len() + foreground.len() + matte.len(),
        graph_setup.as_secs_f64() * 1000.0,
        core::get_build_information()?
            .lines()
            .find(|line| line.contains("CPU/HW features")),
    );
    Ok(())
}

struct OpenCvBlend {
    matte_alpha: Mat,
    map_x: Mat,
    map_y: Mat,
    resized_alpha: Mat,
    resized_alpha_f32: Mat,
    background_rgb: [Mat; 3],
    background_alpha: Mat,
    foreground_rgb: [Mat; 3],
    foreground_alpha: Mat,
    one: Mat,
    inverse_alpha: Mat,
    source_weight: Mat,
    background_weight: Mat,
    output_alpha: Mat,
    source_term: Mat,
    background_term: Mat,
    numerator: Mat,
    denominator: Mat,
    output_rgb: [Mat; 3],
    output_f32: Mat,
    output_u8: Mat,
}

impl OpenCvBlend {
    #[allow(clippy::too_many_arguments)]
    fn new(
        width: u32,
        height: u32,
        matte_width: u32,
        matte_height: u32,
        background: &[u8],
        foreground: &[u8],
        matte: &[u8],
        offset_x: i32,
        offset_y: i32,
    ) -> opencv::Result<Self> {
        let rows = height as i32;
        let columns = width as i32;
        let background_rgba = mat_from_rgba(rows, columns, background)?;
        let foreground_rgba = mat_from_rgba(rows, columns, foreground)?;
        let matte_rgba = mat_from_rgba(matte_height as i32, matte_width as i32, matte)?;
        let mut matte_alpha_u8 = Mat::default();
        core::extract_channel(&matte_rgba, &mut matte_alpha_u8, 3)?;
        let mut matte_alpha = Mat::default();
        matte_alpha_u8.convert_to(&mut matte_alpha, CV_32F, 1.0 / 255.0, 0.0)?;

        let mut background_channels = Vector::<Mat>::new();
        core::split(&background_rgba, &mut background_channels)?;
        let mut foreground_channels = Vector::<Mat>::new();
        core::split(&foreground_rgba, &mut foreground_channels)?;
        let background_rgb = float_channels(&background_channels)?;
        let foreground_rgb = float_channels(&foreground_channels)?;
        let background_alpha = float_channel(background_channels.get(3)?)?;
        let foreground_alpha = float_channel(foreground_channels.get(3)?)?;
        let (map_x, map_y) =
            contain_maps(width, height, matte_width, matte_height, offset_x, offset_y)?;
        let f32_image =
            || Mat::new_rows_cols_with_default(rows, columns, CV_32FC1, Scalar::all(0.0));
        let output_f32 =
            Mat::new_rows_cols_with_default(rows, columns, CV_32FC4, Scalar::all(0.0))?;
        let output_u8 = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?;
        Ok(Self {
            matte_alpha,
            map_x,
            map_y,
            resized_alpha: Mat::new_rows_cols_with_default(
                rows,
                columns,
                CV_32FC1,
                Scalar::all(0.0),
            )?,
            resized_alpha_f32: f32_image()?,
            background_rgb,
            background_alpha,
            foreground_rgb,
            foreground_alpha,
            one: Mat::new_rows_cols_with_default(rows, columns, CV_32FC1, Scalar::all(1.0))?,
            inverse_alpha: f32_image()?,
            source_weight: f32_image()?,
            background_weight: f32_image()?,
            output_alpha: f32_image()?,
            source_term: f32_image()?,
            background_term: f32_image()?,
            numerator: f32_image()?,
            denominator: f32_image()?,
            output_rgb: [f32_image()?, f32_image()?, f32_image()?],
            output_f32,
            output_u8,
        })
    }

    fn run(&mut self) -> opencv::Result<()> {
        imgproc::remap(
            &self.matte_alpha,
            &mut self.resized_alpha,
            &self.map_x,
            &self.map_y,
            imgproc::INTER_LINEAR,
            core::BORDER_CONSTANT,
            Scalar::all(0.0),
        )?;
        core::multiply(
            &self.foreground_alpha,
            &self.resized_alpha,
            &mut self.source_weight,
            1.0,
            -1,
        )?;
        self.source_weight
            .convert_to(&mut self.resized_alpha_f32, CV_8UC1, 255.0, 0.0)?;
        self.resized_alpha_f32
            .convert_to(&mut self.source_weight, CV_32F, 1.0 / 255.0, 0.0)?;
        core::subtract(
            &self.one,
            &self.source_weight,
            &mut self.inverse_alpha,
            &core::no_array(),
            -1,
        )?;
        core::multiply(
            &self.background_alpha,
            &self.inverse_alpha,
            &mut self.background_weight,
            1.0,
            -1,
        )?;
        core::add(
            &self.source_weight,
            &self.background_weight,
            &mut self.output_alpha,
            &core::no_array(),
            -1,
        )?;
        for channel in 0..3 {
            core::multiply(
                &self.foreground_rgb[channel],
                &self.source_weight,
                &mut self.source_term,
                1.0,
                -1,
            )?;
            core::multiply(
                &self.background_rgb[channel],
                &self.background_weight,
                &mut self.background_term,
                1.0,
                -1,
            )?;
            core::add(
                &self.source_term,
                &self.background_term,
                &mut self.numerator,
                &core::no_array(),
                -1,
            )?;
            core::max(
                &self.output_alpha,
                &Mat::new_rows_cols_with_default(
                    self.output_alpha.rows(),
                    self.output_alpha.cols(),
                    CV_32FC1,
                    Scalar::all(1.0e-12),
                )?,
                &mut self.denominator,
            )?;
            core::divide2(
                &self.numerator,
                &self.denominator,
                &mut self.output_rgb[channel],
                1.0,
                -1,
            )?;
        }
        let mut channels = Vector::<Mat>::new();
        for channel in &self.output_rgb {
            channels.push(channel.clone());
        }
        channels.push(self.output_alpha.clone());
        core::merge(&channels, &mut self.output_f32)?;
        self.output_f32
            .convert_to(&mut self.output_u8, CV_8UC4, 255.0, 0.0)
    }

    fn output(&self) -> opencv::Result<Vec<u8>> {
        Ok(self.output_u8.data_bytes()?.to_vec())
    }
}

fn make_session(
    width: u32,
    height: u32,
    matte_width: u32,
    matte_height: u32,
    fused: bool,
) -> Result<GraphSession, Box<dyn Error>> {
    let texture = |w, h| {
        TextureDesc::rgba8_2d(
            w,
            h,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        )
    };
    let mut graph = RenderGraph::new();
    let background = graph.import_texture(texture(width, height))?;
    let foreground = graph.import_texture(texture(width, height))?;
    let matte = graph.import_texture(texture(matte_width, matte_height))?;
    let output = if fused {
        graph.attach(
            BlendNode::new(background, foreground, Blend::new(BlendMode::Normal, 1.0)?)
                .with_mask(matte)
                .with_mask_fit(BlendMaskFit::Contain)
                .with_mask_offset(40, -12),
        )?
    } else {
        let masked_foreground =
            graph.attach(UnaryEffectNode::new(foreground, TwoPassMatte { matte }))?;
        graph.attach(BlendNode::new(
            background,
            masked_foreground,
            Blend::new(BlendMode::Normal, 1.0)?,
        ))?
    };
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("background", InputResource::Texture(background)),
        InputBinding::new("foreground", InputResource::Texture(foreground)),
        InputBinding::new("matte", InputResource::Texture(matte)),
    ])?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "blend",
        OutputResource::Texture(output),
    )])?;
    Ok(GraphSession::new_with_inputs(
        graph,
        inputs,
        "background",
        outputs,
        1,
    )?)
}

struct TwoPassMatte {
    matte: motionforge::graph::TextureId,
}

impl EffectNode for TwoPassMatte {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: motionforge::graph::TextureId,
    ) -> Result<motionforge::graph::TextureId, EffectError> {
        let parameters = [
            1_u32.to_ne_bytes(),
            40_i32.to_ne_bytes(),
            (-12_i32).to_ne_bytes(),
            0_u32.to_ne_bytes(),
        ]
        .concat();
        context.add_shader_pass(
            ShaderPass::new(
                "benchmark.two-pass-matte",
                "motionforge.apply-mask",
                motionforge::algorithms::shaders::APPLY_MASK_WGSL,
                input,
                parameters,
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(self.matte),
        )
    }
}

fn run_gpu(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    background: &[u8],
    foreground: &[u8],
    matte: &[u8],
) -> Result<(Duration, Vec<u8>), Box<dyn Error>> {
    let started = Instant::now();
    session.submit_inputs(
        descriptor,
        &[
            GraphSessionInput {
                name: "background",
                pixels: background,
            },
            GraphSessionInput {
                name: "foreground",
                pixels: foreground,
            },
            GraphSessionInput {
                name: "matte",
                pixels: matte,
            },
        ],
    )?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            break batch;
        }
        std::thread::yield_now();
    };
    let elapsed = started.elapsed();
    let output = batch
        .outputs
        .into_iter()
        .find(|value| value.name == "blend")
        .ok_or("missing Blend output")?;
    match output.value {
        GraphOutputValue::Texture { pixels, .. } => Ok((elapsed, pixels)),
        GraphOutputValue::Buffer(_) => Err("Blend output unexpectedly used a buffer".into()),
    }
}

fn time_gpu(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    background: &[u8],
    foreground: &[u8],
    matte: &[u8],
    expected: &[u8],
) -> Result<Duration, Box<dyn Error>> {
    let (elapsed, actual) = run_gpu(session, descriptor, background, foreground, matte)?;
    assert_close(expected, &actual, 1, "MotionForge sample")?;
    black_box(actual);
    Ok(elapsed)
}

fn time_opencv(operation: &mut OpenCvBlend) -> Result<Duration, Box<dyn Error>> {
    let started = Instant::now();
    operation.run()?;
    let elapsed = started.elapsed();
    black_box(operation.output()?);
    Ok(elapsed)
}

fn assert_close(
    expected: &[u8],
    actual: &[u8],
    tolerance: u8,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err(format!("{label}: output length mismatch").into());
    }
    let mut maximum_error = 0_u8;
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let error = expected.abs_diff(*actual);
        maximum_error = maximum_error.max(error);
        if error > tolerance {
            return Err(format!(
                "{label}: byte {index} differs by {error}, maximum allowed {tolerance}"
            )
            .into());
        }
    }
    Ok(())
}

fn mat_from_rgba(rows: i32, columns: i32, pixels: &[u8]) -> opencv::Result<Mat> {
    let mut output = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?;
    output.data_bytes_mut()?.copy_from_slice(pixels);
    Ok(output)
}

fn float_channels(channels: &Vector<Mat>) -> opencv::Result<[Mat; 3]> {
    Ok([
        float_channel(channels.get(0)?)?,
        float_channel(channels.get(1)?)?,
        float_channel(channels.get(2)?)?,
    ])
}

fn float_channel(source: Mat) -> opencv::Result<Mat> {
    let mut output = Mat::default();
    source.convert_to(&mut output, CV_32F, 1.0 / 255.0, 0.0)?;
    Ok(output)
}

fn contain_maps(
    width: u32,
    height: u32,
    matte_width: u32,
    matte_height: u32,
    offset_x: i32,
    offset_y: i32,
) -> opencv::Result<(Mat, Mat)> {
    let sx = f64::from(width) / f64::from(matte_width);
    let sy = f64::from(height) / f64::from(matte_height);
    let scale = sx.min(sy);
    let fitted_width = f64::from(matte_width) * scale;
    let fitted_height = f64::from(matte_height) * scale;
    let origin_x = (f64::from(width) - fitted_width) * 0.5 + f64::from(offset_x);
    let origin_y = (f64::from(height) - fitted_height) * 0.5 + f64::from(offset_y);
    let mut xs = Vec::with_capacity((width * height) as usize);
    let mut ys = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let dx = f64::from(x) + 0.5;
            let dy = f64::from(y) + 0.5;
            if dx < origin_x
                || dy < origin_y
                || dx >= origin_x + fitted_width
                || dy >= origin_y + fitted_height
            {
                xs.push(-10_000.0_f32);
                ys.push(-10_000.0_f32);
            } else {
                xs.push(
                    (((dx - origin_x) / scale) - 0.5).clamp(0.0, f64::from(matte_width - 1)) as f32,
                );
                ys.push(
                    (((dy - origin_y) / scale) - 0.5).clamp(0.0, f64::from(matte_height - 1))
                        as f32,
                );
            }
        }
    }
    let mut map_x =
        Mat::new_rows_cols_with_default(height as i32, width as i32, CV_32FC1, Scalar::all(0.0))?;
    let mut map_y =
        Mat::new_rows_cols_with_default(height as i32, width as i32, CV_32FC1, Scalar::all(0.0))?;
    map_x.data_typed_mut::<f32>()?.copy_from_slice(&xs);
    map_y.data_typed_mut::<f32>()?.copy_from_slice(&ys);
    Ok((map_x, map_y))
}

fn apply_reference_matte(
    foreground: &mut [u8],
    matte: &[u8],
    width: u32,
    height: u32,
    matte_width: u32,
    matte_height: u32,
    offset_x: i32,
    offset_y: i32,
) {
    let sx = f64::from(width) / f64::from(matte_width);
    let sy = f64::from(height) / f64::from(matte_height);
    let scale = sx.min(sy);
    let fitted_width = f64::from(matte_width) * scale;
    let fitted_height = f64::from(matte_height) * scale;
    let origin_x = (f64::from(width) - fitted_width) * 0.5 + f64::from(offset_x);
    let origin_y = (f64::from(height) - fitted_height) * 0.5 + f64::from(offset_y);
    for y in 0..height {
        for x in 0..width {
            let dx = f64::from(x) + 0.5;
            let dy = f64::from(y) + 0.5;
            let alpha = if dx < origin_x
                || dy < origin_y
                || dx >= origin_x + fitted_width
                || dy >= origin_y + fitted_height
            {
                0.0
            } else {
                let mx = (((dx - origin_x) / scale) - 0.5).clamp(0.0, f64::from(matte_width - 1));
                let my = (((dy - origin_y) / scale) - 0.5).clamp(0.0, f64::from(matte_height - 1));
                let x0 = mx.floor() as u32;
                let y0 = my.floor() as u32;
                let x1 = (x0 + 1).min(matte_width - 1);
                let y1 = (y0 + 1).min(matte_height - 1);
                let tx = mx - f64::from(x0);
                let ty = my - f64::from(y0);
                let sample = |ix: u32, iy: u32| {
                    f64::from(matte[((iy * matte_width + ix) * 4 + 3) as usize]) / 255.0
                };
                let top = sample(x0, y0) * (1.0 - tx) + sample(x1, y0) * tx;
                let bottom = sample(x0, y1) * (1.0 - tx) + sample(x1, y1) * tx;
                top * (1.0 - ty) + bottom * ty
            };
            let index = ((y * width + x) * 4 + 3) as usize;
            foreground[index] = (f64::from(foreground[index]) * alpha).round() as u8;
        }
    }
}

fn pixels(width: u32, height: u32, seed: u8) -> Vec<u8> {
    (0..width * height)
        .flat_map(|index| {
            let value = seed.wrapping_add(index as u8);
            [
                value,
                value.wrapping_add(47),
                value.wrapping_add(101),
                value.wrapping_add(157),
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

fn report(width: u32, height: u32, implementation: &str, samples: &[Duration]) {
    let mut ordered = samples.to_vec();
    ordered.sort_unstable();
    let median = ordered[ordered.len() / 2];
    let p95 = ordered[((ordered.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(ordered.len() - 1)];
    let raw = samples
        .iter()
        .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1000.0))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "benchmark=blend_mask_fit_compare implementation={implementation} width={width} height={height} warmups={WARMUPS} paired_samples={SAMPLES} median_ms={:.6} p95_ms={:.6} raw_ms={raw}",
        median.as_secs_f64() * 1000.0,
        p95.as_secs_f64() * 1000.0
    );
}
