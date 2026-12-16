use std::error::Error;
use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::graph::{
    GraphInputs, GraphSessionInput, InputBinding, InputResource, OutputBinding, OutputResource,
    RenderGraph,
};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use motionforge::{
    GraphOutputValue, GraphOutputs, GraphSession,
    algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource},
    effects::ShaderEffect,
};
use opencv::core::{self, CV_8UC4, Mat, Scalar, Vector};
use opencv::prelude::{MatTraitConstManual, MatTraitManual};

const WARMUPS: usize = 5;
const SAMPLES: usize = 31;
const OUTPUT_MAP: [i32; 8] = [6, 0, 3, 1, 8, 2, 12, 3];
const INVERT_SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(1.0) - pixel);
}
"#;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU comparison".into());
    }

    core::set_use_optimized(true)?;
    let opencv_version = core::get_version_string()?;
    let adapter_probe = motionforge::wgpu::WgpuBackend::new()?;
    let adapter = adapter_probe.adapter().get_info();
    drop(adapter_probe);
    println!(
        "benchmark=shuffle_compare opencv_version={} opencv_optimized=true wgpu_backend={} adapter={:?} device={} driver={} driver_info={:?} os={} arch={} warmups={} paired_samples={} mapping={:?}",
        opencv_version,
        std::env::var("WGPU_BACKEND").unwrap_or_else(|_| "default".to_owned()),
        adapter.backend,
        adapter.name,
        adapter.driver,
        adapter.driver_info,
        std::env::consts::OS,
        std::env::consts::ARCH,
        WARMUPS,
        SAMPLES,
        OUTPUT_MAP,
    );

    for (width, height) in [(640, 360), (1920, 1080)] {
        run_workload(width, height)?;
    }
    Ok(())
}

fn run_workload(width: u32, height: u32) -> Result<(), Box<dyn Error>> {
    let primary_pixels = make_pixels(width, height, 11);
    let secondary_pixels = make_pixels(width, height, 97);
    let expected = expected_pixels(&primary_pixels, &secondary_pixels);
    let mut opencv = OpenCvShuffle::new(width, height, &primary_pixels, &secondary_pixels)?;
    let mut opencv_chain =
        OpenCvShuffleInvert::new(width, height, &primary_pixels, &secondary_pixels)?;
    let graph_start = Instant::now();
    let mut session = make_session(width, height)?;
    let mut chain_session = make_chain_session(width, height)?;
    let graph_setup = graph_start.elapsed();
    let frame = frame_desc(width, height);
    let chain_expected = expected.iter().map(|value| 255 - value).collect::<Vec<_>>();

    for warmup in 0..WARMUPS {
        opencv.run()?;
        assert_eq!(opencv.output()?, expected, "OpenCV warmup {warmup}");
        let (gpu_elapsed, gpu_output) = run_gpu(
            &mut session,
            frame_for_index(frame, warmup as u64),
            &primary_pixels,
            &secondary_pixels,
            "shuffle",
        )?;
        assert_eq!(gpu_output, expected, "MotionForge GPU warmup {warmup}");
        black_box(gpu_elapsed);
        opencv_chain.run()?;
        assert_eq!(
            opencv_chain.output()?,
            chain_expected,
            "OpenCV chained warmup {warmup}"
        );
        let (_, chained_gpu_output) = run_gpu(
            &mut chain_session,
            frame_for_index(frame, warmup as u64),
            &primary_pixels,
            &secondary_pixels,
            "inverted",
        )?;
        assert_eq!(
            chained_gpu_output, chain_expected,
            "MotionForge chained warmup {warmup}"
        );
    }

    let mut opencv_samples = Vec::with_capacity(SAMPLES);
    let mut motionforge_samples = Vec::with_capacity(SAMPLES);
    let mut opencv_shuffle_stage = Vec::with_capacity(SAMPLES);
    let mut opencv_invert_stage = Vec::with_capacity(SAMPLES);
    let mut opencv_chain_total = Vec::with_capacity(SAMPLES);
    let mut motionforge_chain_total = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        let frame = frame_for_index(frame, (WARMUPS + sample) as u64);
        if sample % 2 == 0 {
            let (opencv_elapsed, opencv_output) = time_opencv(&mut opencv)?;
            assert_eq!(opencv_output, expected, "OpenCV sample {sample}");
            opencv_samples.push(opencv_elapsed);
            let (gpu_elapsed, gpu_output) = run_gpu(
                &mut session,
                frame,
                &primary_pixels,
                &secondary_pixels,
                "shuffle",
            )?;
            assert_eq!(gpu_output, expected, "MotionForge sample {sample}");
            motionforge_samples.push(gpu_elapsed);
            let chain_sample = time_opencv_chain(&mut opencv_chain)?;
            assert_eq!(
                chain_sample.output, chain_expected,
                "OpenCV chain sample {sample}"
            );
            opencv_shuffle_stage.push(chain_sample.shuffle);
            opencv_invert_stage.push(chain_sample.invert);
            opencv_chain_total.push(chain_sample.total);
            let (chain_elapsed, chain_output) = run_gpu(
                &mut chain_session,
                frame,
                &primary_pixels,
                &secondary_pixels,
                "inverted",
            )?;
            assert_eq!(
                chain_output, chain_expected,
                "MotionForge chain sample {sample}"
            );
            motionforge_chain_total.push(chain_elapsed);
        } else {
            let (gpu_elapsed, gpu_output) = run_gpu(
                &mut session,
                frame,
                &primary_pixels,
                &secondary_pixels,
                "shuffle",
            )?;
            assert_eq!(gpu_output, expected, "MotionForge sample {sample}");
            motionforge_samples.push(gpu_elapsed);
            let (opencv_elapsed, opencv_output) = time_opencv(&mut opencv)?;
            assert_eq!(opencv_output, expected, "OpenCV sample {sample}");
            opencv_samples.push(opencv_elapsed);
            let (chain_elapsed, chain_output) = run_gpu(
                &mut chain_session,
                frame,
                &primary_pixels,
                &secondary_pixels,
                "inverted",
            )?;
            assert_eq!(
                chain_output, chain_expected,
                "MotionForge chain sample {sample}"
            );
            motionforge_chain_total.push(chain_elapsed);
            let chain_sample = time_opencv_chain(&mut opencv_chain)?;
            assert_eq!(
                chain_sample.output, chain_expected,
                "OpenCV chain sample {sample}"
            );
            opencv_shuffle_stage.push(chain_sample.shuffle);
            opencv_invert_stage.push(chain_sample.invert);
            opencv_chain_total.push(chain_sample.total);
        }
    }

    report(
        width,
        height,
        graph_setup,
        "opencv_host_kernel_preallocated_mats",
        &opencv_samples,
    );
    report(
        width,
        height,
        graph_setup,
        "opencv_chain_shuffle_stage",
        &opencv_shuffle_stage,
    );
    report(
        width,
        height,
        graph_setup,
        "opencv_chain_bitwise_not_stage",
        &opencv_invert_stage,
    );
    report(
        width,
        height,
        graph_setup,
        "opencv_chain_two_stage_total",
        &opencv_chain_total,
    );
    report(
        width,
        height,
        graph_setup,
        "motionforge_graphsession_chain_two_dispatches_one_readback",
        &motionforge_chain_total,
    );
    println!(
        "benchmark=shuffle_compare_chain_parity width={width} height={height} operations=shuffle_then_rgba_bitwise_not output=exact_rgba8 bytes={} differing_bytes=0 opencv_stage_timings=separately_measured motionforge_stage_timings=per_node_unavailable motionforge_total_includes_one_upload_dispatch_chain_readback=true",
        chain_expected.len(),
    );
    report(
        width,
        height,
        graph_setup,
        "motionforge_graphsession_upload_gpu_dispatch_readback",
        &motionforge_samples,
    );
    println!(
        "benchmark=shuffle_compare_parity width={width} height={height} output=exact_rgba8 bytes={} differing_bytes=0 opencv_host_output_copy=excluded motionforge_session_input_copy_and_readback=included graph_setup_ms={:.3}",
        expected.len(),
        graph_setup.as_secs_f64() * 1000.0,
    );
    Ok(())
}

struct OpenCvShuffle {
    sources: Vector<Mat>,
    destinations: Vector<Mat>,
    mapping: Vector<i32>,
}

struct OpenCvShuffleInvert {
    shuffle: OpenCvShuffle,
    output: Mat,
}

impl OpenCvShuffleInvert {
    fn new(width: u32, height: u32, primary: &[u8], secondary: &[u8]) -> opencv::Result<Self> {
        Ok(Self {
            shuffle: OpenCvShuffle::new(width, height, primary, secondary)?,
            output: Mat::new_rows_cols_with_default(
                height as i32,
                width as i32,
                CV_8UC4,
                Scalar::all(0.0),
            )?,
        })
    }

    fn run(&mut self) -> opencv::Result<(Duration, Duration, Duration)> {
        let chain_started = Instant::now();
        let started = Instant::now();
        self.shuffle.run()?;
        let shuffle_elapsed = started.elapsed();
        let started = Instant::now();
        core::bitwise_not(
            &self.shuffle.destinations.get(0)?,
            &mut self.output,
            &core::no_array(),
        )?;
        let invert_elapsed = started.elapsed();
        let total_elapsed = chain_started.elapsed();
        Ok((shuffle_elapsed, invert_elapsed, total_elapsed))
    }

    fn output(&self) -> opencv::Result<Vec<u8>> {
        Ok(self.output.data_bytes()?.to_vec())
    }
}

impl OpenCvShuffle {
    fn new(width: u32, height: u32, primary: &[u8], secondary: &[u8]) -> opencv::Result<Self> {
        let rows = height as i32;
        let columns = width as i32;
        let primary = mat_from_rgba(rows, columns, primary)?;
        let secondary = mat_from_rgba(rows, columns, secondary)?;
        let black = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?;
        let white = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(255.0))?;
        let output = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?;
        Ok(Self {
            sources: Vector::from_iter([primary, secondary, black, white]),
            destinations: Vector::from_iter([output]),
            mapping: Vector::from_slice(&OUTPUT_MAP),
        })
    }

    fn run(&mut self) -> opencv::Result<()> {
        core::mix_channels_vec(&self.sources, &mut self.destinations, &self.mapping)
    }

    fn output(&self) -> opencv::Result<Vec<u8>> {
        Ok(self.destinations.get(0)?.data_bytes()?.to_vec())
    }
}

fn mat_from_rgba(rows: i32, columns: i32, pixels: &[u8]) -> opencv::Result<Mat> {
    let mut mat = Mat::new_rows_cols_with_default(rows, columns, CV_8UC4, Scalar::all(0.0))?;
    mat.data_bytes_mut()?.copy_from_slice(pixels);
    Ok(mat)
}

fn time_opencv(operation: &mut OpenCvShuffle) -> Result<(Duration, Vec<u8>), Box<dyn Error>> {
    let started = Instant::now();
    operation.run()?;
    let elapsed = started.elapsed();
    Ok((elapsed, operation.output()?))
}

fn time_opencv_chain(
    operation: &mut OpenCvShuffleInvert,
) -> Result<OpenCvChainSample, Box<dyn Error>> {
    let (shuffle, invert, total) = operation.run()?;
    Ok(OpenCvChainSample {
        shuffle,
        invert,
        total,
        output: operation.output()?,
    })
}

struct OpenCvChainSample {
    shuffle: Duration,
    invert: Duration,
    total: Duration,
    output: Vec<u8>,
}

fn make_session(width: u32, height: u32) -> Result<GraphSession, Box<dyn Error>> {
    make_session_with_chain(width, height, false)
}

fn make_chain_session(width: u32, height: u32) -> Result<GraphSession, Box<dyn Error>> {
    make_session_with_chain(width, height, true)
}

fn make_session_with_chain(
    width: u32,
    height: u32,
    invert: bool,
) -> Result<GraphSession, Box<dyn Error>> {
    let descriptor = texture_desc(width, height);
    let mut graph = RenderGraph::new();
    let primary = graph.import_texture(descriptor)?;
    let secondary = graph.import_texture(descriptor)?;
    let output = graph.attach(
        motionforge::graph::ShuffleNode::new(
            primary,
            ChannelShuffle::identity()
                .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
                .with_green(ShuffleSource::Primary(RgbaChannel::Alpha))
                .with_blue(ShuffleSource::Black)
                .with_alpha(ShuffleSource::White),
        )
        .with_secondary(secondary),
    )?;
    let inputs = GraphInputs::try_new(vec![
        InputBinding::new("primary", InputResource::Texture(primary)),
        InputBinding::new("secondary", InputResource::Texture(secondary)),
    ])?;
    let output = if invert {
        graph.attach(motionforge::graph::ShaderNode::new(
            output,
            ShaderEffect::new("bench.shuffle_compare.rgba_bitwise_not", INVERT_SHADER)
                .with_parameters(vec![0; 16])
                .with_workgroup_size([16, 16, 1]),
        ))?
    } else {
        output
    };
    let output_name = if invert { "inverted" } else { "shuffle" };
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        output_name,
        OutputResource::Texture(output),
    )])?;
    Ok(GraphSession::new_with_inputs(
        graph, inputs, "primary", outputs, 1,
    )?)
}

fn run_gpu(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    primary: &[u8],
    secondary: &[u8],
    output_name: &str,
) -> Result<(Duration, Vec<u8>), Box<dyn Error>> {
    let started = Instant::now();
    session.submit_inputs(
        descriptor,
        &[
            GraphSessionInput {
                name: "primary",
                pixels: primary,
            },
            GraphSessionInput {
                name: "secondary",
                pixels: secondary,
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
        .find(|output| output.name == output_name)
        .ok_or("missing Shuffle output")?;
    match output.value {
        GraphOutputValue::Texture { pixels, .. } => Ok((elapsed, pixels)),
        GraphOutputValue::Buffer(_) => Err("Shuffle output unexpectedly used a buffer".into()),
    }
}

fn texture_desc(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn frame_desc(width: u32, height: u32) -> FrameDesc {
    FrameDesc {
        image: texture_desc(width, height),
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

fn make_pixels(width: u32, height: u32, seed: u8) -> Vec<u8> {
    (0..width * height)
        .flat_map(|pixel| {
            let value = seed.wrapping_add(pixel as u8);
            [
                value,
                value.wrapping_add(43),
                value.wrapping_add(101),
                value.wrapping_add(157),
            ]
        })
        .collect()
}

fn expected_pixels(primary: &[u8], secondary: &[u8]) -> Vec<u8> {
    primary
        .as_chunks::<4>()
        .0
        .iter()
        .zip(secondary.as_chunks::<4>().0.iter())
        .flat_map(|(primary, secondary)| [secondary[2], primary[3], 0, 255])
        .collect()
}

fn report(width: u32, height: u32, setup: Duration, implementation: &str, samples: &[Duration]) {
    let mut ordered = samples.to_vec();
    ordered.sort_unstable();
    let median = ordered[ordered.len() / 2];
    let p95_index = ((ordered.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(ordered.len() - 1);
    let p95 = ordered[p95_index];
    let raw = samples
        .iter()
        .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1000.0))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "benchmark=shuffle_compare implementation={implementation} width={width} height={height} warmups={WARMUPS} samples={} setup_ms={:.3} median_ms={:.6} p95_ms={:.6} raw_ms={raw}",
        samples.len(),
        setup.as_secs_f64() * 1000.0,
        median.as_secs_f64() * 1000.0,
        p95.as_secs_f64() * 1000.0,
    );
}
