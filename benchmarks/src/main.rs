use std::{collections::VecDeque, time::Instant};

use motionforge::advanced::EffectChain;
use motionforge::{
    AlphaMode, BrightnessContrast, BrightnessContrastEffect, ColorMetadata, ColorSpace, Executor,
    Exposure, ExposureEffect, Frame, FrameDesc, Gamma, GammaEffect, GaussianBlur,
    GaussianBlurEffect, GraphSession, ImageBuffer, Levels, LevelsEffect, LiftGammaGain,
    LiftGammaGainEffect, ProcessingSessionError, RenderGraph, Saturation, SaturationEffect,
    Sharpen, SharpenEffect, SubmissionStatus, TextureDesc, TextureId, TextureUsage, Timestamp,
    Vibrance, VibranceEffect, WgpuBackend, WgpuSubmission,
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const CAPACITY: usize = 3;

fn main() {
    let iterations = std::env::var("MOTIONFORGE_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(512);
    let graph_iterations = std::env::var("MOTIONFORGE_BENCH_GRAPH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(iterations.min(256));
    let frame = descriptor();
    let pixels = pixels();

    benchmark_graph_build(graph_iterations, frame, pixels.len());
    benchmark_gpu_without_readback(iterations, frame, &pixels);
    benchmark_session(iterations, frame, &pixels);
    benchmark_high_level_sync(iterations.min(16), frame, &pixels);
    benchmark_high_level(iterations.min(64), frame, &pixels);
}

fn descriptor() -> FrameDesc {
    FrameDesc {
        image: TextureDesc::rgba8_2d(
            WIDTH,
            HEIGHT,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn pixels() -> Vec<u8> {
    (0..(WIDTH * HEIGHT))
        .flat_map(|index| {
            let value = (index % 251) as u8;
            [value, value.wrapping_mul(3), value.wrapping_mul(7), 255]
        })
        .collect()
}

fn effects() -> EffectChain {
    let mut effects = EffectChain::new();
    effects.push(LevelsEffect::new(
        Levels::new(0.02, 0.98, 1.04, 0.0, 1.0).expect("benchmark levels are valid"),
    ));
    effects.push(ExposureEffect::new(
        Exposure::new(0.15).expect("benchmark exposure is valid"),
    ));
    effects.push(BrightnessContrastEffect::new(
        BrightnessContrast::new(0.01, 1.06).expect("benchmark contrast is valid"),
    ));
    effects.push(GammaEffect::new(
        Gamma::new(0.97).expect("benchmark gamma is valid"),
    ));
    effects.push(LiftGammaGainEffect::new(
        LiftGammaGain::new([0.004, 0.002, 0.0], [1.0, 0.99, 0.98], [1.02, 1.0, 0.98])
            .expect("benchmark lift-gamma-gain is valid"),
    ));
    effects.push(SaturationEffect::new(
        Saturation::new(1.1).expect("benchmark saturation is valid"),
    ));
    effects.push(VibranceEffect::new(
        Vibrance::new(0.15).expect("benchmark vibrance is valid"),
    ));
    effects.push(GaussianBlurEffect::new(
        GaussianBlur::new(2, 1.25).expect("benchmark blur is valid"),
    ));
    effects.push(SharpenEffect::new(
        Sharpen::new(0.55).expect("benchmark sharpen is valid"),
    ));
    effects
}

fn build_plan(
    mut effects: EffectChain,
    descriptor: TextureDesc,
    input_size: usize,
) -> (motionforge::RenderPlan, TextureId, TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor)
        .expect("benchmark descriptor is valid");
    graph
        .add_upload(input, vec![0; input_size])
        .expect("benchmark upload is valid");
    let output = effects
        .build(&mut graph, input)
        .expect("benchmark effects are valid");
    let plan = graph.finish().expect("benchmark graph is valid");
    (plan, input, output)
}

fn benchmark_graph_build(iterations: usize, frame: FrameDesc, input_size: usize) {
    let start = Instant::now();
    let mut pass_count = 0_usize;
    for _ in 0..iterations {
        let (plan, _, _) = build_plan(effects(), frame.image, input_size);
        pass_count += plan.passes().len();
    }
    report(
        "graph_build",
        iterations,
        start.elapsed(),
        pass_count as u64,
        frame.image,
    );
}

fn benchmark_gpu_without_readback(iterations: usize, frame: FrameDesc, pixels: &[u8]) {
    let (mut plan, input, _) = build_plan(effects(), frame.image, pixels.len());
    let backend = WgpuBackend::new()
        .expect("wgpu benchmark backend")
        .with_max_in_flight(CAPACITY)
        .expect("benchmark capacity is valid");
    let mut executor = Executor::new(backend);
    let mut pending = VecDeque::new();
    let mut upload = pixels.to_vec();
    let start = Instant::now();
    let mut checksum = 0_u64;
    for index in 0..iterations as u64 {
        let mut descriptor = frame;
        descriptor.index = index;
        descriptor.timestamp = Timestamp(index as f64 / 24.0);
        upload = plan
            .replace_upload(input, upload)
            .expect("benchmark upload replacement");
        pending.push_back(
            executor
                .execute(&descriptor, &plan)
                .expect("benchmark GPU execution"),
        );
        if pending.len() == CAPACITY {
            checksum = checksum.wrapping_add(drain_submission(&mut executor, &mut pending));
        }
    }
    while !pending.is_empty() {
        checksum = checksum.wrapping_add(drain_submission(&mut executor, &mut pending));
    }
    report(
        "gpu_no_readback",
        iterations,
        start.elapsed(),
        checksum,
        frame.image,
    );
}

fn drain_submission(
    executor: &mut Executor<WgpuBackend>,
    pending: &mut VecDeque<WgpuSubmission>,
) -> u64 {
    let submission = pending.front_mut().expect("pending submission exists");
    while executor
        .poll_submission(submission)
        .expect("benchmark submission polling")
        == SubmissionStatus::Pending
    {
        std::thread::yield_now();
    }
    pending.pop_front();
    1
}

fn benchmark_session(iterations: usize, frame: FrameDesc, pixels: &[u8]) {
    let mut session = match build_session(effects(), frame, pixels.len(), CAPACITY) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("benchmark skipped: {error}");
            return;
        }
    };
    for index in 0..32 {
        let mut descriptor = frame;
        descriptor.index = index;
        session
            .submit(descriptor, pixels.to_vec())
            .expect("warmup submit");
        if session.pending_len() == session.capacity() {
            session.finish().expect("warmup drain");
        }
    }
    session.finish().expect("warmup finish");

    let start = Instant::now();
    let mut checksum = 0_u64;
    for index in 0..iterations as u64 {
        let mut descriptor = frame;
        descriptor.index = index;
        descriptor.timestamp = Timestamp(index as f64 / 24.0);
        session
            .submit(descriptor, pixels.to_vec())
            .expect("benchmark submit");
        if session.pending_len() == session.capacity() {
            for output in session.finish().expect("benchmark drain") {
                checksum = checksum.wrapping_add(u64::from(output.pixels[0]));
            }
        }
    }
    for output in session.finish().expect("benchmark finish") {
        checksum = checksum.wrapping_add(u64::from(output.pixels[0]));
    }
    report(
        "session_with_readback",
        iterations,
        start.elapsed(),
        checksum,
        frame.image,
    );
}

fn benchmark_high_level_sync(iterations: usize, frame: FrameDesc, pixels: &[u8]) {
    let mut session = match build_session(effects(), frame, pixels.len(), 1) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("benchmark skipped: {error}");
            return;
        }
    };
    session
        .process(frame, pixels.to_vec())
        .expect("high-level warmup processing");
    let start = Instant::now();
    let mut checksum = 0_u64;
    for _ in 0..iterations {
        let output = session
            .process(frame, pixels.to_vec())
            .expect("benchmark high-level processing");
        checksum = checksum.wrapping_add(u64::from(output.pixels[0]));
    }
    report(
        "high_level_sync",
        iterations,
        start.elapsed(),
        checksum,
        frame.image,
    );
}

fn benchmark_high_level(iterations: usize, frame: FrameDesc, pixels: &[u8]) {
    let mut session = match build_session(effects(), frame, pixels.len(), CAPACITY) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("benchmark skipped: {error}");
            return;
        }
    };
    session
        .process_frames((0..8).map(|index| make_frame(frame, pixels, index)))
        .expect("high-level batch warmup processing");
    let inputs: Vec<_> = (0..iterations)
        .map(|index| make_frame(frame, pixels, index as u64))
        .collect();
    let start = Instant::now();
    let outputs = session
        .process_frames(inputs)
        .expect("benchmark high-level batch processing");
    let checksum = outputs.iter().fold(0_u64, |checksum, output| {
        checksum.wrapping_add(u64::from(output.image.pixels[0]))
    });
    report(
        "high_level",
        iterations,
        start.elapsed(),
        checksum,
        frame.image,
    );
}

fn build_session(
    mut effects: EffectChain,
    frame: FrameDesc,
    input_size: usize,
    capacity: usize,
) -> Result<GraphSession, ProcessingSessionError> {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(frame.image)?;
    graph.add_upload(input, vec![0; input_size])?;
    let output = effects.build(&mut graph, input)?;
    GraphSession::new(graph, input, output, capacity)
}

fn make_image(frame: FrameDesc, pixels: &[u8]) -> ImageBuffer {
    ImageBuffer::rgba8(
        frame.image.extent.width,
        frame.image.extent.height,
        pixels.to_vec(),
        frame.color,
    )
    .expect("benchmark image is valid")
}

fn make_frame(frame: FrameDesc, pixels: &[u8], index: u64) -> Frame {
    Frame::new(
        make_image(frame, pixels),
        index,
        Timestamp(index as f64 / 24.0),
    )
    .expect("benchmark frame is valid")
}

fn report(
    label: &str,
    iterations: usize,
    elapsed: std::time::Duration,
    checksum: u64,
    image: TextureDesc,
) {
    let elapsed_seconds = elapsed.as_secs_f64();
    let frame_time_us = elapsed_seconds * 1_000_000.0 / iterations as f64;
    let frames_per_second = iterations as f64 / elapsed_seconds;
    println!(
        "benchmark=wgpu_{label} width={} height={} effects=9 bytes_per_frame={} iterations={iterations} elapsed_ns={} frame_time_us={frame_time_us:.2} fps={frames_per_second:.2} checksum={checksum}",
        image.extent.width,
        image.extent.height,
        image.byte_size().expect("benchmark image size"),
        elapsed.as_nanos(),
    );
}
