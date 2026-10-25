use std::time::Instant;

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, EffectChain, FrameDesc, GaussianBlur, GaussianBlurEffect,
    TextureDesc, TextureUsage, Timestamp, WgpuProcessingSession,
};

fn main() {
    let iterations = std::env::var("MOTIONFORGE_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(16);
    let width = 192;
    let height = 108;
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let pixels = (0..(width * height))
        .flat_map(|index| {
            let value = (index % 251) as u8;
            [value, value.wrapping_mul(3), value.wrapping_mul(7), 255]
        })
        .collect::<Vec<_>>();
    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(
        GaussianBlur::new(2, 1.25).expect("benchmark configuration is valid"),
    ));
    let mut session = match WgpuProcessingSession::new(effects, 3) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("benchmark skipped: {error}");
            return;
        }
    };

    let warmup_start = Instant::now();
    for index in 0..2 {
        let mut frame = descriptor;
        frame.index = index;
        session
            .submit(frame, pixels.clone())
            .expect("warmup submit");
    }
    session.finish().expect("warmup finish");
    let warmup_ns = warmup_start.elapsed().as_nanos();

    let start = Instant::now();
    let mut checksum = 0_u64;
    for index in 0..iterations as u64 {
        let mut frame = descriptor;
        frame.index = index;
        frame.timestamp = Timestamp(index as f64 / 24.0);
        session
            .submit(frame, pixels.clone())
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
    let elapsed_ns = start.elapsed().as_nanos();
    println!(
        "benchmark=wgpu_blur width={width} height={height} iterations={iterations} warmup_ns={warmup_ns} elapsed_ns={elapsed_ns} checksum={checksum}"
    );
}
