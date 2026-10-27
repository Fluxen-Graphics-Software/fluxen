//! Estimate motion, reduce it to a camera trajectory, and calculate stabilization offsets.

#[path = "../support.rs"]
mod support;

use motionforge::{
    Fft2d, Pipeline, RenderGraph, Result, StabilizationConfig, StabilizationCrop,
    StabilizationEffect, StabilizationTransform, TextureDesc, TextureUsage, cross_correlate_rgba8,
    dense_optical_flow_rgba8, stabilization_corrections, trajectory_from_dense_motion,
};

fn main() -> Result<()> {
    let (width, height) = (32, 32);
    let reference = test_frame(width, height, 0);
    let current = test_frame(width, height, 1);

    let translation =
        cross_correlate_rgba8(&reference, &current, width, height, 4).expect("valid frames");
    println!(
        "translation: ({}, {}), confidence {:.3}",
        translation.dx,
        translation.dy,
        translation.confidence()
    );

    let field =
        dense_optical_flow_rgba8(&reference, &current, width, height, 2).expect("valid flow");
    let sample_count = field.values().len();
    let trajectory =
        trajectory_from_dense_motion(&[field.clone(), field], 0.1).expect("reliable motion");
    let corrections = stabilization_corrections(
        &trajectory,
        StabilizationConfig::new(1).expect("positive smoothing radius"),
    )
    .expect("valid trajectory");

    println!("dense samples: {sample_count}");
    println!("trajectory samples: {}", trajectory.len());
    println!("first correction: {:?}", corrections[0]);

    let mut graph = RenderGraph::new();
    let fft_input = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .expect("valid FFT input");
    let fft_output = Fft2d::forward(4, 4)
        .expect("power-of-two FFT extent")
        .add_to_graph(&mut graph, fft_input)
        .expect("FFT graph");
    let fft_plan = graph.finish().expect("valid FFT render plan");
    println!(
        "FFT graph output {fft_output:?}, passes {}",
        fft_plan.passes().len()
    );

    let correction = corrections[0];
    let transform = StabilizationTransform::new(correction, StabilizationCrop::Zoom(1.04))
        .expect("valid stabilization transform");
    let mut pipeline =
        Pipeline::wgpu().map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    pipeline.push(StabilizationEffect::new(transform));
    support::run_sequence("motion", pipeline)?;
    Ok(())
}

fn test_frame(width: u32, height: u32, offset: u32) -> Vec<u8> {
    let mut frame = vec![0; (width * height * 4) as usize];
    for y in 4..height - 4 {
        for x in 4..width - 4 {
            let shifted_x = x.saturating_sub(offset);
            let index = ((y * width + shifted_x) * 4) as usize;
            frame[index..index + 4].copy_from_slice(&[220, 160, 80, 255]);
        }
    }
    frame
}
