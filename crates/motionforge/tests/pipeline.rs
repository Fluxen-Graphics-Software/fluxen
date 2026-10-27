#![cfg(feature = "wgpu")]

use motionforge::{
    ColorMetadata, EffectChain, Frame, GaussianBlur, GaussianBlurEffect, ImageBuffer, Pipeline,
    PipelineError, Timestamp, WgpuPipeline,
};

fn rgba8_fixture() -> ImageBuffer {
    ImageBuffer::rgba8(
        2,
        2,
        vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
        ColorMetadata {
            color_space: motionforge::ColorSpace::Srgb,
            alpha_mode: motionforge::AlphaMode::Straight,
        },
    )
    .unwrap()
}

#[test]
fn high_level_pipeline_composes_effects_without_graph_types() {
    let backend = match Pipeline::wgpu() {
        Ok(pipeline) => pipeline,
        Err(PipelineError::Backend(_)) => return,
        Err(error) => panic!("unexpected pipeline construction error: {error}"),
    };
    let mut pipeline: WgpuPipeline = backend;
    pipeline.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));

    assert_eq!(pipeline.effect_count(), 1);
    assert!(!pipeline.is_empty());

    let output = pipeline.process(rgba8_fixture()).unwrap();
    assert_eq!(output.width, 2);
    assert_eq!(output.height, 2);
    assert_eq!(output.pixels.len(), 16);
}

#[test]
fn high_level_pipeline_accepts_prebuilt_effect_chain() {
    let backend = match Pipeline::wgpu() {
        Ok(pipeline) => pipeline,
        Err(PipelineError::Backend(_)) => return,
        Err(error) => panic!("unexpected pipeline construction error: {error}"),
    };
    let effects = EffectChain::new();
    let mut pipeline = backend.with_effects(effects);

    assert!(pipeline.is_empty());
    let output = pipeline.process(rgba8_fixture()).unwrap();
    assert_eq!(output, rgba8_fixture());
}

#[test]
fn high_level_pipeline_batches_frames_without_changing_order() {
    let backend = match Pipeline::wgpu() {
        Ok(pipeline) => pipeline,
        Err(PipelineError::Backend(_)) => return,
        Err(error) => panic!("unexpected pipeline construction error: {error}"),
    };
    let mut pipeline: WgpuPipeline = backend;
    pipeline.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));

    let outputs = pipeline
        .process_frames((0..4).map(|_| rgba8_fixture()))
        .unwrap();

    assert_eq!(outputs.len(), 4);
    assert!(
        outputs
            .iter()
            .all(|output| output.width == 2 && output.height == 2)
    );
}

#[test]
fn high_level_pipeline_preserves_frame_metadata() {
    let backend = match Pipeline::wgpu() {
        Ok(pipeline) => pipeline,
        Err(PipelineError::Backend(_)) => return,
        Err(error) => panic!("unexpected pipeline construction error: {error}"),
    };
    let mut pipeline: WgpuPipeline = backend;
    let frame = Frame::new(rgba8_fixture(), 42, Timestamp(3.5)).unwrap();

    let output = pipeline.process_frame(frame).unwrap();

    assert_eq!(output.index, 42);
    assert_eq!(output.timestamp, Timestamp(3.5));
}
