//! Build a temporal effect graph and process an image sequence with temporal accumulation.

use std::path::PathBuf;

use motionforge::graph::TemporalNode;
use motionforge::{
    CachePaths, DiscontinuityPolicy, Error, FrameDesc, FrameHistory, FrameRate, FrameSequence,
    FrameSink, FrameStream, FrameWriter, Input, Output, RenderGraph, Result, SequenceFormat,
    TemporalBlend, TemporalBlendEffect, TemporalFrameAction, TemporalRequirements,
    TemporalScheduler, TextureDesc, TextureUsage, Timestamp, temporal_blend_rgba8,
};

fn main() -> Result<()> {
    let mut graph = RenderGraph::new();
    let frame_texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            1920,
            1080,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .expect("frame descriptor must be valid");
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(1920, 1080, TextureUsage::SAMPLED))
        .expect("history descriptor must be valid");

    let output = graph
        .attach(TemporalNode::new_with_history(
            frame_texture,
            history,
            TemporalBlendEffect::new(
                TemporalBlend::new(0.85).expect("history weight must be in [0, 1]"),
            ),
        ))
        .expect("temporal graph must build");
    let plan = graph.finish().expect("graph must be valid");

    assert_eq!(plan.history_textures(), &[history]);
    assert_eq!(plan.passes().len(), 1);
    println!("built temporal blend output {output:?}");

    let mut history_values = FrameHistory::new(2).expect("positive history capacity");
    history_values.push("frame-0");
    history_values.push("frame-1");
    history_values.push("frame-2");
    let requirements = TemporalRequirements {
        history: 1,
        discontinuity: DiscontinuityPolicy::ResetHistory,
        ..TemporalRequirements::default()
    };
    let mut scheduler =
        TemporalScheduler::new(Some(1.0 / 30.0), 0.0001, requirements).expect("valid scheduler");
    let actions = [
        scheduler.observe(frame_desc(frame_texture_desc(), 0, 0.0)),
        scheduler.observe(frame_desc(frame_texture_desc(), 1, 1.0 / 30.0)),
        scheduler.observe(frame_desc(frame_texture_desc(), 4, 4.0 / 30.0)),
    ];
    assert_eq!(actions[0], Ok(TemporalFrameAction::Start));
    println!(
        "temporal actions: {actions:?}, retained history {}",
        history_values.len()
    );
    write_temporal_sequence()?;
    Ok(())
}

fn frame_desc(image: TextureDesc, index: u64, timestamp: f64) -> FrameDesc {
    FrameDesc {
        image,
        color: motionforge::ColorMetadata {
            color_space: motionforge::ColorSpace::Srgb,
            alpha_mode: motionforge::AlphaMode::Straight,
        },
        timestamp: Timestamp(timestamp),
        index,
    }
}

fn frame_texture_desc() -> TextureDesc {
    TextureDesc::rgba8_2d(1920, 1080, TextureUsage::SAMPLED)
}

fn write_temporal_sequence() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("temporal_blend/input/frame-%03d.png");
    let output = root.join("temporal_blend/output/frame-%03d.png");
    let cache = CachePaths::from_stem(root.join("temporal_blend/output/cache"));
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRate::new(4, 1)?, 1),
        Some(cache),
    )?;
    let config =
        TemporalBlend::new(0.85).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut history: Option<Vec<u8>> = None;
    let mut writer = None;
    let mut count = 0_u64;

    while let Some(frame) = stream.next_envelope()? {
        let packed = frame.packed()?;
        let pixels = if let Some(previous) = &history {
            temporal_blend_rgba8(
                &packed.pixels,
                previous,
                packed.width,
                packed.height,
                config,
            )
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        } else {
            packed.pixels.clone()
        };
        history = Some(pixels.clone());
        let frame = motionforge::FrameEnvelope::new(
            frame.index,
            frame.pts_seconds,
            motionforge::FramePayload::Packed(motionforge::PackedImage {
                pixels,
                ..packed.clone()
            }),
        )?;
        if writer.is_none() {
            writer = Some(FrameWriter::open(Output::Sequence {
                pattern: output.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1)?,
                start_number: 1,
            })?);
        }
        writer
            .as_mut()
            .expect("writer initialized before writing")
            .write_envelope(&frame)?;
        count += 1;
    }

    if let Some(writer) = writer {
        writer.finish()?;
    }
    println!("temporal blend processed {count} frames");
    Ok(())
}
