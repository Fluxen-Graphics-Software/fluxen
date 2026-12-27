//! Blend a moving bar with session-owned GPU history and reset on a frame gap.

use std::{fs, path::PathBuf};

use fluxen::{
    DiscontinuityPolicy, TemporalFrameAction, TemporalRequirements,
    algorithms::TemporalBlend,
    graph::{GraphSession, RenderGraph, TemporalBlendNode},
    io::{FrameEnvelope, FramePayload, FrameRate, FrameSink, FrameWriter, Output, SequenceFormat},
    prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, ImageBuffer, Timestamp},
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const BLACK: [u8; 4] = [0, 0, 0, 255];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::create_dir_all(root.join("temporal_graph/output"))?;
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    };
    let initial = ImageBuffer::rgba8(
        WIDTH,
        HEIGHT,
        BLACK.repeat((WIDTH * HEIGHT) as usize),
        color,
    )?;
    let descriptor = initial.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image)?;
    let history = graph.import_history_texture(descriptor.image)?;
    graph.add_upload(input, initial.pixels)?;
    let output = graph
        .attach(TemporalBlendNode::new(input, TemporalBlend::new(0.5)?).with_history(history))?;
    let mut session = GraphSession::new_temporal(
        graph,
        input,
        output,
        1,
        Some(1.0),
        0.001,
        TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory),
    )?;

    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("temporal_graph/output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    let frames = [
        (0, 0, [254, 32, 16, 255], TemporalFrameAction::Start),
        (1, 4, [16, 32, 254, 255], TemporalFrameAction::Continue),
        (3, 8, [16, 254, 32, 255], TemporalFrameAction::ResetHistory),
    ];
    for (number, (index, left, bar, action)) in frames.into_iter().enumerate() {
        let row: Vec<_> = (0..WIDTH)
            .flat_map(|x| {
                if (left..left + 9).contains(&x) {
                    bar
                } else {
                    BLACK
                }
            })
            .collect();
        let frame = FrameDesc {
            timestamp: Timestamp(index as f64),
            index,
            ..descriptor
        };
        let pixels = row.repeat(HEIGHT as usize);
        let expected = if index == 1 {
            let blended_row = [
                [127, 16, 8, 255].repeat(4),
                [135, 32, 135, 255].repeat(5),
                [8, 16, 127, 255].repeat(4),
                BLACK.repeat(4),
            ]
            .concat();
            blended_row.repeat(HEIGHT as usize)
        } else {
            pixels.clone()
        };
        let processed = session.process(frame, pixels)?;
        assert_eq!(processed.temporal.unwrap().action, action);
        assert_eq!(
            processed.pixels, expected,
            "temporal output at frame {index}"
        );
        let envelope = FrameEnvelope::new(
            number as u64,
            number as f64,
            FramePayload::Packed(ImageBuffer::rgba8(WIDTH, HEIGHT, processed.pixels, color)?),
        )?;
        writer.write_envelope(&envelope)?;
    }
    writer.finish()?;
    Ok(())
}
