//! Execute a temporal graph with session-owned GPU history.

use std::{fs, path::PathBuf};

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, ComputePass, DiscontinuityPolicy, Error, FrameDesc,
    FrameEnvelope, FramePayload, FrameRate, FrameSink, FrameWriter, GraphSession, ImageBuffer,
    Output, RenderGraph, Result, SequenceFormat, ShaderId, TemporalRequirements, TextureDesc,
    TextureUsage, Timestamp,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::create_dir_all(root.join("temporal_graph/output"))?;
    let descriptor = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::COPY_DST | TextureUsage::SAMPLED | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let history = graph
        .import_history_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .create_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, vec![0; 4])
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let shader = ShaderId::new("motionforge.example.temporal-blend");
    graph
        .register_wgsl(shader.clone(), SHADER)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_compute_pass(ComputePass {
            label: "temporal blend".into(),
            shader,
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let mut session = GraphSession::new_temporal(
        graph,
        input,
        output,
        1,
        Some(1.0),
        0.001,
        TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory),
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let frames = [
        (0, 0.0, [255, 32, 16, 255]),
        (1, 1.0, [16, 32, 255, 255]),
        (3, 3.0, [16, 255, 32, 255]),
    ];
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("temporal_graph/output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    for (output_index, (index, timestamp, pixels)) in frames.into_iter().enumerate() {
        let frame = FrameDesc {
            image: descriptor,
            color: color(),
            timestamp: Timestamp(timestamp),
            index,
        };
        let processed = session
            .process(frame, pixels.to_vec())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let expected = match output_index {
            0 => [255, 32, 16, 255],
            1 => [135, 32, 135, 255],
            2 => [16, 255, 32, 255],
            _ => unreachable!("the temporal fixture has exactly three frames"),
        };
        assert_eq!(
            processed.pixels, expected,
            "unexpected temporal output at frame {index}"
        );
        let envelope = FrameEnvelope::new(
            output_index as u64,
            output_index as f64,
            FramePayload::Packed(ImageBuffer::rgba8(1, 1, processed.pixels, color())?),
        )?;
        writer.write_envelope(&envelope)?;
        println!("frame {index}: {:?}", processed.temporal);
    }
    writer.finish()?;
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

const SHADER: &str = r#"
@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<f32>;
@group(0) @binding(3) var history_image: texture_2d<f32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = textureLoad(input_image, vec2<i32>(id.xy), 0);
    let previous = textureLoad(history_image, vec2<i32>(id.xy), 0);
    textureStore(output_image, vec2<i32>(id.xy), (current + previous) * 0.5);
}
"#;
