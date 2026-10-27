use std::path::PathBuf;

use motionforge::effects::{EffectError, ShaderEffect};
use motionforge::graph::{GraphNode, RenderGraph, ShaderNode};
use motionforge::io::{
    Error, FrameEnvelope, FramePayload, FrameRate, FrameSink, FrameWriter, Output, Result,
    SequenceFormat,
};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Frame, GraphSession, ImageBuffer, TextureId, Timestamp,
};

const INVERT_WGSL: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(1.0 - pixel.rgb, pixel.a));
}
"#;

struct InvertNode {
    input: TextureId,
}

impl GraphNode for InvertNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> std::result::Result<Self::Output, Self::Error> {
        ShaderNode::new(
            self.input,
            ShaderEffect::new("examples.custom_processor.invert", INVERT_WGSL)
                .with_parameters(vec![0; 16])
                .with_workgroup_size([16, 16, 1]),
        )
        .attach(graph)
    }
}

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let width = 320;
    let height = 180;
    let image = ImageBuffer::rgba8(width, height, gradient(width, height), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, image.pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(InvertNode { input })
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let frame = Frame::new(image, 0, Timestamp(0.0))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let processed = session
        .process_frame(frame)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let envelope = FrameEnvelope::new(
        processed.index,
        processed.timestamp.0,
        FramePayload::Packed(processed.image),
    )?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join("custom_processor/output/frame-%03d.png"),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&envelope)?;
    writer.finish()?;
    println!("processed one frame through a user-defined GraphNode");
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                96,
                255,
            ]);
        }
    }
    pixels
}
