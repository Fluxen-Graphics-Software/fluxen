use std::path::PathBuf;

use motionforge::effects::{EffectError, ShaderEffect};
use motionforge::graph::ShaderNode;
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, DispatchShape, Executor, FrameDesc, RenderGraph, Result,
    TextureDesc, TextureUsage, Timestamp, WgpuBackend,
};

const WIDTH: u32 = 32;
const HEIGHT: u32 = 24;
const DEPTH: u32 = 8;

const VOLUME_SHADER: &str = r#"
@group(0) @binding(0) var input_volume: texture_3d<f32>;
@group(0) @binding(1) var output_volume: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_volume);
    if (any(id >= size)) { return; }
    let voxel = textureLoad(input_volume, vec3<i32>(id), 0);
    let slice = f32(id.z) / max(f32(size.z - 1u), 1.0);
    let output = vec4<f32>(voxel.r * (0.5 + slice * 0.5), voxel.g, 1.0 - voxel.b, voxel.a);
    textureStore(output_volume, vec3<i32>(id), output);
}
"#;

fn main() -> Result<()> {
    let input_data = procedural_volume();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_3d(
            WIDTH,
            HEIGHT,
            DEPTH,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, input_data)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let shape = DispatchShape::new([8, 8, 1])
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(ShaderNode::new(
            input,
            ShaderEffect::new("examples.volume.slice-gradient", VOLUME_SHADER)
                .with_parameters(vec![0; 16])
                .with_dispatch_shape(shape),
        ))
        .map_err(|error: EffectError| motionforge::Error::InvalidArgument(error.to_string()))?;
    let plan = graph
        .finish()
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(
        WgpuBackend::new()
            .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?,
    );
    let mut submission = executor
        .execute(&frame, &plan)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let output_data = executor
        .backend_mut()
        .readback_rgba8_3d(output, WIDTH, HEIGHT, DEPTH)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    while executor
        .poll_submission(&mut submission)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?
        != motionforge::SubmissionStatus::Ready
    {
        std::thread::yield_now();
    }

    let output_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("volume/output/volume.rgba");
    std::fs::write(&output_path, output_data)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    println!(
        "volume example processed {WIDTH}x{HEIGHT}x{DEPTH} into {}",
        output_path.display()
    );
    Ok(())
}

fn procedural_volume() -> Vec<u8> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT * DEPTH * 4) as usize);
    for z in 0..DEPTH {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                data.extend_from_slice(&[
                    (x * 255 / (WIDTH - 1)) as u8,
                    (y * 255 / (HEIGHT - 1)) as u8,
                    (z * 255 / (DEPTH - 1)) as u8,
                    255,
                ]);
            }
        }
    }
    data
}
