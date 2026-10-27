#[path = "../support.rs"]
mod support;

use motionforge::Pipeline;
use motionforge::effects::ShaderEffect;
use motionforge::io::Result;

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

fn main() -> Result<()> {
    let mut pipeline =
        Pipeline::wgpu().map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    pipeline.push(
        ShaderEffect::new("examples.custom.invert", INVERT_WGSL)
            .with_parameters(vec![0; 16])
            .with_workgroup_size([16, 16, 1]),
    );
    support::run_sequence("custom_shader", pipeline)
}
