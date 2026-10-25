
struct Parameters {
    width: u32,
    height: u32,
    dx: i32,
    dy: i32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }

    let source = vec2<i32>(id.xy) + vec2<i32>(parameters.dx, parameters.dy);
    if (source.x < 0 || source.y < 0 ||
        source.x >= i32(parameters.width) || source.y >= i32(parameters.height)) {
        textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }

    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, source, 0));
}
