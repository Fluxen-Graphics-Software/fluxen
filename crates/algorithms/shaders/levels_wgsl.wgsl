
struct LevelsParams {
    input: vec4<f32>,
    output: vec4<f32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: LevelsParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let normalized = clamp((pixel.rgb - vec3<f32>(params.input.x)) /
        (params.input.y - params.input.x), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = pow(normalized, vec3<f32>(1.0 / params.input.z));
    let rgb = params.output.x + curved * (params.output.y - params.output.x);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
