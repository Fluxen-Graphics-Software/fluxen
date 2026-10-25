
struct Params { values: vec4<f32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let temperature = params.values.x;
    let tint = params.values.y;
    let balance = vec3<f32>(
        1.0 + temperature * 0.25 - tint * 0.1,
        1.0 + tint * 0.1,
        1.0 - temperature * 0.25 - tint * 0.1);
    let rgb = max(pixel.rgb * balance, vec3<f32>(0.0));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
