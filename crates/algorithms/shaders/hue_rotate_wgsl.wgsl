
struct Params { values: vec4<f32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let luma = dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sine = sin(params.values.x);
    let cosine = cos(params.values.x);
    let rgb = vec3<f32>(
        luma + (pixel.r - luma) * cosine + (pixel.g - pixel.b) * sine * 0.25,
        luma + (pixel.g - luma) * cosine + (pixel.b - pixel.r) * sine * 0.25,
        luma + (pixel.b - luma) * cosine + (pixel.r - pixel.g) * sine * 0.25);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
