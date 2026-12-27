
struct Params { modes: vec4<u32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let alpha = pixel.a;
    var rgb = pixel.rgb;
    if (params.modes.z == 2u && alpha > 0.0) { rgb /= alpha; }
    rgb = vec3<f32>(decode_transfer(rgb.r, params.modes.x), decode_transfer(rgb.g, params.modes.x), decode_transfer(rgb.b, params.modes.x));
    rgb = vec3<f32>(encode_transfer(rgb.r, params.modes.y), encode_transfer(rgb.g, params.modes.y), encode_transfer(rgb.b, params.modes.y));
    if (params.modes.w == 2u) { rgb *= alpha; }
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), alpha));
}
