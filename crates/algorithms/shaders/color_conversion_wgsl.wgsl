
struct Params { modes: vec4<u32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn decode_srgb(value: f32) -> f32 {
    if (value <= 0.04045) { return value / 12.92; }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn encode_srgb(value: f32) -> f32 {
    if (value <= 0.0031308) { return value * 12.92; }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

fn decode_pq(value: f32) -> f32 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let powered = pow(max(value, 0.0), 1.0 / m2);
    return pow(max((powered - c1) / (c2 - c3 * powered), 0.0), 1.0 / m1);
}

fn encode_pq(value: f32) -> f32 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let powered = pow(max(value, 0.0), m1);
    return pow((c1 + c2 * powered) / (1.0 + c3 * powered), m2);
}

fn decode_hlg(value: f32) -> f32 {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if (value <= 0.5) { return (value * value) / 3.0; }
    return (exp((value - c) / a) + b) / 12.0;
}

fn encode_hlg(value: f32) -> f32 {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if (value <= 1.0 / 12.0) { return sqrt(3.0 * value); }
    return a * log(12.0 * value - b) + c;
}

fn decode_transfer(value: f32, mode: u32) -> f32 {
    if (mode == 1u) { return decode_srgb(value); }
    if (mode == 2u) { return decode_pq(value); }
    if (mode == 3u) { return decode_hlg(value); }
    return value;
}

fn encode_transfer(value: f32, mode: u32) -> f32 {
    if (mode == 1u) { return encode_srgb(value); }
    if (mode == 2u) { return encode_pq(value); }
    if (mode == 3u) { return encode_hlg(value); }
    return value;
}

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
