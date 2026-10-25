
struct Params {
    size: vec4<u32>,
    domain_min: vec4<f32>,
    domain_max: vec4<f32>,
};
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var lut: texture_3d<f32>;

fn decode_transfer(value: f32, transfer: u32) -> f32 {
    if (transfer == 0u) { return value; }
    if (value <= 0.04045) { return value / 12.92; }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn encode_transfer(value: f32, transfer: u32) -> f32 {
    if (transfer == 0u) { return value; }
    if (value <= 0.0031308) { return value * 12.92; }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

fn lut_value(coordinates: vec3<u32>) -> vec3<f32> {
    return textureLoad(lut, vec3<i32>(coordinates), 0).rgb;
}

fn lookup_lut(rgb: vec3<f32>) -> vec3<f32> {
    let scale = f32(params.size.x - 1u);
    let position = vec3<f32>(rgb.b, rgb.g, rgb.r) * scale;
    let base = vec3<u32>(floor(position));
    let next = min(base + vec3<u32>(1u), vec3<u32>(params.size.x - 1u));
    let weight = fract(position);
    var result = vec3<f32>(0.0);
    for (var z = 0u; z < 2u; z++) {
        for (var y = 0u; y < 2u; y++) {
            for (var x = 0u; x < 2u; x++) {
                let coordinate = vec3<u32>(
                    select(base.x, next.x, x == 1u),
                    select(base.y, next.y, y == 1u),
                    select(base.z, next.z, z == 1u));
                let factor = select(1.0 - weight.x, weight.x, x == 1u) *
                    select(1.0 - weight.y, weight.y, y == 1u) *
                    select(1.0 - weight.z, weight.z, z == 1u);
                result += lut_value(coordinate) * factor;
            }
        }
    }
    return result;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let linear = vec3<f32>(
        decode_transfer(pixel.r, params.size.y),
        decode_transfer(pixel.g, params.size.y),
        decode_transfer(pixel.b, params.size.y));
    let domain_range = params.domain_max.xyz - params.domain_min.xyz;
    let domain_normalized = clamp((linear - params.domain_min.xyz) / domain_range,
        vec3<f32>(0.0), vec3<f32>(1.0));
    let sampled = lookup_lut(domain_normalized);
    let rgb = vec3<f32>(
        encode_transfer(sampled.r, params.size.z),
        encode_transfer(sampled.g, params.size.z),
        encode_transfer(sampled.b, params.size.z));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
