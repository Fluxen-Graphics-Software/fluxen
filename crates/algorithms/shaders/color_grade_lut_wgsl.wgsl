
struct Params {
    levels_input: vec4<f32>,
    levels_output: vec4<f32>,
    exposure_brightness_gamma: vec4<f32>,
    white_balance: vec4<f32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    creative: vec4<f32>,
    domain_min: vec4<f32>,
    domain_max: vec4<f32>,
};
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var lut: texture_3d<f32>;

fn lut_value(coordinates: vec3<u32>) -> vec3<f32> {
    return textureLoad(lut, vec3<i32>(coordinates), 0).rgb;
}

fn lookup_lut(rgb: vec3<f32>) -> vec3<f32> {
    let domain_range = params.domain_max.xyz - params.domain_min.xyz;
    let domain_normalized = clamp((rgb - params.domain_min.xyz) / domain_range,
        vec3<f32>(0.0), vec3<f32>(1.0));
    let scale = params.creative.w - 1.0;
    let position = vec3<f32>(domain_normalized.b, domain_normalized.g, domain_normalized.r) * scale;
    let base = vec3<u32>(floor(position));
    let next = min(base + vec3<u32>(1u), vec3<u32>(u32(params.creative.w - 1.0)));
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
    let input_levels = clamp((pixel.rgb - vec3<f32>(params.levels_input.x)) /
        (params.levels_input.y - params.levels_input.x), vec3<f32>(0.0), vec3<f32>(1.0));
    var rgb = params.levels_output.x +
        pow(input_levels, vec3<f32>(1.0 / params.levels_input.z)) *
        (params.levels_output.y - params.levels_output.x);
    rgb = (rgb * pow(2.0, params.exposure_brightness_gamma.x) - vec3<f32>(0.5)) *
        params.exposure_brightness_gamma.z + vec3<f32>(0.5 + params.exposure_brightness_gamma.y);
    rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / params.exposure_brightness_gamma.w));
    let temperature = params.white_balance.x;
    let tint = params.white_balance.y;
    rgb *= vec3<f32>(1.0 + temperature * 0.25 - tint * 0.1, 1.0 + tint * 0.1,
        1.0 - temperature * 0.25 - tint * 0.1);
    rgb = pow(max((rgb + params.lift.xyz) * params.gain.xyz, vec3<f32>(0.0)),
        vec3<f32>(1.0) / params.gamma.xyz);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * params.creative.x;
    let color_saturation = max(rgb.r, max(rgb.g, rgb.b)) - min(rgb.r, min(rgb.g, rgb.b));
    rgb = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) *
        (1.0 + params.creative.y * (1.0 - color_saturation));
    let sine = sin(params.creative.z);
    let cosine = cos(params.creative.z);
    rgb = vec3<f32>(
        luma + (rgb.r - luma) * cosine + (rgb.g - rgb.b) * sine * 0.25,
        luma + (rgb.g - luma) * cosine + (rgb.b - rgb.r) * sine * 0.25,
        luma + (rgb.b - luma) * cosine + (rgb.r - rgb.g) * sine * 0.25);
    rgb = lookup_lut(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
