struct Params {
    levels_input: vec4<f32>,
    levels_output: vec4<f32>,
    exposure_brightness_gamma: vec4<f32>,
    white_balance: vec4<f32>,
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    creative: vec4<f32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn quantize_stage(rgb: vec3<f32>) -> vec3<f32> {
    return round(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) / 255.0;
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
    rgb = quantize_stage(rgb);
    rgb = quantize_stage(rgb * pow(2.0, params.exposure_brightness_gamma.x));
    rgb = (rgb - vec3<f32>(0.5)) * params.exposure_brightness_gamma.z +
        vec3<f32>(0.5 + params.exposure_brightness_gamma.y);
    rgb = quantize_stage(rgb);
    rgb = pow(max(rgb, vec3<f32>(0.0)),
        vec3<f32>(1.0 / params.exposure_brightness_gamma.w));
    rgb = quantize_stage(rgb);
    let temperature = params.white_balance.x;
    let tint = params.white_balance.y;
    rgb *= vec3<f32>(
        1.0 + temperature * 0.25 - tint * 0.1,
        1.0 + tint * 0.1,
        1.0 - temperature * 0.25 - tint * 0.1);
    rgb = quantize_stage(rgb);
    rgb = pow(max((rgb + params.lift.xyz) * params.gain.xyz, vec3<f32>(0.0)),
        vec3<f32>(1.0) / params.gamma.xyz);
    rgb = quantize_stage(rgb);
    let weights = vec3<f32>(0.2126, 0.7152, 0.0722);
    var luma = dot(rgb, weights);
    rgb = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * params.creative.x;
    rgb = quantize_stage(rgb);
    luma = dot(rgb, weights);
    let color_saturation = max(rgb.r, max(rgb.g, rgb.b)) - min(rgb.r, min(rgb.g, rgb.b));
    rgb = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) *
        (1.0 + params.creative.y * (1.0 - color_saturation));
    rgb = quantize_stage(rgb);
    luma = dot(rgb, weights);
    let sine = sin(params.creative.z);
    let cosine = cos(params.creative.z);
    rgb = vec3<f32>(
        luma + (rgb.r - luma) * cosine + (rgb.g - rgb.b) * sine * 0.25,
        luma + (rgb.g - luma) * cosine + (rgb.b - rgb.r) * sine * 0.25,
        luma + (rgb.b - luma) * cosine + (rgb.r - rgb.g) * sine * 0.25);
    textureStore(output_texture, vec2<i32>(id.xy),
        vec4<f32>(quantize_stage(rgb), pixel.a));
}
