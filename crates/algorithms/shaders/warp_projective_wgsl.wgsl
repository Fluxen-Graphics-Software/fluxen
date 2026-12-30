
struct Parameters {
    width: u32,
    height: u32,
    m00: f32, m01: f32, m02: f32,
    m10: f32, m11: f32, m12: f32,
    m20: f32, m21: f32, m22: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

fn sample_or_zero(coordinate: vec2<i32>) -> vec4<f32> {
    if (coordinate.x < 0 || coordinate.y < 0 ||
        coordinate.x >= i32(parameters.width) || coordinate.y >= i32(parameters.height)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(input_texture, coordinate, 0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) { return; }
    let output = vec2<f32>(id.xy);
    let denominator = parameters.m20 * output.x + parameters.m21 * output.y + parameters.m22;
    let denominator_limit = 1.1920928955078125e-7f; // f32::EPSILON, as in warp_rgba8_projective
    if (abs(denominator) <= denominator_limit) {
        textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }
    let source = vec2<f32>(
        (parameters.m00 * output.x + parameters.m01 * output.y + parameters.m02) / denominator,
        (parameters.m10 * output.x + parameters.m11 * output.y + parameters.m12) / denominator);
    let base = vec2<i32>(floor(source));
    let weight = fract(source);
    let top = mix(sample_or_zero(base), sample_or_zero(base + vec2<i32>(1, 0)), weight.x);
    let bottom = mix(sample_or_zero(base + vec2<i32>(0, 1)),
        sample_or_zero(base + vec2<i32>(1, 1)), weight.x);
    textureStore(output_texture, vec2<i32>(id.xy), mix(top, bottom, weight.y));
}
