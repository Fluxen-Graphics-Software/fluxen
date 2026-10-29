
struct Parameters {
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    x0: f32,
    x1: f32,
    x2: f32,
    y0: f32,
    y1: f32,
    y2: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

fn sample_or_zero(coordinate: vec2<i32>) -> vec4<f32> {
    if (coordinate.x < 0 || coordinate.y < 0 ||
        coordinate.x >= i32(parameters.input_width) || coordinate.y >= i32(parameters.input_height)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(input_texture, coordinate, 0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.output_width || id.y >= parameters.output_height) {
        return;
    }

    let output = vec3<f32>(f32(id.x), f32(id.y), 1.0);
    let source = vec2<f32>(
        parameters.x0 * output.x + parameters.x1 * output.y + parameters.x2,
        parameters.y0 * output.x + parameters.y1 * output.y + parameters.y2
    );
    let base = vec2<i32>(floor(source));
    let weight = fract(source);
    let top = mix(sample_or_zero(base), sample_or_zero(base + vec2<i32>(1, 0)), weight.x);
    let bottom = mix(
        sample_or_zero(base + vec2<i32>(0, 1)),
        sample_or_zero(base + vec2<i32>(1, 1)),
        weight.x
    );
    textureStore(output_texture, vec2<i32>(id.xy), mix(top, bottom, weight.y));
}
