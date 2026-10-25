
struct SobelParams {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: SobelParams;

fn luma(pixel: vec4<f32>) -> f32 {
    return dot(pixel.rgb, vec3<f32>(0.299, 0.587, 0.114));
}

fn sample_luma(center: vec2<i32>) -> f32 {
    let clamped = clamp(center, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    return luma(textureLoad(input_texture, clamped, 0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let center = vec2<i32>(id.xy);
    let gx = sample_luma(center + vec2<i32>(1, -1))
        + 2.0 * sample_luma(center + vec2<i32>(1, 0))
        + sample_luma(center + vec2<i32>(1, 1))
        - sample_luma(center + vec2<i32>(-1, -1))
        - 2.0 * sample_luma(center + vec2<i32>(-1, 0))
        - sample_luma(center + vec2<i32>(-1, 1));
    let gy = sample_luma(center + vec2<i32>(-1, 1))
        + 2.0 * sample_luma(center + vec2<i32>(0, 1))
        + sample_luma(center + vec2<i32>(1, 1))
        - sample_luma(center + vec2<i32>(-1, -1))
        - 2.0 * sample_luma(center + vec2<i32>(0, -1))
        - sample_luma(center + vec2<i32>(1, -1));
    let magnitude = clamp(sqrt(gx * gx + gy * gy), 0.0, 1.0);
    let alpha = textureLoad(input_texture, center, 0).a;
    textureStore(output_texture, center, vec4<f32>(magnitude, magnitude, magnitude, alpha));
}
