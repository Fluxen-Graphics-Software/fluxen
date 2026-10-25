struct CurvesParams { points: array<vec4<f32>, 4>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: CurvesParams;

fn sample_curve(value: f32, channel: u32) -> f32 {
    let position = clamp(value, 0.0, 1.0) * 4.0;
    let index = min(u32(floor(position)), 3u);
    let fraction = position - f32(index);
    var points = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
    if (channel == 0u) { points = array<f32, 5>(params.points[0].x, params.points[0].y, params.points[0].z, params.points[0].w, params.points[1].x); }
    if (channel == 1u) { points = array<f32, 5>(params.points[1].y, params.points[1].z, params.points[1].w, params.points[2].x, params.points[2].y); }
    if (channel == 2u) { points = array<f32, 5>(params.points[2].z, params.points[2].w, params.points[3].x, params.points[3].y, params.points[3].z); }
    return points[index] + (points[index + 1u] - points[index]) * fraction;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let rgb = vec3<f32>(sample_curve(pixel.r, 0u), sample_curve(pixel.g, 1u), sample_curve(pixel.b, 2u));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(rgb, pixel.a));
}
