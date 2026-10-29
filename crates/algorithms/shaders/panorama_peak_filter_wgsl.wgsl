struct Params {
    width: u32,
    height: u32,
    radius: u32,
    _padding: u32,
};

@group(0) @binding(0) var correlation_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var peak_texture: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let peak = textureLoad(peak_texture, vec2<i32>(0), 0);
    let peak_x = i32(peak.g);
    let peak_y = i32(peak.b);
    let x = i32(id.x);
    let y = i32(id.y);
    let width = i32(params.width);
    let height = i32(params.height);
    let raw_dx = abs(x - peak_x);
    let raw_dy = abs(y - peak_y);
    let wrapped_dx = min(raw_dx, width - raw_dx);
    let wrapped_dy = min(raw_dy, height - raw_dy);
    let in_peak_neighborhood = max(wrapped_dx, wrapped_dy) <= i32(params.radius);
    let source = textureLoad(correlation_texture, vec2<i32>(id.xy), 0);
    let score = select(source.r, -3.402823e38, in_peak_neighborhood);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(score, 0.0, 0.0, 1.0));
}
