struct Params { canvas_width: u32, canvas_height: u32, source_width: u32, source_height: u32, feather: u32, source_index: u32, dispatch_width: u32 };
@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> weights: array<f32>;
@group(0) @binding(3) var<storage, read> layout_data: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.y * params.dispatch_width + gid.x;
    let pixel_count = params.canvas_width * params.canvas_height;
    if (index >= pixel_count || layout_data[0] != 0u) { return; }
    let x = index % params.canvas_width;
    let y = index / params.canvas_width;
    let placement = 4u + params.source_index * 2u;
    let source_x = i32(x) - bitcast<i32>(layout_data[placement]);
    let source_y = i32(y) - bitcast<i32>(layout_data[placement + 1u]);
    if (source_x < 0 || source_y < 0 || source_x >= i32(params.source_width) || source_y >= i32(params.source_height)) { return; }
    let edge = min(min(source_x + 1, source_y + 1), min(i32(params.source_width) - source_x, i32(params.source_height) - source_y));
    let amount = clamp(f32(edge) / f32(params.feather), 0.0, 1.0);
    sums[index] += textureLoad(source_image, vec2<i32>(source_x, source_y), 0) * amount;
    weights[index] += amount;
}
