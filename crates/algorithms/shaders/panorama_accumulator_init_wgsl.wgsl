struct Params {
    pixel_count: u32,
    source_count: u32,
    origin_x: i32,
    origin_y: i32,
    single_source: u32,
    source_width: u32,
    source_height: u32,
    canvas_width: u32,
    canvas_height: u32,
    dispatch_width: u32,
};

@group(0) @binding(0) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> layout_data: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layout_index = gid.y * params.dispatch_width + gid.x;
    if (layout_index < params.pixel_count) {
        sums[layout_index] = vec4<f32>(0.0);
        weights[layout_index] = 0.0;
    }
    let layout_words = 4u + params.source_count * 2u;
    if (layout_index < layout_words) { layout_data[layout_index] = 0u; }
    if (layout_index == 0u) {
        layout_data[0] = 0u;
        layout_data[1] = 0u;
        layout_data[2] = 0u;
        layout_data[3] = 0u;
        layout_data[4] = bitcast<u32>(-params.origin_x);
        layout_data[5] = bitcast<u32>(-params.origin_y);
        if (params.single_source != 0u &&
            (params.origin_x > 0 || params.origin_y > 0 ||
             -params.origin_x + i32(params.source_width) > i32(params.canvas_width) ||
             -params.origin_y + i32(params.source_height) > i32(params.canvas_height))) {
            layout_data[0] = 4u;
            layout_data[1] = 0u;
        }
    }
}
