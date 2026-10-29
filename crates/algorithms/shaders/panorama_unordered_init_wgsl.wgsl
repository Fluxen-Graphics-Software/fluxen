struct Params {
    pixel_count: u32,
    source_count: u32,
    origin_x: i32,
    origin_y: i32,
    source_width: u32,
    source_height: u32,
    canvas_width: u32,
    canvas_height: u32,
    dispatch_width: u32,
    _pair_count: u32,
};

@group(0) @binding(0) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> layout_data: array<u32>;
@group(0) @binding(3) var<storage, read_write> pair_matrix: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> poses: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> selected: array<u32>;
@group(0) @binding(6) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.y * params.dispatch_width + gid.x;
    let layout_words = 4u + params.source_count * 2u;
    let matrix_entries = params.source_count * params.source_count;

    if (index < params.pixel_count) {
        sums[index] = vec4<f32>(0.0);
        weights[index] = 0.0;
    }
    if (index < layout_words) {
        layout_data[index] = 0u;
    }
    if (index < matrix_entries) {
        pair_matrix[index] = vec4<u32>(0u);
    }
    if (index < params.source_count) {
        if (index == 0u) {
            poses[index] = vec4<u32>(bitcast<u32>(1.0), 0u, 0u, 0u);
        } else {
            poses[index] = vec4<u32>(0u);
        }
    }
    if (index == 0u) {
        layout_data[0] = 0u;
        layout_data[1] = 0u;
        layout_data[2] = 0u;
        layout_data[3] = 0u;
        selected[0] = 0xffffffffu;
        atomicStore(&status[0], 0xffffffffu);
    }
}
