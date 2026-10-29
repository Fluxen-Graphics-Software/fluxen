struct Params {
    source_count: u32,
    origin_x: i32,
    origin_y: i32,
    canvas_width: u32,
    canvas_height: u32,
};

@group(0) @binding(0) var<storage, read> poses: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> status: array<u32>;
@group(0) @binding(2) var<storage, read_write> layout_data: array<u32>;
@group(0) @binding(3) var<storage, read> pair_matrix: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    let packed = status[0];
    var code = 0u;
    var failing_index = 0u;
    if (packed != 0xffffffffu) {
        code = packed >> 28u;
        failing_index = packed & 0x0fffffffu;
    }

    if (index == 0u) {
        layout_data[0] = code;
        layout_data[1] = failing_index;
        layout_data[2] = 0u;
        layout_data[3] = 0u;
        if (code == 6u) {
            let left = failing_index / params.source_count;
            let right = failing_index % params.source_count;
            let edge = pair_matrix[failing_index];
            let left_pose = poses[left];
            let right_pose = poses[right];
            let residual_x = bitcast<i32>(right_pose.z) - bitcast<i32>(left_pose.z) - bitcast<i32>(edge.x);
            let residual_y = bitcast<i32>(right_pose.w) - bitcast<i32>(left_pose.w) - bitcast<i32>(edge.y);
            layout_data[2] = bitcast<u32>(residual_x);
            layout_data[3] = bitcast<u32>(residual_y);
        }
    }
    if (index < params.source_count) {
        let pose = poses[index];
        let world_x = bitcast<i32>(pose.z);
        let world_y = bitcast<i32>(pose.w);
        let canvas_x = bitcast<u32>(world_x) - bitcast<u32>(params.origin_x);
        let canvas_y = bitcast<u32>(world_y) - bitcast<u32>(params.origin_y);
        let offset = 4u + index * 2u;
        layout_data[offset] = canvas_x;
        layout_data[offset + 1u] = canvas_y;
    }
}
