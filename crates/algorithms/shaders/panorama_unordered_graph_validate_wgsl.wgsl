struct Params {
    source_count: u32,
    source_width: u32,
    source_height: u32,
    canvas_width: u32,
    canvas_height: u32,
    origin_x: i32,
    origin_y: i32,
    loop_tolerance: u32,
};

@group(0) @binding(0) var<storage, read> pair_matrix: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> poses: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

fn packed_status(code: u32, index: u32) -> u32 {
    return (code << 28u) | (index & 0x0fffffffu);
}

fn inside_canvas(position: i32, origin: i32, canvas_size: u32, source_size: u32) -> bool {
    if (position < origin || canvas_size < source_size) {
        return false;
    }
    let local = bitcast<u32>(position) - bitcast<u32>(origin);
    return local <= canvas_size - source_size;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * 4194240u + id.x;
    let matrix_size = params.source_count * params.source_count;

    if (index < params.source_count) {
        let pose = poses[index];
        if (bitcast<f32>(pose.x) <= 0.0) {
            atomicMin(&status[0], packed_status(5u, index));
        } else {
            let x = bitcast<i32>(pose.z);
            let y = bitcast<i32>(pose.w);
            if (!inside_canvas(x, params.origin_x, params.canvas_width, params.source_width) ||
                !inside_canvas(y, params.origin_y, params.canvas_height, params.source_height)) {
                atomicMin(&status[0], packed_status(4u, index));
            }
        }
    }

    if (index < matrix_size) {
        let left = index / params.source_count;
        let right = index % params.source_count;
        if (left < right) {
            let edge = pair_matrix[index];
            if (edge.w == 1u) {
                let left_pose = poses[left];
                let right_pose = poses[right];
                let left_x = bitcast<i32>(left_pose.z);
                let left_y = bitcast<i32>(left_pose.w);
                let right_x = bitcast<i32>(right_pose.z);
                let right_y = bitcast<i32>(right_pose.w);
                let residual_x = right_x - left_x - bitcast<i32>(edge.x);
                let residual_y = right_y - left_y - bitcast<i32>(edge.y);
                let path_bottleneck = min(
                    bitcast<f32>(left_pose.x),
                    bitcast<f32>(right_pose.x),
                );
                let edge_score = bitcast<f32>(edge.z);
                let weaker_than_solved_path = edge_score + 0.000001 < path_bottleneck;
                if (abs(residual_x) > i32(params.loop_tolerance) ||
                    abs(residual_y) > i32(params.loop_tolerance)) && !weaker_than_solved_path {
                    atomicMin(&status[0], packed_status(6u, index));
                }
            } else if (params.source_count == 2u && left == 0u && right == 1u) {
                if (edge.w == 2u) {
                    atomicMin(&status[0], packed_status(1u, 0u));
                } else if (edge.w == 3u) {
                    atomicMin(&status[0], packed_status(2u, 0u));
                } else if (edge.w == 5u) {
                    atomicMin(&status[0], packed_status(3u, 0u));
                }
            }
        }
    }
}
