struct Params {
    source_count: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
};

@group(0) @binding(0) var<storage, read> pair_matrix: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> poses: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> selected: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let destination = id.x;
    let source = selected[0];
    if (destination >= params.source_count || source >= params.source_count) {
        return;
    }
    let existing = poses[destination];
    if ((existing.y & 0x80000000u) != 0u || destination == source) {
        return;
    }

    let edge = pair_matrix[source * params.source_count + destination];
    if (edge.w != 1u) {
        return;
    }
    let source_pose = poses[source];
    let source_score = bitcast<f32>(source_pose.x);
    let edge_score = bitcast<f32>(edge.z);
    let candidate_score = min(source_score, edge_score);
    let source_hops = source_pose.y & 0x7fffffffu;
    let candidate_hops = source_hops + 1u;
    let existing_score = bitcast<f32>(existing.x);
    let existing_hops = existing.y & 0x7fffffffu;
    let improves = candidate_score > existing_score ||
        (candidate_score == existing_score && candidate_hops < existing_hops);
    if (!improves || candidate_score <= 0.0) {
        return;
    }

    let source_x = bitcast<i32>(source_pose.z);
    let source_y = bitcast<i32>(source_pose.w);
    let offset_x = bitcast<i32>(edge.x);
    let offset_y = bitcast<i32>(edge.y);
    poses[destination] = vec4<u32>(
        bitcast<u32>(candidate_score),
        candidate_hops,
        bitcast<u32>(source_x + offset_x),
        bitcast<u32>(source_y + offset_y),
    );
}
