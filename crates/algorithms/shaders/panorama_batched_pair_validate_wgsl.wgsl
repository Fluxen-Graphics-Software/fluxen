@group(0) @binding(2) var<storage, read> source_features: array<f32>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2<u32>>;

fn left_feature_value(index: u32) -> f32 {
    return source_features[index];
}

fn right_feature_value(index: u32) -> f32 {
    return source_features[index];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let pair_index = group.x;
    let pair = pairs[pair_index];
    let feature_stride = params.width * params.height * 2u;
    validate_pair(lane, pair.x, pair.y, pair_index, pair.x * feature_stride, pair.y * feature_stride);
}
