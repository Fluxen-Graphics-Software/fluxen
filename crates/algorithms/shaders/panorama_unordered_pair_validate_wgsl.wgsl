@group(0) @binding(2) var<storage, read> left_features: array<f32>;
@group(0) @binding(3) var<storage, read> right_features: array<f32>;

fn left_feature_value(index: u32) -> f32 {
    return left_features[index];
}

fn right_feature_value(index: u32) -> f32 {
    return right_features[index];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) lane: u32) {
    validate_pair(lane, params.left, params.right, params.control_index, 0u, 0u);
}
