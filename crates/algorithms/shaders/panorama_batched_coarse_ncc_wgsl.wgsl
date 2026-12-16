struct Params {
    image_width: u32,
    image_height: u32,
    score_width: u32,
    score_height: u32,
    pair_count: u32,
    _padding: u32,
};

@group(0) @binding(0) var<storage, read> luminance: array<f32>;
@group(0) @binding(1) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const SAMPLE_SIDE: u32 = 16u;
const INVALID_SCORE: f32 = -3.402823e38;

fn source_luma(source_base: u32, position: vec2<i32>) -> f32 {
    return luminance[source_base + u32(position.y) * params.image_width + u32(position.x)];
}

fn score_translation(dx: i32, dy: i32, left_base: u32, right_base: u32) -> f32 {
    if (u32(abs(dx)) >= params.image_width || u32(abs(dy)) >= params.image_height) {
        return INVALID_SCORE;
    }
    let overlap_width = params.image_width - u32(abs(dx));
    let overlap_height = params.image_height - u32(abs(dy));
    if (f32(overlap_width) * f32(overlap_height) * 100.0 <
        f32(params.image_width) * f32(params.image_height) * 30.0) {
        return INVALID_SCORE;
    }
    let reference_start_x = u32(max(0, -dx));
    let reference_start_y = u32(max(0, -dy));
    var sum_left = 0.0;
    var sum_right = 0.0;
    var sum_left_squared = 0.0;
    var sum_right_squared = 0.0;
    var sum_product = 0.0;
    for (var sample_y = 0u; sample_y < SAMPLE_SIDE; sample_y++) {
        let local_y = min(((sample_y * 2u + 1u) * overlap_height) /
            (SAMPLE_SIDE * 2u), overlap_height - 1u);
        for (var sample_x = 0u; sample_x < SAMPLE_SIDE; sample_x++) {
            let local_x = min(((sample_x * 2u + 1u) * overlap_width) /
                (SAMPLE_SIDE * 2u), overlap_width - 1u);
            let reference_position = vec2<i32>(
                i32(reference_start_x + local_x), i32(reference_start_y + local_y));
            let current_position = reference_position + vec2<i32>(dx, dy);
            let left_luma = source_luma(left_base, reference_position);
            let right_luma = source_luma(right_base, current_position);
            sum_left += left_luma;
            sum_right += right_luma;
            sum_left_squared += left_luma * left_luma;
            sum_right_squared += right_luma * right_luma;
            sum_product += left_luma * right_luma;
        }
    }
    let sample_count = f32(SAMPLE_SIDE * SAMPLE_SIDE);
    let centered_left = sum_left_squared - sum_left * sum_left / sample_count;
    let centered_right = sum_right_squared - sum_right * sum_right / sample_count;
    let covariance = sum_product - sum_left * sum_right / sample_count;
    let denominator = sqrt(max(centered_left * centered_right, 0.0));
    if (denominator < 0.000001) {
        return -1.0;
    }
    return covariance / denominator;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.score_width || gid.y >= params.score_height || gid.z >= params.pair_count) {
        return;
    }
    let half_width = params.score_width / 2u;
    let half_height = params.score_height / 2u;
    let dx = select(i32(gid.x) - i32(params.score_width), i32(gid.x), gid.x <= half_width);
    let dy = select(i32(gid.y) - i32(params.score_height), i32(gid.y), gid.y <= half_height);
    let pair = pairs[gid.z];
    let source_stride = params.image_width * params.image_height;
    let score_index = (gid.z * params.score_height + gid.y) * params.score_width + gid.x;
    scores[score_index] = score_translation(dx, dy, pair.x * source_stride, pair.y * source_stride);
}
