struct Params {
    width: u32,
    height: u32,
    control_width: u32,
    control_height: u32,
    source_count: u32,
    left: u32,
    right: u32,
    scale: u32,
    search_radius: u32,
    control_index: u32,
};

struct PairControl {
    offset: vec2<i32>,
    outcome: u32,
};

@group(0) @binding(0) var registration: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pair_matrix: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

const SAMPLE_SIDE: u32 = 16u;
const MINIMUM_CONTENT_CORRELATION: f32 = 0.70;
const CANDIDATE_LANES: u32 = 64u;
const NO_CANDIDATE: u32 = 0xffffffffu;
var<workgroup> lane_scores: array<f32, CANDIDATE_LANES>;
var<workgroup> lane_candidates: array<u32, CANDIDATE_LANES>;

fn store_pair(left: u32, right: u32, dx: i32, dy: i32, score: f32, outcome: u32) {
    let forward = left * params.source_count + right;
    let reverse = right * params.source_count + left;
    let score_bits = bitcast<u32>(score);
    pair_matrix[forward] = vec4<u32>(bitcast<u32>(dx), bitcast<u32>(dy), score_bits, outcome);
    pair_matrix[reverse] = vec4<u32>(bitcast<u32>(-dx), bitcast<u32>(-dy), score_bits, outcome);
}

fn feature_index(position: vec2<i32>) -> u32 {
    return (u32(position.y) * params.width + u32(position.x)) * 2u;
}

fn load_pair_control(control_index: u32) -> PairControl {
    let record = textureLoad(registration, vec2<i32>(i32(control_index), 0), 0);
    let finite = all(record == record) && all(abs(record) <= vec4<f32>(3.402823e38));
    if (!finite || fract(record.x) != 0.0 || fract(record.y) != 0.0 ||
        abs(record.x) > f32(params.control_width / 2u) ||
        abs(record.y) > f32(params.control_height / 2u)) {
        return PairControl(vec2<i32>(0), 5u);
    }
    let peak = record.z;
    let runner_up = record.w;
    let confidence = (peak - runner_up) / max(abs(peak), 0.000001);
    let ambiguous = peak <= 0.0001 || runner_up >= peak || confidence < 0.05;
    return PairControl(vec2<i32>(round(record.xy)), select(1u, 2u, ambiguous));
}

fn candidate_similarity(dx: i32, dy: i32, left_feature_base: u32, right_feature_base: u32) -> f32 {
    let overlap_width = params.width - u32(abs(dx));
    let overlap_height = params.height - u32(abs(dy));
    if (f32(overlap_width) * f32(overlap_height) * 100.0 <
        f32(params.width) * f32(params.height) * 30.0) {
        return -2.0;
    }
    let reference_start_x = u32(max(0, -dx));
    let reference_start_y = u32(max(0, -dy));
    var sum_left = 0.0;
    var sum_right = 0.0;
    var sum_left_squared = 0.0;
    var sum_right_squared = 0.0;
    var sum_product = 0.0;
    var sum_left_high_pass = 0.0;
    var sum_right_high_pass = 0.0;
    var sum_left_high_pass_squared = 0.0;
    var sum_right_high_pass_squared = 0.0;
    var sum_high_pass_product = 0.0;
    for (var sample_y = 0u; sample_y < SAMPLE_SIDE; sample_y++) {
        let local_y = min(((sample_y * 2u + 1u) * overlap_height) /
            (SAMPLE_SIDE * 2u), overlap_height - 1u);
        for (var sample_x = 0u; sample_x < SAMPLE_SIDE; sample_x++) {
            let local_x = min(((sample_x * 2u + 1u) * overlap_width) /
                (SAMPLE_SIDE * 2u), overlap_width - 1u);
            let reference_position = vec2<i32>(
                i32(reference_start_x + local_x), i32(reference_start_y + local_y));
            let current_position = reference_position + vec2<i32>(dx, dy);
            let left_feature = left_feature_base + feature_index(reference_position);
            let right_feature = right_feature_base + feature_index(current_position);
            let left_luma = left_feature_value(left_feature);
            let right_luma = right_feature_value(right_feature);
            sum_left += left_luma;
            sum_right += right_luma;
            sum_left_squared += left_luma * left_luma;
            sum_right_squared += right_luma * right_luma;
            sum_product += left_luma * right_luma;
            let left_high_pass = left_feature_value(left_feature + 1u);
            let right_high_pass = right_feature_value(right_feature + 1u);
            sum_left_high_pass += left_high_pass;
            sum_right_high_pass += right_high_pass;
            sum_left_high_pass_squared += left_high_pass * left_high_pass;
            sum_right_high_pass_squared += right_high_pass * right_high_pass;
            sum_high_pass_product += left_high_pass * right_high_pass;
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
    let luminance_similarity = covariance / denominator;
    let centered_left_high_pass = sum_left_high_pass_squared -
        sum_left_high_pass * sum_left_high_pass / sample_count;
    let centered_right_high_pass = sum_right_high_pass_squared -
        sum_right_high_pass * sum_right_high_pass / sample_count;
    let high_pass_covariance = sum_high_pass_product -
        sum_left_high_pass * sum_right_high_pass / sample_count;
    let high_pass_denominator = sqrt(max(
        centered_left_high_pass * centered_right_high_pass,
        0.0,
    ));
    if (high_pass_denominator < 0.000001) {
        return -1.0;
    }
    let high_pass_similarity = high_pass_covariance / high_pass_denominator;
    return min(luminance_similarity, high_pass_similarity);
}

fn validate_pair(
    lane: u32,
    left: u32,
    right: u32,
    control_index: u32,
    left_feature_base: u32,
    right_feature_base: u32,
) {
    let control = load_pair_control(control_index);
    let outcome = control.outcome;
    let center_dx = control.offset.x * i32(params.scale);
    let center_dy = control.offset.y * i32(params.scale);
    let side = params.search_radius * 2u + 1u;
    var best_similarity = -2.0;
    var best_candidate = NO_CANDIDATE;
    if (outcome == 1u) {
        for (var candidate = lane; candidate < side * side; candidate += CANDIDATE_LANES) {
            let candidate_dx = center_dx + i32(candidate % side) - i32(params.search_radius);
            let candidate_dy = center_dy + i32(candidate / side) - i32(params.search_radius);
            if (u32(abs(candidate_dx)) >= params.width || u32(abs(candidate_dy)) >= params.height) {
                continue;
            }
            let similarity = candidate_similarity(candidate_dx, candidate_dy, left_feature_base, right_feature_base);
            if (similarity > best_similarity) {
                best_similarity = similarity;
                best_candidate = candidate;
            }
        }
    }
    lane_scores[lane] = best_similarity;
    lane_candidates[lane] = best_candidate;
    workgroupBarrier();
    if (lane != 0u) {
        return;
    }
    if (outcome != 1u) {
        store_pair(left, right, -center_dx, -center_dy, 0.0, outcome);
        return;
    }
    for (var index = 1u; index < CANDIDATE_LANES; index++) {
        let score = lane_scores[index];
        let candidate = lane_candidates[index];
        if (score > best_similarity || (score == best_similarity && candidate < best_candidate)) {
            best_similarity = score;
            best_candidate = candidate;
        }
    }
    var best_dx = center_dx;
    var best_dy = center_dy;
    if (best_candidate != NO_CANDIDATE) {
        best_dx += i32(best_candidate % side) - i32(params.search_radius);
        best_dy += i32(best_candidate / side) - i32(params.search_radius);
    }
    if (best_similarity < MINIMUM_CONTENT_CORRELATION) {
        store_pair(left, right, -best_dx, -best_dy, 0.0, 4u);
        return;
    }
    let score = clamp(best_similarity, 0.0, 1.0);
    store_pair(left, right, -best_dx, -best_dy, score, 1u);
}
