struct Params {
    width: u32,
    height: u32,
    source_count: u32,
    left: u32,
    right: u32,
    _padding0: u32,
    scale: u32,
    search_radius: u32,
};

@group(0) @binding(0) var left_image: texture_2d<f32>;
@group(0) @binding(1) var pair_record_output: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var right_image: texture_2d<f32>;
@group(0) @binding(4) var registration: texture_2d<f32>;

const SAMPLE_SIDE: u32 = 16u;
const MINIMUM_CONTENT_CORRELATION: f32 = 0.70;

fn store_pair(dx: i32, dy: i32, score: f32, outcome: u32) {
    textureStore(pair_record_output, vec2<i32>(0, 0),
        vec4<f32>(f32(dx), f32(dy), score, f32(outcome)));
}

fn decode_word(pixel: vec4<f32>) -> u32 {
    return (u32(round(pixel.r * 255.0)) << 24u) |
        (u32(round(pixel.g * 255.0)) << 16u) |
        (u32(round(pixel.b * 255.0)) << 8u) |
        u32(round(pixel.a * 255.0));
}

fn luminance(pixel: vec4<f32>) -> f32 {
    return dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn luminance_high_pass(image: texture_2d<f32>, position: vec2<i32>) -> f32 {
    let center = luminance(textureLoad(image, position, 0));
    var neighborhood = 0.0;
    for (var offset_y = -1; offset_y <= 1; offset_y++) {
        for (var offset_x = -1; offset_x <= 1; offset_x++) {
            if (offset_x == 0 && offset_y == 0) {
                continue;
            }
            let neighbor = clamp(
                position + vec2<i32>(offset_x, offset_y),
                vec2<i32>(0),
                vec2<i32>(i32(params.width) - 1, i32(params.height) - 1),
            );
            neighborhood += luminance(textureLoad(image, neighbor, 0));
        }
    }
    return center - neighborhood / 8.0;
}

fn candidate_similarity(dx: i32, dy: i32) -> f32 {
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
            let left_luma = luminance(textureLoad(left_image, reference_position, 0));
            let right_luma = luminance(textureLoad(right_image, current_position, 0));
            sum_left += left_luma;
            sum_right += right_luma;
            sum_left_squared += left_luma * left_luma;
            sum_right_squared += right_luma * right_luma;
            sum_product += left_luma * right_luma;
            let left_high_pass = luminance_high_pass(left_image, reference_position);
            let right_high_pass = luminance_high_pass(right_image, current_position);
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

@compute @workgroup_size(1, 1, 1)
fn main() {
    let encoded_x = textureLoad(registration, vec2<i32>(0, 0), 0);
    let encoded_y = textureLoad(registration, vec2<i32>(1, 0), 0);
    let encoded_status = textureLoad(registration, vec2<i32>(2, 0), 0);
    let coarse_dx = bitcast<i32>(decode_word(encoded_x));
    let coarse_dy = bitcast<i32>(decode_word(encoded_y));
    let outcome = u32(round(encoded_status.r * 255.0));
    let confidence = encoded_status.g;
    if (outcome != 1u) {
        store_pair(-coarse_dx * i32(params.scale), -coarse_dy * i32(params.scale),
            0.0, outcome);
        return;
    }

    let center_dx = coarse_dx * i32(params.scale);
    let center_dy = coarse_dy * i32(params.scale);
    var best_dx = center_dx;
    var best_dy = center_dy;
    var best_similarity = -2.0;
    for (var offset_y = -i32(params.search_radius); offset_y <= i32(params.search_radius); offset_y++) {
        for (var offset_x = -i32(params.search_radius); offset_x <= i32(params.search_radius); offset_x++) {
            let candidate_dx = center_dx + offset_x;
            let candidate_dy = center_dy + offset_y;
            if (u32(abs(candidate_dx)) >= params.width || u32(abs(candidate_dy)) >= params.height) {
                continue;
            }
            let similarity = candidate_similarity(candidate_dx, candidate_dy);
            if (similarity > best_similarity) {
                best_similarity = similarity;
                best_dx = candidate_dx;
                best_dy = candidate_dy;
            }
        }
    }
    if (best_similarity < MINIMUM_CONTENT_CORRELATION) {
        store_pair(-best_dx, -best_dy, 0.0, 4u);
        return;
    }
    let score = clamp(best_similarity, 0.0, 1.0);
    store_pair(-best_dx, -best_dy, score, 1u);
}
