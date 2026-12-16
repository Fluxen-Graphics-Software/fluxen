struct Params {
    width: u32,
    height: u32,
    radius: u32,
    pair_count: u32,
};

@group(0) @binding(0) var registration: texture_storage_2d<rgba32float, write>;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

const LANE_COUNT: u32 = 256u;
const INVALID_SCORE: f32 = -3.402823e38;

var<workgroup> peak_scores: array<f32, 256>;
var<workgroup> peak_indices: array<u32, 256>;
var<workgroup> runner_scores: array<f32, 256>;

fn better_peak(score: f32, index: u32, other_score: f32, other_index: u32) -> bool {
    return score > other_score || (score == other_score && index < other_index);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let pair = group.x;
    if (pair >= params.pair_count) {
        return;
    }
    let count = params.width * params.height;
    let score_base = pair * count;
    var best_score = INVALID_SCORE;
    var best_index = 0xffffffffu;
    for (var index = lane; index < count; index += LANE_COUNT) {
        let score = scores[score_base + index];
        if (better_peak(score, index, best_score, best_index)) {
            best_score = score;
            best_index = index;
        }
    }
    peak_scores[lane] = best_score;
    peak_indices[lane] = best_index;
    workgroupBarrier();

    for (var stride = LANE_COUNT / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride && better_peak(
            peak_scores[lane + stride], peak_indices[lane + stride],
            peak_scores[lane], peak_indices[lane])) {
            peak_scores[lane] = peak_scores[lane + stride];
            peak_indices[lane] = peak_indices[lane + stride];
        }
        workgroupBarrier();
    }

    let peak_index = peak_indices[0];
    let peak_x = peak_index % params.width;
    let peak_y = peak_index / params.width;
    var runner_up = INVALID_SCORE;
    for (var index = lane; index < count; index += LANE_COUNT) {
        let x = index % params.width;
        let y = index / params.width;
        let dx = abs(i32(x) - i32(peak_x));
        let dy = abs(i32(y) - i32(peak_y));
        let wrapped_dx = min(dx, i32(params.width) - dx);
        let wrapped_dy = min(dy, i32(params.height) - dy);
        if (max(wrapped_dx, wrapped_dy) > i32(params.radius)) {
            runner_up = max(runner_up, scores[score_base + index]);
        }
    }
    runner_scores[lane] = runner_up;
    workgroupBarrier();

    for (var stride = LANE_COUNT / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            runner_scores[lane] = max(runner_scores[lane], runner_scores[lane + stride]);
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        let dx = select(i32(peak_x) - i32(params.width), i32(peak_x), peak_x <= params.width / 2u);
        let dy = select(i32(peak_y) - i32(params.height), i32(peak_y), peak_y <= params.height / 2u);
        textureStore(
            registration,
            vec2<i32>(i32(pair), 0),
            vec4<f32>(f32(dx), f32(dy), peak_scores[0], runner_scores[0]),
        );
    }
}
