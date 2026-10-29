struct Params {
    width: u32,
    height: u32,
    radius: u32,
    _padding: u32,
};

@group(0) @binding(0) var score_surface: texture_2d<f32>;
@group(0) @binding(1) var registration: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn earlier(x: u32, y: u32, best_x: u32, best_y: u32) -> bool {
    return y < best_y || (y == best_y && x < best_x);
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    var peak = -3.402823e38;
    var peak_x = 0u;
    var peak_y = 0u;
    for (var y = 0u; y < params.height; y++) {
        for (var x = 0u; x < params.width; x++) {
            let score = textureLoad(score_surface, vec2<i32>(i32(x), i32(y)), 0).r;
            if (score > peak || (score == peak && earlier(x, y, peak_x, peak_y))) {
                peak = score;
                peak_x = x;
                peak_y = y;
            }
        }
    }

    var runner_up = -3.402823e38;
    for (var y = 0u; y < params.height; y++) {
        for (var x = 0u; x < params.width; x++) {
            let dx = abs(i32(x) - i32(peak_x));
            let dy = abs(i32(y) - i32(peak_y));
            let wrapped_dx = min(dx, i32(params.width) - dx);
            let wrapped_dy = min(dy, i32(params.height) - dy);
            if (max(wrapped_dx, wrapped_dy) <= i32(params.radius)) {
                continue;
            }
            let score = textureLoad(score_surface, vec2<i32>(i32(x), i32(y)), 0).r;
            runner_up = max(runner_up, score);
        }
    }
    let dx = select(i32(peak_x) - i32(params.width), i32(peak_x), peak_x <= params.width / 2u);
    let dy = select(i32(peak_y) - i32(params.height), i32(peak_y), peak_y <= params.height / 2u);
    textureStore(
        registration,
        vec2<i32>(0, 0),
        vec4<f32>(f32(dx), f32(dy), peak, runner_up),
    );
}
