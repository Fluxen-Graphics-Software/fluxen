struct Params {
    width: u32,
    height: u32,
    column_start: u32,
    column_count: u32,
};

@group(0) @binding(0) var horizontal_distance: texture_2d<f32>;
@group(0) @binding(1) var output_distance: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read_write> envelope: array<vec2<i32>>;
@group(0) @binding(3) var<uniform> params: Params;

fn ceil_divide(numerator: i32, denominator: i32) -> i32 {
    if (numerator <= 0) {
        return numerator / denominator;
    }
    return (numerator + denominator - 1) / denominator;
}

@compute @workgroup_size(8, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.column_count) {
        return;
    }
    let column = params.column_start + id.x;
    let infinity = bitcast<f32>(0x7f800000u);
    let negative_infinity = bitcast<i32>(0x80000000u);

    let base = id.x * params.height;
    var count = 0u;
    for (var y = 0u; y < params.height; y++) {
        let cost = textureLoad(horizontal_distance, vec2<i32>(i32(column), i32(y)), 0).r;
        if (cost == infinity) {
            continue;
        }

        var breakpoint = negative_infinity;
        loop {
            if (count == 0u) {
                break;
            }
            let previous = envelope[base + count - 1u];
            let previous_y = previous.x;
            let previous_cost = i32(textureLoad(
                horizontal_distance,
                vec2<i32>(i32(column), previous_y),
                0,
            ).r);
            let current_cost = i32(cost);
            let current_y = i32(y);
            let numerator =
                current_cost + current_y * current_y -
                previous_cost - previous_y * previous_y;
            let denominator = 2 * (current_y - previous_y);
            breakpoint = ceil_divide(numerator, denominator);
            if (breakpoint > previous.y) {
                break;
            }
            count -= 1u;
        }

        if (count == 0u) {
            breakpoint = negative_infinity;
        }
        envelope[base + count] = vec2<i32>(i32(y), breakpoint);
        count += 1u;
    }

    storageBarrier();

    var active_index = 0u;
    for (var y = 0u; y < params.height; y++) {
        let source = textureLoad(horizontal_distance, vec2<i32>(i32(column), i32(y)), 0);
        var distance = infinity;
        if (count > 0u) {
            loop {
                if (active_index + 1u >= count) {
                    break;
                }
                if (i32(y) < envelope[base + active_index + 1u].y) {
                    break;
                }
                active_index += 1u;
            }
            let site_y = envelope[base + active_index].x;
            let site_cost = textureLoad(
                horizontal_distance,
                vec2<i32>(i32(column), site_y),
                0,
            ).r;
            let dy = f32(i32(y) - site_y);
            distance = sqrt(site_cost + dy * dy);
        }
        textureStore(
            output_distance,
            vec2<i32>(i32(column), i32(y)),
            vec4<f32>(distance, 0.0, 0.0, source.a),
        );
    }
}
