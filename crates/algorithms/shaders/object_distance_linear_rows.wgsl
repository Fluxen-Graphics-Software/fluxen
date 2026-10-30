struct Params {
    width: u32,
    height: u32,
    row_start: u32,
    row_count: u32,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var horizontal_distance: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<storage, read_write> row_distances: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.y >= params.row_count) {
        return;
    }
    let row = params.row_start + id.y;
    let infinity = bitcast<f32>(0x7f800000u);

    var nearest_background = -1;
    for (var x = 0u; x < params.width; x++) {
        let pixel = textureLoad(source, vec2<i32>(i32(x), i32(row)), 0);
        if (pixel.r < 0.5) {
            nearest_background = i32(x);
        }
        let distance = select(
            infinity,
            f32(i32(x) - nearest_background) * f32(i32(x) - nearest_background),
            nearest_background >= 0,
        );
        row_distances[id.y * params.width + x] = distance;
    }

    storageBarrier();

    nearest_background = -1;
    var x = params.width;
    loop {
        if (x == 0u) {
            break;
        }
        x -= 1u;
        let pixel = textureLoad(source, vec2<i32>(i32(x), i32(row)), 0);
        if (pixel.r < 0.5) {
            nearest_background = i32(x);
        }
        let right_distance = select(
            infinity,
            f32(nearest_background - i32(x)) * f32(nearest_background - i32(x)),
            nearest_background >= 0,
        );
        let index = id.y * params.width + x;
        let distance = min(row_distances[index], right_distance);
        let foreground = select(0.0, 1.0, pixel.r >= 0.5);
        textureStore(
            horizontal_distance,
            vec2<i32>(i32(x), i32(row)),
            vec4<f32>(distance, 0.0, 0.0, foreground),
        );
    }
}
