struct Params {
    input_width: u32,
    input_height: u32,
    canvas_width: u32,
    canvas_height: u32,
    canvas_origin_x: i32,
    canvas_origin_y: i32,
};

@group(0) @binding(0) var edge_top: texture_2d<f32>;
@group(0) @binding(1) var packed_layout: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var edge_left: texture_2d<f32>;
@group(0) @binding(4) var edge_right: texture_2d<f32>;
@group(0) @binding(5) var edge_bottom: texture_2d<f32>;

fn finite(value: f32) -> bool {
    return value == value && abs(value) < 3.0e38;
}

fn byte(value: u32, shift: u32) -> f32 {
    return f32((value >> shift) & 255u) / 255.0;
}

fn store_word(pixel: i32, value: u32) {
    textureStore(
        packed_layout,
        vec2<i32>(pixel, 0),
        vec4<f32>(byte(value, 0u), byte(value, 8u), byte(value, 16u), byte(value, 24u)),
    );
}

fn store_status(code: u32, detail: u32) {
    textureStore(
        packed_layout,
        vec2<i32>(8, 0),
        vec4<f32>(
            f32(code) / 255.0,
            f32(detail & 255u) / 255.0,
            0.0,
            0.0,
        ),
    );
}

fn store_cycle(residual: vec2<i32>) {
    store_status(9u, 0u);
    store_word(9, bitcast<u32>(residual.x));
    store_word(10, bitcast<u32>(residual.y));
}

fn valid_registration(record: vec4<f32>, edge: u32) -> u32 {
    if !finite(record.x) || !finite(record.y) || !finite(record.z) || !finite(record.w) {
        return 11u;
    }
    if fract(record.x) != 0.0 || fract(record.y) != 0.0
        || abs(record.x) > f32(params.input_width / 2u)
        || abs(record.y) > f32(params.input_height / 2u)
    {
        return 11u;
    }
    let confidence = clamp((record.z - record.w) / max(abs(record.z), 1.1920929e-7), 0.0, 1.0);
    if record.z <= 1.0e-4 || record.w >= record.z || confidence < 0.05 {
        return 1u + edge;
    }
    let dx = abs(i32(record.x));
    let dy = abs(i32(record.y));
    let overlap = f32(params.input_width - u32(dx)) * f32(params.input_height - u32(dy));
    let required = ceil(f32(params.input_width) * f32(params.input_height) * 0.30);
    if overlap < required {
        return 5u + edge;
    }
    return 0u;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id != vec3<u32>(0u)) {
        return;
    }
    let edges = array<vec4<f32>, 4>(
        textureLoad(edge_top, vec2<i32>(0), 0),
        textureLoad(edge_left, vec2<i32>(0), 0),
        textureLoad(edge_right, vec2<i32>(0), 0),
        textureLoad(edge_bottom, vec2<i32>(0), 0),
    );
    for (var edge = 0u; edge < 4u; edge += 1u) {
        let status = valid_registration(edges[edge], edge);
        if status != 0u {
            store_status(status, edge);
            return;
        }
    }

    let top_right = -vec2<i32>(i32(edges[0].x), i32(edges[0].y));
    let bottom_left = -vec2<i32>(i32(edges[1].x), i32(edges[1].y));
    let bottom_right_top = top_right - vec2<i32>(i32(edges[2].x), i32(edges[2].y));
    let bottom_right_left = bottom_left - vec2<i32>(i32(edges[3].x), i32(edges[3].y));
    let residual = bottom_right_top - bottom_right_left;
    if abs(residual.x) > 1 || abs(residual.y) > 1 {
        store_cycle(residual);
        return;
    }
    let origins = array<vec2<i32>, 4>(
        vec2<i32>(0),
        top_right,
        bottom_left,
        (bottom_right_top + bottom_right_left) / 2,
    );
    for (var tile = 0u; tile < 4u; tile += 1u) {
        let world = origins[tile];
        if params.canvas_width < params.input_width || params.canvas_height < params.input_height {
            store_status(10u, tile);
            return;
        }
        let canvas_right = params.canvas_origin_x + i32(params.canvas_width);
        let canvas_bottom = params.canvas_origin_y + i32(params.canvas_height);
        if world.x < params.canvas_origin_x
            || world.y < params.canvas_origin_y
            || world.x > canvas_right - i32(params.input_width)
            || world.y > canvas_bottom - i32(params.input_height)
        {
            store_status(10u, tile);
            return;
        }
        store_word(i32(tile), u32(world.x - params.canvas_origin_x));
        store_word(i32(tile + 4u), u32(world.y - params.canvas_origin_y));
    }
    store_status(0u, 0u);
}
