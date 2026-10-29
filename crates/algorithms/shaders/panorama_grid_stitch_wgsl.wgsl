struct Params {
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    canvas_origin_x: i32,
    canvas_origin_y: i32,
    feather_width: u32,
    _padding: u32,
    source_0_origin: vec2<i32>,
    source_1_origin: vec2<i32>,
    source_2_origin: vec2<i32>,
    source_3_origin: vec2<i32>,
};

@group(0) @binding(0) var source_0: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var source_1: texture_2d<f32>;
@group(0) @binding(4) var source_2: texture_2d<f32>;
@group(0) @binding(5) var source_3: texture_2d<f32>;

fn inside(point: vec2<i32>) -> bool {
    return point.x >= 0 && point.y >= 0
        && point.x < i32(params.input_width)
        && point.y < i32(params.input_height);
}

fn edge_weight(point: vec2<i32>) -> f32 {
    let distance = min(
        min(point.x + 1, point.y + 1),
        min(i32(params.input_width) - point.x, i32(params.input_height) - point.y),
    );
    return clamp(f32(distance) / f32(params.feather_width), 0.0, 1.0);
}

fn accumulate(
    source: texture_2d<f32>,
    source_origin: vec2<i32>,
    world: vec2<i32>,
    color_sum: ptr<function, vec4<f32>>,
    weight_sum: ptr<function, f32>,
) {
    let point = world - source_origin;
    if (inside(point)) {
        let weight = edge_weight(point);
        *color_sum += textureLoad(source, point, 0) * weight;
        *weight_sum += weight;
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.output_width || id.y >= params.output_height) {
        return;
    }
    let world = vec2<i32>(params.canvas_origin_x, params.canvas_origin_y) + vec2<i32>(id.xy);
    var color_sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    accumulate(source_0, params.source_0_origin, world, &color_sum, &weight_sum);
    accumulate(source_1, params.source_1_origin, world, &color_sum, &weight_sum);
    accumulate(source_2, params.source_2_origin, world, &color_sum, &weight_sum);
    accumulate(source_3, params.source_3_origin, world, &color_sum, &weight_sum);
    var color = vec4<f32>(0.0);
    if (weight_sum > 0.0) {
        color = color_sum / weight_sum;
    }
    textureStore(output_texture, vec2<i32>(id.xy), clamp(color, vec4<f32>(0.0), vec4<f32>(1.0)));
}
