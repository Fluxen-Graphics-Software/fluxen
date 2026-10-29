struct Params {
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    origin_x: i32,
    origin_y: i32,
    current_origin_x: i32,
    current_origin_y: i32,
    feather_width: u32,
    _padding_0: u32,
    _padding_1: u32,
    _padding_2: u32,
};

@group(0) @binding(0) var reference_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var current_texture: texture_2d<f32>;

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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.output_width || id.y >= params.output_height) {
        return;
    }
    let world = vec2<i32>(params.origin_x, params.origin_y) + vec2<i32>(id.xy);
    let reference_point = world;
    let current_point = world - vec2<i32>(params.current_origin_x, params.current_origin_y);
    let has_reference = inside(reference_point);
    let has_current = inside(current_point);
    var result = vec4<f32>(0.0);
    if (has_reference && has_current) {
        let reference_color = textureLoad(reference_texture, reference_point, 0);
        let current_color = textureLoad(current_texture, current_point, 0);
        let reference_weight = edge_weight(reference_point);
        let current_weight = edge_weight(current_point);
        let total_weight = reference_weight + current_weight;
        let weight = select(0.5, current_weight / total_weight, total_weight > 0.0);
        result = mix(reference_color, current_color, weight);
    } else if (has_reference) {
        result = textureLoad(reference_texture, reference_point, 0);
    } else if (has_current) {
        result = textureLoad(current_texture, current_point, 0);
    }
    textureStore(output_texture, vec2<i32>(id.xy), clamp(result, vec4<f32>(0.0), vec4<f32>(1.0)));
}
