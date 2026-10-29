struct Params {
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    feather_width: u32,
    _padding_0: u32,
    _padding_1: u32,
    _padding_2: u32,
};

@group(0) @binding(0) var source_0: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var source_1: texture_2d<f32>;
@group(0) @binding(4) var source_2: texture_2d<f32>;
@group(0) @binding(5) var source_3: texture_2d<f32>;
@group(0) @binding(6) var placements: texture_2d<f32>;

fn unpack_word(index: i32) -> i32 {
    let bytes = vec4<u32>(round(textureLoad(placements, vec2<i32>(index, 0), 0) * 255.0));
    let value = bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
    return bitcast<i32>(value);
}

fn tile_origin(tile: i32) -> vec2<i32> {
    return vec2<i32>(unpack_word(tile), unpack_word(tile + 4));
}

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
    output_point: vec2<i32>,
    color_sum: ptr<function, vec4<f32>>,
    weight_sum: ptr<function, f32>,
) {
    let source_point = output_point - source_origin;
    if inside(source_point) {
        let weight = edge_weight(source_point);
        *color_sum += textureLoad(source, source_point, 0) * weight;
        *weight_sum += weight;
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.output_width || id.y >= params.output_height {
        return;
    }
    let status = u32(round(textureLoad(placements, vec2<i32>(8, 0), 0).r * 255.0));
    if status != 0u {
        textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }
    let output_point = vec2<i32>(id.xy);
    var color_sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    accumulate(source_0, tile_origin(0), output_point, &color_sum, &weight_sum);
    accumulate(source_1, tile_origin(1), output_point, &color_sum, &weight_sum);
    accumulate(source_2, tile_origin(2), output_point, &color_sum, &weight_sum);
    accumulate(source_3, tile_origin(3), output_point, &color_sum, &weight_sum);
    var color = vec4<f32>(0.0);
    if weight_sum > 0.0 {
        color = color_sum / weight_sum;
    }
    textureStore(output_texture, output_point, clamp(color, vec4<f32>(0.0), vec4<f32>(1.0)));
}
