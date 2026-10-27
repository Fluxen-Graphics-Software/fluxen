struct Params {
    width: u32,
    height: u32,
    radius_x: u32,
    radius_y: u32,
    operation: u32,
    channels: u32,
    alpha: u32,
    border: u32,
    binary: u32,
    threshold: u32,
    padding: vec2<u32>,
};

@group(0) @binding(0) var first_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var second_texture: texture_2d<f32>;

fn luminance(pixel: vec4<f32>) -> f32 {
    let weighted = pixel.r * 54.0 + pixel.g * 183.0 + pixel.b * 19.0;
    return floor(weighted * 255.0 / 256.0 + 0.5) / 255.0;
}

fn project(pixel: vec4<f32>) -> vec4<f32> {
    var result = pixel;
    if (params.channels == 0u) {
        let value = luminance(pixel);
        result = vec4<f32>(value, value, value, pixel.a);
    }
    if (params.binary == 1u) {
        let threshold = f32(params.threshold) / 255.0;
        if (params.channels == 0u) {
            let value = select(0.0, 1.0, result.r >= threshold);
            result = vec4<f32>(value, value, value, result.a);
        } else {
            result = vec4<f32>(
                select(0.0, 1.0, result.r >= threshold),
                select(0.0, 1.0, result.g >= threshold),
                select(0.0, 1.0, result.b >= threshold),
                result.a);
        }
        if (params.alpha == 2u) {
            result.a = select(0.0, 1.0, result.a >= threshold);
        }
    }
    return result;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let coordinate = vec2<i32>(id.xy);
    var first = textureLoad(first_texture, coordinate, 0);
    var second = textureLoad(second_texture, coordinate, 0);
    let source = select(first, second, params.operation == 2u);
    if (params.operation == 1u) { first = project(first); }
    if (params.operation == 2u) { second = project(second); }
    var result = max(first - second, vec4<f32>(0.0));
    if (params.alpha == 0u) { result.a = source.a; }
    if (params.alpha == 1u) { result.a = 1.0; }
    textureStore(output_texture, coordinate, result);
}
