struct Params {
    width: u32,
    height: u32,
    output_base: u32,
    _padding1: u32,
};

@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> features: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn luminance(position: vec2<i32>) -> f32 {
    let pixel = textureLoad(source_image, position, 0);
    return dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let position = vec2<i32>(gid.xy);
    let center = luminance(position);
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
            neighborhood += luminance(neighbor);
        }
    }

    let pixel_index = gid.y * params.width + gid.x;
    let feature_index = params.output_base + pixel_index * 2u;
    features[feature_index] = center;
    features[feature_index + 1u] = center - neighborhood / 8.0;
}
