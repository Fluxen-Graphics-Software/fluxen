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
    border_value: vec4<f32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn positive_mod(value: i32, period: i32) -> i32 {
    let remainder = value % period;
    return select(remainder, remainder + period, remainder < 0);
}

fn mirror_coordinate(value: i32, size: i32) -> i32 {
    if (size == 1) { return 0; }
    let period = size * 2 - 2;
    let reflected = positive_mod(value, period);
    return select(reflected, period - reflected, reflected >= size);
}

fn mapped_coordinate(value: i32, size: i32, border: u32) -> i32 {
    if (border == 0u) { return clamp(value, 0, size - 1); }
    if (border == 1u) { return mirror_coordinate(value, size); }
    return positive_mod(value, size);
}

fn sample_pixel(coordinate: vec2<i32>) -> vec4<f32> {
    let inside = coordinate.x >= 0 && coordinate.x < i32(params.width) &&
        coordinate.y >= 0 && coordinate.y < i32(params.height);
    if (!inside && params.border >= 3u) {
        return select(vec4<f32>(0.0), params.border_value, params.border == 3u);
    }
    let mapped = vec2<i32>(
        mapped_coordinate(coordinate.x, i32(params.width), params.border),
        mapped_coordinate(coordinate.y, i32(params.height), params.border));
    return textureLoad(input_texture, mapped, 0);
}

fn luma(pixel: vec4<f32>) -> f32 {
    let weighted = pixel.r * 54.0 + pixel.g * 183.0 + pixel.b * 19.0;
    return floor(weighted * 255.0 / 256.0 + 0.5) / 255.0;
}

fn project_sample(pixel: vec4<f32>) -> vec4<f32> {
    var result = pixel;
    if (params.channels == 0u) {
        let value = luma(pixel);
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
            result.a = select(0.0, 1.0, pixel.a >= threshold);
        }
    }
    return result;
}

fn combine(current: f32, sample: f32) -> f32 {
    if (params.operation == 0u) { return max(current, sample); }
    return min(current, sample);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }

    let coordinate = vec2<i32>(id.xy);
    let source = textureLoad(input_texture, coordinate, 0);
    let seed = select(1.0, 0.0, params.operation == 0u);
    var rgb = vec3<f32>(seed);
    var alpha = seed;

    for (var offset_y: i32 = -i32(params.radius_y); offset_y <= i32(params.radius_y); offset_y = offset_y + 1) {
        for (var offset_x: i32 = -i32(params.radius_x); offset_x <= i32(params.radius_x); offset_x = offset_x + 1) {
            if (params.padding.x == 1u && params.radius_y > 0u) {
                let relative_y = f32(offset_y) / f32(params.radius_y);
                let row_radius = i32(round(f32(params.radius_x) * sqrt(max(0.0, 1.0 - relative_y * relative_y))));
                if (abs(offset_x) > row_radius) { continue; }
            }
            let sample = project_sample(sample_pixel(coordinate + vec2<i32>(offset_x, offset_y)));
            if (params.channels == 0u) {
                let value = luma(sample);
                rgb = vec3<f32>(combine(rgb.r, value));
            } else {
                rgb = vec3<f32>(
                    combine(rgb.r, sample.r),
                    combine(rgb.g, sample.g),
                    combine(rgb.b, sample.b));
            }
            var alpha_sample = sample.a;
            if (params.binary == 1u && params.alpha == 2u) {
                alpha_sample = select(0.0, 1.0, sample.a >= f32(params.threshold) / 255.0);
            }
            alpha = combine(alpha, alpha_sample);
        }
    }

    if (params.alpha == 0u) { alpha = source.a; }
    if (params.alpha == 1u) { alpha = 1.0; }
    textureStore(output_texture, coordinate, vec4<f32>(rgb, alpha));
}
