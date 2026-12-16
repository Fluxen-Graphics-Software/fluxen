
struct Parameters {
    mode: u32,
    opacity: f32,
    has_mask: u32,
    mask_fit: u32,
    mask_offset_x: i32,
    mask_offset_y: i32,
    padding: vec2<u32>,
};
@group(0) @binding(0) var background_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var foreground_texture: texture_2d<f32>;
@group(0) @binding(4) var mask_texture: texture_2d<f32>;

fn bilinear_mask_alpha(coordinate: vec2<f32>, mask_size: vec2<u32>) -> f32 {
    let clamped = clamp(coordinate, vec2<f32>(0.0), vec2<f32>(mask_size) - vec2<f32>(1.0));
    let low = vec2<u32>(floor(clamped));
    let high = min(low + vec2<u32>(1u), mask_size - vec2<u32>(1u));
    let fraction = clamped - vec2<f32>(low);
    let top_left = textureLoad(mask_texture, vec2<i32>(low), 0).a;
    let top_right = textureLoad(mask_texture, vec2<i32>(i32(high.x), i32(low.y)), 0).a;
    let bottom_left = textureLoad(mask_texture, vec2<i32>(i32(low.x), i32(high.y)), 0).a;
    let bottom_right = textureLoad(mask_texture, vec2<i32>(high), 0).a;
    let top = mix(top_left, top_right, fraction.x);
    let bottom = mix(bottom_left, bottom_right, fraction.x);
    return mix(top, bottom, fraction.y);
}

fn fitted_mask_alpha(id: vec2<u32>, output_size: vec2<u32>) -> f32 {
    let mask_size = textureDimensions(mask_texture);
    let output_dimensions = vec2<f32>(output_size);
    let mask_dimensions = vec2<f32>(mask_size);
    var scale = vec2<f32>(1.0);
    switch parameters.mask_fit {
        case 1u: {
            let uniform_scale = min(output_dimensions.x / mask_dimensions.x, output_dimensions.y / mask_dimensions.y);
            scale = vec2<f32>(uniform_scale);
        }
        case 2u: {
            let uniform_scale = max(output_dimensions.x / mask_dimensions.x, output_dimensions.y / mask_dimensions.y);
            scale = vec2<f32>(uniform_scale);
        }
        case 3u: { scale = output_dimensions / mask_dimensions; }
        default: {}
    }
    let fitted_size = mask_dimensions * scale;
    let offset = vec2<f32>(f32(parameters.mask_offset_x), f32(parameters.mask_offset_y));
    let origin = (output_dimensions - fitted_size) * 0.5 + offset;
    let destination_center = vec2<f32>(id) + vec2<f32>(0.5);
    if (any(destination_center < origin) || any(destination_center >= origin + fitted_size)) {
        return 0.0;
    }
    let source_coordinate = (destination_center - origin) / scale - vec2<f32>(0.5);
    return clamp(bilinear_mask_alpha(source_coordinate, mask_size), 0.0, 1.0);
}

fn color_burn(background: f32, foreground: f32) -> f32 {
    if (foreground == 0.0) { return 0.0; }
    return max(1.0 - (1.0 - background) / foreground, 0.0);
}

fn color_dodge(background: f32, foreground: f32) -> f32 {
    if (foreground >= 1.0) { return 1.0; }
    return min(background / (1.0 - foreground), 1.0);
}

fn dissolve_keeps_pixel(coordinate: vec2<u32>, probability: f32) -> bool {
    var hash = coordinate.x * 1664525u + coordinate.y * 1013904223u + 374761393u;
    hash = (hash ^ (hash >> 16u)) * 2246822519u;
    hash = hash ^ (hash >> 13u);
    return f32(hash & 65535u) / 65536.0 < probability;
}

fn blend_channel(mode: u32, background: f32, foreground: f32) -> f32 {
    switch mode {
        case 0u, 1u, 2u, 3u: { return foreground; }
        case 4u, 13u: { return min(background + foreground, 1.0); }
        case 5u: { return background * foreground; }
        case 6u: { return 1.0 - (1.0 - background) * (1.0 - foreground); }
        case 7u: { return min(background, foreground); }
        case 8u: { return max(background, foreground); }
        case 9u: { return color_burn(background, foreground); }
        case 10u: { return max(background + foreground - 1.0, 0.0); }
        case 12u: { return color_dodge(background, foreground); }
        case 15u: {
            if (background <= 0.5) { return 2.0 * background * foreground; }
            return 1.0 - 2.0 * (1.0 - background) * (1.0 - foreground);
        }
        case 16u: {
            if (foreground <= 0.5) {
                return background - (1.0 - 2.0 * foreground) * background * (1.0 - background);
            }
            var curve = sqrt(background);
            if (background <= 0.25) {
                curve = ((16.0 * background - 12.0) * background + 4.0) * background;
            }
            return background + (2.0 * foreground - 1.0) * (curve - background);
        }
        case 17u: {
            if (foreground <= 0.5) { return 2.0 * foreground * background; }
            return 1.0 - 2.0 * (1.0 - foreground) * (1.0 - background);
        }
        case 18u: {
            if (foreground <= 0.5) { return color_burn(background, foreground * 2.0); }
            return color_dodge(background, foreground * 2.0 - 1.0);
        }
        case 19u: { return clamp(background + 2.0 * foreground - 1.0, 0.0, 1.0); }
        case 20u: {
            if (foreground <= 0.5) { return min(background, 2.0 * foreground); }
            return max(background, 2.0 * foreground - 1.0);
        }
        case 21u: {
            var vivid = 0.0;
            if (foreground <= 0.5) { vivid = color_burn(background, foreground * 2.0); }
            else { vivid = color_dodge(background, foreground * 2.0 - 1.0); }
            if (vivid < 0.5) { return 0.0; }
            return 1.0;
        }
        case 22u: { return abs(background - foreground); }
        case 23u: { return background + foreground - 2.0 * background * foreground; }
        case 24u: { return max(background - foreground, 0.0); }
        case 25u: {
            if (foreground == 0.0) { return 1.0; }
            return min(background / foreground, 1.0);
        }
        default: { return foreground; }
    }
}

fn rgb_to_hsl(rgb: vec3<f32>) -> vec3<f32> {
    let maximum = max(rgb.r, max(rgb.g, rgb.b));
    let minimum = min(rgb.r, min(rgb.g, rgb.b));
    let luminance = (maximum + minimum) * 0.5;
    let delta = maximum - minimum;
    if (delta == 0.0) { return vec3<f32>(0.0, 0.0, luminance); }
    let saturation = delta / (1.0 - abs(2.0 * luminance - 1.0));
    var hue = 0.0;
    if (maximum == rgb.r) { hue = ((rgb.g - rgb.b) / delta) % 6.0; }
    else if (maximum == rgb.g) { hue = (rgb.b - rgb.r) / delta + 2.0; }
    else { hue = (rgb.r - rgb.g) / delta + 4.0; }
    return vec3<f32>(hue / 6.0, saturation, luminance);
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let chroma = (1.0 - abs(2.0 * hsl.z - 1.0)) * hsl.y;
    let hue_position = (hsl.x - floor(hsl.x)) * 6.0;
    let secondary = chroma * (1.0 - abs((hue_position % 2.0) - 1.0));
    let match_value = hsl.z - chroma * 0.5;
    var rgb = vec3<f32>(0.0);
    if (hue_position < 1.0) { rgb = vec3<f32>(chroma, secondary, 0.0); }
    else if (hue_position < 2.0) { rgb = vec3<f32>(secondary, chroma, 0.0); }
    else if (hue_position < 3.0) { rgb = vec3<f32>(0.0, chroma, secondary); }
    else if (hue_position < 4.0) { rgb = vec3<f32>(0.0, secondary, chroma); }
    else if (hue_position < 5.0) { rgb = vec3<f32>(secondary, 0.0, chroma); }
    else { rgb = vec3<f32>(chroma, 0.0, secondary); }
    return rgb + vec3<f32>(match_value);
}

fn blend_rgb(background: vec3<f32>, foreground: vec3<f32>) -> vec3<f32> {
    if (parameters.mode == 11u || parameters.mode == 14u) {
        let background_sum = background.r + background.g + background.b;
        let foreground_sum = foreground.r + foreground.g + foreground.b;
        if ((parameters.mode == 11u && background_sum <= foreground_sum) ||
            (parameters.mode == 14u && background_sum >= foreground_sum)) { return background; }
        return foreground;
    }
    if (parameters.mode >= 26u && parameters.mode <= 29u) {
        let base = rgb_to_hsl(background);
        let blend = rgb_to_hsl(foreground);
        if (parameters.mode == 26u) { return hsl_to_rgb(vec3<f32>(blend.x, base.y, base.z)); }
        if (parameters.mode == 27u) { return hsl_to_rgb(vec3<f32>(base.x, blend.y, base.z)); }
        if (parameters.mode == 28u) { return hsl_to_rgb(vec3<f32>(blend.x, blend.y, base.z)); }
        return hsl_to_rgb(vec3<f32>(base.x, base.y, blend.z));
    }
    return vec3<f32>(
        blend_channel(parameters.mode, background.r, foreground.r),
        blend_channel(parameters.mode, background.g, foreground.g),
        blend_channel(parameters.mode, background.b, foreground.b));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(background_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let coordinate = vec2<i32>(id.xy);
    let background = textureLoad(background_texture, coordinate, 0);
    var foreground = textureLoad(foreground_texture, coordinate, 0);
    if (parameters.has_mask != 0u) {
        let coverage = fitted_mask_alpha(id.xy, size);
        let quantized_alpha = floor(foreground.a * coverage * 255.0 + 0.5) / 255.0;
        foreground = vec4<f32>(foreground.rgb, quantized_alpha);
    }
    let background_alpha = background.a;
    var foreground_alpha = foreground.a * parameters.opacity;
    if (parameters.mode == 1u) {
        foreground_alpha = select(0.0, foreground.a,
            dissolve_keeps_pixel(id.xy, foreground.a * parameters.opacity));
    }
    if (parameters.mode == 2u) { foreground_alpha *= 1.0 - background_alpha; }
    if (parameters.mode == 3u) {
        textureStore(output_texture, coordinate,
            vec4<f32>(background.rgb, background_alpha * (1.0 - foreground_alpha)));
        return;
    }
    let output_alpha = foreground_alpha + background_alpha * (1.0 - foreground_alpha);
    let blended = blend_rgb(background.rgb, foreground.rgb);
    let premultiplied = blended * foreground_alpha * background_alpha +
        foreground.rgb * foreground_alpha * (1.0 - background_alpha) +
        background.rgb * background_alpha * (1.0 - foreground_alpha);
    let rgb = select(vec3<f32>(0.0), premultiplied / output_alpha, output_alpha > 0.0);
    textureStore(output_texture, coordinate, vec4<f32>(rgb, output_alpha));
}
