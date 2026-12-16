@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;
@group(0) @binding(3) var mask_texture: texture_2d<f32>;

fn bilinear_alpha(coordinate: vec2<f32>, mask_size: vec2<u32>) -> f32 {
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let output_size = textureDimensions(source_texture);
    if (id.x >= output_size.x || id.y >= output_size.y) { return; }
    let mask_size = textureDimensions(mask_texture);
    let output_dimensions = vec2<f32>(output_size);
    let mask_dimensions = vec2<f32>(mask_size);
    var scale = vec2<f32>(1.0);
    switch parameters.x {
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
    let offset = vec2<f32>(
        f32(bitcast<i32>(parameters.y)),
        f32(bitcast<i32>(parameters.z)),
    );
    let origin = (output_dimensions - fitted_size) * 0.5 + offset;
    let destination_center = vec2<f32>(id.xy) + vec2<f32>(0.5);
    var coverage = 0.0;
    if (all(destination_center >= origin) && all(destination_center < origin + fitted_size)) {
        let source_coordinate = (destination_center - origin) / scale - vec2<f32>(0.5);
        coverage = clamp(bilinear_alpha(source_coordinate, mask_size), 0.0, 1.0);
    }
    let coordinate = vec2<i32>(id.xy);
    let source = textureLoad(source_texture, coordinate, 0);
    textureStore(output_texture, coordinate, vec4<f32>(source.rgb, source.a * coverage));
}
