@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(3) var depth_m: texture_2d<f32>;
MASK_BINDING
@group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> settings: vec4<f32>;

// The valid signed bands occupy -16 through +16.
const MISSING: i32 = 17;

fn band(z: f32) -> i32 {
    let bits = bitcast<u32>(z);
    if bits < 0x00800000u || bits >= 0x7f800000u {
        return MISSING;
    }
    // Bound the focus-to-depth ratio before division.
    if z < 0.5 * settings.x {
        return -i32(settings.y);
    }
    let distance = min(1.0, abs(1.0 - settings.x / z));
    let radius = i32(floor(distance * settings.y + 0.5));
    return select(radius, -radius, z < settings.x);
}

fn associated(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(color.rgb * color.a, color.a);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(result);
    if any(id.xy >= extent) { return; }
    let pixel = vec2<i32>(id.xy);
    let source = textureLoad(image, pixel, 0);
    let amount = MASK_AMOUNT;
    if settings.y == 0.0 || amount == 0.0 {
        textureStore(result, pixel, source);
        return;
    }
    let center = band(textureLoad(depth_m, pixel, 0).r);
    if center == MISSING {
        textureStore(result, pixel, vec4<f32>(0.0));
        return;
    }
    if center == 0 {
        textureStore(result, pixel, source);
        return;
    }

    let radius = abs(center);
    var sum = vec4<f32>(0.0);
    var count = 0u;
    for (var y = -radius; y <= radius; y += 1) {
        for (var x = -radius; x <= radius; x += 1) {
            if x * x + y * y > radius * radius { continue; }
            let tap = pixel + vec2<i32>(x, y);
            if any(tap < vec2<i32>(0)) || any(tap >= vec2<i32>(extent)) { continue; }
            if band(textureLoad(depth_m, tap, 0).r) != center { continue; }
            sum += associated(textureLoad(image, tap, 0));
            count += 1u;
        }
    }
    // The valid center always contributes, including zero-alpha texels.
    let value = mix(associated(source), sum / f32(count), amount);
    let alpha = floor(clamp(value.a, 0.0, 1.0) * 255.0 + 0.5);
    if alpha == 0.0 {
        textureStore(result, pixel, vec4<f32>(0.0));
        return;
    }
    let rgb = floor(clamp(value.rgb / value.a, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    textureStore(result, pixel, vec4<f32>(rgb, alpha) / 255.0);
}
