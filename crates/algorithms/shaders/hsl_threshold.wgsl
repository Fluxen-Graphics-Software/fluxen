struct Params { width: u32, height: u32, hue_min: f32, hue_max: f32, sat_min: f32, sat_max: f32, light_min: f32, light_max: f32 };
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.width || id.y >= p.height) { return; }
    let rgb = textureLoad(source, vec2<i32>(id.xy), 0).rgb;
    let hi = max(rgb.r, max(rgb.g, rgb.b));
    let lo = min(rgb.r, min(rgb.g, rgb.b));
    let delta = hi - lo;
    let light = (hi + lo) * 0.5;
    var saturation = 0.0;
    var hue = 0.0;
    if (delta > 0.0) {
        saturation = delta / (1.0 - abs(2.0 * light - 1.0));
        if (hi == rgb.r) { hue = (rgb.g - rgb.b) / delta; }
        else if (hi == rgb.g) { hue = (rgb.b - rgb.r) / delta + 2.0; }
        else { hue = (rgb.r - rgb.g) / delta + 4.0; }
        hue *= 60.0;
        if (hue < 0.0) { hue += 360.0; }
    }
    let hue_match = select(hue >= p.hue_min || hue <= p.hue_max, hue >= p.hue_min && hue <= p.hue_max, p.hue_min <= p.hue_max);
    let selected = hue_match && saturation >= p.sat_min && saturation <= p.sat_max && light >= p.light_min && light <= p.light_max;
    let value = select(0.0, 1.0, selected);
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(value, value, value, 1.0));
}
