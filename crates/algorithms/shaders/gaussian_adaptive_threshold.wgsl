struct Params { width: u32, height: u32, radius: u32, offset: f32 };
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> p: Params;
fn gray(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.299, 0.587, 0.114)); }
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.width || id.y >= p.height) { return; }
    let sigma = 0.3 * (f32(p.radius) - 1.0) + 0.8;
    let origin = vec2<i32>(id.xy);
    let upper = vec2<i32>(i32(p.width) - 1, i32(p.height) - 1);
    var total = 0.0;
    var weights = 0.0;
    let radius = i32(p.radius);
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let weight = exp(-f32(x * x + y * y) / (2.0 * sigma * sigma));
            let at = clamp(origin + vec2<i32>(x, y), vec2<i32>(0), upper);
            total += gray(textureLoad(source, at, 0).rgb) * weight;
            weights += weight;
        }
    }
    let source_value = gray(textureLoad(source, origin, 0).rgb);
    let selected = source_value <= total / weights - p.offset / 255.0;
    let value = select(0.0, 1.0, selected);
    textureStore(output, origin, vec4<f32>(value, value, value, 1.0));
}
