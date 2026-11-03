struct Params { radius: u32, padding0: u32, padding1: u32, padding2: u32 };
@group(0) @binding(0) var distance: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var original: texture_2d<f32>;
@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(distance);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let point = vec2<i32>(id.xy);
    let upper = vec2<i32>(size) - vec2<i32>(1);
    let center = textureLoad(distance, point, 0).r;
    var maximum = 0.0;
    let r = i32(p.radius);
    for (var y = -r; y <= r; y++) {
        let ratio = f32(y) / f32(r);
        let row_radius = i32(round(f32(r) * sqrt(max(0.0, 1.0 - ratio * ratio))));
        for (var x = -row_radius; x <= row_radius; x++) {
            let sample = clamp(point + vec2<i32>(x,y), vec2<i32>(0), upper);
            maximum = max(maximum, textureLoad(distance, sample, 0).r);
        }
    }
    let comparison_scale = clamp(abs(maximum), 1.0, 1.0e20);
    let tolerance = 1.0e-6 * comparison_scale;
    let is_local_maximum = center >= maximum || maximum - center <= tolerance;
    let selected = center >= 0.5 && is_local_maximum && textureLoad(original, point, 0).a >= 0.5;
    let value = select(0.0, 1.0, selected);
    textureStore(output, point, vec4<f32>(value,value,value,1.0));
}
