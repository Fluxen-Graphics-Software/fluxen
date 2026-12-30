@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> rows: array<vec4<f32>, 3>;

fn associated(p: vec2<i32>) -> vec4<f32> {
    if any(p < vec2<i32>(0)) || any(p >= vec2<i32>(textureDimensions(source))) {
        return vec4<f32>(0.0);
    }
    let pixel = textureLoad(source, p, 0);
    return vec4<f32>(pixel.rgb * pixel.a, pixel.a);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(source)) { return; }
    let current = vec3<f32>(vec2<f32>(id.xy), 1.0);
    let reference = vec2<f32>(dot(rows[0].xyz, current), dot(rows[1].xyz, current))
        / dot(rows[2].xyz, current);
    let p = vec2<i32>(floor(reference));
    let f = fract(reference);
    let top = mix(associated(p), associated(p + vec2<i32>(1, 0)), f.x);
    let bottom = mix(associated(p + vec2<i32>(0, 1)), associated(p + vec2<i32>(1, 1)), f.x);
    let pixel = mix(top, bottom, f.y);
    var straight = vec4<f32>(0.0);
    if pixel.a > 0.0 {
        straight = vec4<f32>(pixel.rgb / pixel.a, pixel.a);
    }
    textureStore(result, vec2<i32>(id.xy), straight);
}
