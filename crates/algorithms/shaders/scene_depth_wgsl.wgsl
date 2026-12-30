@group(0) @binding(0) var depth_m: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> limits: vec4<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(result)) { return; }
    let pixel = vec2<i32>(id.xy);
    let d = textureLoad(depth_m, pixel, 0).r;
    let value = clamp((limits.y - d) / (limits.y - limits.x), 0.0, 1.0);
    textureStore(result, pixel, vec4<f32>(vec3<f32>(select(0.0, value, d > 0.0)), 1.0));
}
