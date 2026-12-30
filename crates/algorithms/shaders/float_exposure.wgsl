@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> gain: vec4<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(source)) { return; }
    let pos = vec2<i32>(id.xy);
    let pixel = textureLoad(source, pos, 0);
    textureStore(result, pos, vec4<f32>(pixel.rgb * gain.x, pixel.a));
}
