struct Params { width: u32, height: u32, processed: u32, _padding: u32, };
@group(0) @binding(0) var accumulated: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var next_image: texture_2d<f32>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let p = vec2<i32>(id.xy);
    let previous = textureLoad(accumulated, p, 0);
    let next = textureLoad(next_image, p, 0);
    let weight = 1.0 / f32(params.processed + 1u);
    textureStore(output_texture, p, vec4<f32>(mix(previous.rgb, next.rgb, weight), previous.a));
}
