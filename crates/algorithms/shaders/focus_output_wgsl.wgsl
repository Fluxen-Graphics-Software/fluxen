struct Params { width: u32, height: u32, _other: vec2<u32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let value = clamp(textureLoad(input_texture, vec2<i32>(id.xy), 0), vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(output_texture, vec2<i32>(id.xy), value);
}
