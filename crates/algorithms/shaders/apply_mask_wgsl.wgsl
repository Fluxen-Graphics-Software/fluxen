@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;
@group(0) @binding(3) var mask_texture: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let coordinate = vec2<i32>(id.xy);
    let source = textureLoad(source_texture, coordinate, 0);
    let mask = textureLoad(mask_texture, coordinate, 0);
    let coverage = clamp(mask.a, 0.0, 1.0);
    textureStore(output_texture, coordinate, vec4<f32>(source.rgb, source.a * coverage));
}
