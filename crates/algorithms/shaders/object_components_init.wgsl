@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> labels: array<u32>;
@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(mask);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let index = id.y * size.x + id.x;
    labels[index] = select(0u, index + 1u, textureLoad(mask, vec2<i32>(id.xy),0).r >= 0.5);
}
