struct Parameters { values: array<vec4<f32>, 2>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let height = parameters.values[0].y;
    let center = max(height - 1.0, 1.0) * 0.5;
    let row = (f32(id.y) - center) / center;
    let offset = parameters.values[0].zw * row * parameters.values[1].x;
    let source = vec2<i32>(vec2<f32>(id.xy) - offset);
    var value = vec4<f32>(0.0);
    if (source.x >= 0 && source.y >= 0 && source.x < i32(size.x) && source.y < i32(size.y)) {
        value = textureLoad(input_texture, source, 0);
    }
    textureStore(output_texture, vec2<i32>(id.xy), value);
}
