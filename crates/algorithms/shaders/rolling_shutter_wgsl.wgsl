struct Parameters { values: array<vec4<f32>, 2>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let height = parameters.values[0].y;
    let center = (height - 1.0) * 0.5;
    var row = 0.0;
    if (center > 0.0) { row = (f32(id.y) - center) / center; }
    let offset = parameters.values[0].zw * row * parameters.values[1].x;
    let position = vec2<f32>(id.xy) - offset;
    let whole = trunc(position);
    // Rust f32::round resolves half-pixel ties away from zero.
    let source = whole + sign(position) * step(vec2<f32>(0.5), abs(position - whole));
    var value = vec4<f32>(0.0);
    if (all(source >= vec2<f32>(0.0)) && all(source < vec2<f32>(size))) {
        value = textureLoad(input_texture, vec2<i32>(source), 0);
    }
    textureStore(output_texture, vec2<i32>(id.xy), value);
}
