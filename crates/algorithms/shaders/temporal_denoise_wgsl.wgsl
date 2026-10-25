struct Parameters { weights: vec4<f32>, };
@group(0) @binding(0) var current_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var history_texture: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(current_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let coordinate = vec2<i32>(id.xy);
    let current = textureLoad(current_texture, coordinate, 0);
    let history = textureLoad(history_texture, coordinate, 0);
    let difference = max(abs(current.r - history.r),
        max(abs(current.g - history.g), abs(current.b - history.b)));
    let filtered = current * parameters.weights.x + history * parameters.weights.y;
    textureStore(output_texture, coordinate,
        select(filtered, current, difference > parameters.weights.z));
}
