struct Parameters {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var reference_spectrum: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var current_spectrum: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }
    let coordinate = vec2<i32>(id.xy);
    let reference = textureLoad(reference_spectrum, coordinate, 0).xy;
    let current = textureLoad(current_spectrum, coordinate, 0).xy;
    let product = vec2<f32>(
        current.x * reference.x + current.y * reference.y,
        current.y * reference.x - current.x * reference.y,
    );
    let magnitude = max(length(product), 0.0000001);
    textureStore(
        output_texture,
        coordinate,
        vec4<f32>(product / magnitude, 0.0, 1.0),
    );
}
