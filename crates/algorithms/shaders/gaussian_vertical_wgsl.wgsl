
struct BlurParams {
    width: u32,
    height: u32,
    radius: u32,
    _padding: u32,
    weights: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BlurParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let center = vec2<i32>(id.xy);
    var value = vec4<f32>(0.0);
    for (var i: i32 = -i32(params.radius); i <= i32(params.radius); i++) {
        let sample = clamp(center + vec2<i32>(0, i), vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
        let weight_index = u32(i + i32(params.radius));
        value += textureLoad(input_texture, sample, 0)
            * params.weights[weight_index / 4u][weight_index % 4u];
    }
    textureStore(output_texture, center, value);
}
