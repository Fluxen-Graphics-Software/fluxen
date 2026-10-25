struct Parameters {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let luminance = dot(pixel.rgb, vec3<f32>(0.299, 0.587, 0.114));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(luminance, 0.0, 0.0, 1.0));
}
