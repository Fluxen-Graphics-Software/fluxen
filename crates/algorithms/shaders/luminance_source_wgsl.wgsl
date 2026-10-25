@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = vec2<i32>(id.xy);
    let source = textureLoad(input_texture, pixel, 0);
    let luminance = dot(source.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let softness = max(parameters.y, 0.00001);
    let confidence = clamp((luminance - parameters.x) / softness, 0.0, 1.0);
    textureStore(output_texture, pixel, vec4<f32>(confidence, luminance, 0.0, 1.0));
}
