struct Params {
    width: u32,
    height: u32,
    threshold: u32,
    channel: u32,
};

@group(0) @binding(0) var input_texture: texture_2d<u32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }

    let raw = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let pixel = vec4<f32>(raw) / 65535.0;
    var value = pixel.r;
    if (params.channel == 0u) {
        value = (pixel.r * 54.0 + pixel.g * 183.0 + pixel.b * 19.0) / 256.0;
    }
    let foreground = select(0.0, 1.0, value >= f32(params.threshold) / 255.0);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(foreground, foreground, foreground, 1.0));
}
