struct BloomCompositeParams {
    strength: f32,
    alpha_is_opaque: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BloomCompositeParams;
@group(0) @binding(3) var halo: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(source);
    if (id.x >= extent.x || id.y >= extent.y) { return; }
    let coord = vec2<i32>(id.xy);
    let pixel = textureLoad(source, coord, 0);
    if (params.alpha_is_opaque == 0u && pixel.a == 0.0) {
        textureStore(output_texture, coord, pixel);
        return;
    }

    let linear = decode_halo_srgb(pixel.rgb);
    let light = sample_bloom_child(halo, id.xy) * params.strength;
    textureStore(output_texture, coord, vec4<f32>(encode_halo_srgb(linear + light), pixel.a));
}
