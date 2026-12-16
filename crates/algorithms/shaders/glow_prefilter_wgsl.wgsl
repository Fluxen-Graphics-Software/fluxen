struct GlowPrefilterParams {
    minimum_luminance: f32,
    alpha_is_opaque: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var emission: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: GlowPrefilterParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(source);
    if (id.x >= extent.x || id.y >= extent.y) { return; }
    let coord = vec2<i32>(id.xy);
    let pixel = textureLoad(source, coord, 0);
    let linear = decode_halo_srgb(pixel.rgb);
    let luminance = dot(linear, vec3<f32>(0.2126, 0.7152, 0.0722));
    let coverage = select(pixel.a, 1.0, params.alpha_is_opaque != 0u);
    let eligible_coverage = select(0.0, coverage, luminance >= params.minimum_luminance);
    textureStore(emission, coord, vec4<f32>(linear * eligible_coverage, 0.0));
}
