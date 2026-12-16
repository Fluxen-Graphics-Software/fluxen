struct BloomPrefilterParams {
    threshold: f32,
    knee: f32,
    alpha_is_opaque: u32,
    _padding: u32,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var band: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: BloomPrefilterParams;

fn bloom_emission(pixel: vec4<f32>) -> vec3<f32> {
    let linear = decode_halo_srgb(pixel.rgb);
    let luminance = dot(linear, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (luminance <= 0.0) { return vec3<f32>(0.0); }

    let above = luminance - params.threshold;
    var extracted = max(above, 0.0);
    if (params.knee > 0.0) {
        let soft = clamp(above + params.knee, 0.0, 2.0 * params.knee);
        extracted = max(extracted, soft * (soft / params.knee) * 0.25);
    }

    let coverage = select(pixel.a, 1.0, params.alpha_is_opaque != 0u);
    return linear * ((extracted / luminance) * coverage);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(band);
    if (id.x >= extent.x || id.y >= extent.y) { return; }

    let maximum = textureDimensions(source) - vec2<u32>(1u);
    let origin = id.xy * 2u;
    var total = vec3<f32>(0.0);
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let coord = vec2<i32>(min(origin + vec2<u32>(x, y), maximum));
            total += bloom_emission(textureLoad(source, coord, 0));
        }
    }
    textureStore(band, vec2<i32>(id.xy), vec4<f32>(total * 0.25, 0.0));
}
