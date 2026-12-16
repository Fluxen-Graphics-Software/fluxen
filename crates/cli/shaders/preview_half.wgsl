struct HalfParams {
    width: u32,
    height: u32,
    opaque: u32,
    _padding: u32,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var proxy: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: HalfParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = textureDimensions(proxy);
    if (id.x >= extent.x || id.y >= extent.y) { return; }

    let last = vec2<u32>(params.width - 1u, params.height - 1u);
    let origin = id.xy * 2u;
    var weighted = vec3<u32>(0u);
    var coverage = 0u;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let coord = vec2<i32>(min(origin + vec2<u32>(x, y), last));
            let sample = vec4<u32>(textureLoad(source, coord, 0) * 255.0 + 0.5);
            let alpha = select(sample.a, 255u, params.opaque != 0u);
            coverage += alpha;
            weighted += sample.rgb * alpha;
        }
    }
    let output_alpha = (coverage + 2u) / 4u;
    let output_coord = vec2<i32>(id.xy);
    if (output_alpha == 0u) {
        textureStore(proxy, output_coord, vec4<f32>(0.0));
        return;
    }
    let rgb = (weighted + vec3<u32>(coverage / 2u)) / vec3<u32>(coverage);
    textureStore(proxy, output_coord, vec4<f32>(vec3<f32>(rgb), f32(output_alpha)) / 255.0);
}
