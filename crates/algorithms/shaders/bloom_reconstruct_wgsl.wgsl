struct BloomReconstructParams {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var band: texture_2d<f32>;
@group(0) @binding(1) var restored: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: BloomReconstructParams;
@group(0) @binding(3) var child: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let coord = vec2<i32>(id.xy);
    let fine = textureLoad(band, coord, 0).rgb;
    let coarse = sample_bloom_child(child, id.xy);
    textureStore(restored, coord, vec4<f32>(fine + coarse, 0.0));
}
