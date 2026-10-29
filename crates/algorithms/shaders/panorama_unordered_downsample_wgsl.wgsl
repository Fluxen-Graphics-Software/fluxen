struct Params {
    source_width: u32,
    source_height: u32,
    output_width: u32,
    output_height: u32,
};

@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var thumbnail: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.output_width || gid.y >= params.output_height) {
        return;
    }
    let origin = gid.xy * 8u;
    var sum = vec4<f32>(0.0);
    for (var y = 0u; y < 8u; y++) {
        for (var x = 0u; x < 8u; x++) {
            sum += textureLoad(source_image, vec2<i32>(origin + vec2<u32>(x, y)), 0);
        }
    }
    textureStore(thumbnail, vec2<i32>(gid.xy), sum / 64.0);
}
