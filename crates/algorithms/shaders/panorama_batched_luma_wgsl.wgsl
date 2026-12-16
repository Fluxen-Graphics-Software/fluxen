struct Params {
    width: u32,
    height: u32,
    source_index: u32,
    _padding: u32,
};

@group(0) @binding(0) var thumbnail: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> luminance: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = textureLoad(thumbnail, vec2<i32>(gid.xy), 0);
    let index = (params.source_index * params.height + gid.y) * params.width + gid.x;
    luminance[index] = dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}
