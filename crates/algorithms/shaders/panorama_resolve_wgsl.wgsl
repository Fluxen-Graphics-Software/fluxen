struct Params { width: u32, height: u32, dispatch_width: u32 };
@group(0) @binding(0) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> sums: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> layout_data: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.y * params.dispatch_width + gid.x;
    if (index >= params.width * params.height) { return; }
    let x = index % params.width;
    let y = index / params.width;
    var color = vec4<f32>(0.0);
    if (layout_data[0] == 0u && weights[index] > 0.0) { color = sums[index] / weights[index]; }
    textureStore(output_image, vec2<i32>(i32(x), i32(y)), color);
}
