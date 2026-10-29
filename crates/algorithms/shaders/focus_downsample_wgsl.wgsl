struct Params { source_width: u32, source_height: u32, width: u32, height: u32, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let source = vec2<i32>(id.xy * 2u);
    let maximum = vec2<i32>(i32(params.source_width) - 1, i32(params.source_height) - 1);
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < 2; y++) { for (var x = 0; x < 2; x++) {
        sum += textureLoad(input_texture, min(source + vec2<i32>(x, y), maximum), 0) * 0.25;
    }}
    textureStore(output_texture, vec2<i32>(id.xy), sum);
}
