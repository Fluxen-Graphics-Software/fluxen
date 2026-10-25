struct Params { amount: f32, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let p = vec2<i32>(id.xy);
    let center = textureLoad(input_texture, p, 0);
    var sum = vec3<f32>(0.0);
    var count = 0.0;
    for (var oy: i32 = -1; oy <= 1; oy++) { for (var ox: i32 = -1; ox <= 1; ox++) {
        if (ox == 0 && oy == 0) { continue; }
        let sample = clamp(p + vec2<i32>(ox, oy), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
        sum += textureLoad(input_texture, sample, 0).rgb;
        count += 1.0;
    }}
    let detail = center.rgb - sum / count;
    textureStore(output_texture, p, vec4<f32>(clamp(center.rgb + detail * params.amount, vec3<f32>(0.0), vec3<f32>(1.0)), center.a));
}
