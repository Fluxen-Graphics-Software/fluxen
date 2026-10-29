struct Params { width: u32, height: u32, _other: vec2<u32>, };
@group(0) @binding(0) var accumulated: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var band_texture: texture_2d<f32>;
fn luma(p: vec4<f32>) -> f32 { return dot(p.rgb, vec3<f32>(0.299, 0.587, 0.114)); }
fn focus_score(p: vec2<i32>) -> f32 {
    var score = 0.0;
    for (var y: i32 = -1; y <= 1; y++) { for (var x: i32 = -1; x <= 1; x++) {
        let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
        score += abs(luma(textureLoad(band_texture, q, 0)));
    }}
    return score;
}
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let p = vec2<i32>(id.xy);
    let previous = textureLoad(accumulated, p, 0);
    let score = focus_score(p);
    let total = previous.a + score;
    let weight = select(0.5, score / total, total > 1e-8);
    textureStore(output_texture, p, vec4<f32>(mix(previous.rgb, textureLoad(band_texture, p, 0).rgb, weight), total));
}
