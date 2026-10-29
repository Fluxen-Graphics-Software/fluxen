struct Params { width: u32, height: u32, coarse_width: u32, coarse_height: u32, };
@group(0) @binding(0) var coarse_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var band_texture: texture_2d<f32>;
@group(0) @binding(4) var baseline_texture: texture_2d<f32>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    let position = vec2<f32>(id.xy) * 0.5;
    let low = floor(position); let fraction = position - low;
    let maximum = vec2<i32>(i32(params.coarse_width) - 1, i32(params.coarse_height) - 1);
    let p = clamp(vec2<i32>(low), vec2<i32>(0), maximum);
    let q = min(p + vec2<i32>(1, 0), maximum);
    let r = min(p + vec2<i32>(0, 1), maximum);
    let s = min(p + vec2<i32>(1, 1), maximum);
    let top = mix(textureLoad(coarse_texture,p,0), textureLoad(coarse_texture,q,0), fraction.x);
    let bottom = mix(textureLoad(coarse_texture,r,0), textureLoad(coarse_texture,s,0), fraction.x);
    let coarse = mix(top,bottom,fraction.y);
    let band = textureLoad(band_texture, vec2<i32>(id.xy), 0);
    let baseline = textureLoad(baseline_texture, vec2<i32>(id.xy), 0);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(coarse.rgb + band.rgb, baseline.a));
}
