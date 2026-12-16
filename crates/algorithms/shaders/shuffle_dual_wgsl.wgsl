struct Params { selectors: vec4<u32>, };
@group(0) @binding(0) var primary: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var secondary: texture_2d<f32>;

fn component(pixel: vec4<f32>, channel: u32) -> f32 {
    if (channel == 0u) { return pixel.r; }
    if (channel == 1u) { return pixel.g; }
    if (channel == 2u) { return pixel.b; }
    return pixel.a;
}

fn route(selector: u32, p: vec4<f32>, s: vec4<f32>) -> f32 {
    if (selector < 4u) { return component(p, selector); }
    if (selector < 8u) { return component(s, selector - 4u); }
    if (selector == 8u) { return 0.0; }
    return 1.0;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(primary);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let coordinate = vec2<i32>(id.xy);
    let p = textureLoad(primary, coordinate, 0);
    let s = textureLoad(secondary, coordinate, 0);
    let result = vec4<f32>(
        route(params.selectors.x, p, s), route(params.selectors.y, p, s),
        route(params.selectors.z, p, s), route(params.selectors.w, p, s));
    textureStore(output, coordinate, result);
}
