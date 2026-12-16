struct Params { selectors: vec4<u32>, };
@group(0) @binding(0) var primary: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn component(pixel: vec4<f32>, channel: u32) -> f32 {
    if (channel == 0u) { return pixel.r; }
    if (channel == 1u) { return pixel.g; }
    if (channel == 2u) { return pixel.b; }
    return pixel.a;
}

fn route(selector: u32, pixel: vec4<f32>) -> f32 {
    if (selector < 4u) { return component(pixel, selector); }
    if (selector == 8u) { return 0.0; }
    return 1.0;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(primary);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(primary, vec2<i32>(id.xy), 0);
    let result = vec4<f32>(
        route(params.selectors.x, pixel), route(params.selectors.y, pixel),
        route(params.selectors.z, pixel), route(params.selectors.w, pixel));
    textureStore(output, vec2<i32>(id.xy), result);
}
