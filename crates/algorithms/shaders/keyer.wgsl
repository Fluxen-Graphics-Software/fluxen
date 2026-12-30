struct Params {
    key: vec4<f32>,
    ramp: vec4<f32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(source)) {
        return;
    }
    let pos = vec2<i32>(id.xy);
    let pixel = textureLoad(source, pos, 0);
    let delta = round(pixel.rgb * 255.0) - params.key.rgb;
    let key_distance = sqrt(dot(delta, delta) / (3.0 * 255.0 * 255.0));
    let excess = key_distance - params.key.a;
    var weight = 0.0;
    if excess > 0.0 {
        weight = 1.0;
        if params.ramp.x > 0.0 {
            weight = min(1.0, excess / params.ramp.x);
        }
    }
    textureStore(result, pos, vec4<f32>(pixel.rgb, pixel.a * weight));
}
