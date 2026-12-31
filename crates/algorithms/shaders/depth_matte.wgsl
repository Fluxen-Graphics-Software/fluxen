@group(0) @binding(0) var depth_m: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> controls: vec4<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(result)) { return; }
    let pixel = vec2<i32>(id.xy);
    let d = textureLoad(depth_m, pixel, 0).r;
    var alpha = 0.0;
    // Positive finite samples only. A miss remains transparent after inversion.
    let bits = bitcast<u32>(d);
    if bits > 0u && bits < 0x7f800000u {
        let near_m = controls.x;
        let far_m = controls.y;
        let feather = controls.z;
        if feather == 0.0 {
            alpha = select(0.0, 1.0, d >= near_m && d <= far_m);
        } else {
            let edge = min(d - near_m, far_m - d);
            let t = clamp(edge, 0.0, feather) / feather;
            alpha = t * t * (3.0 - 2.0 * t);
        }
        if controls.w != 0.0 { alpha = 1.0 - alpha; }
    }
    let byte = floor(alpha * 255.0 + 0.5);
    textureStore(result, pixel, vec4<f32>(0.0, 0.0, 0.0, byte / 255.0));
}
