@group(0) @binding(0) var foreground: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> controls: vec4<f32>;
@group(0) @binding(3) var background: texture_2d<f32>;
@group(0) @binding(4) var matte: texture_2d<f32>;
@group(0) @binding(5) var holdout: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(foreground)) { return; }
    let pos = vec2<i32>(id.xy);
    let a = textureLoad(foreground, pos, 0);
    let b = textureLoad(background, pos, 0);
    let mask = textureLoad(matte, pos, 0).a;
    let blocked = textureLoad(holdout, pos, 0).a * controls.y;
    let front = a.a * controls.x * mask * (1.0 - blocked);
    let back = b.a * (1.0 - front);
    let alpha = front + back;
    var rgb = vec3<f32>(0.0);
    if front > 0.0 && back > 0.0 {
        rgb = (a.rgb * front + b.rgb * back) / alpha;
    } else if front > 0.0 {
        rgb = a.rgb;
    } else if back > 0.0 {
        rgb = b.rgb;
    }
    textureStore(result, pos, vec4<f32>(rgb, alpha));
}
