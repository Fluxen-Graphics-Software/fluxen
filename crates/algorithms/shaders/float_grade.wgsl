struct Grade {
    offset: vec4<f32>,
    gain: vec4<f32>,
    gamma: vec4<f32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> controls: Grade;

fn grade_channel(value: f32, offset: f32, gain: f32, gamma: f32) -> f32 {
    if gain == 0.0 {
        return 0.0;
    }
    let linear = (value + offset) * gain;
    if gamma == 1.0 || linear == 0.0 {
        return linear;
    }
    return sign(linear) * pow(abs(linear), 1.0 / gamma);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(source)) { return; }
    let pos = vec2<i32>(id.xy);
    let pixel = textureLoad(source, pos, 0);
    let rgb = vec3<f32>(
        grade_channel(pixel.r, controls.offset.r, controls.gain.r, controls.gamma.r),
        grade_channel(pixel.g, controls.offset.g, controls.gain.g, controls.gamma.g),
        grade_channel(pixel.b, controls.offset.b, controls.gain.b, controls.gamma.b),
    );
    textureStore(result, pos, vec4<f32>(rgb, pixel.a));
}
