struct Parameters {
    size: vec2<u32>,
    direction: u32,
    pad0: u32,
    principal: vec2<f32>,
    coefficient: f32,
    pad1: f32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

fn tap(position: vec2<i32>) -> vec4<f32> {
    if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(parameters.size))) {
        return vec4<f32>(0.0);
    }
    return textureLoad(input_texture, position, 0);
}

fn inverse_scale(q: f32) -> f32 {
    // The admitted negative range keeps the first root inside [1, 1.5].
    var low = select(0.0, 1.0, q < 0.0);
    var high = select(1.0, 1.5, q < 0.0);
    for (var i = 0u; i < 32u; i++) {
        let s = (low + high) * 0.5;
        if (s * (1.0 + q * s * s) < 1.0) {
            low = s;
        } else {
            high = s;
        }
    }
    return (low + high) * 0.5;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= parameters.size)) {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    let index = vec2<f32>(id.xy);
    let offset = index + vec2<f32>(0.5) - parameters.principal;
    let q = parameters.coefficient * dot(offset, offset);
    if (q == 0.0) {
        textureStore(output_texture, pixel, tap(pixel));
        return;
    }
    var correction = q;
    if (parameters.direction == 1u) {
        let s = inverse_scale(q);
        correction = -q * s * s * s;
    }
    let source = index + offset * correction;
    let base = vec2<i32>(floor(source));
    let weight = fract(source);
    let top = mix(tap(base), tap(base + vec2<i32>(1, 0)), weight.x);
    let bottom = mix(tap(base + vec2<i32>(0, 1)), tap(base + vec2<i32>(1, 1)), weight.x);
    let rgba = mix(top, bottom, weight.y);
    let bytes = floor(rgba * 255.0 + vec4<f32>(0.5));
    textureStore(output_texture, pixel, bytes / 255.0);
}
