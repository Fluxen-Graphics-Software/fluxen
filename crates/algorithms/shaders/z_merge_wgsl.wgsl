@group(0) @binding(0) var color_a: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<Z_MERGE_OUTPUT_FORMAT, write>;
@group(0) @binding(2) var<uniform> controls: vec4<u32>;
@group(0) @binding(3) var depth_a: texture_2d<f32>;
@group(0) @binding(4) var color_b: texture_2d<f32>;
@group(0) @binding(5) var depth_b: texture_2d<f32>;

fn covered(color: vec4<f32>, depth: u32) -> bool {
    let alpha = bitcast<u32>(color.a);
    // A normal positive front alpha keeps the straight-over denominator nonzero under FTZ.
    return alpha >= 0x00800000u && alpha <= 0x3f800000u && depth > 0u && depth < 0x7f800000u;
}

fn over(front: vec4<f32>, back: vec4<f32>) -> vec4<f32> {
    if front.a == 1.0 { return front; }
    let back_coverage = (1.0 - front.a) * back.a;
    let alpha = front.a + back_coverage;
    let rgb = front.rgb * (front.a / alpha) + back.rgb * (back_coverage / alpha);
    return vec4<f32>(rgb, alpha);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(result)) { return; }
    let pos = vec2<i32>(id.xy);
    let a = textureLoad(color_a, pos, 0);
    let za = bitcast<u32>(textureLoad(depth_a, pos, 0).r);
    let b = textureLoad(color_b, pos, 0);
    let zb = bitcast<u32>(textureLoad(depth_b, pos, 0).r);
    let has_a = covered(a, za);
    let has_b = covered(b, zb);
    let a_first = has_a && (!has_b || za <= zb);
    if controls.x != 0u {
        let nearest = bitcast<f32>(select(select(0u, zb, has_b), za, a_first));
        textureStore(result, pos, vec4<f32>(nearest, 0.0, 0.0, 1.0));
        return;
    }
    var color = vec4<f32>(0.0);
    if has_a && has_b {
        if a_first {
            color = over(a, b);
        } else {
            color = over(b, a);
        }
    } else if has_a {
        color = a;
    } else if has_b {
        color = b;
    }
    if controls.y != 0u {
        color = floor(clamp(color, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5) / 255.0;
    }
    textureStore(result, pos, color);
}
