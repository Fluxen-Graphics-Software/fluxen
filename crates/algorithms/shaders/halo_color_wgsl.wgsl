fn decode_halo_srgb(rgb: vec3<f32>) -> vec3<f32> {
    let lower = rgb / 12.92;
    let upper = pow((rgb + 0.055) / 1.055, vec3<f32>(2.4));
    return select(upper, lower, rgb <= vec3<f32>(0.04045));
}

fn encode_halo_srgb(linear: vec3<f32>) -> vec3<f32> {
    let rgb = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let lower = rgb * 12.92;
    let upper = 1.055 * pow(rgb, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(upper, lower, rgb <= vec3<f32>(0.0031308));
}

