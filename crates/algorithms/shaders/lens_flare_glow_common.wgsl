fn glow_amount(delta: vec2<f32>, radius: f32, intensity: f32) -> f32 {
    let safe_radius = max(radius, 0.00001);
    return exp(-dot(delta, delta) / (safe_radius * safe_radius)) * intensity;
}

fn element_color(color: vec3<f32>, tint: vec4<f32>, amount: f32) -> vec3<f32> {
    return color + tint.rgb * amount * tint.a;
}
