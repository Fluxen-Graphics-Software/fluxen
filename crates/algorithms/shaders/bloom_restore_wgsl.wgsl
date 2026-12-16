fn sample_bloom_child(child: texture_2d<f32>, parent_texel: vec2<u32>) -> vec3<f32> {
    let position = (vec2<f32>(parent_texel) + 0.5) * 0.5 - 0.5;
    let floor_position = floor(position);
    let fraction = position - floor_position;
    let low = vec2<i32>(floor_position);
    let maximum = vec2<i32>(textureDimensions(child)) - vec2<i32>(1);
    let minimum = vec2<i32>(0);
    let top_left = clamp(low, minimum, maximum);
    let top_right = clamp(low + vec2<i32>(1, 0), minimum, maximum);
    let bottom_left = clamp(low + vec2<i32>(0, 1), minimum, maximum);
    let bottom_right = clamp(low + vec2<i32>(1, 1), minimum, maximum);
    let top = mix(textureLoad(child, top_left, 0).rgb, textureLoad(child, top_right, 0).rgb, fraction.x);
    let bottom = mix(textureLoad(child, bottom_left, 0).rgb, textureLoad(child, bottom_right, 0).rgb, fraction.x);
    return mix(top, bottom, fraction.y);
}

