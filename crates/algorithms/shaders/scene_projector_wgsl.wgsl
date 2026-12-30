struct Projector {
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    lens: vec4<f32>,
};

fn source_size(slot: u32) -> vec2<f32> {
    switch slot {
        SIZE_CASES
        default: { return vec2<f32>(textureDimensions(layer0)); }
    }
}

fn projected_sample(index: u32, point: vec4<f32>, local: vec2<f32>) -> vec4<f32> {
    let card = camera.cards[index];
    let slot = u32(card.size_slot.z);
    let projector = camera.projectors[index];
    if projector.lens.w == 0.0 {
        return shade(slot, local, card.size_slot.xy);
    }
    let distance = -dot(projector.z, point);
    if !(distance >= projector.lens.y && distance < projector.lens.z) {
        return vec4<f32>(0.0);
    }
    let size = source_size(slot);
    let focal = size.x * projector.lens.x;
    let relative = vec2<f32>(dot(projector.x, point), -dot(projector.y, point));
    let centered = select(relative * (focal / distance), relative, focal == distance);
    let half_size = 0.5 * size;
    if !all(centered >= -half_size) || !all(centered < half_size) {
        return vec4<f32>(0.0);
    }
    return shade(slot, centered, size);
}
