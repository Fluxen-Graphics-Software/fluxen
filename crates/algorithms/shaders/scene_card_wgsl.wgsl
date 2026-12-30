struct Card {
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    size_slot: vec4<f32>,
};
struct Camera {
    lens: vec4<f32>,
    cards: array<Card, 4>,
};
struct Hit {
    distance_m: f32,
    color: vec4<f32>,
};
@group(0) @binding(0) var layer0: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<FORMAT, write>;
@group(0) @binding(2) var<uniform> camera: Camera;
BINDINGS

fn tap(image: texture_2d<f32>, coord: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(image)) - 1;
    let texel = textureLoad(image, clamp(coord, vec2<i32>(0), last), 0);
    return vec4<f32>(texel.rgb * texel.a, texel.a);
}

fn filtered(image: texture_2d<f32>, local: vec2<f32>, extent: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(image));
    // Keep the signed distance from the nearest texel in centered coordinates.
    // Adding the texture midpoint before measuring it can erase tiny offsets.
    let centered = select(local * (size / extent), local, size == extent);
    let midpoint = (size - 1.0) * 0.5;
    let base = vec2<i32>(round(centered + midpoint));
    let delta = centered - (vec2<f32>(base) - midpoint);
    let neighbor = base + vec2<i32>(sign(delta));
    let f = abs(delta);
    let top = mix(tap(image, base), tap(image, vec2<i32>(neighbor.x, base.y)), f.x);
    let bottom = mix(tap(image, vec2<i32>(base.x, neighbor.y)), tap(image, neighbor), f.x);
    return mix(top, bottom, f.y);
}

fn shade(slot: u32, local: vec2<f32>, extent: vec2<f32>) -> vec4<f32> {
    switch slot {
        CASES
        default: { return filtered(layer0, local, extent); }
    }
}

// At an exact edge, moving right (or down on horizontal edges) must
// enter the card. Differentiate the local intersection along the raster.
fn inside(value: f32, half_extent: f32, axis: vec3<f32>, normal: vec3<f32>, ray: vec3<f32>, slope: f32) -> bool {
    if abs(value) < half_extent { return true; }
    if abs(value) != half_extent { return false; }
    let gradient = axis.xy - normal.xy * (dot(axis, ray) / slope);
    let inward = select(gradient, -gradient, value > 0.0);
    return inward.x > 0.0 || (inward.x == 0.0 && inward.y < 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(result);
    if any(id.xy >= size) { return; }
    let center = vec2<f32>(id.xy) + 0.5 - vec2<f32>(size) * 0.5;
    let raster = vec2<f32>(center.x, -center.y);
    let ray = vec3<f32>(raster / camera.lens.x, -1.0);
    var hits: array<Hit, 4>;
    var count = 0u;
    for (var i = 0u; i < u32(camera.lens.w); i++) {
        let card = camera.cards[i];
        let slope = dot(card.z.xyz, ray);
        if slope >= 0.0 { continue; }
        let d = -card.z.w / slope;
        if !(d >= camera.lens.y && d < camera.lens.z) { continue; }
        // Avoid a reciprocal round trip for an exact unit projection.
        let xy = select(raster * (d / camera.lens.x), raster, d == camera.lens.x);
        let point = vec4<f32>(xy, -d, 1.0);
        let local = vec2<f32>(dot(card.x, point), -dot(card.y, point));
        let half_extent = 0.5 * card.size_slot.xy;
        if !inside(local.x, half_extent.x, card.x.xyz, card.z.xyz, ray, slope) ||
           !inside(local.y, half_extent.y, -card.y.xyz, card.z.xyz, ray, slope) { continue; }
        let color = shade(u32(card.size_slot.z), local, card.size_slot.xy);
        if color.a <= 0.0 { continue; }
        var slot = count;
        while slot > 0u {
            if hits[slot-1u].distance_m <= d { break; }
            hits[slot] = hits[slot-1u];
            slot--;
        }
        hits[slot] = Hit(d, color);
        count++;
    }
    let pixel = vec2<i32>(id.xy);
    if WRITE_DEPTH {
        textureStore(result, pixel, vec4<f32>(hits[0].distance_m, 0.0, 0.0, 1.0));
        return;
    }
    var total = vec4<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        total += (1.0 - total.a) * hits[i].color;
    }
    if total.a > 0.0 {
        total = vec4<f32>(total.rgb / total.a, total.a);
    }
    textureStore(result, pixel, total);
}
