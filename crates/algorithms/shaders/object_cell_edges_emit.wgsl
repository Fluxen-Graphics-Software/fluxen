@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> edges: array<u32>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;

fn foreground(x: i32, y: i32, size: vec2<u32>) -> bool {
    if (x < 0 || y < 0 || x >= i32(size.x) || y >= i32(size.y)) { return false; }
    return textureLoad(mask, vec2<i32>(x, y), 0).r >= 0.5;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(mask);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = id.y * size.x + id.x;
    let center = foreground(i32(id.x), i32(id.y), size);
    for (var direction = 0u; direction < 4u; direction++) {
        let delta = array<vec2<i32>, 4>(
            vec2<i32>(0, -1), vec2<i32>(1, 0),
            vec2<i32>(0, 1), vec2<i32>(-1, 0)
        )[direction];
        let is_edge = center && !foreground(i32(id.x) + delta.x, i32(id.y) + delta.y, size);
        let slot = pixel * 4u + direction;
        let base = slot * 4u;
        edges[base] = select(0u, 1u, is_edge);
        edges[base + 1u] = slot;
        edges[base + 2u] = slot;
        edges[base + 3u] = 0u;
    }
}
