@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> cycles: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<uniform> params: vec4<u32>;

fn edge_is_active(slot: u32) -> bool { return (cycles[slot * 3u] >> 30u) == 1u; }
fn direction(slot: u32) -> u32 { return slot % 4u; }
fn successor(slot: u32, size: vec2<u32>) -> u32 {
    let pixel = slot / 4u;
    let x = i32(pixel % size.x);
    let y = i32(pixel / size.x);
    let dir = direction(slot);
    let end = array<vec2<i32>, 4>(
        vec2<i32>(x + 1, y), vec2<i32>(x + 1, y + 1),
        vec2<i32>(x, y + 1), vec2<i32>(x, y)
    )[dir];
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(0, -1),
        vec2<i32>(0, 0), vec2<i32>(-1, 0)
    );
    let dirs = array<u32, 4>(2u, 3u, 0u, 1u);
    var best = 0xffffffffu;
    var best_turn = 4u;
    for (var i = 0u; i < 4u; i++) {
        let cx = end.x + offsets[i].x;
        let cy = end.y + offsets[i].y;
        if (cx < 0 || cy < 0 || cx >= i32(size.x) || cy >= i32(size.y)) { continue; }
        let candidate = (u32(cy) * size.x + u32(cx)) * 4u + dirs[i];
        if (!edge_is_active(candidate)) { continue; }
        let turn = (direction(candidate) + 4u - dir) % 4u;
        var priority = 3u;
        if (turn == 1u) { priority = 0u; }
        else if (turn == 0u) { priority = 1u; }
        else if (turn == 3u) { priority = 2u; }
        if (priority < best_turn) { best_turn = priority; best = candidate; }
    }
    return best;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.z) { return; }
    let base = id.x * 3u;
    let packed = cycles[base];
    let is_active = (packed >> 30u) == 1u;
    output[base] = packed;
    output[base + 1u] = cycles[base + 1u];
    output[base + 2u] = select(0u, 1u, is_active);
    if (!is_active) { return; }
    if (cycles[base + 1u] == id.x) {
        output[base] = 0x7fffffffu;
        output[base + 2u] = 0u;
        return;
    }
    let next = successor(id.x, textureDimensions(mask));
    output[base] = select(next | 0x40000000u, 0x80000000u, next == 0xffffffffu);
}
