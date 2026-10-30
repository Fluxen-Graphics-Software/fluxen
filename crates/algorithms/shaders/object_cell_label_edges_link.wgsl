@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read> source: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<uniform> params: vec4<u32>;

fn edge_active(slot: u32) -> bool { return (source[slot * 3u] >> 30u) == 1u; }
fn edge_direction(slot: u32) -> u32 { return slot % 4u; }

fn successor(slot: u32, size: vec2<u32>) -> u32 {
    let pixel = slot / 4u;
    let x = i32(pixel % size.x);
    let y = i32(pixel / size.x);
    let direction = edge_direction(slot);
    let end = array<vec2<i32>, 4>(
        vec2<i32>(x + 1, y), vec2<i32>(x + 1, y + 1),
        vec2<i32>(x, y + 1), vec2<i32>(x, y)
    )[direction];
    var best = 0xffffffffu;
    var best_turn = 4u;
    for (var cell = 0u; cell < 4u; cell++) {
        let offsets = array<vec2<i32>, 4>(
            vec2<i32>(-1, -1), vec2<i32>(0, -1),
            vec2<i32>(0, 0), vec2<i32>(-1, 0)
        );
        let dirs = array<u32, 4>(2u, 3u, 0u, 1u);
        let cx = end.x + offsets[cell].x;
        let cy = end.y + offsets[cell].y;
        if (cx < 0 || cy < 0 || cx >= i32(size.x) || cy >= i32(size.y)) { continue; }
        let candidate = (u32(cy) * size.x + u32(cx)) * 4u + dirs[cell];
        if (!edge_active(candidate)) { continue; }
        if (labels[candidate / 4u] != labels[slot / 4u]) { continue; }
        let turn = (edge_direction(candidate) + 4u - direction) % 4u;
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
    let edge_count = params.z;
    if (id.x >= edge_count) { return; }
    let base = id.x * 3u;
    let state_next = source[base];
    output[base] = state_next;
    output[base + 1u] = source[base + 1u];
    output[base + 2u] = source[base + 2u];
    if ((state_next >> 30u) != 1u) { return; }
    let next = successor(id.x, textureDimensions(mask));
    output[base] = select(next | 0x40000000u, 0x80000000u, next == 0xffffffffu);
}
