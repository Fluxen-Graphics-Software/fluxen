@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&source) / 3u) { return; }
    let base = id.x * 3u;
    let packed = id.x * 2u;
    output[packed] = 0u;
    let edge_state = source[base] >> 30u;
    output[packed + 1u] = select(0u, 2u, edge_state == 2u);
    if (edge_state != 1u) { return; }

    let size = textureDimensions(mask);
    let pixel = id.x / 4u;
    let x = i32(pixel % size.x);
    let y = i32(pixel / size.x);
    let direction = id.x % 4u;
    let start = array<vec2<i32>, 4>(
        vec2<i32>(x, y), vec2<i32>(x + 1, y),
        vec2<i32>(x + 1, y + 1), vec2<i32>(x, y + 1)
    )[direction];
    let cycle = source[base + 1u];
    let length = counts[cycle];
    if (length == 0u) { output[packed + 1u] = 2u; return; }
    let rank = source[base + 2u];
    let previous_rank = select(rank - 1u, length - 1u, rank == 0u);
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(0, -1),
        vec2<i32>(0, 0), vec2<i32>(-1, 0)
    );
    let directions = array<u32, 4>(1u, 2u, 3u, 0u);
    var previous_direction = 0xffffffffu;
    for (var i = 0u; i < 4u; i++) {
        let cx = start.x + offsets[i].x;
        let cy = start.y + offsets[i].y;
        if (cx < 0 || cy < 0 || cx >= i32(size.x) || cy >= i32(size.y)) { continue; }
        let candidate = (u32(cy) * size.x + u32(cx)) * 4u + directions[i];
        let candidate_base = candidate * 3u;
        if ((source[candidate_base] >> 30u) == 1u
            && source[candidate_base + 1u] == cycle
            && source[candidate_base + 2u] == previous_rank) {
            previous_direction = directions[i];
        }
    }
    if (previous_direction == 0xffffffffu) { output[packed + 1u] = 2u; return; }
    if (previous_direction == direction) { return; }
    output[packed] = cycle;
    output[packed + 1u] = 0x80000000u | source[base + 2u];
}
