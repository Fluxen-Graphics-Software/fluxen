@group(0) @binding(0) var<storage, read> source_successors: array<u32>;
@group(0) @binding(1) var<storage, read> cycles: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_successors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_ranks: array<u32>;
@group(0) @binding(4) var<uniform> params: vec4<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ROOT: u32 = 0xfffffffeu;
const ERROR: u32 = 0xfffffffdu;

fn edge_active(slot: u32) -> bool { return source_successors[slot] < params.z; }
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
    var best = INACTIVE;
    var best_turn = 4u;
    for (var i = 0u; i < 4u; i++) {
        let cx = end.x + offsets[i].x;
        let cy = end.y + offsets[i].y;
        if (cx < 0 || cy < 0 || cx >= i32(size.x) || cy >= i32(size.y)) { continue; }
        let candidate = (u32(cy) * size.x + u32(cx)) * 4u + dirs[i];
        if (!edge_active(candidate)) { continue; }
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
    let previous = source_successors[id.x];
    output_successors[id.x] = previous;
    output_ranks[id.x] = select(0u, 1u, previous < params.z);
    if (previous == INACTIVE || previous == ERROR) { return; }
    if (cycles[id.x] == id.x) {
        output_successors[id.x] = ROOT;
        output_ranks[id.x] = 0u;
        return;
    }
    let next = successor(id.x, params.xy);
    output_successors[id.x] = select(next, ERROR, next == INACTIVE);
}
