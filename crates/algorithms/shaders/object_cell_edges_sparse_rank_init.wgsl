@group(0) @binding(0) var<storage, read> labels: array<u32>;
@group(0) @binding(1) var<storage, read> slots: array<u32>;
@group(0) @binding(2) var<storage, read> cycle_successors: array<u32>;
@group(0) @binding(3) var<storage, read> cycles: array<u32>;
@group(0) @binding(4) var<storage, read_write> successors: array<u32>;
@group(0) @binding(5) var<storage, read_write> ranks: array<u32>;
@group(0) @binding(6) var<uniform> params: vec4<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ROOT: u32 = 0xfffffffeu;
const ERROR: u32 = 0xfffffffdu;

fn compact_index_for_slot(slot: u32) -> u32 {
    var low = 0u;
    var high = arrayLength(&slots);
    while (low < high) {
        let middle = low + (high - low) / 2u;
        if (slots[middle] < slot) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    if (low < arrayLength(&slots) && slots[low] == slot) { return low; }
    return INACTIVE;
}

fn successor_index(index: u32) -> u32 {
    let slot = slots[index];
    let pixel = slot / 4u;
    let direction = slot % 4u;
    let x = i32(pixel % params.x);
    let y = i32(pixel / params.x);
    let end = array<vec2<i32>, 4>(
        vec2<i32>(x + 1, y), vec2<i32>(x + 1, y + 1),
        vec2<i32>(x, y + 1), vec2<i32>(x, y)
    )[direction];
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(0, -1),
        vec2<i32>(0, 0), vec2<i32>(-1, 0)
    );
    let directions = array<u32, 4>(2u, 3u, 0u, 1u);
    var best = INACTIVE;
    var best_priority = 4u;
    for (var cell = 0u; cell < 4u; cell++) {
        let cx = end.x + offsets[cell].x;
        let cy = end.y + offsets[cell].y;
        if (cx < 0 || cy < 0 || cx >= i32(params.x) || cy >= i32(params.y)) { continue; }
        let candidate_slot = (u32(cy) * params.x + u32(cx)) * 4u + directions[cell];
        let candidate = compact_index_for_slot(candidate_slot);
        if (candidate == INACTIVE || labels[candidate_slot / 4u] != labels[pixel]) { continue; }
        let turn = (directions[cell] + 4u - direction) % 4u;
        var priority = 3u;
        if (turn == 1u) { priority = 0u; }
        else if (turn == 0u) { priority = 1u; }
        else if (turn == 3u) { priority = 2u; }
        if (priority < best_priority) {
            best_priority = priority;
            best = candidate;
        }
    }
    return best;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&slots)) { return; }
    let cycle = cycles[id.x];
    if (cycle == ERROR || cycle_successors[id.x] == ERROR) {
        successors[id.x] = ERROR;
        ranks[id.x] = 0u;
        return;
    }
    if (cycle == id.x) {
        successors[id.x] = ROOT;
        ranks[id.x] = 0u;
        return;
    }
    let next = successor_index(id.x);
    successors[id.x] = select(ERROR, next, next != INACTIVE);
    ranks[id.x] = select(0u, 1u, next != INACTIVE);
}
