@group(0) @binding(0) var<storage, read> slots: array<u32>;
@group(0) @binding(1) var<storage, read> successors: array<u32>;
@group(0) @binding(2) var<storage, read> cycles: array<u32>;
@group(0) @binding(3) var<storage, read> ranks: array<u32>;
@group(0) @binding(4) var<storage, read> counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> params: vec4<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ERROR: u32 = 0xfffffffdu;

fn fail(slot: u32, code: u32) {
    atomicMin(&output[4], slot);
    atomicMax(&output[3], code);
}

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

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&slots)) { return; }
    if (successors[id.x] == ERROR) {
        fail(slots[id.x], 2u);
        return;
    }
    let cycle = cycles[id.x];
    if (cycle == ERROR || cycle >= arrayLength(&slots)) {
        fail(slots[id.x], 2u);
        return;
    }
    let length = counts[cycle];
    if (length == 0u) {
        fail(slots[id.x], 2u);
        return;
    }
    let slot = slots[id.x];
    let direction = slot % 4u;
    let rank = ranks[id.x];
    let previous_rank = select(rank - 1u, length - 1u, rank == 0u);
    let pixel = slot / 4u;
    let size_x = params.x;
    let x = i32(pixel % size_x);
    let y = i32(pixel / size_x);
    let start = array<vec2<i32>, 4>(
        vec2<i32>(x, y), vec2<i32>(x + 1, y),
        vec2<i32>(x + 1, y + 1), vec2<i32>(x, y + 1)
    )[direction];
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(0, -1),
        vec2<i32>(0, 0), vec2<i32>(-1, 0)
    );
    let directions = array<u32, 4>(1u, 2u, 3u, 0u);
    var previous_direction = INACTIVE;
    for (var i = 0u; i < 4u; i++) {
        let cx = start.x + offsets[i].x;
        let cy = start.y + offsets[i].y;
        if (cx < 0 || cy < 0 || cx >= i32(size_x) || cy >= i32(params.y)) { continue; }
        let candidate_slot = (u32(cy) * size_x + u32(cx)) * 4u + directions[i];
        let candidate = compact_index_for_slot(candidate_slot);
        if (candidate != INACTIVE
            && cycles[candidate] == cycle
            && ranks[candidate] == previous_rank) {
            previous_direction = directions[i];
        }
    }
    if (previous_direction == INACTIVE) {
        fail(slot, 2u);
        return;
    }
    if (previous_direction == direction) { return; }

    let record = atomicAdd(&output[2], 1u);
    let maximum_records = (arrayLength(&output) - 5u) / 3u;
    if (record >= maximum_records) {
        fail(slot, 3u);
        return;
    }
    let base = 5u + record * 3u;
    atomicStore(&output[base], slot);
    atomicStore(&output[base + 1u], slots[cycle]);
    atomicStore(&output[base + 2u], rank);
}
