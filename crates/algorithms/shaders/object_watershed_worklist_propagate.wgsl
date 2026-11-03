@group(0) @binding(0) var<storage, read> active_queue: array<u32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> proposals: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> candidate_queue: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> dimensions: array<u32>;

fn propose(pixel_index: u32, owner: u32) {
    loop {
        let existing = atomicLoad(&proposals[pixel_index]);
        if (existing == 0u) {
            let claim = atomicCompareExchangeWeak(&proposals[pixel_index], 0u, owner);
            if (claim.exchanged) {
                let slot = atomicAdd(&counters[1], 1u);
                if (slot < arrayLength(&candidate_queue)) {
                    candidate_queue[slot] = pixel_index;
                } else {
                    atomicStore(&counters[3], 1u);
                }
                break;
            }
        } else if (existing == owner || existing == 0xffffffffu) {
            break;
        } else {
            let conflict = atomicCompareExchangeWeak(&proposals[pixel_index], existing, 0xffffffffu);
            if (conflict.exchanged) { break; }
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let queue_index = (group.y * 65535u + group.x) * 64u + lane;
    let active_count = atomicLoad(&counters[0]);
    if (queue_index >= active_count) { return; }
    let index = active_queue[queue_index];
    let owner = labels[index];
    let width = dimensions[0];
    let height = dimensions[1];
    let x = index % width;
    let y = index / width;
    if (x > 0u) {
        let pixel_index = index - 1u;
        if (labels[pixel_index] == 0u) { propose(pixel_index, owner); }
    }
    if (x + 1u < width) {
        let pixel_index = index + 1u;
        if (labels[pixel_index] == 0u) { propose(pixel_index, owner); }
    }
    if (y > 0u) {
        let pixel_index = index - width;
        if (labels[pixel_index] == 0u) { propose(pixel_index, owner); }
    }
    if (y + 1u < height) {
        let pixel_index = index + width;
        if (labels[pixel_index] == 0u) { propose(pixel_index, owner); }
    }
}
