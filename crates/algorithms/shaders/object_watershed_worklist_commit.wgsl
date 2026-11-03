@group(0) @binding(0) var<storage, read> candidate_queue: array<u32>;
@group(0) @binding(1) var<storage, read_write> proposals: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> labels: array<u32>;
@group(0) @binding(3) var<storage, read_write> active_queue: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let candidate_index = (group.y * 65535u + group.x) * 64u + lane;
    let candidate_count = atomicLoad(&counters[1]);
    if (candidate_index >= candidate_count || candidate_index >= arrayLength(&candidate_queue)) { return; }
    let index = candidate_queue[candidate_index];
    let owner = atomicLoad(&proposals[index]);
    labels[index] = owner;
    if (owner > 1u && owner != 0xffffffffu) {
        let slot = atomicAdd(&counters[2], 1u);
        if (slot < arrayLength(&active_queue)) {
            active_queue[slot] = index;
        } else {
            atomicStore(&counters[3], 1u);
        }
    }
    atomicStore(&proposals[index], 0u);
}
