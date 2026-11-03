@group(0) @binding(0) var<storage, read> labels: array<u32>;
@group(0) @binding(1) var<storage, read_write> active_queue: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = (group.y * 65535u + group.x) * 64u + lane;
    if (index >= arrayLength(&labels)) { return; }
    let label = labels[index];
    if (label <= 1u || label == 0xffffffffu) { return; }
    let slot = atomicAdd(&counters[0], 1u);
    if (slot < arrayLength(&active_queue)) {
        active_queue[slot] = index;
    } else {
        atomicStore(&counters[3], 1u);
    }
}
