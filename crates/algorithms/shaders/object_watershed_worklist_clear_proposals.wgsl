@group(0) @binding(0) var<storage, read_write> proposals: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = (group.y * 65535u + group.x) * 64u + lane;
    if (index < arrayLength(&proposals)) {
        atomicStore(&proposals[index], 0u);
    }
}
