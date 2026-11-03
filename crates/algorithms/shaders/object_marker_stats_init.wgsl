@group(0) @binding(0) var<storage,read_write> stats: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) workgroups: vec3<u32>,
) {
    let index = id.x + id.y * workgroups.x * 64u;
    if (index >= arrayLength(&stats) / 3u) { return; }
    atomicStore(&stats[index * 3u], 0u);
    atomicStore(&stats[index * 3u + 1u], 0u);
    atomicStore(&stats[index * 3u + 2u], 0xffffffffu);
}
