@group(0) @binding(0) var<storage, read> current: array<u32>;
@group(0) @binding(1) var<storage, read> previous: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> dims: array<u32>;
@group(0) @binding(4) var<storage, read_write> group_flags: array<u32>;

var<workgroup> changed: atomic<u32>;

@compute @workgroup_size(16,16,1)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    if (local_index == 0u) { atomicStore(&changed, 0u); }
    workgroupBarrier();

    if (id.x < dims[0] && id.y < dims[1]) {
        let index = id.y * dims[0] + id.x;
        let label = current[index];
        output[index] = label;
        if (label != previous[index]) { atomicOr(&changed, 1u); }
    }

    workgroupBarrier();
    if (local_index == 0u) {
        let groups_x = dims[0] / 16u + select(0u, 1u, dims[0] % 16u != 0u);
        let group_index = workgroup_id.y * groups_x + workgroup_id.x;
        group_flags[group_index] = atomicLoad(&changed);
    }
}
