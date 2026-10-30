@group(0) @binding(0) var<storage, read> current: array<u32>;
@group(0) @binding(1) var<storage, read> previous: array<u32>;
@group(0) @binding(2) var<storage, read> markers: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read> dims: array<u32>;
@group(0) @binding(5) var<storage, read> components: array<u32>;
@group(0) @binding(6) var<storage, read_write> group_flags: array<u32>;

var<workgroup> status_flags: atomic<u32>;

@compute @workgroup_size(16,16,1)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    if (local_index == 0u) { atomicStore(&status_flags, 0u); }
    workgroupBarrier();

    if (id.x < dims[0] && id.y < dims[1]) {
        let width = dims[0];
        let height = dims[1];
        let index = id.y * width + id.x;
        let value = current[index];
        var flags = 0u;
        if (value != previous[index]) { flags |= 1u; }
        if (value == 0u) { flags |= 2u; }
        if (components[index] != 0u) { flags |= 4u; }
        if (markers[index] != 0u) { flags |= 8u; }
        if (flags != 0u) { atomicOr(&status_flags, flags); }

        var boundary = false;
        if (value > 1u && value != 0xffffffffu) {
            let position = vec2<i32>(i32(id.x), i32(id.y));
            let offsets = array<vec2<i32>, 4>(
                vec2<i32>(-1, 0),
                vec2<i32>(1, 0),
                vec2<i32>(0, -1),
                vec2<i32>(0, 1),
            );
            for (var neighbor_index = 0u; neighbor_index < 4u; neighbor_index++) {
                let neighbor = position + offsets[neighbor_index];
                if (neighbor.x < 0 || neighbor.y < 0 ||
                    neighbor.x >= i32(width) || neighbor.y >= i32(height)) {
                    continue;
                }
                let other = current[u32(neighbor.y) * width + u32(neighbor.x)];
                if (other > 1u && other != 0xffffffffu && other < value) {
                    boundary = true;
                }
            }
        }
        output[index] = select(value, 0xffffffffu, boundary);
    }

    workgroupBarrier();
    if (local_index == 0u) {
        let groups_x = dims[0] / 16u + select(0u, 1u, dims[0] % 16u != 0u);
        let group_index = workgroup_id.y * groups_x + workgroup_id.x;
        group_flags[group_index] = atomicLoad(&status_flags);
    }
}
