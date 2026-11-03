@group(0) @binding(0) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> active_args: array<u32>;
@group(0) @binding(2) var<storage, read_write> candidate_args: array<u32>;
@group(0) @binding(3) var<storage, read_write> status: array<u32>;

@compute @workgroup_size(1)
fn main() {
    for (var index = 0u; index < 4u; index += 1u) {
        atomicStore(&counters[index], 0u);
    }
    for (var index = 0u; index < 3u; index += 1u) {
        active_args[index] = 0u;
        candidate_args[index] = 0u;
    }
    status[0] = 0u;
}
