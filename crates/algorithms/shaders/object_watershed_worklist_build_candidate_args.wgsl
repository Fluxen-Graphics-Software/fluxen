@group(0) @binding(0) var<storage, read> counters: array<u32>;
@group(0) @binding(1) var<storage, read_write> dispatch_args: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let count = counters[1];
    let groups = count / 64u + select(0u, 1u, count % 64u != 0u);
    dispatch_args[0] = min(groups, 65535u);
    dispatch_args[1] = groups / 65535u + select(0u, 1u, groups % 65535u != 0u);
    dispatch_args[2] = 1u;
}
