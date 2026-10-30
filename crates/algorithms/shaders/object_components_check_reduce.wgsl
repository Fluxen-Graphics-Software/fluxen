@group(0) @binding(0) var<storage, read> group_flags: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

var<workgroup> partials: array<u32, 128>;

@compute @workgroup_size(128,1,1)
fn main(@builtin(local_invocation_index) local_index: u32) {
    var changed = 0u;
    let group_count = arrayLength(&group_flags);
    for (var index = local_index; index < group_count; index += 128u) {
        changed |= group_flags[index];
    }
    partials[local_index] = changed;
    workgroupBarrier();

    var stride = 64u;
    loop {
        if (local_index < stride) {
            partials[local_index] |= partials[local_index + stride];
        }
        workgroupBarrier();
        if (stride == 1u) { break; }
        stride /= 2u;
    }

    if (local_index == 0u) {
        output[arrayLength(&output) - 1u] = partials[0];
    }
}
