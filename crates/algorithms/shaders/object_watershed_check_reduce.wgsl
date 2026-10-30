@group(0) @binding(0) var<storage, read> group_flags: array<u32>;
@group(0) @binding(1) var<storage, read> markers: array<u32>;
@group(0) @binding(2) var<storage, read> components: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

var<workgroup> partials: array<u32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) local_index: u32) {
    var flags = 0u;
    let group_count = arrayLength(&group_flags);
    for (var index = local_index; index < group_count; index += 128u) {
        flags |= group_flags[index];
    }
    let pixel_count = arrayLength(&markers) - 1u;
    if (local_index == 0u &&
        (markers[pixel_count] != 0u || components[pixel_count] != 0u)) {
        flags |= 16u;
    }
    partials[local_index] = flags;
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
        let combined = partials[0];
        var status = 0u;
        if ((combined & 2u) != 0u) { status = 3u; }
        if ((combined & 1u) != 0u) { status = 1u; }
        if ((combined & 4u) != 0u && (combined & 8u) == 0u) { status = 4u; }
        if ((combined & 16u) != 0u) { status = 2u; }
        output[pixel_count] = status;
    }
}
