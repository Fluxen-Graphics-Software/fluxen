@group(0) @binding(0) var<storage, read> current: array<u32>;
@group(0) @binding(1) var<storage, read> previous: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> dims: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let count = dims[0] * dims[1];
    var changed = 0u;
    for (var i = 0u; i < count; i++) {
        output[i] = current[i];
        if (current[i] != previous[i]) { changed = 1u; }
    }
    output[count] = changed;
}
