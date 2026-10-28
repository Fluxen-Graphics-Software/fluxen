@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&source) / 4u) { return; }
    let base = id.x * 4u;
    output[base] = source[base];
    output[base + 1u] = source[base + 1u];
    output[base + 2u] = source[base + 2u];
    output[base + 3u] = source[base + 3u];
    if (source[base] != 1u) { return; }
    let cycle = source[base + 2u];
    let length = counts[cycle];
    if (length == 0u) { output[base] = 2u; return; }
    output[base + 3u] = (length - (source[base + 3u] % length)) % length;
}
