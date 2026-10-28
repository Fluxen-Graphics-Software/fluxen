@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> areas: array<i32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
fn edge_count() -> u32 { return arrayLength(&source) / 4u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= edge_count()) { return; }
    let base = id.x * 4u;
    output[base] = source[base];
    output[base + 1u] = source[base + 2u];
    output[base + 2u] = source[base + 3u];
    output[base + 3u] = bitcast<u32>(areas[source[base + 2u]]);
}
