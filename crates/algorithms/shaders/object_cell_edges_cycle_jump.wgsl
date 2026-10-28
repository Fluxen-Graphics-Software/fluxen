@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
fn edge_count() -> u32 { return arrayLength(&source) / 4u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= edge_count()) { return; }
    let base = id.x * 4u;
    let edge_state = source[base];
    output[base] = edge_state;
    output[base + 1u] = source[base + 1u];
    output[base + 2u] = source[base + 2u];
    output[base + 3u] = 0u;
    if (edge_state != 1u) { return; }
    let jump = source[base + 1u];
    if (jump >= edge_count()) { output[base] = 2u; return; }
    let next = jump * 4u;
    if (source[next] == 0u) { output[base] = 2u; return; }
    output[base + 1u] = source[next + 1u];
    output[base + 2u] = min(source[base + 2u], source[next + 2u]);
}
