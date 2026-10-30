@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
fn edge_count() -> u32 { return arrayLength(&source) / 3u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= edge_count()) { return; }
    let base = id.x * 3u;
    let packed = source[base];
    let edge_state = packed >> 30u;
    output[base] = packed;
    output[base + 1u] = source[base + 1u];
    output[base + 2u] = 0u;
    if (edge_state != 1u) { return; }
    let jump = packed & 0x3fffffffu;
    if (jump >= edge_count()) { output[base] = 0x80000000u; return; }
    let next = jump * 3u;
    if ((source[next] >> 30u) != 1u) { output[base] = 0x80000000u; return; }
    output[base] = (source[next] & 0x3fffffffu) | 0x40000000u;
    output[base + 1u] = min(source[base + 1u], source[next + 1u]);
}
