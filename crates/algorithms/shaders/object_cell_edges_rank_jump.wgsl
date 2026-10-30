@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
fn edge_count() -> u32 { return arrayLength(&source) / 3u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= edge_count()) { return; }
    let base = id.x * 3u;
    let packed = source[base];
    let state = packed >> 30u;
    output[base] = packed;
    output[base + 1u] = source[base + 1u];
    output[base + 2u] = source[base + 2u];
    if (state != 1u) { return; }
    let jump = packed & 0x3fffffffu;
    if (jump == 0x3fffffffu) { return; }
    if (jump >= edge_count() || (source[jump * 3u] >> 30u) != 1u) { output[base] = 0x80000000u; return; }
    output[base + 2u] += source[jump * 3u + 2u];
    output[base] = (source[jump * 3u] & 0x3fffffffu) | 0x40000000u;
}
