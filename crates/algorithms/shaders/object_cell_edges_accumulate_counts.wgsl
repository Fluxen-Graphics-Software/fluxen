@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> edges: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&edges) / 4u) { return; }
    let base = id.x * 4u;
    if (edges[base] == 1u) { atomicAdd(&counts[edges[base + 2u]], 1u); }
}
