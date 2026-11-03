struct Params { width: u32, height: u32, tile_columns: u32, tile_rows: u32, max_pairs: u32, }
@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
 if (id.x >= params.width || id.y >= params.height) { return; }
 let index = id.y * params.width + id.x;
 labels[index] = select(0u, index + 1u, textureLoad(mask, vec2<i32>(id.xy), 0).r >= 0.5);
 if (lane == 0u) { atomicStore(&flags[group.y * params.tile_columns + group.x], 0u); }
}
