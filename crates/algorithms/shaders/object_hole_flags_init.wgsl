@group(0) @binding(0) var<storage,read_write> flags: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { if (id.x<arrayLength(&flags)) { atomicStore(&flags[id.x],0u); } }
