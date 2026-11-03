@group(0) @binding(0) var<storage, read> successors: array<u32>;
@group(0) @binding(1) var<storage, read> cycles: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;

const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&successors)) { return; }
    let successor = successors[id.x];
    if (successor == ERROR || successor == 0xffffffffu) { return; }
    let cycle = cycles[id.x];
    atomicAdd(&counts[cycle], 1u);
}
