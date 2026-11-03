@group(0) @binding(0) var<storage, read> successors: array<u32>;
@group(0) @binding(1) var<storage, read_write> cycles: array<u32>;

const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&successors)) { return; }
    cycles[id.x] = select(id.x, ERROR, successors[id.x] == ERROR);
}
