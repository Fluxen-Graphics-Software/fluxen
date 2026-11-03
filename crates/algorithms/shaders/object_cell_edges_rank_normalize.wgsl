@group(0) @binding(0) var<storage, read> successors: array<u32>;
@group(0) @binding(1) var<storage, read> cycles: array<u32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read> source_ranks: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_ranks: array<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&successors)) { return; }
    let successor = successors[id.x];
    output_ranks[id.x] = source_ranks[id.x];
    if (successor == INACTIVE || successor == ERROR) { return; }
    let length = counts[cycles[id.x]];
    if (length == 0u) { output_ranks[id.x] = 0xffffffffu; return; }
    output_ranks[id.x] = (length - (source_ranks[id.x] % length)) % length;
}
