@group(0) @binding(0) var<storage, read> source_successors: array<u32>;
@group(0) @binding(1) var<storage, read> source_ranks: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_successors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_ranks: array<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ROOT: u32 = 0xfffffffeu;
const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&source_successors)) { return; }
    let jump = source_successors[id.x];
    output_successors[id.x] = jump;
    output_ranks[id.x] = source_ranks[id.x];
    if (jump == INACTIVE || jump == ERROR || jump == ROOT) { return; }
    if (jump >= arrayLength(&source_successors)) {
        output_successors[id.x] = ERROR;
        return;
    }
    let next = source_successors[jump];
    if (next == INACTIVE || next == ERROR) {
        output_successors[id.x] = ERROR;
        return;
    }
    output_successors[id.x] = next;
    output_ranks[id.x] += source_ranks[jump];
}
