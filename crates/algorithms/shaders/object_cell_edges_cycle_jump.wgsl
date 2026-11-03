@group(0) @binding(0) var<storage, read> source_successors: array<u32>;
@group(0) @binding(1) var<storage, read> source_cycles: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_successors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_cycles: array<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&source_successors)) { return; }
    let successor = source_successors[id.x];
    output_successors[id.x] = successor;
    output_cycles[id.x] = source_cycles[id.x];
    if (successor == INACTIVE || successor == ERROR) { return; }
    let edge_count = arrayLength(&source_successors);
    if (successor >= edge_count) { output_successors[id.x] = ERROR; return; }
    let next = source_successors[successor];
    if (next == INACTIVE || next == ERROR || next >= edge_count) {
        output_successors[id.x] = ERROR;
        return;
    }
    output_successors[id.x] = next;
    output_cycles[id.x] = min(source_cycles[id.x], source_cycles[successor]);
}
