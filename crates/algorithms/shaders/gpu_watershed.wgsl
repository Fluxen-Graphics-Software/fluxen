@group(0) @binding(0) var<storage, read_write> labels: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> foreground: array<u32>;
@group(0) @binding(2) var<storage, read> dimensions: array<u32>;
const UNLABELED: u32 = 0xffffffffu;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = dimensions[0];
    let height = dimensions[1];
    let tie_policy = dimensions[2];
    if (id.x >= width || id.y >= height) { return; }
    let index = id.y * width + id.x;
    if (foreground[index] == 0u || atomicLoad(&labels[index]) != UNLABELED) { return; }
    var owner = select(UNLABELED, 0u, tie_policy == 1u);
    if (id.x > 0u) {
        let neighbor = atomicLoad(&labels[index - 1u]);
        if (neighbor != UNLABELED) { owner = select(min(owner, neighbor), max(owner, neighbor), tie_policy == 1u); }
    }
    if (id.x + 1u < width) {
        let neighbor = atomicLoad(&labels[index + 1u]);
        if (neighbor != UNLABELED) { owner = select(min(owner, neighbor), max(owner, neighbor), tie_policy == 1u); }
    }
    if (id.y > 0u) {
        let neighbor = atomicLoad(&labels[index - width]);
        if (neighbor != UNLABELED) { owner = select(min(owner, neighbor), max(owner, neighbor), tie_policy == 1u); }
    }
    if (id.y + 1u < height) {
        let neighbor = atomicLoad(&labels[index + width]);
        if (neighbor != UNLABELED) { owner = select(min(owner, neighbor), max(owner, neighbor), tie_policy == 1u); }
    }
    if (owner != UNLABELED) { atomicMin(&labels[index], owner); }
}
