@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read> dims: array<u32>;
@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = dims[0]; let height = dims[1];
    if (id.x >= width || id.y >= height) { return; }
    let index = id.y * width + id.x;
    var best = source[index];
    if (best != 0u) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                if (dims[2] == 4u && dx != 0 && dy != 0) { continue; }
                let x = i32(id.x) + dx; let y = i32(id.y) + dy;
                if (x >= 0 && y >= 0 && x < i32(width) && y < i32(height)) {
                    let label = source[u32(y) * width + u32(x)];
                    if (label != 0u) { best = min(best, label); }
                }
            }
        }
    }
    output[index] = best;
}
