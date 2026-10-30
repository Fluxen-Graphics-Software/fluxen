@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<storage, read> dims: array<u32>;

var<workgroup> labels_a: array<u32, 256>;
var<workgroup> labels_b: array<u32, 256>;
var<workgroup> changed: atomic<u32>;

@compute @workgroup_size(16,16,1)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let width = dims[0];
    let height = dims[1];
    let valid = id.x < width && id.y < height;
    let local_x = i32(local_id.x);
    let local_y = i32(local_id.y);
    let global_x = i32(id.x);
    let global_y = i32(id.y);
    var best = 0u;

    if (valid) {
        let index = id.y * width + id.x;
        best = source[index];
        if (best != 0u) {
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) { continue; }
                    if (dims[2] == 4u && dx != 0 && dy != 0) { continue; }
                    let neighbor_local_x = local_x + dx;
                    let neighbor_local_y = local_y + dy;
                    if (neighbor_local_x >= 0 && neighbor_local_x < 16 &&
                        neighbor_local_y >= 0 && neighbor_local_y < 16) {
                        continue;
                    }
                    let neighbor_x = global_x + dx;
                    let neighbor_y = global_y + dy;
                    if (neighbor_x >= 0 && neighbor_y >= 0 &&
                        neighbor_x < i32(width) && neighbor_y < i32(height)) {
                        let neighbor = source[u32(neighbor_y) * width + u32(neighbor_x)];
                        if (neighbor != 0u) { best = min(best, neighbor); }
                    }
                }
            }
        }
    }
    labels_a[local_index] = best;
    workgroupBarrier();

    var source_is_a = true;
    let local_round_limit = 30u;
    for (var round = 0u; round < local_round_limit; round++) {
        if (local_index == 0u) { atomicStore(&changed, 0u); }
        workgroupBarrier();

        var current = 0u;
        if (source_is_a) {
            current = labels_a[local_index];
        } else {
            current = labels_b[local_index];
        }
        var next = current;
        if (current != 0u) {
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) { continue; }
                    if (dims[2] == 4u && dx != 0 && dy != 0) { continue; }
                    let neighbor_x = i32(local_id.x) + dx;
                    let neighbor_y = i32(local_id.y) + dy;
                    if (neighbor_x >= 0 && neighbor_x < 16 &&
                        neighbor_y >= 0 && neighbor_y < 16) {
                        let neighbor_index = u32(neighbor_y) * 16u + u32(neighbor_x);
                        var neighbor = 0u;
                        if (source_is_a) {
                            neighbor = labels_a[neighbor_index];
                        } else {
                            neighbor = labels_b[neighbor_index];
                        }
                        if (neighbor != 0u) { next = min(next, neighbor); }
                    }
                }
            }
        }

        if (source_is_a) {
            labels_b[local_index] = next;
        } else {
            labels_a[local_index] = next;
        }
        if (next != current) { atomicOr(&changed, 1u); }
        workgroupBarrier();
        source_is_a = !source_is_a;
        if (atomicLoad(&changed) == 0u) { break; }
        workgroupBarrier();
    }

    if (valid) {
        let label = select(labels_b[local_index], labels_a[local_index], source_is_a);
        output[id.y * width + id.x] = label;
    }
}
