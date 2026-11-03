@group(0) @binding(0) var foreground: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> markers: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

var<workgroup> labels_a: array<u32, 256>;
var<workgroup> labels_b: array<u32, 256>;
var<workgroup> changed: atomic<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let dimensions = textureDimensions(foreground);
    let width = dimensions.x;
    let height = dimensions.y;
    let pixel_count = width * height;
    let valid = id.x < width && id.y < height;
    var initial = 1u;
    if (valid) {
        let index = id.y * width + id.x;
        if (markers[pixel_count] != 0u) {
            initial = 0u;
        } else if (textureLoad(foreground, vec2<i32>(id.xy), 0).r >= 0.5) {
            initial = select(0u, markers[index] + 1u, markers[index] != 0u);
        }
    }
    labels_a[local_index] = initial;
    workgroupBarrier();

    var source_is_a = true;
    for (var round = 0u; round < 255u; round++) {
        if (local_index == 0u) {
            atomicStore(&changed, 0u);
        }
        workgroupBarrier();

        var current = 0u;
        if (source_is_a) {
            current = labels_a[local_index];
        } else {
            current = labels_b[local_index];
        }
        var next = current;
        if (current == 0u) {
            var owner = 0u;
            var conflict = false;
            let x = i32(local_id.x);
            let y = i32(local_id.y);
            let neighbors = array<vec2<i32>, 4>(
                vec2<i32>(x - 1, y),
                vec2<i32>(x + 1, y),
                vec2<i32>(x, y - 1),
                vec2<i32>(x, y + 1),
            );
            for (var neighbor_index = 0u; neighbor_index < 4u; neighbor_index++) {
                let neighbor_position = neighbors[neighbor_index];
                if (neighbor_position.x < 0 || neighbor_position.x >= 16 ||
                    neighbor_position.y < 0 || neighbor_position.y >= 16) {
                    continue;
                }
                let neighbor_index_in_tile = u32(neighbor_position.y) * 16u +
                    u32(neighbor_position.x);
                var neighbor = 0u;
                if (source_is_a) {
                    neighbor = labels_a[neighbor_index_in_tile];
                } else {
                    neighbor = labels_b[neighbor_index_in_tile];
                }
                if (neighbor <= 1u || neighbor == 0xffffffffu) {
                    continue;
                }
                if (owner != 0u && owner != neighbor) {
                    conflict = true;
                } else {
                    owner = neighbor;
                }
            }
            next = select(owner, 0xffffffffu, conflict);
        }

        if (source_is_a) {
            labels_b[local_index] = next;
        } else {
            labels_a[local_index] = next;
        }
        if (next != current) {
            atomicOr(&changed, 1u);
        }
        workgroupBarrier();
        source_is_a = !source_is_a;
        if (atomicLoad(&changed) == 0u) {
            break;
        }
        workgroupBarrier();
    }

    var final_label = 0u;
    if (source_is_a) {
        final_label = labels_a[local_index];
    } else {
        final_label = labels_b[local_index];
    }
    if (final_label > 1u && final_label != 0xffffffffu) {
        let x = i32(local_id.x);
        let y = i32(local_id.y);
        let neighbors = array<vec2<i32>, 4>(
            vec2<i32>(x - 1, y),
            vec2<i32>(x + 1, y),
            vec2<i32>(x, y - 1),
            vec2<i32>(x, y + 1),
        );
        for (var neighbor_index = 0u; neighbor_index < 4u; neighbor_index++) {
            let neighbor_position = neighbors[neighbor_index];
            if (neighbor_position.x < 0 || neighbor_position.x >= 16 ||
                neighbor_position.y < 0 || neighbor_position.y >= 16) {
                continue;
            }
            let neighbor_index_in_tile = u32(neighbor_position.y) * 16u +
                u32(neighbor_position.x);
            var neighbor = 0u;
            if (source_is_a) {
                neighbor = labels_a[neighbor_index_in_tile];
            } else {
                neighbor = labels_b[neighbor_index_in_tile];
            }
            if (neighbor > 1u && neighbor != 0xffffffffu && neighbor < final_label) {
                final_label = 0xffffffffu;
            }
        }
    }
    if (source_is_a) {
        labels_b[local_index] = final_label;
    } else {
        labels_a[local_index] = final_label;
    }
    workgroupBarrier();

    if (valid) {
        let index = id.y * width + id.x;
        var label = 0u;
        if (source_is_a) {
            label = labels_b[local_index];
        } else {
            label = labels_a[local_index];
        }
        output[index] = label;
    }
    if (workgroup_id.x == 0u && workgroup_id.y == 0u && local_index == 0u) {
        output[pixel_count] = markers[pixel_count];
    }
}
