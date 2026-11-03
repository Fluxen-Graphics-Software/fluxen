@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<storage, read> dimensions: array<u32>;

var<workgroup> generation_a: array<u32, 400>;
var<workgroup> generation_b: array<u32, 400>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let width = dimensions[0];
    let height = dimensions[1];
    let tile_width = 20u;
    let tile_cells = tile_width * tile_width;
    let base_x = i32(workgroup_id.x * 16u) - 2;
    let base_y = i32(workgroup_id.y * 16u) - 2;

    for (var index = local_index; index < tile_cells; index += 256u) {
        let tile_x = i32(index % tile_width);
        let tile_y = i32(index / tile_width);
        let image_x = base_x + tile_x;
        let image_y = base_y + tile_y;
        if image_x < 0 || image_y < 0 || image_x >= i32(width) || image_y >= i32(height) {
            generation_a[index] = 1u;
        } else {
            generation_a[index] = source[u32(image_y) * width + u32(image_x)];
        }
    }
    workgroupBarrier();

    for (var index = local_index; index < tile_cells; index += 256u) {
        let tile_x = i32(index % tile_width);
        let tile_y = i32(index / tile_width);
        if tile_x >= 1 && tile_x < 19 && tile_y >= 1 && tile_y < 19 {
            let image_x = base_x + tile_x;
            let image_y = base_y + tile_y;
            if image_x < 0 || image_y < 0 || image_x >= i32(width) || image_y >= i32(height) {
                generation_b[index] = 1u;
            } else {
                let old = generation_a[index];
                if old != 0u {
                    generation_b[index] = old;
                } else {
                    var owner = 0u;
                    var conflict = false;
                    let neighbors = array<u32, 4>(
                        index - 1u,
                        index + 1u,
                        index - tile_width,
                        index + tile_width,
                    );
                    for (var neighbor_index = 0u; neighbor_index < 4u; neighbor_index += 1u) {
                        let label = generation_a[neighbors[neighbor_index]];
                        if label <= 1u || label == 0xffffffffu {
                            continue;
                        }
                        if owner != 0u && owner != label {
                            conflict = true;
                        } else {
                            owner = label;
                        }
                    }
                    generation_b[index] = select(owner, 0xffffffffu, conflict);
                }
            }
        }
    }
    workgroupBarrier();

    for (var index = local_index; index < tile_cells; index += 256u) {
        let tile_x = i32(index % tile_width);
        let tile_y = i32(index / tile_width);
        if tile_x >= 2 && tile_x < 18 && tile_y >= 2 && tile_y < 18 {
            let image_x = base_x + tile_x;
            let image_y = base_y + tile_y;
            if image_x >= 0 && image_y >= 0 && image_x < i32(width) && image_y < i32(height) {
                let old = generation_b[index];
                if old != 0u {
                    generation_a[index] = old;
                } else {
                    var owner = 0u;
                    var conflict = false;
                    let neighbors = array<u32, 4>(
                        index - 1u,
                        index + 1u,
                        index - tile_width,
                        index + tile_width,
                    );
                    for (var neighbor_index = 0u; neighbor_index < 4u; neighbor_index += 1u) {
                        let label = generation_b[neighbors[neighbor_index]];
                        if label <= 1u || label == 0xffffffffu {
                            continue;
                        }
                        if owner != 0u && owner != label {
                            conflict = true;
                        } else {
                            owner = label;
                        }
                    }
                    generation_a[index] = select(owner, 0xffffffffu, conflict);
                }
            }
        }
    }
    workgroupBarrier();

    for (var index = local_index; index < tile_cells; index += 256u) {
        let tile_x = i32(index % tile_width);
        let tile_y = i32(index / tile_width);
        if tile_x >= 2 && tile_x < 18 && tile_y >= 2 && tile_y < 18 {
            let image_x = base_x + tile_x;
            let image_y = base_y + tile_y;
            if image_x >= 0 && image_y >= 0 && image_x < i32(width) && image_y < i32(height) {
                destination[u32(image_y) * width + u32(image_x)] = generation_a[index];
            }
        }
    }
}
