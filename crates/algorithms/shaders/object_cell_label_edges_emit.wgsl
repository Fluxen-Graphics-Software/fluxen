@group(0) @binding(0) var mask: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> successors: array<u32>;
@group(0) @binding(3) var<storage, read_write> cycles: array<u32>;
@group(0) @binding(4) var<uniform> params: vec4<u32>;

const INACTIVE: u32 = 0xffffffffu;

fn foreground(x: i32, y: i32, size: vec2<u32>) -> bool {
    if (x < 0 || y < 0 || x >= i32(size.x) || y >= i32(size.y)) { return false; }
    return textureLoad(mask, vec2<i32>(x, y), 0).r >= 0.5;
}

fn object_label(value: u32) -> bool { return value > 1u && value != 0xffffffffu; }

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(mask);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = id.y * size.x + id.x;
    let center_label = labels[pixel];
    let center = object_label(center_label);
    for (var direction = 0u; direction < 4u; direction++) {
        let delta = array<vec2<i32>, 4>(
            vec2<i32>(0, -1), vec2<i32>(1, 0),
            vec2<i32>(0, 1), vec2<i32>(-1, 0)
        )[direction];
        let nx = i32(id.x) + delta.x;
        let ny = i32(id.y) + delta.y;
        let neighbor = foreground(nx, ny, size);
        var neighbor_label = 1u;
        if (neighbor) { neighbor_label = labels[u32(ny) * size.x + u32(nx)]; }
        let is_edge = center && neighbor_label != center_label;
        let slot = pixel * 4u + direction;
        successors[slot] = select(INACTIVE, slot, is_edge);
        cycles[slot] = slot;
    }
}
