@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> edges: array<u32>;
@group(0) @binding(2) var<storage, read_write> areas: array<atomic<i32>>;
@group(0) @binding(3) var<uniform> dims: vec4<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&edges) / 4u) { return; }
    let base = id.x * 4u;
    if (edges[base] != 1u) { return; }
    let slot = id.x;
    let pixel = slot / 4u;
    let x = i32(pixel % dims.x);
    let y = i32(pixel / dims.x);
    let direction = slot % 4u;
    let start = array<vec2<i32>, 4>(
        vec2<i32>(x, y), vec2<i32>(x + 1, y),
        vec2<i32>(x + 1, y + 1), vec2<i32>(x, y + 1)
    )[direction];
    let end = array<vec2<i32>, 4>(
        vec2<i32>(x + 1, y), vec2<i32>(x + 1, y + 1),
        vec2<i32>(x, y + 1), vec2<i32>(x, y)
    )[direction];
    let cross = start.x * end.y - end.x * start.y;
    atomicAdd(&areas[edges[base + 2u]], cross);
}
