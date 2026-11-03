@group(0) @binding(0) var labels: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;

fn decode_label(pixel: vec2<i32>) -> u32 {
    let bytes = vec4<u32>(round(textureLoad(labels, pixel, 0) * 255.0));
    return bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let core_size = params.xy;
    if (id.x >= core_size.x || id.y >= core_size.y) { return; }
    let tile_pixel = vec2<i32>(id.xy) + vec2<i32>(1, 1);
    let source_label = decode_label(tile_pixel);
    let local_pixel = id.y * core_size.x + id.x;
    let deltas = array<vec2<i32>, 4>(
        vec2<i32>(0, -1), vec2<i32>(1, 0),
        vec2<i32>(0, 1), vec2<i32>(-1, 0)
    );
    var edge_mask = 0u;
    let label = select(source_label, 0u, source_label <= 1u || source_label == 0xffffffffu);
    if (label != 0u) {
        for (var direction = 0u; direction < 4u; direction++) {
            let neighbor = decode_label(tile_pixel + deltas[direction]);
            if (neighbor != label) { edge_mask |= 1u << direction; }
        }
    }
    let base = local_pixel * 2u;
    output[base] = edge_mask;
    output[base + 1u] = label;
}
