struct Params {
    core_width: u32,
    core_height: u32,
}

@group(0) @binding(0) var packed_labels: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn label_at(coordinate: vec2<i32>) -> u32 {
    let bytes = vec4<u32>(round(textureLoad(packed_labels, coordinate, 0) * 255.0));
    return bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let input_size = textureDimensions(packed_labels);
    if (input_size.x != params.core_width + 2u ||
        input_size.y != params.core_height + 2u) {
        return;
    }
    if (id.x >= params.core_width || id.y >= params.core_height) {
        return;
    }

    let center = vec2<i32>(id.xy) + vec2<i32>(1, 1);
    let old = label_at(center);
    let output_index = id.y * params.core_width + id.x;
    if (old != 0u) {
        output[output_index] = old;
        return;
    }

    var owner = 0u;
    var conflict = false;
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, -1),
        vec2<i32>(0, 1),
    );
    for (var index = 0u; index < 4u; index += 1u) {
        let neighbor = label_at(center + offsets[index]);
        if (neighbor <= 1u || neighbor == 0xffffffffu) {
            continue;
        }
        if (owner != 0u && owner != neighbor) {
            conflict = true;
        } else {
            owner = neighbor;
        }
    }
    output[output_index] = select(owner, 0xffffffffu, conflict);
}
