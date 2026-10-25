struct Parameters {
    width: u32,
    height: u32,
    axis: u32,
    _padding: u32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }

    let coordinate = select(id.x, id.y, parameters.axis == 1u);
    let length = select(parameters.width, parameters.height, parameters.axis == 1u);
    var value = coordinate;
    var remaining = length;
    var reversed = 0u;
    loop {
        if (remaining <= 1u) {
            break;
        }
        reversed = (reversed << 1u) | (value & 1u);
        value = value >> 1u;
        remaining = remaining >> 1u;
    }

    var source = id;
    if (parameters.axis == 0u) {
        source.x = reversed;
    } else {
        source.y = reversed;
    }
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(source.xy), 0));
}
