struct Parameters {
    width: u32,
    height: u32,
    stage_size: u32,
    axis: u32,
    inverse: u32,
    scale: f32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;

const PI: f32 = 3.14159265358979323846;

fn complex_multiply(left: vec2<f32>, right: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        left.x * right.x - left.y * right.y,
        left.x * right.y + left.y * right.x,
    );
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }

    let coordinate = select(id.x, id.y, parameters.axis == 1u);
    let length = select(parameters.width, parameters.height, parameters.axis == 1u);
    let half = parameters.stage_size / 2u;
    let group_start = (coordinate / parameters.stage_size) * parameters.stage_size;
    let offset = coordinate % parameters.stage_size;
    let pair_offset = offset % half;
    let pair_coordinate = group_start + pair_offset;
    let partner_coordinate = pair_coordinate + half;
    let angle = select(-1.0, 1.0, parameters.inverse == 1u)
        * 2.0 * PI * f32(pair_offset) / f32(parameters.stage_size);
    let twiddle = vec2<f32>(cos(angle), sin(angle));

    var first = id;
    var second = id;
    if (parameters.axis == 0u) {
        first.x = pair_coordinate;
        second.x = partner_coordinate;
    } else {
        first.y = pair_coordinate;
        second.y = partner_coordinate;
    }

    let left = textureLoad(input_texture, vec2<i32>(first.xy), 0).xy;
    let right = textureLoad(input_texture, vec2<i32>(second.xy), 0).xy;
    let product = complex_multiply(right, twiddle);
    let result = select(left + product, left - product, offset >= half) * parameters.scale;
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(result, 0.0, 1.0));
}
