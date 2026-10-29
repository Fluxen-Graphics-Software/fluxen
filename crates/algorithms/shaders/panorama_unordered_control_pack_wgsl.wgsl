struct Params {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var control: texture_2d<f32>;
@group(0) @binding(1) var packed_control: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn byte_channel(value: u32, shift: u32) -> f32 {
    return f32((value >> shift) & 255u) / 255.0;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    let record = textureLoad(control, vec2<i32>(0, 0), 0);
    var dx = 0i;
    var dy = 0i;
    var confidence = 0.0;
    var outcome = 1u;
    let finite = all(record == record) && all(abs(record) <= vec4<f32>(3.402823e38));
    if (!finite || fract(record.x) != 0.0 || fract(record.y) != 0.0 ||
        abs(record.x) > f32(params.width / 2u) || abs(record.y) > f32(params.height / 2u)) {
        outcome = 5u;
    } else {
        dx = i32(round(record.x));
        dy = i32(round(record.y));
        let peak = record.z;
        let runner_up = record.w;
        confidence = (peak - runner_up) / max(abs(peak), 0.000001);
        if (peak <= 0.0001 || runner_up >= peak || confidence < 0.05) {
            outcome = 2u;
        }
    }

    let encoded_x = bitcast<u32>(dx);
    let encoded_y = bitcast<u32>(dy);
    textureStore(
        packed_control,
        vec2<i32>(0, 0),
        vec4<f32>(
            byte_channel(encoded_x, 24u),
            byte_channel(encoded_x, 16u),
            byte_channel(encoded_x, 8u),
            byte_channel(encoded_x, 0u),
        ),
    );
    textureStore(
        packed_control,
        vec2<i32>(1, 0),
        vec4<f32>(
            byte_channel(encoded_y, 24u),
            byte_channel(encoded_y, 16u),
            byte_channel(encoded_y, 8u),
            byte_channel(encoded_y, 0u),
        ),
    );
    textureStore(
        packed_control,
        vec2<i32>(2, 0),
        vec4<f32>(
            f32(outcome) / 255.0,
            clamp(confidence, 0.0, 1.0),
            0.0,
            1.0,
        ),
    );
}
