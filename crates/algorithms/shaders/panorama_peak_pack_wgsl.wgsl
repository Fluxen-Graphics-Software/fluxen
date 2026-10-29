struct Params {
    width: u32,
    height: u32,
    _padding: vec2<u32>,
};

@group(0) @binding(0) var peak_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var runner_up_texture: texture_2d<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let peak = textureLoad(peak_texture, vec2<i32>(0), 0);
    let runner_record = textureLoad(runner_up_texture, vec2<i32>(0), 0);
    let x = u32(peak.g);
    let y = u32(peak.b);
    let dx = select(i32(x) - i32(params.width), i32(x), x <= params.width / 2u);
    let dy = select(i32(y) - i32(params.height), i32(y), y <= params.height / 2u);
    let runner_up = select(runner_record.r, peak.r, runner_record.r < -1e20);
    textureStore(
        output_texture,
        vec2<i32>(id.xy),
        vec4<f32>(f32(dx), f32(dy), peak.r, runner_up),
    );
}
