@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: array<vec4<f32>, 33>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = vec2<i32>(id.xy);
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);
    let aspect = f32(size.x) / max(f32(size.y), 1.0);
    let source_point = parameters[0].xy;
    let delta = vec2<f32>((uv.x - source_point.x) * aspect, uv.y - source_point.y);
    let source = textureLoad(input_texture, pixel, 0);
    let amount = glow_amount(delta, parameters[1].z, parameters[2].w);
    let color = element_color(source.rgb, parameters[3], amount);
    let output_color = select(min(color, vec3<f32>(1.0)), color, parameters[0].w > 0.5);
    textureStore(output_texture, pixel, vec4<f32>(output_color, source.a));
}
