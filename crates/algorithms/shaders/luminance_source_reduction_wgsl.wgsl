@group(0) @binding(0) var confidence_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
// Header, followed by up to eight normalized source positions.
@group(0) @binding(2) var<uniform> parameters: array<vec4<f32>, 9>;

@compute @workgroup_size(8, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 8u || id.y != 0u) { return; }
    let source_count = min(u32(parameters[0].x), 8u);
    if (id.x >= source_count) {
        textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }

    let source = clamp(parameters[1u + id.x].xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let size = textureDimensions(confidence_texture);
    let coordinate = min(
        vec2<u32>(source * vec2<f32>(size)),
        size - vec2<u32>(1u),
    );
    let confidence = clamp(textureLoad(confidence_texture, vec2<i32>(coordinate), 0).r, 0.0, 1.0);
    let threshold = parameters[0].y;
    let upper = max(parameters[0].z, threshold + 0.00001);
    let visibility = smoothstep(threshold, upper, confidence);
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(visibility, confidence, 0.0, 1.0));
}
