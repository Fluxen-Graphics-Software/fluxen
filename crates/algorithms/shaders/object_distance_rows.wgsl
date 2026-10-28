@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source);
    if (id.x >= size.x || id.y >= size.y) { return; }
    var best = bitcast<f32>(0x7f800000u);
    for (var x = 0u; x < size.x; x++) {
        if (textureLoad(source, vec2<i32>(i32(x),i32(id.y)), 0).r < 0.5) {
            let dx = f32(i32(x) - i32(id.x));
            best = min(best, dx * dx);
        }
    }
    let foreground = select(0.0, 1.0, textureLoad(source, vec2<i32>(id.xy), 0).r >= 0.5);
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(best,0.0,0.0,foreground));
}
