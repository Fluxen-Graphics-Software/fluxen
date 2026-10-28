@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(16,16,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source);
    if (id.x >= size.x || id.y >= size.y) { return; }
    var best = bitcast<f32>(0x7f800000u);
    for (var y = 0u; y < size.y; y++) {
        let dy = f32(i32(y) - i32(id.y));
        let row = textureLoad(source, vec2<i32>(i32(id.x),i32(y)),0).r;
        best = min(best, row + dy * dy);
    }
    let foreground = textureLoad(source, vec2<i32>(id.xy), 0).a;
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(sqrt(best),0.0,0.0,foreground));
}
