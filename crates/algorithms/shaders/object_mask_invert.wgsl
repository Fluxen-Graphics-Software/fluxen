@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm,write>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(image); if (id.x>=size.x || id.y>=size.y) { return; }
    let value=select(1.0,0.0,textureLoad(image,vec2<i32>(id.xy),0).r>=0.5);
    textureStore(output,vec2<i32>(id.xy),vec4<f32>(value,value,value,1.0));
}
