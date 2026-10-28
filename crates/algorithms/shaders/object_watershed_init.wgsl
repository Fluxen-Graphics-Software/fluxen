@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage,read> markers: array<u32>;
@group(0) @binding(2) var<storage,read_write> output: array<u32>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(image); if (id.x>=size.x || id.y>=size.y) { return; }
    let index=id.y*size.x+id.x; let count=size.x*size.y;
    if (markers[count]!=0u) { output[index]=0u; return; }
    let is_foreground=textureLoad(image,vec2<i32>(id.xy),0).r>=0.5;
    if (!is_foreground) { output[index]=1u; }
    else if (markers[index]!=0u) { output[index]=markers[index]+1u; }
    else { output[index]=0u; }
}
