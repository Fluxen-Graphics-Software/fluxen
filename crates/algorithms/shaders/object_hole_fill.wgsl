@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(2) var<storage,read> labels: array<u32>;
@group(0) @binding(3) var<storage,read_write> flags: array<atomic<u32>>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(image); if (id.x>=size.x || id.y>=size.y) { return; }
    let count=size.x*size.y; let label=labels[id.y*size.x+id.x]; var selected=false;
    if (labels[count]==0u) { if (label==0u) { selected=true; } else { selected=atomicLoad(&flags[label-1u])==0u; } }
    let value=select(0.0,1.0,selected); textureStore(output,vec2<i32>(id.xy),vec4<f32>(value,value,value,1.0));
}
