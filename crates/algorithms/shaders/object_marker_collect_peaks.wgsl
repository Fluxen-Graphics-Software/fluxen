@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage,read> labels: array<u32>;
@group(0) @binding(2) var<storage,read_write> stats: array<atomic<u32>>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(image); if (id.x>=size.x || id.y>=size.y) { return; }
    let count=size.x*size.y; if (labels[count]!=0u) { return; }
    let label=labels[id.y*size.x+id.x];
    if (label!=0u && textureLoad(image,vec2<i32>(id.xy),0).r>=0.5) { atomicStore(&stats[(label-1u)*3u+1u],1u); }
}
