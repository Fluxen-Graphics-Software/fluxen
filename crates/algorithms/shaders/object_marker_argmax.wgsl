@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage,read> labels: array<u32>;
@group(0) @binding(2) var<storage,read_write> stats: array<atomic<u32>>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(image); if (id.x>=size.x || id.y>=size.y) { return; }
    let count=size.x*size.y; if (labels[count]!=0u) { return; }
    let index=id.y*size.x+id.x; let label=labels[index];
    if (label!=0u) {
        let base=(label-1u)*3u; let value=max(0.0,textureLoad(image,vec2<i32>(id.xy),0).r);
        if (atomicLoad(&stats[base+1u])==0u && bitcast<u32>(value)==atomicLoad(&stats[base])) { atomicMin(&stats[base+2u],index); }
    }
}
