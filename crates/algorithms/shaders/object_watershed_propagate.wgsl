@group(0) @binding(0) var<storage,read> source: array<u32>;
@group(0) @binding(1) var<storage,read_write> output: array<u32>;
@group(0) @binding(2) var<storage,read> dims: array<u32>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w=dims[0]; let h=dims[1]; if (id.x>=w || id.y>=h) { return; }
    let index=id.y*w+id.x; let old=source[index];
    if (old!=0u) { output[index]=old; return; }
    var owner=0u; var conflict=false;
    let offsets=array<vec2<i32>,4>(vec2<i32>(-1,0),vec2<i32>(1,0),vec2<i32>(0,-1),vec2<i32>(0,1));
    for (var i=0u;i<4u;i++) {
        let p=vec2<i32>(id.xy)+offsets[i];
        if (p.x<0 || p.y<0 || p.x>=i32(w) || p.y>=i32(h)) { continue; }
        let neighbor=source[u32(p.y)*w+u32(p.x)];
        if (neighbor<=1u || neighbor==0xffffffffu) { continue; }
        if (owner!=0u && owner!=neighbor) { conflict=true; } else { owner=neighbor; }
    }
    output[index]=select(owner,0xffffffffu,conflict);
}
