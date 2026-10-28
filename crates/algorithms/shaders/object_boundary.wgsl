@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm,write>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size=textureDimensions(source); if (id.x>=size.x || id.y>=size.y) { return; }
    let point=vec2<i32>(id.xy); var edge=false;
    if (textureLoad(source,point,0).r>=0.5) {
        for (var dy=-1;dy<=1;dy++) { for (var dx=-1;dx<=1;dx++) {
            let p=point+vec2<i32>(dx,dy);
            if (p.x<0 || p.y<0 || p.x>=i32(size.x) || p.y>=i32(size.y)) { edge=true; }
            else if (textureLoad(source,p,0).r<0.5) { edge=true; }
        } }
    }
    let value=select(0.0,1.0,edge); textureStore(output,point,vec4<f32>(value,value,value,1.0));
}
