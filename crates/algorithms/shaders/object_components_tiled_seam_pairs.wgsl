struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32, }
@group(0) @binding(0) var<storage,read> labels:array<u32>;
@group(0) @binding(1) var<storage,read_write> pairs:array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params:Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id:vec3<u32>){if(id.x>=params.width||id.y>=params.height){return;}let i=id.y*params.width+id.x;let a=labels[i];if(a==0u){return;}
 let dxs=array<i32,4>(1,0,-1,1);let dys=array<i32,4>(0,1,1,1);
 for(var d=0u;d<4u;d++){let x=i32(id.x)+dxs[d];let y=i32(id.y)+dys[d];if(x<0||y<0||x>=i32(params.width)||y>=i32(params.height)){continue;}
 if(id.x/16u==u32(x)/16u&&id.y/16u==u32(y)/16u){continue;}let b=labels[u32(y)*params.width+u32(x)];if(b==0u){continue;}
 let n=atomicAdd(&pairs[0],1u);if(n<params.max_pairs){atomicStore(&pairs[2u+n*2u],min(a,b));atomicStore(&pairs[3u+n*2u],max(a,b));}else{atomicStore(&pairs[1],1u);}}
}
