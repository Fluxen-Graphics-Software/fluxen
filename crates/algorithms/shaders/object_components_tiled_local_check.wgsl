struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32, }
@group(0) @binding(0) var mask:texture_2d<f32>;
@group(0) @binding(1) var<storage,read> labels:array<u32>;
@group(0) @binding(2) var<storage,read_write> flags:array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 if(lane==0u){atomicStore(&flags[group.y*params.tile_columns+group.x],0u);} workgroupBarrier(); if(id.x>=params.width||id.y>=params.height){return;} let idx=id.y*params.width+id.x; let label=labels[idx];
 let fg=textureLoad(mask,vec2<i32>(id.xy),0).r>=0.5;
 if(fg!=(label!=0u)){atomicMax(&flags[group.y*params.tile_columns+group.x],2u);return;}
 var stable=true; for(var dy=-1;dy<=1;dy++){for(var dx=-1;dx<=1;dx++){let x=i32(id.x)+dx;let y=i32(id.y)+dy;
 if((dx!=0||dy!=0)&&x>=i32(group.x*16u)&&x<i32(min((group.x+1u)*16u,params.width))&&y>=i32(group.y*16u)&&y<i32(min((group.y+1u)*16u,params.height))&&x>=0&&y>=0){let n=labels[u32(y)*params.width+u32(x)]; if(n!=0u&&label!=0u&&n<label){stable=false;}}}}
 if(!stable){atomicMax(&flags[group.y*params.tile_columns+group.x],1u);}
}
