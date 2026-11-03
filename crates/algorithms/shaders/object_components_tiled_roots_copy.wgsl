struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32,dispatch_groups_x:u32, }
@group(0) @binding(0) var<storage,read> src:array<u32>;@group(0) @binding(1) var<storage,read_write> dst:array<u32>;@group(0) @binding(2) var<uniform> params:Params;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3<u32>){let i=id.y*params.dispatch_groups_x*256u+id.x;let n=params.width*params.height;if(i<n){dst[i]=src[i];}}
