struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32, }
@group(0) @binding(0) var<storage,read> local:array<u32>;
@group(0) @binding(1) var<storage,read> roots:array<u32>;
@group(0) @binding(2) var<storage,read> local_status:array<u32>;
@group(0) @binding(3) var<storage,read> merge_status:array<u32>;
@group(0) @binding(4) var<storage,read_write> output:array<u32>;
@group(0) @binding(5) var<uniform> params:Params;
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>){let n=params.width*params.height;if(id.x<params.width&&id.y<params.height){let i=id.y*params.width+id.x;let l=local[i];if(l==0u){output[i]=0u;}else{output[i]=roots[l-1u];}}if(id.x==0u&&id.y==0u){output[n]=max(local_status[0],merge_status[0]);}}
