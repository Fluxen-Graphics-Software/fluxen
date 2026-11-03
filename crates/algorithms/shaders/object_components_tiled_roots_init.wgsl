struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32,root_groups_x:u32, }
@group(0) @binding(0) var<storage,read_write> a:array<u32>;
@group(0) @binding(1) var<storage,read_write> b:array<u32>;
@group(0) @binding(2) var<uniform> params:Params;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>){let n=params.width*params.height;let i=(group.y*params.root_groups_x+group.x)*256u+lane.x;if(i<n){a[i]=i+1u;b[i]=i+1u;}}
