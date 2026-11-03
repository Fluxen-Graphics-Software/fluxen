struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32, }
@group(0) @binding(0) var<storage,read> flags:array<u32>;@group(0) @binding(1) var<storage,read_write> status:array<u32>;@group(0) @binding(2) var<uniform> params:Params;
@compute @workgroup_size(1) fn main(){var v=0u;let pixels=params.width*params.height;let n=(pixels-1u)/256u+1u;for(var i=0u;i<n;i++){v=max(v,flags[i]);}status[0]=v;}
