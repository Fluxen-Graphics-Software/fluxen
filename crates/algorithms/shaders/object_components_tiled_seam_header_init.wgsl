struct Params { width:u32,height:u32,tile_columns:u32,tile_rows:u32,max_pairs:u32, }
@group(0) @binding(0) var<storage,read_write> pairs:array<atomic<u32>>;
@group(0) @binding(1) var<uniform> params:Params;
@compute @workgroup_size(1) fn main(){atomicStore(&pairs[0],0u);atomicStore(&pairs[1],0u);}
