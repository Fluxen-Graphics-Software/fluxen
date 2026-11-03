struct Params { width: u32, height: u32, tile_columns: u32, tile_rows: u32, max_pairs: u32, }
@group(0) @binding(0) var<storage, read_write> labels: array<u32>;
@group(0) @binding(1) var<storage, read_write> flags: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> a: array<u32,256>;
var<workgroup> b: array<u32,256>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
 let x = group.x * 16u + lid.x; let y = group.y * 16u + lid.y;
 let valid = x < params.width && y < params.height;
 let index = y * params.width + x;
 var initial = 0u;
 if (valid) { initial = labels[index]; }
 a[lane] = initial;
 workgroupBarrier();
 for (var step=0u; step<30u; step++) {
  var v = select(a[lane], b[lane], (step & 1u) == 1u);
  let px = i32(lid.x); let py = i32(lid.y);
  for (var dy=-1; dy<=1; dy++) { for (var dx=-1; dx<=1; dx++) {
   let nx=px+dx; let ny=py+dy;
   if ((dx != 0 || dy != 0) && nx>=0 && nx<16 && ny>=0 && ny<16) {
    let ni=u32(ny)*16u+u32(nx); let n=select(a[ni],b[ni],(step&1u)==1u); if (n != 0u && v != 0u) { v=min(v,n); }
   }
  }}
  if ((step & 1u)==0u) { b[lane]=v; } else { a[lane]=v; }
  workgroupBarrier();
 }
 if (valid) { labels[index] = a[lane]; }
}
