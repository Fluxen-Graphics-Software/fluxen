struct Params {
    source_count: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
};

@group(0) @binding(0) var<storage, read_write> poses: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> selected: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(1, 1, 1)
fn main() {
    var best_index = 0xffffffffu;
    var best_score = 0.0;
    var best_hops = 0xffffffffu;
    for (var index = 0u; index < params.source_count; index++) {
        let pose = poses[index];
        let visited = (pose.y & 0x80000000u) != 0u;
        let hops = pose.y & 0x7fffffffu;
        let score = bitcast<f32>(pose.x);
        if (!visited && score > 0.0 &&
            (score > best_score ||
             (score == best_score && (hops < best_hops ||
              (hops == best_hops && index < best_index))))) {
            best_index = index;
            best_score = score;
            best_hops = hops;
        }
    }
    selected[0] = best_index;
    if (best_index != 0xffffffffu) {
        poses[best_index].y = poses[best_index].y | 0x80000000u;
    }
}
