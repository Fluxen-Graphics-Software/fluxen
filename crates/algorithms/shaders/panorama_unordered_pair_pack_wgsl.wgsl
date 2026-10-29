struct Params {
    source_count: u32,
    left: u32,
    right: u32,
    _padding: u32,
};

@group(0) @binding(0) var pair_record: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pair_matrix: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(1, 1, 1)
fn main() {
    let record = textureLoad(pair_record, vec2<i32>(0, 0), 0);
    let dx = i32(round(record.x));
    let dy = i32(round(record.y));
    let score = record.z;
    let outcome = u32(round(record.w));
    let forward_index = params.left * params.source_count + params.right;
    let reverse_index = params.right * params.source_count + params.left;
    pair_matrix[forward_index] = vec4<u32>(
        bitcast<u32>(dx),
        bitcast<u32>(dy),
        bitcast<u32>(score),
        outcome,
    );
    pair_matrix[reverse_index] = vec4<u32>(
        bitcast<u32>(-dx),
        bitcast<u32>(-dy),
        bitcast<u32>(score),
        outcome,
    );
}
