struct Params { edge: u32, source_width: u32, source_height: u32, canvas_width: u32, canvas_height: u32 };
@group(0) @binding(0) var control: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> layout_data: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(1)
fn main() {
    if (layout_data[0] != 0u) { return; }
    let record = textureLoad(control, vec2<i32>(0, 0), 0);
    if (record.x != record.x || record.y != record.y || record.z != record.z || record.w != record.w ||
        abs(record.x) > 3.402823e38 || abs(record.y) > 3.402823e38 ||
        abs(record.z) > 3.402823e38 || abs(record.w) > 3.402823e38 ||
        fract(record.x) != 0.0 || fract(record.y) != 0.0 ||
        abs(record.x) > f32(params.source_width / 2u) || abs(record.y) > f32(params.source_height / 2u)) {
        layout_data[0] = 3u;
        layout_data[1] = params.edge;
        return;
    }
    let dx = i32(round(record.x));
    let dy = i32(round(record.y));
    let peak = record.z;
    let runner = record.w;
    let confidence = (peak - runner) / max(abs(peak), 0.000001);
    if (peak <= 0.0001 || runner >= peak || confidence < 0.05) {
        layout_data[0] = 1u;
        layout_data[1] = params.edge;
        return;
    }
    if (f32(params.source_width - u32(abs(dx))) * f32(params.source_height - u32(abs(dy))) * 100.0 < f32(params.source_width) * f32(params.source_height) * 30.0) {
        layout_data[0] = 2u;
        layout_data[1] = params.edge;
        return;
    }
    let previous = 4u + params.edge * 2u;
    let x = bitcast<i32>(layout_data[previous]) - dx;
    let y = bitcast<i32>(layout_data[previous + 1u]) - dy;
    let source = params.edge + 1u;
    let end_x = x + i32(params.source_width);
    let end_y = y + i32(params.source_height);
    if (x < 0 || y < 0 || x > i32(params.canvas_width) - i32(params.source_width) || y > i32(params.canvas_height) - i32(params.source_height)) {
        layout_data[0] = 4u;
        layout_data[1] = source;
        return;
    }
    let placement_index = 4u + source * 2u;
    layout_data[placement_index] = bitcast<u32>(x);
    layout_data[placement_index + 1u] = bitcast<u32>(y);
}
