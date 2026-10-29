struct Params {
    source_width: u32,
    source_height: u32,
    destination_width: u32,
    destination_height: u32,
    input_is_score_surface: u32,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn earlier(candidate_x: u32, candidate_y: u32, best_x: u32, best_y: u32) -> bool {
    return candidate_y < best_y || (candidate_y == best_y && candidate_x < best_x);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.destination_width || id.y >= params.destination_height) {
        return;
    }

    var best_score = -3.402823e38;
    var best_x = 0u;
    var best_y = 0u;
    for (var offset_y = 0u; offset_y < 2u; offset_y++) {
        for (var offset_x = 0u; offset_x < 2u; offset_x++) {
            let source_x = min(id.x * 2u + offset_x, params.source_width - 1u);
            let source_y = min(id.y * 2u + offset_y, params.source_height - 1u);
            let value = textureLoad(input_texture, vec2<i32>(i32(source_x), i32(source_y)), 0);
            var score = value.r;
            var candidate_x = source_x;
            var candidate_y = source_y;
            if (params.input_is_score_surface == 0u) {
                candidate_x = u32(max(0.0, value.g));
                candidate_y = u32(max(0.0, value.b));
            }
            if (score > best_score || (score == best_score && earlier(candidate_x, candidate_y, best_x, best_y))) {
                best_score = score;
                best_x = candidate_x;
                best_y = candidate_y;
            }
        }
    }
    textureStore(
        output_texture,
        vec2<i32>(id.xy),
        vec4<f32>(best_score, f32(best_x), f32(best_y), 0.0),
    );
}
