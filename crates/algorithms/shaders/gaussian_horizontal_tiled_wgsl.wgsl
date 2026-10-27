struct TileBlurParams {
    core_origin: vec2<u32>,
    core_extent: vec2<u32>,
    source_origin: vec2<u32>,
    source_extent: vec2<u32>,
    image_extent: vec2<u32>,
    radius: u32,
    border_policy: u32,
    weights: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> tile: TileBlurParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= tile.core_extent.x || id.y >= tile.core_extent.y) {
        return;
    }
    let destination = tile.core_origin + id.xy;
    let center = vec2<i32>(destination);
    let source_min = vec2<i32>(tile.source_origin);
    let source_max = source_min + vec2<i32>(tile.source_extent) - vec2<i32>(1);
    let image_min = vec2<i32>(0);
    let image_max = vec2<i32>(tile.image_extent) - vec2<i32>(1);
    var value = vec4<f32>(0.0);
    for (var i: i32 = -i32(tile.radius); i <= i32(tile.radius); i++) {
        var sample = center + vec2<i32>(i, 0);
        sample = clamp(sample, image_min, image_max);
        sample = clamp(sample, source_min, source_max);
        let weight_index = u32(i + i32(tile.radius));
        value += textureLoad(input_texture, sample, 0)
            * tile.weights[weight_index / 4u][weight_index % 4u];
    }
    textureStore(output_texture, vec2<i32>(destination), value);
}
