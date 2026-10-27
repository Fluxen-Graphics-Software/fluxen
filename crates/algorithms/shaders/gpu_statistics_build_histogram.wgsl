struct Histogram {
    bins: array<atomic<u32>>,
};

@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> partials: Histogram;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let dimensions = textureDimensions(input_image);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }
    let pixel = textureLoad(input_image, vec2<i32>(id.xy), 0);
    let brightness = clamp(dot(pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let bin = min(u32(floor(brightness * 256.0)), 255u);
    let groups_x = (dimensions.x + 15u) / 16u;
    let partial_offset = (group.y * groups_x + group.x) * 256u;
    atomicAdd(&partials.bins[partial_offset + bin], 1u);
}
