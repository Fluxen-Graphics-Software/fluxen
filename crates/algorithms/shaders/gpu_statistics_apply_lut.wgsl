struct Lut {
    values: array<u32, 256>,
};

@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> lut: Lut;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(input_image);
    if (id.x >= dimensions.x || id.y >= dimensions.y) {
        return;
    }
    let pixel = textureLoad(input_image, vec2<i32>(id.xy), 0);
    let red_bin = min(u32(round(pixel.r * 255.0)), 255u);
    let green_bin = min(u32(round(pixel.g * 255.0)), 255u);
    let blue_bin = min(u32(round(pixel.b * 255.0)), 255u);
    let scale = 1.0 / max(f32(lut.values[255u]), 1.0);
    let output = vec4<f32>(
        f32(lut.values[red_bin]) * scale,
        f32(lut.values[green_bin]) * scale,
        f32(lut.values[blue_bin]) * scale,
        pixel.a,
    );
    textureStore(output_image, vec2<i32>(id.xy), output);
}
