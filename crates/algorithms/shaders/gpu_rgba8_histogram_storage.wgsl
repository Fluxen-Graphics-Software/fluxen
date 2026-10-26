@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&pixels)) { return; }
    let pixel = pixels[id.x];
    let red = pixel & 255u;
    let green = (pixel >> 8u) & 255u;
    let blue = (pixel >> 16u) & 255u;
    let brightness = (299u * red + 587u * green + 114u * blue) / 1000u;
    atomicAdd(&bins[brightness], 1u);
}
