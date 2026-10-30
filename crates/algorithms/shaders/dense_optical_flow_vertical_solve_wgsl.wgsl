struct Parameters {
    width: u32,
    height: u32,
    window_radius: u32,
    _padding: u32,
};

@group(0) @binding(0) var primary_map: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> parameters: Parameters;
@group(0) @binding(3) var secondary_map: texture_2d<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }
    if (id.x < parameters.window_radius + 1u
        || id.y < parameters.window_radius + 1u
        || id.x + parameters.window_radius + 1u >= parameters.width
        || id.y + parameters.window_radius + 1u >= parameters.height) {
        textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let radius = i32(parameters.window_radius);
    let center = vec2<i32>(id.xy);
    var xx = 0.0;
    var xy = 0.0;
    var yy = 0.0;
    var xt = 0.0;
    var yt = 0.0;
    var gradient_energy = 0.0;
    for (var offset_y = -radius; offset_y <= radius; offset_y++) {
        let coordinate = center + vec2<i32>(0, offset_y);
        let primary = textureLoad(primary_map, coordinate, 0);
        let secondary = textureLoad(secondary_map, coordinate, 0);
        xx += primary.r;
        xy += primary.g;
        yy += primary.b;
        xt += primary.a;
        yt += secondary.r;
        gradient_energy += secondary.g;
    }

    let determinant = xx * yy - xy * xy;
    if (determinant <= 0.000001) {
        textureStore(output_texture, center, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let dx = (xy * yt - yy * xt) / determinant;
    let dy = (xy * xt - xx * yt) / determinant;
    let confidence = clamp(determinant / (gradient_energy * gradient_energy + 0.000001), 0.0, 1.0);
    textureStore(output_texture, center, vec4<f32>(dx, dy, confidence, 1.0));
}
