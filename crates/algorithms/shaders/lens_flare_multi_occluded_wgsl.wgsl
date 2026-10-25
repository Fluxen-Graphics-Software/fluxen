@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
// Header, eight source records, then eight four-vec4 element records.
@group(0) @binding(2) var<uniform> parameters: array<vec4<f32>, 41>;
@group(0) @binding(3) var occlusion_texture: texture_2d<f32>;

fn rotate(point: vec2<f32>, angle: f32) -> vec2<f32> {
    let direction = vec2<f32>(cos(angle), sin(angle));
    return vec2<f32>(dot(point, direction), dot(point, vec2<f32>(-direction.y, direction.x)));
}

fn element_color(color: vec3<f32>, tint: vec4<f32>, amount: f32) -> vec3<f32> {
    return color + tint.rgb * amount * tint.a;
}

fn render_element(
    color: vec3<f32>,
    uv: vec2<f32>,
    aspect: f32,
    source_point: vec2<f32>,
    metadata: vec4<f32>,
    values: vec4<f32>,
    tint: vec4<f32>,
    visibility: f32,
) -> vec3<f32> {
    let axis = source_point - vec2<f32>(0.5);
    var center = source_point;
    if (metadata.x == 4.0) { center = vec2<f32>(0.5) + axis * metadata.y; }
    let delta = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y);
    let local = rotate(delta, metadata.w);
    let radius = length(delta);
    var amount = 0.0;
    if (metadata.x == 0.0) {
        let safe_radius = max(metadata.z, 0.00001);
        amount = exp(-dot(delta, delta) / (safe_radius * safe_radius)) * values.w;
    } else if (metadata.x == 1.0) {
        let distance = min(abs(radius - values.x) / max(values.y - values.x, 0.00001), 1.0);
        amount = pow(1.0 - distance, 2.0) * values.z;
    } else if (metadata.x == 2.0) {
        let distance = min(abs(radius - values.x) / max(values.y, 0.00001), 1.0);
        amount = pow(1.0 - distance, 2.0) * values.z;
    } else if (metadata.x == 3.0) {
        let along = min(abs(local.x) / max(values.x, 0.00001), 1.0);
        let across = min(abs(local.y) / max(values.y, 0.00001), 1.0);
        amount = pow(1.0 - along, 2.0) * pow(1.0 - across, 2.0) * values.w;
    } else if (metadata.x == 4.0) {
        let safe_radius = max(metadata.z, 0.00001);
        amount = exp(-dot(delta, delta) / (safe_radius * safe_radius)) * values.w;
    } else if (metadata.x == 5.0) {
        let blades = max(values.z, 3.0);
        let blade_radius = (abs(cos(atan2(delta.y, delta.x) * blades / 6.2831853)) * 0.5 + 0.5) * metadata.z;
        amount = clamp((blade_radius - radius) / max(values.y, 0.00001), 0.0, 1.0) * values.w;
    } else if (metadata.x == 6.0) {
        let rays = max(values.y, 2.0);
        let ray = abs(cos((atan2(delta.y, delta.x) + metadata.w) * rays / 6.2831853));
        amount = pow(ray, 8.0) * clamp(1.0 - radius / max(metadata.z, 0.00001), 0.0, 1.0) * values.w;
    }
    return element_color(color, tint, amount * visibility);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = vec2<i32>(id.xy);
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);
    let aspect = f32(size.x) / max(f32(size.y), 1.0);
    let matte_pixel = textureLoad(occlusion_texture, pixel, 0);
    let use_alpha = parameters[0].z == 1.0 || parameters[0].z == 3.0;
    let matte = select(dot(matte_pixel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), matte_pixel.a, use_alpha);
    let upper = min(parameters[0].w, 1.0);
    let normalized = clamp((matte - parameters[0].y) / max(upper - parameters[0].y, 0.00001), 0.0, 1.0);
    let visibility = 1.0 - normalized * normalized * (3.0 - 2.0 * normalized);
    let source_count = min(u32(parameters[0].x), 8u);
    var color = textureLoad(input_texture, pixel, 0).rgb;
    for (var source_index = 0u; source_index < 8u; source_index = source_index + 1u) {
        if (source_index >= source_count) { continue; }
        let source_point = parameters[1u + source_index].xy;
        for (var element_index = 0u; element_index < 8u; element_index = element_index + 1u) {
            let base = 9u + element_index * 4u;
            let metadata = parameters[base];
            if (metadata.x < 0.0) { continue; }
            color = render_element(color, uv, aspect, source_point, metadata, parameters[base + 1u], parameters[base + 2u], visibility);
        }
    }
    let output_color = select(min(color, vec3<f32>(1.0)), color, parameters[0].z >= 2.0);
    textureStore(output_texture, pixel, vec4<f32>(output_color, textureLoad(input_texture, pixel, 0).a));
}
