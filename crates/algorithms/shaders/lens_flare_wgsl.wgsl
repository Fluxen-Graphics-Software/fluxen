@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
// Header followed by eight four-vec4 element records: metadata, parameters, color, extra.
@group(0) @binding(2) var<uniform> parameters: array<vec4<f32>, 33>;

fn rotate(point: vec2<f32>, angle: f32) -> vec2<f32> {
    let direction = vec2<f32>(cos(angle), sin(angle));
    return vec2<f32>(dot(point, direction), dot(point, vec2<f32>(-direction.y, direction.x)));
}

fn element_color(color: vec3<f32>, tint: vec4<f32>, amount: f32) -> vec3<f32> {
    return color + tint.rgb * amount * tint.a;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = vec2<i32>(id.xy);
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);
    let aspect = f32(size.x) / max(f32(size.y), 1.0);
    let source_point = parameters[0].xy;
    let axis = source_point - vec2<f32>(0.5);
    let source = textureLoad(input_texture, pixel, 0);
    var color = source.rgb;

    for (var index = 0u; index < 8u; index = index + 1u) {
        let base = 1u + index * 4u;
        let metadata = parameters[base];
        let kind = metadata.x;
        if (kind < 0.0) { continue; }
        var center = source_point;
        if (kind == 4.0) { center = vec2<f32>(0.5) + axis * metadata.y; }
        let delta = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y);
        let local = rotate(delta, metadata.w);
        let values = parameters[base + 1u];
        let tint = parameters[base + 2u];
        let radius = length(delta);
        var amount = 0.0;

        if (kind == 0.0) {
            let safe_radius = max(metadata.z, 0.00001);
            amount = exp(-dot(delta, delta) / (safe_radius * safe_radius)) * values.w;
        } else if (kind == 1.0) {
            let width = max(values.y - values.x, 0.00001);
            let distance = min(abs(radius - values.x) / width, 1.0);
            amount = pow(1.0 - distance, 2.0) * values.z;
        } else if (kind == 2.0) {
            let width = max(values.y, 0.00001);
            let distance = min(abs(radius - values.x) / width, 1.0);
            amount = pow(1.0 - distance, 2.0) * values.z;
        } else if (kind == 3.0) {
            let along = min(abs(local.x) / max(values.x, 0.00001), 1.0);
            let across = min(abs(local.y) / max(values.y, 0.00001), 1.0);
            amount = pow(1.0 - along, 2.0) * pow(1.0 - across, 2.0) * values.w;
        } else if (kind == 4.0) {
            let safe_radius = max(metadata.z, 0.00001);
            amount = exp(-dot(delta, delta) / (safe_radius * safe_radius)) * values.w;
        } else if (kind == 5.0) {
            let blades = max(values.z, 3.0);
            let blade_radius = (abs(cos(atan2(delta.y, delta.x) * blades / 6.2831853)) * 0.5 + 0.5) * metadata.z;
            amount = clamp((blade_radius - radius) / max(values.y, 0.00001), 0.0, 1.0) * values.w;
        } else if (kind == 6.0) {
            let rays = max(values.y, 2.0);
            let ray = abs(cos((atan2(delta.y, delta.x) + metadata.w) * rays / 6.2831853));
            amount = pow(ray, 8.0) * clamp(1.0 - radius / max(metadata.z, 0.00001), 0.0, 1.0) * values.w;
        }
        color = element_color(color, tint, amount);
    }
    let output_color = select(min(color, vec3<f32>(1.0)), color, parameters[0].w > 0.5);
    textureStore(output_texture, pixel, vec4<f32>(output_color, source.a));
}
